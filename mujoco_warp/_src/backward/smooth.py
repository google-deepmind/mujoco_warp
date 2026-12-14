# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Adjoints for rigid-body kinematics and smooth dynamics."""

import warp as wp

from mujoco_warp._src import derivative
from mujoco_warp._src import forward
from mujoco_warp._src import math
from mujoco_warp._src import smooth
from mujoco_warp._src import support
from mujoco_warp._src import util_misc
from mujoco_warp._src.backward import math as math_bwd
from mujoco_warp._src.backward import util as util_bwd
from mujoco_warp._src.backward.types import BackwardContext
from mujoco_warp._src.types import MJ_MINVAL
from mujoco_warp._src.types import BiasType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import GainType
from mujoco_warp._src.types import IntegratorType
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import TrnType
from mujoco_warp._src.types import vec10
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope
from mujoco_warp._src.warp_util import tile_sync

# Adjoint reductions use unordered atomics; deterministic backward execution is deferred.
wp.set_module_options({"enable_backward": True})


@wp.func
def joint_quat_vjp(quat: wp.quat, tangent: wp.vec3) -> wp.quat:
  """Lifts a joint-local angular cotangent into quaternion coordinates."""
  norm2 = wp.dot(quat, quat)
  return (2.0 / norm2) * math.quat_mul_axis(quat, tangent) if norm2 > 0.0 else wp.quat()


@wp.func
def mocap_quat_vjp(quat: wp.quat, torque: wp.vec3) -> wp.quat:
  """Lifts a world angular cotangent through normalization of the wxyz mocap quaternion."""
  norm2 = wp.dot(quat, quat)
  if norm2 > 0.0:
    return (2.0 / norm2) * math.mul_quat(wp.quat(0.0, torque[0], torque[1], torque[2]), quat)
  return wp.quat(0.0, 0.0, 0.0, 0.0)


@wp.func
def _body_wrench(
  # In:
  rotation: wp.quat,
  adj_xpos: wp.array2d[wp.vec3],
  adj_xquat: wp.array2d[wp.quat],
  worldid: int,
  bodyid: int,
) -> wp.spatial_vector:
  """Converts Cartesian position/orientation cotangents to a wrench about the body origin."""
  force, torque = wp.vec3(), wp.vec3()
  if adj_xpos:
    force = adj_xpos[worldid, bodyid]
  if adj_xquat:
    torque = math_bwd.adj_quat_rotation(rotation, adj_xquat[worldid, bodyid])
  return wp.spatial_vector(torque, force)


@cache_kernel
def _kinematics_vjp(nbody: int):
  """Projects joint and mocap subtree wrenches in bounded body chunks."""
  tile_size = util_bwd.body_tile_size(nbody, smooth.WORLD_SUM_CHUNK)

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    njnt: int,
    nsite: int,
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_bodyid: wp.array[int],
    site_bodyid: wp.array[int],
    site_pos: wp.array2d[wp.vec3],
    body_subtreenum: wp.array[int],
    mocap_bodyid: wp.array[int],
    # Data in:
    qpos_in: wp.array2d[float],
    mocap_quat_in: wp.array2d[wp.quat],
    xpos_in: wp.array2d[wp.vec3],
    xquat_in: wp.array2d[wp.quat],
    xanchor_in: wp.array2d[wp.vec3],
    xaxis_in: wp.array2d[wp.vec3],
    # In:
    ninput: int,
    # Out:
    adj_site_xpos_out: wp.array2d[wp.vec3],
    adj_xpos_out: wp.array2d[wp.vec3],
    adj_xquat_out: wp.array2d[wp.quat],
    adj_qpos_out: wp.array2d[float],
    adj_mocap_pos_out: wp.array2d[wp.vec3],
    adj_mocap_quat_out: wp.array2d[wp.quat],
  ):
    worldid, lane = wp.tid()
    # Taping enables pose gradients even for a state-only loss. Check the seeds
    # per world on every graph replay before doing the subtree projections.
    seeded = int(0)
    for body in range(lane, wp.static(nbody), wp.block_dim()):
      if adj_xpos_out and not (adj_xpos_out[worldid, body] == wp.vec3()):
        seeded = 1
      if adj_xquat_out and not (adj_xquat_out[worldid, body] == wp.quat()):
        seeded = 1
    if adj_site_xpos_out:
      for siteid in range(lane, nsite, wp.block_dim()):
        if not (adj_site_xpos_out[worldid, siteid] == wp.vec3()):
          seeded = 1
    if wp.tile_sum(wp.tile(seeded))[0] == 0:
      return

    site_worldid = worldid % site_pos.shape[0]
    positions = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.vec3, storage="shared")
    wrenches = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
    for body_start in range(0, wp.static(nbody), wp.static(tile_size)):
      for start in range(0, wp.static(tile_size), wp.block_dim()):
        body = body_start + start + lane
        position, wrench = wp.vec3(), wp.spatial_vector()
        if body < wp.static(nbody):
          position = xpos_in[worldid, body]
          rotation = xquat_in[worldid, body]
          wrench = _body_wrench(rotation, adj_xpos_out, adj_xquat_out, worldid, body)
          # The same lane owns this body's pose and its sites.
          if adj_xpos_out:
            adj_xpos_out[worldid, body] = wp.vec3()
          if adj_xquat_out:
            adj_xquat_out[worldid, body] = wp.quat(0.0, 0.0, 0.0, 0.0)
          if adj_site_xpos_out:
            for siteid in range(nsite):
              if site_bodyid[siteid] == body:
                pos_bar = adj_site_xpos_out[worldid, siteid]
                adj_site_xpos_out[worldid, siteid] = wp.vec3()
                offset = math.rot_vec_quat(site_pos[site_worldid, siteid], rotation)
                wrench += smooth.transform_force(pos_bar, wp.vec3(), -offset)
        wp.tile_assign(positions, wp.tile(position, preserve_type=True), offset=(start,))
        wp.tile_assign(wrenches, wp.tile(wrench, preserve_type=True), offset=(start,))

      for inputid in range(lane, ninput, wp.block_dim()):
        if inputid < njnt:
          bodyid = jnt_bodyid[inputid]
          origin = xanchor_in[worldid, inputid]
        else:
          bodyid = mocap_bodyid[inputid - njnt]
          origin = xpos_in[worldid, bodyid]
        subtree_end = wp.min(bodyid + body_subtreenum[bodyid], body_start + wp.static(tile_size))
        force, torque = wp.vec3(), wp.vec3()
        for child in range(wp.max(bodyid, body_start), subtree_end):
          position = positions[child - body_start]
          wrench = wrenches[child - body_start]
          child_force = wp.spatial_bottom(wrench)
          force += child_force
          shifted = smooth.transform_force(child_force, wp.spatial_top(wrench), origin - position)
          torque += wp.spatial_top(shifted)
        if inputid < njnt:
          qposadr = jnt_qposadr[inputid]
          jnttype = jnt_type[inputid]
          if jnttype == JointType.FREE or jnttype == JointType.BALL:
            if jnttype == JointType.FREE:
              for i in range(3):
                value = force[i]
                adj_qpos_out[worldid, qposadr + i] = adj_qpos_out[worldid, qposadr + i] + value
              qposadr += 3
            torque_local = math.rot_vec_quat(torque, math.quat_inv(xquat_in[worldid, bodyid]))
            qpos_quat = wp.quat(
              qpos_in[worldid, qposadr],
              qpos_in[worldid, qposadr + 1],
              qpos_in[worldid, qposadr + 2],
              qpos_in[worldid, qposadr + 3],
            )
            quat_grad = joint_quat_vjp(qpos_quat, torque_local)
            for i in range(4):
              value = quat_grad[i]
              adj_qpos_out[worldid, qposadr + i] = adj_qpos_out[worldid, qposadr + i] + value
          else:
            value = wp.dot(xaxis_in[worldid, inputid], torque)
            if jnttype == JointType.SLIDE:
              value = wp.dot(xaxis_in[worldid, inputid], force)
            adj_qpos_out[worldid, qposadr] = adj_qpos_out[worldid, qposadr] + value
        else:
          mocapid = inputid - njnt
          quat_grad = mocap_quat_vjp(mocap_quat_in[worldid, mocapid], torque)
          adj_mocap_pos_out[worldid, mocapid] = adj_mocap_pos_out[worldid, mocapid] + force
          adj_mocap_quat_out[worldid, mocapid] = adj_mocap_quat_out[worldid, mocapid] + quat_grad
      if wp.static(nbody > tile_size):
        # Synchronize readers before the next chunk overwrites shared storage.
        tile_sync()

  return kernel


@event_scope
def kinematics_backward(m: Model, d_in: Data, d_out: Data, d_bwd: Data):
  """Maps kinematic output gradients to qpos and mocap inputs."""
  mocap_grad = d_in.mocap_pos.grad is not None or d_in.mocap_quat.grad is not None
  ninput = m.njnt + (m.nmocap if mocap_grad else 0)
  block_dim = util_bwd.body_tile_size(m.nbody, smooth.WORLD_SUM_CHUNK)
  wp.launch_tiled(
    _kinematics_vjp(m.nbody),
    dim=d_bwd.nworld,
    block_dim=block_dim,
    inputs=[
      m.njnt,
      m.nsite,
      m.jnt_type,
      m.jnt_qposadr,
      m.jnt_bodyid,
      m.site_bodyid,
      m.site_pos,
      m.body_subtreenum,
      m.mocap_bodyid,
      d_bwd.qpos,
      d_bwd.mocap_quat,
      d_bwd.xpos,
      d_bwd.xquat,
      d_bwd.xanchor,
      d_bwd.xaxis,
      ninput,
    ],
    outputs=[
      d_out.site_xpos.grad,
      d_out.xpos.grad,
      d_out.xquat.grad,
      d_in.qpos.grad,
      d_in.mocap_pos.grad,
      d_in.mocap_quat.grad,
    ],
  )


@wp.kernel
def kinematics_mocap_vjp(
  # Model:
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_geomnum: wp.array[int],
  body_geomadr: wp.array[int],
  body_subtreenum: wp.array[int],
  mocap_bodyid: wp.array[int],
  # Data in:
  mocap_pos_in: wp.array2d[wp.vec3],
  mocap_quat_in: wp.array2d[wp.quat],
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  adj_xipos: wp.array2d[wp.vec3],
  adj_xiquat: wp.array2d[wp.quat],
  adj_geom_xpos: wp.array2d[wp.vec3],
  adj_geom_xquat: wp.array2d[wp.quat],
  adj_subtree_com: wp.array2d[wp.vec3],
  adj_cdof: wp.array2d[wp.spatial_vector],
  scale: float,
  # Out:
  adj_mocap_pos_out: wp.array2d[wp.vec3],
  adj_mocap_quat_out: wp.array2d[wp.quat],
):
  w, mocapid = wp.tid()
  root = mocap_bodyid[mocapid]
  end = root + body_subtreenum[root]
  origin = mocap_pos_in[w, mocapid]
  force, torque = wp.vec3(), wp.vec3()
  for body in range(root, end):
    if adj_xipos:
      pos_bar = adj_xipos[w, body]
      force += pos_bar
      torque += wp.cross(xipos_in[w, body] - origin, pos_bar)
      torque += math_bwd.adj_quat_rotation(xiquat_in[w, body], adj_xiquat[w, body])
    if adj_subtree_com:
      pos_bar = adj_subtree_com[w, body]
      force += pos_bar
      torque += wp.cross(subtree_com_in[w, body] - origin, pos_bar)
  if adj_geom_xpos:
    for body in range(root, end):
      start = body_geomadr[body]
      for geom in range(start, start + body_geomnum[body]):
        pos_bar = adj_geom_xpos[w, geom]
        force += pos_bar
        torque += wp.cross(geom_xpos_in[w, geom] - origin, pos_bar)
        torque += math_bwd.adj_quat_rotation(geom_xquat_in[w, geom], adj_geom_xquat[w, geom])
  if adj_cdof:
    for body in range(root, end):
      start = body_dofadr[body]
      for dof in range(start, start + body_dofnum[body]):
        value, cdof_bar = cdof_in[w, dof], adj_cdof[w, dof]
        torque += wp.cross(wp.spatial_top(value), wp.spatial_top(cdof_bar))
        torque += wp.cross(wp.spatial_bottom(value), wp.spatial_bottom(cdof_bar))
  adj_mocap_pos_out[w, mocapid] += scale * force
  adj_mocap_quat_out[w, mocapid] += scale * mocap_quat_vjp(mocap_quat_in[w, mocapid], torque)


def kinematics_mocap_backward(m: Model, d_bwd: Data, bc: BackwardContext, *, contact: bool = False, scale: float = -1.0):
  """Accumulates kinematic cotangents from contact and smooth dynamics into mocap inputs."""
  wp.launch(
    kinematics_mocap_vjp,
    dim=(d_bwd.nworld, m.nmocap),
    inputs=[
      m.body_dofnum,
      m.body_dofadr,
      m.body_geomnum,
      m.body_geomadr,
      m.body_subtreenum,
      m.mocap_bodyid,
      d_bwd.mocap_pos,
      d_bwd.mocap_quat,
      d_bwd.xipos,
      d_bwd.xiquat,
      d_bwd.geom_xpos,
      d_bwd.geom_xquat,
      d_bwd.subtree_com,
      d_bwd.cdof,
      bc.adj_xipos if not contact else None,
      bc.adj_xiquat if not contact else None,
      bc.res_geom_xpos if contact else None,
      bc.res_geom_xquat if contact else None,
      bc.adj_subtree_com,
      bc.adj_cdof,
      scale,
    ],
    outputs=[bc.adj_mocap_pos, bc.adj_mocap_quat],
  )


@wp.func
def _subtree_range(adr: wp.array[int], num: wp.array[int], body: int, count: int):
  """Return the contiguous DOF or geom range, skipping empty bodies at either end."""
  first = body
  last = body + count - 1
  while first < last and num[first] == 0:
    first += 1
  while last > first and num[last] == 0:
    last -= 1
  return adr[first], adr[last] + num[last]


@wp.kernel
def _build_ceff(
  # Model:
  body_rootid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_subtreenum: wp.array[int],
  # Data in:
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  adj_cdof: wp.array2d[wp.spatial_vector],
  adj_subtree_com: wp.array2d[wp.vec3],
  # Out:
  ceff_out: wp.array2d[wp.vec3],
):
  w, b = wp.tid()
  if b == 0 or body_rootid[b] != b:
    return
  # A fixed root can contain several independently moving trees.
  begin, end = _subtree_range(body_dofadr, body_dofnum, b, body_subtreenum[b])
  origin = wp.vec3()
  for offset in range(end - begin):
    i = end - 1 - offset
    origin += wp.cross(wp.spatial_top(cdof_in[w, i]), wp.spatial_bottom(adj_cdof[w, i]))
  ceff_out[w, b] = adj_subtree_com[w, b] - origin


@wp.kernel
def dof_to_qpos(
  # Model:
  jnt_type: wp.array[int],
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
  # Data in:
  qpos_in: wp.array2d[float],
  # In:
  adj_dof: wp.array2d[float],
  # Out:
  adj_qpos_out: wp.array2d[float],
):
  w, j = wp.tid()
  jnttype = jnt_type[j]
  qadr = jnt_qposadr[j]
  dadr = jnt_dofadr[j]
  if jnttype == JointType.FREE or jnttype == JointType.BALL:
    if jnttype == JointType.FREE:
      adj_qpos_out[w, qadr + 0] += adj_dof[w, dadr + 0]
      adj_qpos_out[w, qadr + 1] += adj_dof[w, dadr + 1]
      adj_qpos_out[w, qadr + 2] += adj_dof[w, dadr + 2]
      qadr += 3
      dadr += 3
    q = wp.quat(qpos_in[w, qadr + 0], qpos_in[w, qadr + 1], qpos_in[w, qadr + 2], qpos_in[w, qadr + 3])
    grad = wp.vec3(adj_dof[w, dadr + 0], adj_dof[w, dadr + 1], adj_dof[w, dadr + 2])
    q_bar = joint_quat_vjp(q, grad)
    adj_qpos_out[w, qadr + 0] += q_bar[0]
    adj_qpos_out[w, qadr + 1] += q_bar[1]
    adj_qpos_out[w, qadr + 2] += q_bar[2]
    adj_qpos_out[w, qadr + 3] += q_bar[3]
  else:
    adj_qpos_out[w, qadr] += adj_dof[w, dadr]


@cache_kernel
def _kinematics_qpos_vjp(nbody: int, contact: bool, with_com: bool, translation_invariant: bool):
  """Shares body wrenches across joint projections in bounded chunks."""
  tile_size = util_bwd.body_tile_size(nbody, smooth.WORLD_SUM_BLOCK)
  # RNE is invariant to translation of the entire tree. Rotate about its COM to
  # avoid subtracting large translation terms in the free joint's rotation VJP.
  rotate_about_com = translation_invariant and not with_com

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    njnt: int,
    body_rootid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_geomnum: wp.array[int],
    body_geomadr: wp.array[int],
    body_mass: wp.array2d[float],
    body_subtreemass: wp.array2d[float],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_bodyid: wp.array[int],
    dof_jntid: wp.array[int],
    geom_pos: wp.array2d[wp.vec3],
    body_subtreenum: wp.array[int],
    # Data in:
    qpos_in: wp.array2d[float],
    xquat_in: wp.array2d[wp.quat],
    xipos_in: wp.array2d[wp.vec3],
    xanchor_in: wp.array2d[wp.vec3],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    pose_xpos_in: wp.array2d[wp.vec3],
    pose_xquat_in: wp.array2d[wp.quat],
    adj_pos: wp.array2d[wp.vec3],
    adj_quat: wp.array2d[wp.quat],
    adj_cdof: wp.array2d[wp.spatial_vector],
    adj_com: wp.array2d[wp.vec3],
    ceff: wp.array2d[wp.vec3],
    # Out:
    adj_dof_out: wp.array2d[float],
    adj_qpos_out: wp.array2d[float],
  ):
    w, lane = wp.tid()
    positions = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.vec3, storage="shared")
    poses = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
    motions = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
    # Preserve per-term free-root rotation contractions instead of cancelling summed wrenches.
    root_poses = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.vec3, storage="shared")
    root_motions = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.vec3, storage="shared")
    if wp.static(with_com):
      coms = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
      root_coms = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.vec3, storage="shared")

    for body_start in range(0, wp.static(nbody), wp.static(tile_size)):
      for start in range(0, wp.static(tile_size), wp.block_dim()):
        body = body_start + start + lane
        position = wp.vec3()
        pose, motion, com = wp.spatial_vector(), wp.spatial_vector(), wp.spatial_vector()
        root_pose, root_motion, root_com = wp.vec3(), wp.vec3(), wp.vec3()
        if body > 0 and body < wp.static(nbody):
          position = xipos_in[w, body]
          root = body_rootid[body]
          origin = subtree_com_in[w, root]
          root_dadr = body_dofadr[root]
          root_joint = int(0)
          free_root = False
          if root_dadr >= 0 and body_dofnum[root] > 0:
            root_joint = dof_jntid[root_dadr]
            free_root = jnt_type[root_joint] == JointType.FREE
          first, count = body, int(1)
          if wp.static(contact):
            first = body_geomadr[body]
            count = body_geomnum[body]
          for item in range(first, first + count):
            force = adj_pos[w, item]
            quat_bar = adj_quat[w, item]
            if force == wp.vec3() and quat_bar == wp.quat():
              continue
            point = pose_xpos_in[w, item]
            torque = math_bwd.adj_quat_rotation(pose_xquat_in[w, item], quat_bar)
            pose += smooth.transform_force(force, torque, position - point)
            if free_root:
              local_point = wp.vec3()
              if wp.static(contact):
                local_point = geom_pos[w % geom_pos.shape[0], item]
              for axis in range(3):
                s = cdof_in[w, root_dadr + 3 + axis]
                jacp = util_bwd.jac_dof_pos(
                  wp.spatial_bottom(s),
                  wp.spatial_top(s),
                  point,
                  origin if wp.static(rotate_about_com) else xanchor_in[w, root_joint],
                  xquat_in[w, body],
                  local_point,
                  wp.static(contact) and body == root,
                )
                root_pose[axis] += wp.dot(jacp, force) + wp.dot(wp.spatial_top(s), torque)
          first = body_dofadr[body]
          for dof in range(first, first + body_dofnum[body]):
            joint = dof_jntid[dof]
            if jnt_type[joint] == JointType.FREE and dof - jnt_dofadr[joint] < 3:
              continue
            motion += math.motion_cross_force(cdof_in[w, dof], adj_cdof[w, dof])
            if free_root:
              for axis in range(3):
                s = cdof_in[w, root_dadr + 3 + axis]
                if wp.static(rotate_about_com):
                  s = wp.spatial_vector(wp.spatial_top(s), wp.vec3())
                root_motion[axis] += wp.dot(adj_cdof[w, dof], math.motion_cross(s, cdof_in[w, dof]))
          if wp.static(with_com):
            mass = body_subtreemass[w % body_subtreemass.shape[0], root]
            weight = float(0.0)
            if mass < MJ_MINVAL:
              weight = 1.0 if body == root else 0.0
            else:
              weight = body_mass[w % body_mass.shape[0], body] / mass
            force = weight * ceff[w, root]
            com = smooth.transform_force(force, wp.vec3(), origin - position)
            if free_root:
              for axis in range(3):
                s = cdof_in[w, root_dadr + 3 + axis]
                jacp = wp.spatial_bottom(s) + wp.cross(wp.spatial_top(s), position - origin)
                root_com[axis] = weight * wp.dot(jacp, ceff[w, root])
        wp.tile_assign(positions, wp.tile(position, preserve_type=True), offset=(start,))
        wp.tile_assign(poses, wp.tile(pose, preserve_type=True), offset=(start,))
        wp.tile_assign(motions, wp.tile(motion, preserve_type=True), offset=(start,))
        wp.tile_assign(root_poses, wp.tile(root_pose, preserve_type=True), offset=(start,))
        wp.tile_assign(root_motions, wp.tile(root_motion, preserve_type=True), offset=(start,))
        if wp.static(with_com):
          wp.tile_assign(coms, wp.tile(com, preserve_type=True), offset=(start,))
          wp.tile_assign(root_coms, wp.tile(root_com, preserve_type=True), offset=(start,))

      for joint in range(lane, njnt, wp.block_dim()):
        body = jnt_bodyid[joint]
        dadr = jnt_dofadr[joint]
        jnttype = jnt_type[joint]
        pose_sum, motion_sum, com_sum = wp.spatial_vector(), wp.spatial_vector(), wp.spatial_vector()
        root_pose_sum, root_motion_sum, root_com_sum = wp.vec3(), wp.vec3(), wp.vec3()
        end = wp.min(body + body_subtreenum[body], body_start + wp.static(tile_size))
        if jnttype == JointType.FREE:
          for child in range(wp.max(body, body_start), end):
            index = child - body_start
            root_pose_sum += root_poses[index]
            root_motion_sum += root_motions[index]
            if wp.static(with_com):
              root_com_sum += root_coms[index]
        else:
          anchor = xanchor_in[w, joint]
          for child in range(wp.max(body, body_start), end):
            index = child - body_start
            wrench = poses[index]
            force = wp.spatial_bottom(wrench)
            pose_sum += smooth.transform_force(force, wp.spatial_top(wrench), anchor - positions[index])
            if wp.static(with_com):
              com_sum += coms[index]
            if child > body:
              motion_sum += motions[index]
        if jnttype != JointType.FREE and body >= body_start and body < body_start + wp.static(tile_size):
          first = body_dofadr[body]
          for dof in range(first, first + body_dofnum[body]):
            other_joint = dof_jntid[dof]
            if jnt_type[other_joint] == JointType.FREE and dof - jnt_dofadr[other_joint] < 3:
              continue
            coupled = other_joint == joint and (jnttype == JointType.FREE or jnttype == JointType.BALL)
            if dadr < dof or coupled:
              motion_sum += math.motion_cross_force(cdof_in[w, dof], adj_cdof[w, dof])
        if jnttype == JointType.FREE:
          dadr += 3
        count = 3 if jnttype == JointType.FREE or jnttype == JointType.BALL else 1
        for axis in range(count):
          if jnttype == JointType.FREE:
            value = root_pose_sum[axis] + root_motion_sum[axis] + root_com_sum[axis]
          else:
            s = cdof_in[w, dadr + axis]
            pose_value = wp.dot(wp.spatial_top(s), wp.spatial_top(pose_sum))
            if jnttype == JointType.SLIDE:
              pose_value = wp.dot(wp.spatial_bottom(s), wp.spatial_bottom(pose_sum))
            value = pose_value + wp.dot(s, motion_sum) + wp.dot(s, com_sum)
          if body_start > 0:
            value += adj_dof_out[w, dadr + axis]
          adj_dof_out[w, dadr + axis] = value
      if wp.static(nbody > tile_size):
        # Synchronize readers before the next chunk overwrites shared storage.
        tile_sync()

    for joint in range(lane, njnt, wp.block_dim()):
      jnttype = jnt_type[joint]
      qadr = jnt_qposadr[joint]
      dadr = jnt_dofadr[joint]
      if jnttype == JointType.FREE:
        body = jnt_bodyid[joint]
        translation, translation_error = wp.vec3(), wp.vec3()
        mass_sum, mass_error = float(0.0), float(0.0)
        # Sum the subtree's geoms in their original order with compensated addition.
        if wp.static(contact):
          begin, end = _subtree_range(body_geomadr, body_geomnum, body, body_subtreenum[body])
          for item in range(begin, end):
            addend = adj_pos[w, item] - translation_error
            total = translation + addend
            translation_error = (total - translation) - addend
            translation = total
        if wp.static(with_com and not translation_invariant):
          for child in range(body, body + body_subtreenum[body]):
            if wp.static(not contact):
              translation += adj_pos[w, child]
            mass_addend = body_mass[w % body_mass.shape[0], child] - mass_error
            mass_total = mass_sum + mass_addend
            mass_error = (mass_total - mass_sum) - mass_addend
            mass_sum = mass_total
        if wp.static(not translation_invariant):
          translation += adj_com[w, body]
        if wp.static(with_com and not translation_invariant):
          mass = body_subtreemass[w % body_subtreemass.shape[0], body]
          if mass >= MJ_MINVAL:
            translation += ((mass_sum - mass) / mass) * ceff[w, body]
        for axis in range(3):
          adj_dof_out[w, dadr + axis] = translation[axis]
          adj_qpos_out[w, qadr + axis] += translation[axis]
        qadr += 3
        dadr += 3
      if jnttype == JointType.FREE or jnttype == JointType.BALL:
        q = wp.quat(qpos_in[w, qadr], qpos_in[w, qadr + 1], qpos_in[w, qadr + 2], qpos_in[w, qadr + 3])
        tangent = wp.vec3(adj_dof_out[w, dadr], adj_dof_out[w, dadr + 1], adj_dof_out[w, dadr + 2])
        quat_grad = joint_quat_vjp(q, tangent)
        for axis in range(4):
          adj_qpos_out[w, qadr + axis] += quat_grad[axis]
      else:
        adj_qpos_out[w, qadr] += adj_dof_out[w, dadr]

  return kernel


def kinematics_qpos_vjp(
  m: Model,
  d: Data,
  qpos: wp.array2d,
  adj_pos: wp.array2d,
  adj_quat: wp.array2d,
  adj_cdof: wp.array2d,
  adj_com: wp.array2d | None,
  ceff: wp.array2d | None,
  adj_dof: wp.array2d,
  adj_qpos: wp.array2d,
  *,
  contact: bool = False,
  translation_invariant: bool = False,
):
  """Maps pose, CDOF and root-COM cotangents to qpos, with model and mocap inputs fixed.

  Contact selects geometry poses; otherwise poses are body-inertial frames.
  Adds to adj_qpos and overwrites adj_dof and the root entries of ceff. Pass None
  for ceff when the COM and cdof origin contributions cancel analytically. Set
  translation_invariant for an RNE contraction with no free translation derivative.
  """
  if ceff is not None:
    wp.launch(
      _build_ceff,
      dim=(d.nworld, m.nbody),
      inputs=[m.body_rootid, m.body_dofnum, m.body_dofadr, m.body_subtreenum, d.cdof, adj_cdof, adj_com],
      outputs=[ceff],
    )
  wp.launch_tiled(
    _kinematics_qpos_vjp(m.nbody, contact, ceff is not None, translation_invariant),
    dim=d.nworld,
    inputs=[
      m.njnt,
      m.body_rootid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_geomnum,
      m.body_geomadr,
      m.body_mass,
      m.body_subtreemass,
      m.jnt_type,
      m.jnt_qposadr,
      m.jnt_dofadr,
      m.jnt_bodyid,
      m.dof_jntid,
      m.geom_pos,
      m.body_subtreenum,
      qpos,
      d.xquat,
      d.xipos,
      d.xanchor,
      d.subtree_com,
      d.cdof,
      d.geom_xpos if contact else d.xipos,
      d.geom_xquat if contact else d.xiquat,
      adj_pos,
      adj_quat,
      adj_cdof,
      adj_com,
      ceff,
    ],
    outputs=[adj_dof, adj_qpos],
    block_dim=util_bwd.body_tile_size(m.nbody, smooth.WORLD_SUM_BLOCK),
  )


@wp.func
def _spring_contract(stiffness: float, poly: wp.vec2, displacement: float, force_bar: float):
  force = -displacement * util_misc._poly_force(stiffness, poly, displacement, 0)
  return force_bar * force


@wp.func
def _spring_contract(stiffness: float, poly: wp.vec2, displacement: wp.vec3, force_bar: wp.vec3):
  k = util_misc._poly_force(stiffness, poly, wp.length(displacement), 0)
  return wp.dot(force_bar, -k * displacement)


@wp.func
def _spring_contract(stiffness: float, poly: wp.vec2, rotation: wp.quat, reference: wp.quat, force_bar: wp.vec3):
  displacement = math.quat_sub(wp.normalize(rotation), reference)
  return _spring_contract(stiffness, poly, displacement, force_bar)


@wp.func
def _spring_qpos_vjp(
  # Model:
  opt_disableflags: int,
  qpos_spring: wp.array2d[float],
  jnt_type: wp.array[int],
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
  jnt_stiffness: wp.array2d[float],
  jnt_stiffnesspoly: wp.array2d[wp.vec2],
  # Data in:
  qpos_in: wp.array2d[float],
  # In:
  worldid: int,
  jntid: int,
  lam: wp.array2d[float],
  # Out:
  qpos_spring_grad_out: wp.array2d[float],
  jnt_stiffness_grad_out: wp.array2d[float],
  jnt_stiffnesspoly_grad_out: wp.array2d[wp.vec2],
  adj_qpos_out: wp.array2d[float],
):
  jnttype = jnt_type[jntid]
  qposid = jnt_qposadr[jntid]
  dofid = jnt_dofadr[jntid]
  stiffness = jnt_stiffness[worldid % jnt_stiffness.shape[0], jntid]
  poly = jnt_stiffnesspoly[worldid % jnt_stiffnesspoly.shape[0], jntid]
  # Zero coefficients still have derivatives when fitting springs.
  has_stiffness = stiffness != 0.0 or poly[0] != 0.0 or poly[1] != 0.0
  if (opt_disableflags & DisableBit.SPRING) or (
    not has_stiffness and not jnt_stiffness_grad_out and not jnt_stiffnesspoly_grad_out
  ):
    return

  spring_worldid = worldid % qpos_spring.shape[0]
  if jnttype == JointType.HINGE or jnttype == JointType.SLIDE:
    scalar_grad = wp.grad(_spring_contract)(
      stiffness, poly, qpos_in[worldid, qposid] - qpos_spring[spring_worldid, qposid], lam[worldid, dofid]
    )
    stiffness_grad, poly_grad = scalar_grad[0], scalar_grad[1]
    adj_qpos_out[worldid, qposid] += scalar_grad[2]
    if qpos_spring_grad_out:
      wp.atomic_sub(qpos_spring_grad_out, spring_worldid, qposid, scalar_grad[2])
  else:
    stiffness_grad, poly_grad = float(0.0), wp.vec2()
    if jnttype == JointType.FREE:
      pos = wp.vec3(qpos_in[worldid, qposid], qpos_in[worldid, qposid + 1], qpos_in[worldid, qposid + 2])
      ref_pos = wp.vec3(
        qpos_spring[spring_worldid, qposid], qpos_spring[spring_worldid, qposid + 1], qpos_spring[spring_worldid, qposid + 2]
      )
      force_bar = wp.vec3(lam[worldid, dofid], lam[worldid, dofid + 1], lam[worldid, dofid + 2])
      linear_grad = wp.grad(_spring_contract)(stiffness, poly, pos - ref_pos, force_bar)
      stiffness_grad += linear_grad[0]
      poly_grad += linear_grad[1]
      pos_grad = linear_grad[2]
      for i in range(3):
        adj_qpos_out[worldid, qposid + i] += pos_grad[i]
        if qpos_spring_grad_out:
          wp.atomic_sub(qpos_spring_grad_out, spring_worldid, qposid + i, pos_grad[i])
      qposid += 3
      dofid += 3
    rot = wp.quat(
      qpos_in[worldid, qposid], qpos_in[worldid, qposid + 1], qpos_in[worldid, qposid + 2], qpos_in[worldid, qposid + 3]
    )
    ref_rot = wp.quat(
      qpos_spring[spring_worldid, qposid],
      qpos_spring[spring_worldid, qposid + 1],
      qpos_spring[spring_worldid, qposid + 2],
      qpos_spring[spring_worldid, qposid + 3],
    )
    force_bar = wp.vec3(lam[worldid, dofid], lam[worldid, dofid + 1], lam[worldid, dofid + 2])
    rotation_grad = wp.grad(_spring_contract)(stiffness, poly, rot, ref_rot, force_bar)
    stiffness_grad += rotation_grad[0]
    poly_grad += rotation_grad[1]
    rot_grad, ref_rot_grad = rotation_grad[2], rotation_grad[3]
    for i in range(4):
      adj_qpos_out[worldid, qposid + i] += rot_grad[i]
      if qpos_spring_grad_out:
        wp.atomic_add(qpos_spring_grad_out, spring_worldid, qposid + i, ref_rot_grad[i])
  if jnt_stiffness_grad_out:
    wp.atomic_add(jnt_stiffness_grad_out, worldid % jnt_stiffness.shape[0], jntid, stiffness_grad)
  if jnt_stiffnesspoly_grad_out:
    wp.atomic_add(jnt_stiffnesspoly_grad_out, worldid % jnt_stiffnesspoly.shape[0], jntid, poly_grad)


@wp.func
def _damping_contract(velocity: float, damping: float, poly: wp.vec2, dt: float, acceleration: float, solve_bar: float):
  """Contracts the velocity-dependent integration matrix with its solve cotangent."""
  phi = dt * util_misc._poly_force_deriv(damping, poly, velocity, 1) * acceleration
  return solve_bar * phi


@cache_kernel
def _joint_forces(nv: int, single_actuator: bool, deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    qpos_spring: wp.array2d[float],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_actuatorid: wp.array[int],
    jnt_actfrclimited: wp.array[bool],
    jnt_stiffness: wp.array2d[float],
    jnt_stiffnesspoly: wp.array2d[wp.vec2],
    jnt_actfrcrange: wp.array2d[wp.vec2],
    dof_jntid: wp.array[int],
    dof_damping: wp.array2d[float],
    dof_dampingpoly: wp.array2d[wp.vec2],
    actuator_trntype: wp.array[int],
    actuator_biastype: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_gainprm: wp.array2d[vec10],
    actuator_biasprm: wp.array2d[vec10],
    actuator_damping: wp.array2d[float],
    actuator_dampingpoly: wp.array2d[wp.vec2],
    actuator_forcelimited: wp.array[bool],
    actuator_forcerange: wp.array2d[wp.vec2],
    actuator_ctrllimited: wp.array[bool],
    actuator_ctrlrange: wp.array2d[wp.vec2],
    actuator_gear: wp.array2d[wp.spatial_vector],
    # Data in:
    qpos_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    ctrl_in: wp.array2d[float],
    actuator_force_in: wp.array2d[float],
    qfrc_actuator_in: wp.array2d[float],
    # In:
    actuator: wp.array[int],
    lam: wp.array2d[float],
    qacc_step_in: wp.array2d[float],
    adj_efc_Ma: wp.array2d[float],
    # Out:
    qpos_spring_grad_out: wp.array2d[float],
    jnt_stiffness_grad_out: wp.array2d[float],
    jnt_stiffnesspoly_grad_out: wp.array2d[wp.vec2],
    dof_damping_grad_out: wp.array2d[float],
    adj_qpos_out: wp.array2d[float],
    adj_qvel_out: wp.array2d[float],
    adj_ctrl_out: wp.array2d[float],
  ):
    tid = wp.tid()
    w, i = tid // wp.static(nv), tid % wp.static(nv)
    joint = dof_jntid[i]
    # One thread per DOF, with the first handling the whole joint spring.
    if i == jnt_dofadr[joint]:
      _spring_qpos_vjp(
        opt_disableflags,
        qpos_spring,
        jnt_type,
        jnt_qposadr,
        jnt_dofadr,
        jnt_stiffness,
        jnt_stiffnesspoly,
        qpos_in,
        w,
        joint,
        lam,
        qpos_spring_grad_out,
        jnt_stiffness_grad_out,
        jnt_stiffnesspoly_grad_out,
        adj_qpos_out,
      )
    dv = float(0.0)
    if not (opt_disableflags & DisableBit.DAMPER):
      damping, poly = util_misc.dof_damping_total(
        jnt_actuatorid,
        dof_jntid,
        dof_damping,
        dof_dampingpoly,
        actuator_trntype,
        actuator_trnid,
        actuator_damping,
        actuator_dampingpoly,
        actuator_gear,
        w,
        i,
      )
      # The same coefficients enter the passive force and the velocity
      # matrix Q. Only nonlinear damping makes Q depend on velocity.
      dv = -lam[w, i] * damping
      if dof_damping_grad_out or not (poly == wp.vec2()):
        velocity = qvel_in[w, i]
        dt = opt_timestep[w % opt_timestep.shape[0]]
        deriv = wp.grad(_damping_contract)(velocity, damping, poly, dt, qacc_step_in[w, i], -adj_efc_Ma[w, i])
        dv = deriv[0] - lam[w, i] * util_misc._poly_force_deriv(damping, poly, velocity, 1)
        if dof_damping_grad_out:
          wp.atomic_add(dof_damping_grad_out, w % dof_damping.shape[0], i, deriv[1])
    if wp.static(single_actuator):
      uid = actuator[joint]
      if uid >= 0 and not (opt_disableflags & DisableBit.ACTUATION):
        # tau = gear * (gain * ctrl + bias(length, velocity)). Neither
        # the gear nor the velocity slope varies on this clamp branch.
        clamped = derivative._jnt_actfrc_clamped(
          jnt_dofadr, jnt_actfrclimited, jnt_actfrcrange, actuator_trntype, actuator_trnid, qfrc_actuator_in, w, uid
        )
        bounds = actuator_forcerange[w % actuator_forcerange.shape[0], uid]
        force = actuator_force_in[w, uid]
        if not clamped and (not actuator_forcelimited[uid] or (bounds[0] < force and force < bounds[1])):
          gear = actuator_gear[w % actuator_gear.shape[0], uid][0]
          force_bar = gear * lam[w, i]
          if actuator_biastype[uid] == BiasType.AFFINE:
            bias = actuator_biasprm[w % actuator_biasprm.shape[0], uid]
            qadr = jnt_qposadr[joint]
            adj_qpos_out[w, qadr] += force_bar * gear * bias[1]
            dv += force_bar * gear * bias[2]
          limit = actuator_ctrlrange[w % actuator_ctrlrange.shape[0], uid]
          ctrl = ctrl_in[w, uid]
          if (
            (opt_disableflags & DisableBit.CLAMPCTRL)
            or not actuator_ctrllimited[uid]
            or (limit[0] <= ctrl and ctrl <= limit[1])
          ):
            adj_ctrl_out[w, uid] += force_bar * actuator_gainprm[w % actuator_gainprm.shape[0], uid][0]
    adj_qvel_out[w, i] += dv

  return kernel


def joint_forces_backward(m: Model, d_in: Data, d_bwd: Data, qacc_step: wp.array, bc: BackwardContext):
  """Apply spring, damping and independent servo derivatives in a single DOF pass."""
  actuator = bc.model_info.actuator if bc.model_info is not None else None
  wp.launch(
    _joint_forces(max(1, m.nv), actuator is not None, bool(m.opt.deterministic & DeterminismType.ATOMICS)),
    dim=d_bwd.nworld * m.nv,
    inputs=[
      m.opt.timestep,
      m.opt.disableflags,
      m.qpos_spring,
      m.jnt_type,
      m.jnt_qposadr,
      m.jnt_dofadr,
      m.jnt_actuatorid,
      m.jnt_actfrclimited,
      m.jnt_stiffness,
      m.jnt_stiffnesspoly,
      m.jnt_actfrcrange,
      m.dof_jntid,
      m.dof_damping,
      m.dof_dampingpoly,
      m.actuator_trntype,
      m.actuator_biastype,
      m.actuator_trnid,
      m.actuator_gainprm,
      m.actuator_biasprm,
      m.actuator_damping,
      m.actuator_dampingpoly,
      m.actuator_forcelimited,
      m.actuator_forcerange,
      m.actuator_ctrllimited,
      m.actuator_ctrlrange,
      m.actuator_gear,
      d_bwd.qpos,
      d_bwd.qvel,
      d_bwd.ctrl,
      d_bwd.actuator_force,
      d_bwd.qfrc_actuator,
      actuator,
      bc.lam,
      qacc_step,
      bc.y_remap,
    ],
    outputs=[
      m.qpos_spring.grad,
      m.jnt_stiffness.grad,
      m.jnt_stiffnesspoly.grad,
      m.dof_damping.grad,
      bc.adj_qpos,
      bc.adj_qvel,
      d_in.ctrl.grad,
    ],
    block_dim=128,
  )


@wp.kernel(enable_backward=False)
def _xfrc_kinematics_vjp(
  # Model:
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  dof_parentid: wp.array[int],
  # Data in:
  xfrc_applied_in: wp.array2d[wp.spatial_vector],
  xipos_in: wp.array2d[wp.vec3],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  # Out:
  adj_xipos_out: wp.array2d[wp.vec3],
  adj_subtree_com_out: wp.array2d[wp.vec3],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
):
  worldid, bodyid = wp.tid()
  wrench = xfrc_applied_in[worldid, bodyid]
  if wrench == wp.spatial_vector():
    return
  weldid = body_weldid[bodyid]
  dofnum = body_dofnum[weldid]
  if dofnum == 0:
    return

  # As in xfrc_accumulate, only loaded bodies need to visit their ancestor DOFs.
  rootid = body_rootid[bodyid]
  offset = xipos_in[worldid, bodyid] - subtree_com_in[worldid, rootid]
  force = wp.spatial_top(wrench)
  torque = wp.spatial_bottom(wrench) + wp.cross(offset, force)
  offset_bar = wp.vec3()
  dofid = body_dofadr[weldid] + dofnum - 1
  while dofid >= 0:
    qfrc_bar = -lam[worldid, dofid]
    offset_bar += qfrc_bar * wp.cross(force, wp.spatial_top(cdof_in[worldid, dofid]))
    cdof_bar = wp.spatial_vector(qfrc_bar * torque, qfrc_bar * force)
    wp.atomic_add(adj_cdof_out, worldid, dofid, cdof_bar)  # kernel_analyzer: ignore[atomic]
    dofid = dof_parentid[dofid]
  adj_xipos_out[worldid, bodyid] += offset_bar
  if adj_subtree_com_out:
    wp.atomic_sub(adj_subtree_com_out, worldid, rootid, offset_bar)  # kernel_analyzer: ignore[atomic]


def xfrc_kinematics_backward(
  m: Model, d: Data, lam: wp.array2d, xfrc_applied: wp.array2d, bc: BackwardContext, *, store_com: bool = True
):
  """Accumulates the kinematic VJP of -lam.T @ J(q).T @ xfrc_applied."""
  wp.launch(
    _xfrc_kinematics_vjp,
    dim=(d.nworld, m.nbody),
    inputs=[
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.dof_parentid,
      xfrc_applied,
      d.xipos,
      d.subtree_com,
      d.cdof,
      lam,
    ],
    outputs=[bc.adj_xipos, bc.adj_subtree_com if store_com else None, bc.adj_cdof],
  )


@wp.func
def _rne_body_force(ci: vec10, cv: wp.spatial_vector, ca: wp.spatial_vector) -> wp.spatial_vector:
  """Computes a body's spatial force from its inertia, velocity, and acceleration."""
  return math.inert_vec(ci, ca) + math.motion_cross_force(cv, math.inert_vec(ci, cv))


@wp.func
def _rne_force_contract(ci: vec10, cv: wp.spatial_vector, ca: wp.spatial_vector, force_bar: wp.spatial_vector):
  return wp.dot(_rne_body_force(ci, cv, ca), force_bar)


@wp.func
def _rne_contract(
  # In:
  ci: vec10,
  cv: wp.spatial_vector,
  ca: wp.spatial_vector,
  mass_ca: wp.spatial_vector,
  force_bar: wp.spatial_vector,
  mass_force_bar: wp.spatial_vector,
):
  return wp.dot(_rne_body_force(ci, cv, ca), force_bar) + wp.dot(math.inert_vec(ci, mass_ca), mass_force_bar)


@wp.func
def _cinert_contract(mass: float, inertia: wp.vec3, orientation: wp.quat, offset: wp.vec3, cinert_bar: vec10):
  return wp.dot(smooth.inert_com(mass, inertia, math.quat_to_mat(orientation), offset), cinert_bar)


@wp.func
def _rne_body_inputs(
  # Model:
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  cdof_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  mass_y: wp.array2d[float],
  mass_w: wp.array2d[float],
  with_mass: bool,
  worldid: int,
  bodyid: int,
):
  """Sums DOF contributions to body acceleration and force cotangents, including the mass term."""
  ca, force_bar = wp.spatial_vector(), wp.spatial_vector()
  mass_ca, mass_force_bar = wp.spatial_vector(), wp.spatial_vector()
  start = body_dofadr[bodyid]
  for i in range(start, start + body_dofnum[bodyid]):
    S = cdof_in[worldid, i]
    ca += cdof_dot_in[worldid, i] * qvel_in[worldid, i] + S * qacc_in[worldid, i]
    force_bar += lam[worldid, i] * S
    if with_mass:
      mass_ca += mass_w[worldid, i] * S
      mass_force_bar -= mass_y[worldid, i] * S
  return ca, force_bar, mass_ca, mass_force_bar


@cache_kernel
def _rne_vjp(nbody: int, with_mass: bool, mass_grad: bool, inertia_grad: bool):
  tile_size = util_bwd.body_tile_size(nbody, smooth.WORLD_SUM_BLOCK)

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    nv: int,
    opt_gravity: wp.array[wp.vec3],
    body_parentid: wp.array[int],
    body_rootid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_mass: wp.array2d[float],
    body_inertia: wp.array2d[wp.vec3],
    body_gravcomp: wp.array2d[float],
    dof_bodyid: wp.array[int],
    body_subtreenum: wp.array[int],
    # Data in:
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    xipos_in: wp.array2d[wp.vec3],
    xiquat_in: wp.array2d[wp.quat],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    cinert_in: wp.array2d[vec10],
    cvel_in: wp.array2d[wp.spatial_vector],
    cdof_dot_in: wp.array2d[wp.spatial_vector],
    # In:
    gravity_enabled: bool,
    lam: wp.array2d[float],
    mass_y: wp.array2d[float],
    mass_w: wp.array2d[float],
    # Out:
    res_qvel_out: wp.array2d[float],
    adj_cdof_out: wp.array2d[wp.spatial_vector],
    adj_cdof_dot_out: wp.array2d[wp.spatial_vector],
    adj_cvel_out: wp.array2d[wp.spatial_vector],
    adj_xipos_out: wp.array2d[wp.vec3],
    adj_xiquat_out: wp.array2d[wp.quat],
    adj_subtree_com_out: wp.array2d[wp.vec3],
    res_body_mass_out: wp.array2d[float],
    res_body_inertia_out: wp.array2d[wp.vec3],
  ):
    w, lane = wp.tid()
    ca_local = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
    force_bar_local = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
    force_tile = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
    ca_bar_tile = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
    if wp.static(with_mass):
      mass_ca_local = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
      mass_force_bar_local = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
      mass_force_tile = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
      mass_ca_bar_tile = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")

    for body_start in range(0, wp.static(nbody), wp.static(tile_size)):
      # Explicit tile shapes also work with the CPU backend's single lane.
      for start in range(0, wp.static(tile_size), wp.block_dim()):
        body = body_start + start + lane
        local_ca, local_force_bar = wp.spatial_vector(), wp.spatial_vector()
        local_mass_ca, local_mass_force_bar = wp.spatial_vector(), wp.spatial_vector()
        if body > 0 and body < wp.static(nbody):
          local_ca, local_force_bar, local_mass_ca, local_mass_force_bar = _rne_body_inputs(
            body_dofnum,
            body_dofadr,
            qvel_in,
            qacc_in,
            cdof_in,
            cdof_dot_in,
            lam,
            mass_y,
            mass_w,
            wp.static(with_mass),
            w,
            body,
          )
        wp.tile_assign(ca_local, wp.tile(local_ca, preserve_type=True), offset=(start,))
        wp.tile_assign(force_bar_local, wp.tile(local_force_bar, preserve_type=True), offset=(start,))
        if wp.static(with_mass):
          wp.tile_assign(mass_ca_local, wp.tile(local_mass_ca, preserve_type=True), offset=(start,))
          wp.tile_assign(mass_force_bar_local, wp.tile(local_mass_force_bar, preserve_type=True), offset=(start,))

      for start in range(0, wp.static(tile_size), wp.block_dim()):
        body = body_start + start + lane
        force, mass_force = wp.spatial_vector(), wp.spatial_vector()
        ca_bar, mass_ca_bar = wp.spatial_vector(), wp.spatial_vector()
        if body > 0 and body < wp.static(nbody):
          ca, force_bar = wp.spatial_vector(), wp.spatial_vector()
          mass_ca, mass_force_bar = wp.spatial_vector(), wp.spatial_vector()
          b = body
          while b > 0:
            if b >= body_start:
              ca += ca_local[b - body_start]
              force_bar += force_bar_local[b - body_start]
              if wp.static(with_mass):
                mass_ca += mass_ca_local[b - body_start]
                mass_force_bar += mass_force_bar_local[b - body_start]
            else:
              local_ca, local_force_bar, local_mass_ca, local_mass_force_bar = _rne_body_inputs(
                body_dofnum,
                body_dofadr,
                qvel_in,
                qacc_in,
                cdof_in,
                cdof_dot_in,
                lam,
                mass_y,
                mass_w,
                wp.static(with_mass),
                w,
                b,
              )
              ca += local_ca
              force_bar += local_force_bar
              if wp.static(with_mass):
                mass_ca += local_mass_ca
                mass_force_bar += local_mass_force_bar
            b = body_parentid[b]
          if gravity_enabled:
            gravity = opt_gravity[w % opt_gravity.shape[0]]
            if body_gravcomp:
              gravity *= 1.0 - body_gravcomp[w % body_gravcomp.shape[0], body]
            ca -= wp.spatial_vector(0.0, 0.0, 0.0, gravity[0], gravity[1], gravity[2])
          ci = cinert_in[w, body]
          cv = cvel_in[w, body]
          if wp.static(with_mass):
            ci_bar, cv_bar, ca_bar, mass_ca_bar, force, mass_force = wp.grad(_rne_contract)(
              ci, cv, ca, mass_ca, force_bar, mass_force_bar
            )
          else:
            ci_bar, cv_bar, ca_bar, force = wp.grad(_rne_force_contract)(ci, cv, ca, force_bar)
          adj_cvel_out[w, body] = cv_bar
          root = body_rootid[body]
          mass_bar, inertia_bar, orientation_bar, offset_bar, _ = wp.grad(_cinert_contract)(
            body_mass[w % body_mass.shape[0], body],
            body_inertia[w % body_inertia.shape[0], body],
            xiquat_in[w, body],
            xipos_in[w, body] - subtree_com_in[w, root],
            ci_bar,
          )
          adj_xipos_out[w, body] = offset_bar
          adj_xiquat_out[w, body] = orientation_bar
          if adj_subtree_com_out:
            wp.atomic_sub(adj_subtree_com_out, w, root, offset_bar)  # kernel_analyzer: ignore[atomic]
          if wp.static(mass_grad):
            wp.atomic_add(res_body_mass_out, w % body_mass.shape[0], body, mass_bar)  # kernel_analyzer: ignore[atomic]
          if wp.static(inertia_grad):
            wp.atomic_add(res_body_inertia_out, w % body_inertia.shape[0], body, inertia_bar)  # kernel_analyzer: ignore[atomic]
        elif body == 0:
          adj_cvel_out[w, 0] = wp.spatial_vector()
          adj_xipos_out[w, 0] = wp.vec3()
          adj_xiquat_out[w, 0] = wp.quat()
        wp.tile_assign(force_tile, wp.tile(force, preserve_type=True), offset=(start,))
        wp.tile_assign(ca_bar_tile, wp.tile(ca_bar, preserve_type=True), offset=(start,))
        if wp.static(with_mass):
          wp.tile_assign(mass_force_tile, wp.tile(mass_force, preserve_type=True), offset=(start,))
          wp.tile_assign(mass_ca_bar_tile, wp.tile(mass_ca_bar, preserve_type=True), offset=(start,))

      for i in range(lane, nv, wp.block_dim()):
        body = dof_bodyid[i]
        acc_force, acc_ca_bar = wp.spatial_vector(), wp.spatial_vector()
        acc_mass_force, acc_mass_ca_bar = wp.spatial_vector(), wp.spatial_vector()
        end = wp.min(body + body_subtreenum[body], body_start + wp.static(tile_size))
        for b in range(wp.max(body, body_start), end):
          acc_force += force_tile[b - body_start]
          acc_ca_bar += ca_bar_tile[b - body_start]
          if wp.static(with_mass):
            acc_mass_force += mass_force_tile[b - body_start]
            acc_mass_ca_bar += mass_ca_bar_tile[b - body_start]
        qvel_bar = wp.dot(acc_ca_bar, cdof_dot_in[w, i])
        cdof_dot_bar = qvel_in[w, i] * acc_ca_bar
        S_bar = lam[w, i] * acc_force + qacc_in[w, i] * acc_ca_bar
        if wp.static(with_mass):
          S_bar += -mass_y[w, i] * acc_mass_force + mass_w[w, i] * acc_mass_ca_bar
        res_qvel_out[w, i] += qvel_bar
        if body_start == 0:
          adj_cdof_dot_out[w, i] = cdof_dot_bar
          adj_cdof_out[w, i] = S_bar
        else:
          adj_cdof_dot_out[w, i] += cdof_dot_bar
          adj_cdof_out[w, i] += S_bar

  return kernel


@event_scope
def rne_backward(
  m: Model,
  d: Data,
  lam: wp.array2d,
  mass_y: wp.array2d | None,
  mass_w: wp.array2d | None,
  res_qpos: wp.array2d,
  res_qvel: wp.array2d,
  bc: BackwardContext,
  xfrc_applied: wp.array2d | None = None,
  body_gravcomp: wp.array2d | None = None,
  *,
  store_com: bool = True,
):
  """Adds the RNE qpos and qvel VJPs with optional -mass_y.T @ M @ mass_w.

  Set store_com to retain the direct COM cotangent for a subsequent mocap VJP.
  """
  # Keep the original CPU reduction order for cancellation-sensitive rotations.
  # On CUDA the centered projection avoids a separate reduction across each tree.
  centered = d.qpos.device.is_cuda
  store_com = store_com or not centered
  if store_com:
    bc.adj_subtree_com.zero_()
  mass_grad = m.body_mass.requires_grad
  inertia_grad = m.body_inertia.requires_grad
  if mass_grad:
    bc.res_body_mass.zero_()
  if inertia_grad:
    bc.res_body_inertia.zero_()
  block_dim = util_bwd.body_tile_size(m.nbody, smooth.WORLD_SUM_BLOCK)
  wp.launch_tiled(
    _rne_vjp(m.nbody, mass_y is not None, mass_grad, inertia_grad),
    dim=d.nworld,
    block_dim=block_dim,
    inputs=[
      m.nv,
      m.opt.gravity,
      m.body_parentid,
      m.body_rootid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_mass,
      m.body_inertia,
      body_gravcomp,
      m.dof_bodyid,
      m.body_subtreenum,
      d.qvel,
      d.qacc,
      d.xipos,
      d.xiquat,
      d.subtree_com,
      d.cdof,
      d.cinert,
      d.cvel,
      d.cdof_dot,
      not bool(m.opt.disableflags & DisableBit.GRAVITY),
      lam,
      mass_y,
      mass_w,
    ],
    outputs=[
      res_qvel,
      bc.adj_cdof,
      bc.adj_cdof_dot,
      bc.adj_cvel,
      bc.adj_xipos,
      bc.adj_xiquat,
      bc.adj_subtree_com if store_com else None,
      bc.res_body_mass if mass_grad else None,
      bc.res_body_inertia if inertia_grad else None,
    ],
  )
  comvel_backward(m, d, bc.adj_cvel, bc.adj_cdof_dot, res_qvel, bc=bc)
  if xfrc_applied is not None:
    xfrc_kinematics_backward(m, d, lam, xfrc_applied, bc, store_com=store_com)
  # A change of spatial origin shifts both cdof and the inertias. Their contributions
  # cancel in the force-motion pairing, including the mass term and applied wrenches.
  kinematics_qpos_vjp(
    m,
    d,
    d.qpos,
    bc.adj_xipos,
    bc.adj_xiquat,
    bc.adj_cdof,
    None if centered else bc.adj_subtree_com,
    None if centered else bc.ceff,
    bc.kinematic_res_dof,
    res_qpos,
    translation_invariant=True,
  )


# Reverse com_vel into qvel and cdof without materializing its Jacobian.


@wp.func
def _cv_scatter(
  # Data in:
  qvel_in: wp.array2d[float],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  w: int,
  j: int,
  t: wp.spatial_vector,
  # Out:
  res_qvel_out: wp.array2d[float],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
):
  """Scatters a running velocity cotangent t to dof j's qvel residual and cdof cotangent."""
  res_qvel_out[w, j] = res_qvel_out[w, j] + wp.dot(cdof_in[w, j], t)
  adj_cdof_out[w, j] = adj_cdof_out[w, j] + qvel_in[w, j] * t


@wp.func
def _cv_scatter3(
  # Data in:
  qvel_in: wp.array2d[float],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  w: int,
  dofid: int,
  t: wp.spatial_vector,
  # Out:
  res_qvel_out: wp.array2d[float],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
):
  for axis in range(3):
    _cv_scatter(qvel_in, cdof_in, w, dofid + 2 - axis, t, res_qvel_out, adj_cdof_out)


@wp.func
def _comvel_child(
  # Model:
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  # Data in:
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  adj_cvel: wp.array2d[wp.spatial_vector],
  adj_cdof_dot: wp.array2d[wp.spatial_vector],
  w: int,
  b: int,
) -> wp.spatial_vector:
  """Velocity cotangent passed to a parent. Free joints only occur at roots."""
  total = wp.spatial_vector()
  first = body_dofadr[b]
  for i in range(first, first + body_dofnum[b]):
    total += math.motion_cross_force(cdof_in[w, i], adj_cdof_dot[w, i])
  return adj_cvel[w, b] + total


@wp.kernel(enable_backward=False)
def _comvel_children(
  # Model:
  body_parentid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  # Data in:
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  adj_cvel: wp.array2d[wp.spatial_vector],
  adj_cdof_dot: wp.array2d[wp.spatial_vector],
  # Out:
  children_out: wp.array2d[wp.spatial_vector],
):
  w, b = wp.tid()
  if body_parentid[b] > 0:
    children_out[w, b] = _comvel_child(body_dofnum, body_dofadr, cdof_in, adj_cvel, adj_cdof_dot, w, b)


@cache_kernel
def _comvel_vjp(nbody: int):
  tile_size = util_bwd.body_tile_size(nbody, smooth.WORLD_SUM_BLOCK)

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    body_parentid: wp.array[int],
    body_jntnum: wp.array[int],
    body_jntadr: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    jnt_type: wp.array[int],
    jnt_dofadr: wp.array[int],
    body_subtreenum: wp.array[int],
    # Data in:
    qvel_in: wp.array2d[float],
    cdof_in: wp.array2d[wp.spatial_vector],
    cvel_in: wp.array2d[wp.spatial_vector],
    # In:
    adj_cvel: wp.array2d[wp.spatial_vector],
    adj_cdof_dot: wp.array2d[wp.spatial_vector],
    children: wp.array2d[wp.spatial_vector],
    # Out:
    res_qvel_out: wp.array2d[float],
    adj_cdof_out: wp.array2d[wp.spatial_vector],
  ):
    w, lane = wp.tid()
    if wp.static(nbody <= tile_size):
      local = wp.tile_empty(shape=(wp.static(tile_size),), dtype=wp.spatial_vector, storage="shared")
      for start in range(0, wp.static(tile_size), wp.block_dim()):
        b = start + lane
        bar = wp.spatial_vector()
        if b < wp.static(nbody) and body_parentid[b] > 0:
          bar = _comvel_child(body_dofnum, body_dofadr, cdof_in, adj_cvel, adj_cdof_dot, w, b)
        wp.tile_assign(local, wp.tile(bar, preserve_type=True), offset=(start,))

    for b in range(lane, wp.static(nbody), wp.block_dim()):
      njnt = body_jntnum[b]
      if njnt == 0:
        continue
      # Only descendants contribute here. The reverse joint scan adds the body's own terms.
      t = adj_cvel[w, b]
      for child in range(b + 1, b + body_subtreenum[b]):
        if wp.static(nbody <= tile_size):
          t += local[child]
        else:
          t += children[w, child]
      for j in range(njnt):
        joint = body_jntadr[b] + njnt - 1 - j
        kind = jnt_type[joint]
        first = jnt_dofadr[joint]
        angular = first + 3 if kind == JointType.FREE else first
        # Rebuild the pre-joint velocity from the body's earlier DOFs (at most five).
        # The rotational axes of a free or ball joint share this velocity.
        u = cvel_in[w, body_parentid[b]]
        for i in range(body_dofadr[b], angular):
          u += cdof_in[w, i] * qvel_in[w, i]
        if kind == JointType.FREE or kind == JointType.BALL:
          _cv_scatter3(qvel_in, cdof_in, w, angular, t, res_qvel_out, adj_cdof_out)
          for axis in range(3):
            i = angular + 2 - axis
            g = adj_cdof_dot[w, i]
            t += math.motion_cross_force(cdof_in[w, i], g)
            adj_cdof_out[w, i] -= math.motion_cross_force(u, g)
          if kind == JointType.FREE:
            _cv_scatter3(qvel_in, cdof_in, w, first, t, res_qvel_out, adj_cdof_out)
        else:
          _cv_scatter(qvel_in, cdof_in, w, first, t, res_qvel_out, adj_cdof_out)
          g = adj_cdof_dot[w, first]
          t += math.motion_cross_force(cdof_in[w, first], g)
          adj_cdof_out[w, first] -= math.motion_cross_force(u, g)

  return kernel


def comvel_backward(
  m: Model,
  d: Data,
  adj_cvel: wp.array2d,
  adj_cdof_dot: wp.array2d,
  res_qvel: wp.array2d,
  bc: BackwardContext | None = None,
):
  """Adds the com-velocity reverse to res_qvel and its cdof cotangent to the workspace."""
  if bc is None:
    from mujoco_warp._src.backward import context as adjoint

    bc = adjoint.create_backward_context(m, d)
    bc.adj_cdof.zero_()
  if m.nbody > smooth.WORLD_SUM_BLOCK:
    wp.launch(
      _comvel_children,
      dim=(d.nworld, m.nbody),
      inputs=[m.body_parentid, m.body_dofnum, m.body_dofadr, d.cdof, adj_cvel, adj_cdof_dot],
      outputs=[bc.smooth_children],
    )
  wp.launch_tiled(
    _comvel_vjp(m.nbody),
    dim=d.nworld,
    block_dim=util_bwd.body_tile_size(m.nbody, smooth.WORLD_SUM_BLOCK),
    inputs=[
      m.body_parentid,
      m.body_jntnum,
      m.body_jntadr,
      m.body_dofnum,
      m.body_dofadr,
      m.jnt_type,
      m.jnt_dofadr,
      m.body_subtreenum,
      d.qvel,
      d.cdof,
      d.cvel,
      adj_cvel,
      adj_cdof_dot,
      bc.smooth_children,
    ],
    outputs=[res_qvel, bc.adj_cdof],
  )
  return {"qvel": res_qvel, "cdof": bc.adj_cdof}


@wp.kernel(enable_backward=False)
def _xfrc_applied_vjp(
  # Model:
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  dof_parentid: wp.array[int],
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  # Out:
  adj_xfrc_applied_out: wp.array2d[wp.spatial_vector],
):
  worldid, bodyid = wp.tid()
  weldid = body_weldid[bodyid]
  dofnum = body_dofnum[weldid]
  bar = adj_xfrc_applied_out[worldid, bodyid]
  if dofnum:
    offset = xipos_in[worldid, bodyid] - subtree_com_in[worldid, body_rootid[bodyid]]
    force = wp.vec3(0.0)
    torque = wp.vec3(0.0)
    dofid = body_dofadr[weldid] + dofnum - 1
    while dofid >= 0:
      cdof = cdof_in[worldid, dofid]
      weight = lam[worldid, dofid]
      force += weight * wp.spatial_bottom(cdof)
      torque += weight * wp.spatial_top(cdof)
      dofid = dof_parentid[dofid]
    force += wp.cross(torque, offset)
    # xfrc_applied stores force followed by torque.
    bar += wp.spatial_vector(force, torque)
  adj_xfrc_applied_out[worldid, bodyid] = bar


def applied_force_backward(m: Model, d_in: Data, d_bwd: Data, lam: wp.array):
  """Accumulate each contribution to the original, possibly held, applied loads."""
  if d_in.qfrc_applied.requires_grad:
    wp.launch(util_bwd.accum_cols, dim=(d_bwd.nworld, m.nv), inputs=[lam], outputs=[d_in.qfrc_applied.grad])
  if d_in.xfrc_applied.requires_grad:
    wp.launch(
      _xfrc_applied_vjp,
      dim=(d_bwd.nworld, m.nbody),
      inputs=[
        m.body_rootid,
        m.body_weldid,
        m.body_dofnum,
        m.body_dofadr,
        m.dof_parentid,
        d_bwd.xipos,
        d_bwd.subtree_com,
        d_bwd.cdof,
        lam,
      ],
      outputs=[d_in.xfrc_applied.grad],
    )


@wp.func
def _actuator_contract(
  # In:
  length: float,
  velocity: float,
  control: float,
  activation: float,
  dt: float,
  flags: int,
  stateful: bool,
  dyntype: int,
  gaintype: int,
  biastype: int,
  dynprm: vec10,
  gainprm: vec10,
  biasprm: vec10,
  actrange: wp.vec2,
  actlimited: bool,
  actearly: bool,
  ctrlrange: wp.vec2,
  ctrllimited: bool,
  forcerange: wp.vec2,
  forcelimited: bool,
  lengthrange: wp.vec2,
  acc0: float,
  force_bar: float,
  slope_bar: float,
  state_bar: float,
  rate_bar: float,
  velocity_matrix: bool,
):
  """Contracts force, activation and the optional implicit velocity derivative."""
  if ctrllimited and not (flags & DisableBit.CLAMPCTRL):
    if control < ctrlrange[0]:
      control = ctrlrange[0]
    elif control > ctrlrange[1]:
      control = ctrlrange[1]
  rate, next_activation, signal = float(0.0), float(0.0), control
  if stateful:
    if not (flags & DisableBit.ACTUATION):
      rate = forward.scalar_act_dot(dyntype, dynprm, control, activation, 0.0)
    next_activation = support.next_act(dt, dyntype, dynprm, actrange, activation, rate, 1.0, actlimited)
    signal = next_activation if actearly else activation
  force, slope = float(0.0), float(0.0)
  if not (flags & DisableBit.ACTUATION):
    gain = gainprm[0]
    gain_velocity = float(0.0)
    if gaintype == GainType.AFFINE:
      gain += gainprm[1] * length + gainprm[2] * velocity
      if velocity_matrix:
        gain_velocity = gainprm[2]
    elif gaintype == GainType.MUSCLE:
      gain = util_misc.muscle_gain(length, velocity, lengthrange, acc0, gainprm)
      if velocity_matrix:
        gain_velocity = util_misc.muscle_gain_vel_deriv(length, velocity, lengthrange, acc0, gainprm)
    bias, bias_velocity = float(0.0), float(0.0)
    if biastype == BiasType.AFFINE:
      bias = biasprm[0] + biasprm[1] * length + biasprm[2] * velocity
      if velocity_matrix:
        bias_velocity = biasprm[2]
    elif biastype == BiasType.MUSCLE:
      bias = util_misc.muscle_bias(length, lengthrange, acc0, biasprm)
    force = gain * signal + bias
    slope = gain_velocity * signal + bias_velocity
    if forcelimited:
      if force <= forcerange[0]:
        force = forcerange[0]
        slope = 0.0
      elif force >= forcerange[1]:
        force = forcerange[1]
        slope = 0.0
  return force_bar * force + slope_bar * slope + state_bar * next_activation + rate_bar * rate


@wp.func
def _dof_actuator_force_clamped(
  # Model:
  jnt_actfrclimited: wp.array[bool],
  jnt_actfrcrange: wp.array2d[wp.vec2],
  dof_jntid: wp.array[int],
  # Data in:
  qfrc_actuator_in: wp.array2d[float],
  # In:
  worldid: int,
  dof: int,
) -> bool:
  """Checks saturation of the summed actuator force on one DOF."""
  joint = dof_jntid[dof]
  if not jnt_actfrclimited[joint]:
    return False
  bounds = jnt_actfrcrange[worldid % jnt_actfrcrange.shape[0], joint]
  force = qfrc_actuator_in[worldid, dof]
  return force <= bounds[0] or force >= bounds[1]


@cache_kernel
def _actuator_vjp(max_moment: int, deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    # One moment entry per scalar joint, or one per DOF in a tendon.
    module_options["deterministic_max_records"] = max_moment

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_actfrclimited: wp.array[bool],
    jnt_actfrcrange: wp.array2d[wp.vec2],
    dof_bodyid: wp.array[int],
    dof_jntid: wp.array[int],
    ten_J_rowadr: wp.array[int],
    actuator_trntype: wp.array[int],
    actuator_dyntype: wp.array[int],
    actuator_gaintype: wp.array[int],
    actuator_biastype: wp.array[int],
    actuator_actadr: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_dynprm: wp.array2d[vec10],
    actuator_gainprm: wp.array2d[vec10],
    actuator_biasprm: wp.array2d[vec10],
    actuator_actlimited: wp.array[bool],
    actuator_actrange: wp.array2d[wp.vec2],
    actuator_actearly: wp.array[bool],
    actuator_forcelimited: wp.array[bool],
    actuator_forcerange: wp.array2d[wp.vec2],
    actuator_ctrllimited: wp.array[bool],
    actuator_ctrlrange: wp.array2d[wp.vec2],
    actuator_gear: wp.array2d[wp.spatial_vector],
    actuator_acc0: wp.array2d[float],
    actuator_lengthrange: wp.array2d[wp.vec2],
    body_is_free: wp.array[bool],
    M_elemid: wp.array2d[int],
    # Data in:
    qvel_in: wp.array2d[float],
    act_in: wp.array2d[float],
    ctrl_in: wp.array2d[float],
    actuator_length_in: wp.array2d[float],
    moment_rownnz_in: wp.array2d[int],
    moment_rowadr_in: wp.array2d[int],
    moment_colind_in: wp.array2d[int],
    actuator_moment_in: wp.array2d[float],
    actuator_velocity_in: wp.array2d[float],
    qfrc_actuator_in: wp.array2d[float],
    # In:
    lam: wp.array2d[float],
    qacc_step_in: wp.array2d[float],
    adj_efc_Ma: wp.array2d[float],
    state_bar: wp.array2d[float],
    rate_bar: wp.array2d[float],
    implicitfast: bool,
    # Out:
    adj_act_out: wp.array2d[float],
    adj_ctrl_out: wp.array2d[float],
    adj_qvel_out: wp.array2d[float],
    adj_qpos_out: wp.array2d[float],
    res_length_out: wp.array2d[float],
    res_J_out: wp.array2d[float],
  ):
    w, uid = wp.tid()
    adr = actuator_actadr[uid]
    start = moment_rowadr_in[w, uid]
    count = moment_rownnz_in[w, uid]
    dt = opt_timestep[w % opt_timestep.shape[0]]
    # Joint force limits also mask the forward implicit matrix. Apply that mask before
    # computing its contractions, independently of per-DOF force saturation below.
    matrix_active = implicitfast and not (opt_disableflags & DisableBit.ACTUATION)
    if matrix_active:
      matrix_active = not derivative._jnt_actfrc_clamped(
        jnt_dofadr, jnt_actfrclimited, jnt_actfrcrange, actuator_trntype, actuator_trnid, qfrc_actuator_in, w, uid
      )
    # Moment columns are sorted. If all are ancestors of the last DOF, their mass-matrix
    # block is complete and the contraction factors into two dot products.
    last_dof = moment_colind_in[w, start + count - 1] if count else 0
    complete_chain = bool(True)
    moment_adj, moment_acceleration = float(0.0), float(0.0)
    force_bar, slope_bar = float(0.0), float(0.0)
    for k in range(start, start + count):
      i = moment_colind_in[w, k]
      Ji = actuator_moment_in[w, k]
      if not _dof_actuator_force_clamped(jnt_actfrclimited, jnt_actfrcrange, dof_jntid, qfrc_actuator_in, w, i):
        force_bar += Ji * lam[w, i]
      if matrix_active:
        complete_chain = complete_chain and util_bwd.implicit_pair(dof_bodyid, body_is_free, M_elemid, last_dof, i)
        moment_adj += Ji * adj_efc_Ma[w, i]
        moment_acceleration += Ji * qacc_step_in[w, i]
    if matrix_active and complete_chain:
      slope_bar = dt * moment_adj * moment_acceleration
    elif matrix_active:
      # Retain the stored mass sparsity and the full standalone free-body blocks.
      for k in range(start, start + count):
        i = moment_colind_in[w, k]
        weighted_moment = dt * adj_efc_Ma[w, i] * actuator_moment_in[w, k]
        for l in range(start, start + count):
          j = moment_colind_in[w, l]
          if util_bwd.implicit_pair(dof_bodyid, body_is_free, M_elemid, i, j):
            slope_bar += weighted_moment * actuator_moment_in[w, l] * qacc_step_in[w, j]
    grads = wp.grad(_actuator_contract)(
      actuator_length_in[w, uid],
      actuator_velocity_in[w, uid],
      ctrl_in[w, uid],
      act_in[w, adr] if adr >= 0 else 0.0,
      dt,
      opt_disableflags,
      adr >= 0,
      actuator_dyntype[uid],
      actuator_gaintype[uid],
      actuator_biastype[uid],
      actuator_dynprm[w % actuator_dynprm.shape[0], uid],
      actuator_gainprm[w % actuator_gainprm.shape[0], uid],
      actuator_biasprm[w % actuator_biasprm.shape[0], uid],
      actuator_actrange[w % actuator_actrange.shape[0], uid],
      actuator_actlimited[uid],
      actuator_actearly[uid],
      actuator_ctrlrange[w % actuator_ctrlrange.shape[0], uid],
      actuator_ctrllimited[uid],
      actuator_forcerange[w % actuator_forcerange.shape[0], uid],
      actuator_forcelimited[uid],
      actuator_lengthrange[w % actuator_lengthrange.shape[0], uid],
      actuator_acc0[w % actuator_acc0.shape[0], uid],
      force_bar,
      slope_bar,
      state_bar[w, adr] if adr >= 0 and state_bar else 0.0,
      rate_bar[w, adr] if adr >= 0 and rate_bar else 0.0,
      matrix_active,
    )
    length_grad, velocity_grad, control_grad, activation_grad = grads[0], grads[1], grads[2], grads[3]
    # The cotangents enter the contract linearly, so their derivatives recover its outputs.
    force, force_velocity = grads[22], grads[23]
    if adj_ctrl_out:
      adj_ctrl_out[w, uid] += control_grad
    if adj_act_out and adr >= 0:
      adj_act_out[w, adr] = activation_grad
    if opt_disableflags & DisableBit.ACTUATION:
      return
    is_tendon = actuator_trntype[uid] == TrnType.TENDON
    tendon = actuator_trnid[uid][0]
    gear = actuator_gear[w % actuator_gear.shape[0], uid][0]
    if is_tendon:
      wp.atomic_sub(res_length_out, w, tendon, gear * length_grad)  # kernel_analyzer: ignore[atomic]
    matrix_scale = dt * force_velocity
    for k in range(start, start + count):
      i = moment_colind_in[w, k]
      Ji = actuator_moment_in[w, k]
      wp.atomic_add(adj_qvel_out, w, i, Ji * velocity_grad)  # kernel_analyzer: ignore[atomic]
      if not is_tendon:
        # Direct joint transmissions are restricted to scalar joints.
        qadr = jnt_qposadr[dof_jntid[i]]
        wp.atomic_add(adj_qpos_out, w, qadr, Ji * length_grad)  # kernel_analyzer: ignore[atomic]
      else:
        moment_bar = velocity_grad * qvel_in[w, i]
        if not _dof_actuator_force_clamped(jnt_actfrclimited, jnt_actfrcrange, dof_jntid, qfrc_actuator_in, w, i):
          moment_bar += force * lam[w, i]
        if matrix_active and complete_chain:
          moment_bar += matrix_scale * (adj_efc_Ma[w, i] * moment_acceleration + qacc_step_in[w, i] * moment_adj)
        elif matrix_active:
          adj_i, acceleration_i = adj_efc_Ma[w, i], qacc_step_in[w, i]
          for l in range(start, start + count):
            j = moment_colind_in[w, l]
            if util_bwd.implicit_pair(dof_bodyid, body_is_free, M_elemid, i, j):
              moment_bar += (
                matrix_scale * actuator_moment_in[w, l] * (adj_i * qacc_step_in[w, j] + adj_efc_Ma[w, j] * acceleration_i)
              )
        wp.atomic_sub(res_J_out, w, ten_J_rowadr[tendon] + k - start, gear * moment_bar)  # kernel_analyzer: ignore[atomic]

  return kernel


def actuation_backward(m: Model, d_in: Data, d_out: Data, d_bwd: Data, qacc_step: wp.array, bc: BackwardContext):
  """Differentiates actuator force, activation dynamics and the implicit velocity matrix."""
  implicitfast = m.opt.integrator == IntegratorType.IMPLICITFAST
  det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  wp.launch(
    _actuator_vjp(max(1, m.max_ten_J_rownnz) if det_atomics else 0, det_atomics),
    (d_in.nworld, m.nactuator),
    inputs=[
      m.opt.timestep,
      m.opt.disableflags,
      m.jnt_qposadr,
      m.jnt_dofadr,
      m.jnt_actfrclimited,
      m.jnt_actfrcrange,
      m.dof_bodyid,
      m.dof_jntid,
      m.ten_J_rowadr,
      m.actuator_trntype,
      m.actuator_dyntype,
      m.actuator_gaintype,
      m.actuator_biastype,
      m.actuator_actadr,
      m.actuator_trnid,
      m.actuator_dynprm,
      m.actuator_gainprm,
      m.actuator_biasprm,
      m.actuator_actlimited,
      m.actuator_actrange,
      m.actuator_actearly,
      m.actuator_forcelimited,
      m.actuator_forcerange,
      m.actuator_ctrllimited,
      m.actuator_ctrlrange,
      m.actuator_gear,
      m.actuator_acc0,
      m.actuator_lengthrange,
      m.body_is_free,
      m.M_elemid,
      d_in.qvel,
      d_in.act,
      d_in.ctrl,
      d_bwd.actuator_length,
      d_bwd.moment_rownnz,
      d_bwd.moment_rowadr,
      d_bwd.moment_colind,
      d_bwd.actuator_moment,
      d_bwd.actuator_velocity,
      d_bwd.qfrc_actuator,
      bc.lam,
      qacc_step,
      bc.y_remap,
      d_out.act.grad,
      d_out.act_dot.grad,
      implicitfast,
    ],
    outputs=[d_out.act.grad, d_in.ctrl.grad, bc.adj_qvel, bc.adj_qpos, bc.res_ten_length, bc.res_ten_J],
  )
