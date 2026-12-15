# Copyright 2026 The Newton Developers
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

from mujoco_warp._src import math
from mujoco_warp._src import smooth
from mujoco_warp._src.bwd import math_bwd
from mujoco_warp._src.bwd import util_bwd
from mujoco_warp._src.bwd.types_bwd import BackwardContext
from mujoco_warp._src.types import MJ_MINVAL
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import Model
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope
from mujoco_warp._src.warp_util import tile_sync

wp.set_module_options({"enable_backward": True})


@wp.func
def joint_quat_vjp(quat: wp.quat, tangent: wp.vec3) -> wp.quat:
  """Lifts a joint-local angular cotangent into quaternion coordinates."""
  norm2 = wp.dot(quat, quat)
  return (2.0 / norm2) * math.quat_mul_axis(quat, tangent) if norm2 > 0.0 else wp.quat()


@wp.func
def _mocap_quat_vjp(quat: wp.quat, torque: wp.vec3) -> wp.quat:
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
          quat_grad = _mocap_quat_vjp(mocap_quat_in[worldid, mocapid], torque)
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
def _kinematics_mocap_vjp(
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
  adj_mocap_quat_out[w, mocapid] += scale * _mocap_quat_vjp(mocap_quat_in[w, mocapid], torque)


def kinematics_mocap_backward(m: Model, d_bwd: Data, bc: BackwardContext, *, contact: bool = False, scale: float = -1.0):
  """Accumulates kinematic cotangents from contact and smooth dynamics into mocap inputs."""
  wp.launch(
    _kinematics_mocap_vjp,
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
  bc: BackwardContext,
  *,
  contact: bool = False,
  with_com: bool = True,
  translation_invariant: bool = False,
):
  """Project pose and motion axis gradients into the position residual.

  Contacts use geom poses. Inverse dynamics uses inertial frames and has no
  free translation derivative. Skip the COM reduction when its contribution
  cancels the change of origin in the motion axes.
  """
  adj_pos = bc.res_geom_xpos if contact else bc.adj_xipos
  adj_quat = bc.res_geom_xquat if contact else bc.adj_xiquat
  ceff = bc.ceff if with_com else None
  adj_com = bc.adj_subtree_com if with_com or not translation_invariant else None
  if with_com:
    wp.launch(
      _build_ceff,
      dim=(d.nworld, m.nbody),
      inputs=[m.body_rootid, m.body_dofnum, m.body_dofadr, m.body_subtreenum, d.cdof, bc.adj_cdof, adj_com],
      outputs=[ceff],
    )
  wp.launch_tiled(
    _kinematics_qpos_vjp(m.nbody, contact, with_com, translation_invariant),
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
      d.qpos,
      d.xquat,
      d.xipos,
      d.xanchor,
      d.subtree_com,
      d.cdof,
      d.geom_xpos if contact else d.xipos,
      d.geom_xquat if contact else d.xiquat,
      adj_pos,
      adj_quat,
      bc.adj_cdof,
      adj_com,
      ceff,
    ],
    outputs=[bc.kinematic_res_dof, bc.res_qpos],
    block_dim=util_bwd.body_tile_size(m.nbody, smooth.WORLD_SUM_BLOCK),
  )


@cache_kernel
def _xfrc_kinematics_vjp(nv: int, deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    # A body wrench reaches every DOF on its path to the root.
    module_options["deterministic_max_records"] = nv

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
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
      wp.atomic_add(adj_cdof_out, worldid, dofid, cdof_bar)
      dofid = dof_parentid[dofid]
    adj_xipos_out[worldid, bodyid] = adj_xipos_out[worldid, bodyid] + offset_bar
    if adj_subtree_com_out:
      wp.atomic_sub(adj_subtree_com_out, worldid, rootid, offset_bar)

  return kernel


def _xfrc_kinematics_backward(m: Model, d: Data, bc: BackwardContext, *, store_com: bool):
  """Accumulates the kinematic VJP of -lam.T @ J(q).T @ xfrc_applied."""
  det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  wp.launch(
    _xfrc_kinematics_vjp(m.nv if det_atomics else 0, det_atomics),
    dim=(d.nworld, m.nbody),
    inputs=[
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.dof_parentid,
      d.xfrc_applied,
      d.xipos,
      d.subtree_com,
      d.cdof,
      bc.lam,
    ],
    outputs=[bc.adj_xipos, bc.adj_subtree_com if store_com else None, bc.adj_cdof],
  )
