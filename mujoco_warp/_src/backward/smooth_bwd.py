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
"""Backward pass for rigid-body kinematics and smooth dynamics."""

import warp as wp

from mujoco_warp._src import derivative
from mujoco_warp._src import forward
from mujoco_warp._src import math
from mujoco_warp._src import smooth
from mujoco_warp._src import support
from mujoco_warp._src import util_misc
from mujoco_warp._src.backward import math_bwd
from mujoco_warp._src.backward.types_bwd import BackwardContext
from mujoco_warp._src.types import BiasType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import GainType
from mujoco_warp._src.types import IntegratorType
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import vec10
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": True})


@wp.func
def joint_quat_vjp(quat: wp.quat, tangent: wp.vec3) -> wp.quat:
  """Lifts a joint-local angular cotangent into quaternion coordinates."""
  norm2 = wp.dot(quat, quat)
  return (2.0 / norm2) * math.quat_mul_axis(quat, tangent) if norm2 > 0.0 else wp.quat()


@wp.kernel(enable_backward=False)
def _kinematics_body_wrench(
  # Model:
  nsite: int,
  site_bodyid: wp.array[int],
  site_pos: wp.array2d[wp.vec3],
  # Data in:
  xquat_in: wp.array2d[wp.quat],
  # Out:
  adj_site_xpos_out: wp.array2d[wp.vec3],
  adj_xpos_out: wp.array2d[wp.vec3],
  adj_xquat_out: wp.array2d[wp.quat],
  body_wrenches_out: wp.array2d[wp.spatial_vector],
):
  """Collects body and site pose cotangents into per-body wrenches and clears pose seeds."""
  worldid, body = wp.tid()
  rotation = xquat_in[worldid, body]
  body_force = adj_xpos_out[worldid, body] if adj_xpos_out else wp.vec3()
  body_torque = math_bwd.adj_quat_rotation(rotation, adj_xquat_out[worldid, body]) if adj_xquat_out else wp.vec3()
  wrench = wp.spatial_vector(body_torque, body_force)
  if adj_xpos_out:
    adj_xpos_out[worldid, body] = wp.vec3()
  if adj_xquat_out:
    adj_xquat_out[worldid, body] = wp.quat()
  if adj_site_xpos_out:
    site_worldid = worldid % site_pos.shape[0]
    for siteid in range(nsite):
      if site_bodyid[siteid] == body:
        pos_bar = adj_site_xpos_out[worldid, siteid]
        adj_site_xpos_out[worldid, siteid] = wp.vec3()
        offset = math.rot_vec_quat(site_pos[site_worldid, siteid], rotation)
        wrench += smooth.transform_force(pos_bar, wp.vec3(), -offset)
  body_wrenches_out[worldid, body] = wrench


@wp.kernel(enable_backward=False)
def _kinematics_joint_vjp(
  # Model:
  jnt_type: wp.array[int],
  jnt_qposadr: wp.array[int],
  jnt_bodyid: wp.array[int],
  body_subtreenum: wp.array[int],
  # Data in:
  qpos_in: wp.array2d[float],
  xpos_in: wp.array2d[wp.vec3],
  xquat_in: wp.array2d[wp.quat],
  xanchor_in: wp.array2d[wp.vec3],
  xaxis_in: wp.array2d[wp.vec3],
  # In:
  body_wrenches: wp.array2d[wp.spatial_vector],
  # Out:
  adj_qpos_out: wp.array2d[float],
):
  """Projects subtree wrenches onto joint coordinates."""
  worldid, jntid = wp.tid()
  bodyid = jnt_bodyid[jntid]
  origin = xanchor_in[worldid, jntid]
  force, torque = wp.vec3(), wp.vec3()
  for child in range(bodyid, bodyid + body_subtreenum[bodyid]):
    wrench = body_wrenches[worldid, child]
    if wrench == wp.spatial_vector():
      continue
    child_force = wp.spatial_bottom(wrench)
    force += child_force
    shifted = smooth.transform_force(child_force, wp.spatial_top(wrench), origin - xpos_in[worldid, child])
    torque += wp.spatial_top(shifted)
  if force == wp.vec3() and torque == wp.vec3():
    return
  if not adj_qpos_out:
    return
  qposadr = jnt_qposadr[jntid]
  jnttype = jnt_type[jntid]
  if jnttype == JointType.FREE or jnttype == JointType.BALL:
    if jnttype == JointType.FREE:
      for i in range(3):
        adj_qpos_out[worldid, qposadr + i] += force[i]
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
      adj_qpos_out[worldid, qposadr + i] += quat_grad[i]
  else:
    axis = xaxis_in[worldid, jntid]
    adj_qpos_out[worldid, qposadr] += wp.dot(axis, force if jnttype == JointType.SLIDE else torque)


@event_scope
def kinematics_backward(m: Model, d_in: Data, d_out: Data, d_bwd: Data):
  """Maps kinematic output gradients to qpos inputs."""
  if d_out.site_xpos.grad is None and d_out.xpos.grad is None and d_out.xquat.grad is None:
    return
  body_wrenches = wp.empty((d_bwd.nworld, m.nbody), dtype=wp.spatial_vector, requires_grad=False)
  wp.launch(
    _kinematics_body_wrench,
    dim=(d_bwd.nworld, m.nbody),
    inputs=[m.nsite, m.site_bodyid, m.site_pos, d_bwd.xquat],
    outputs=[d_out.site_xpos.grad, d_out.xpos.grad, d_out.xquat.grad, body_wrenches],
  )
  wp.launch(
    _kinematics_joint_vjp,
    dim=(d_bwd.nworld, m.njnt),
    inputs=[
      m.jnt_type,
      m.jnt_qposadr,
      m.jnt_bodyid,
      m.body_subtreenum,
      d_bwd.qpos,
      d_bwd.xpos,
      d_bwd.xquat,
      d_bwd.xanchor,
      d_bwd.xaxis,
      body_wrenches,
    ],
    outputs=[d_in.qpos.grad],
  )


@cache_kernel
def _kinematics_qpos_body(contact: bool, translation_invariant: bool):
  """Computes per-body wrenches and motion-axis contractions for qpos projection."""

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    body_rootid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_geomnum: wp.array[int],
    body_geomadr: wp.array[int],
    jnt_type: wp.array[int],
    jnt_dofadr: wp.array[int],
    dof_jntid: wp.array[int],
    geom_pos: wp.array2d[wp.vec3],
    # Data in:
    xquat_in: wp.array2d[wp.quat],
    xipos_in: wp.array2d[wp.vec3],
    xanchor_in: wp.array2d[wp.vec3],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    pose_xpos: wp.array2d[wp.vec3],
    pose_xquat: wp.array2d[wp.quat],
    adj_pos: wp.array2d[wp.vec3],
    adj_quat: wp.array2d[wp.quat],
    adj_cdof: wp.array2d[wp.spatial_vector],
    # Out:
    poses_out: wp.array2d[wp.spatial_vector],
    motions_out: wp.array2d[wp.spatial_vector],
    root_poses_out: wp.array2d[wp.vec3],
    root_motions_out: wp.array2d[wp.vec3],
  ):
    w, body = wp.tid()
    pose, motion = wp.spatial_vector(), wp.spatial_vector()
    # Preserve per-term free-root rotation contractions instead of cancelling summed wrenches.
    root_pose, root_motion = wp.vec3(), wp.vec3()
    if body > 0:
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
        point = pose_xpos[w, item]
        torque = math_bwd.adj_quat_rotation(pose_xquat[w, item], quat_bar)
        pose += smooth.transform_force(force, torque, position - point)
        if free_root:
          local_point = wp.vec3()
          if wp.static(contact):
            local_point = geom_pos[w % geom_pos.shape[0], item]
          for axis in range(3):
            s = cdof_in[w, root_dadr + 3 + axis]
            jacr = wp.spatial_top(s)
            if jacr == wp.vec3():
              jacp = wp.spatial_bottom(s)
            elif wp.static(contact) and body == root:
              jacp = wp.cross(jacr, math.rot_vec_quat(local_point, xquat_in[w, body]))
            else:
              # Rotate translation-invariant terms about COM to avoid cancelling translations.
              anchor = origin if wp.static(translation_invariant) else xanchor_in[w, root_joint]
              jacp = wp.cross(jacr, point - anchor)
            root_pose[axis] += wp.dot(jacp, force) + wp.dot(jacr, torque)
      first = body_dofadr[body]
      for dof in range(first, first + body_dofnum[body]):
        joint = dof_jntid[dof]
        if jnt_type[joint] == JointType.FREE and dof - jnt_dofadr[joint] < 3:
          continue
        motion += math.motion_cross_force(cdof_in[w, dof], adj_cdof[w, dof])
        if free_root:
          for axis in range(3):
            s = cdof_in[w, root_dadr + 3 + axis]
            if wp.static(translation_invariant):
              s = wp.spatial_vector(wp.spatial_top(s), wp.vec3())
            root_motion[axis] += wp.dot(adj_cdof[w, dof], math.motion_cross(s, cdof_in[w, dof]))
    poses_out[w, body] = pose
    motions_out[w, body] = motion
    root_poses_out[w, body] = root_pose
    root_motions_out[w, body] = root_motion

  return kernel


@cache_kernel
def _kinematics_qpos_joint(contact: bool, translation_invariant: bool):
  """Reduces subtree body wrenches onto each joint's qpos coordinates."""

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_geomnum: wp.array[int],
    body_geomadr: wp.array[int],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_bodyid: wp.array[int],
    dof_jntid: wp.array[int],
    body_subtreenum: wp.array[int],
    # Data in:
    qpos_in: wp.array2d[float],
    xipos_in: wp.array2d[wp.vec3],
    xanchor_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    adj_pos: wp.array2d[wp.vec3],
    adj_cdof: wp.array2d[wp.spatial_vector],
    adj_com: wp.array2d[wp.vec3],
    poses: wp.array2d[wp.spatial_vector],
    motions: wp.array2d[wp.spatial_vector],
    root_poses: wp.array2d[wp.vec3],
    root_motions: wp.array2d[wp.vec3],
    # Out:
    adj_qpos_out: wp.array2d[float],
  ):
    w, joint = wp.tid()
    body = jnt_bodyid[joint]
    qadr = jnt_qposadr[joint]
    dadr = jnt_dofadr[joint]
    jnttype = jnt_type[joint]
    end = body + body_subtreenum[body]

    if jnttype == JointType.FREE:
      if wp.static(not translation_invariant):
        translation = wp.vec3()
        if wp.static(contact):
          # Sum subtree geom forces in original order with compensated addition.
          first_b = body
          last_b = end - 1
          while first_b < last_b and body_geomnum[first_b] == 0:
            first_b += 1
          while last_b > first_b and body_geomnum[last_b] == 0:
            last_b -= 1
          translation_error = wp.vec3()
          for item in range(body_geomadr[first_b], body_geomadr[last_b] + body_geomnum[last_b]):
            addend = adj_pos[w, item] - translation_error
            total = translation + addend
            translation_error = (total - translation) - addend
            translation = total
        else:
          for child in range(body, end):
            translation += adj_pos[w, child]
        if adj_com:
          translation += adj_com[w, body]
        for axis in range(3):
          adj_qpos_out[w, qadr + axis] += translation[axis]
      root_pose_sum, root_motion_sum = wp.vec3(), wp.vec3()
      for child in range(body, end):
        root_pose_sum += root_poses[w, child]
        root_motion_sum += root_motions[w, child]
      q = wp.quat(qpos_in[w, qadr + 3], qpos_in[w, qadr + 4], qpos_in[w, qadr + 5], qpos_in[w, qadr + 6])
      quat_grad = joint_quat_vjp(q, root_pose_sum + root_motion_sum)
      for axis in range(4):
        adj_qpos_out[w, qadr + 3 + axis] += quat_grad[axis]
      return

    anchor = xanchor_in[w, joint]
    pose_sum, motion_sum = wp.spatial_vector(), wp.spatial_vector()
    for child in range(body, end):
      wrench = poses[w, child]
      pose_sum += smooth.transform_force(wp.spatial_bottom(wrench), wp.spatial_top(wrench), anchor - xipos_in[w, child])
      if child > body:
        motion_sum += motions[w, child]
    first = body_dofadr[body]
    for dof in range(first, first + body_dofnum[body]):
      other_joint = dof_jntid[dof]
      if jnt_type[other_joint] == JointType.FREE and dof - jnt_dofadr[other_joint] < 3:
        continue
      if dadr < dof or (other_joint == joint and jnttype == JointType.BALL):
        motion_sum += math.motion_cross_force(cdof_in[w, dof], adj_cdof[w, dof])

    if jnttype == JointType.BALL:
      tangent = wp.vec3()
      for axis in range(3):
        s = cdof_in[w, dadr + axis]
        tangent[axis] = wp.dot(wp.spatial_top(s), wp.spatial_top(pose_sum)) + wp.dot(s, motion_sum)
      q = wp.quat(qpos_in[w, qadr], qpos_in[w, qadr + 1], qpos_in[w, qadr + 2], qpos_in[w, qadr + 3])
      quat_grad = joint_quat_vjp(q, tangent)
      for axis in range(4):
        adj_qpos_out[w, qadr + axis] += quat_grad[axis]
    else:
      s = cdof_in[w, dadr]
      pose_value = (
        wp.dot(wp.spatial_bottom(s), wp.spatial_bottom(pose_sum))
        if jnttype == JointType.SLIDE
        else wp.dot(wp.spatial_top(s), wp.spatial_top(pose_sum))
      )
      adj_qpos_out[w, qadr] += pose_value + wp.dot(s, motion_sum)

  return kernel


def kinematics_qpos_vjp(
  m: Model,
  d: Data,
  adj_pos: wp.array,
  adj_quat: wp.array,
  adj_cdof: wp.array,
  res_qpos: wp.array,
  *,
  contact: bool = False,
  adj_com: wp.array | None = None,
  translation_invariant: bool = False,
):
  """Project frame-invariant pose and motion-axis cotangents into the position residual."""
  poses = wp.empty((d.nworld, m.nbody), dtype=wp.spatial_vector, requires_grad=False)
  motions = wp.empty((d.nworld, m.nbody), dtype=wp.spatial_vector, requires_grad=False)
  root_poses = wp.empty((d.nworld, m.nbody), dtype=wp.vec3, requires_grad=False)
  root_motions = wp.empty((d.nworld, m.nbody), dtype=wp.vec3, requires_grad=False)
  wp.launch(
    _kinematics_qpos_body(contact, translation_invariant),
    dim=(d.nworld, m.nbody),
    inputs=[
      m.body_rootid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_geomnum,
      m.body_geomadr,
      m.jnt_type,
      m.jnt_dofadr,
      m.dof_jntid,
      m.geom_pos,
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
    ],
    outputs=[poses, motions, root_poses, root_motions],
  )
  wp.launch(
    _kinematics_qpos_joint(contact, translation_invariant),
    dim=(d.nworld, m.njnt),
    inputs=[
      m.body_dofnum,
      m.body_dofadr,
      m.body_geomnum,
      m.body_geomadr,
      m.jnt_type,
      m.jnt_qposadr,
      m.jnt_dofadr,
      m.jnt_bodyid,
      m.dof_jntid,
      m.body_subtreenum,
      d.qpos,
      d.xipos,
      d.xanchor,
      d.cdof,
      adj_pos,
      adj_cdof,
      adj_com if not translation_invariant else None,
      poses,
      motions,
      root_poses,
      root_motions,
    ],
    outputs=[res_qpos],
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

  return kernel


@wp.func
def _rne_force_contract(ci: vec10, cv: wp.spatial_vector, ca: wp.spatial_vector, force_bar: wp.spatial_vector):
  return wp.dot(math.inert_vec(ci, ca) + math.motion_cross_force(cv, math.inert_vec(ci, cv)), force_bar)


@wp.func
def _cinert_contract(mass: float, inertia: wp.vec3, orientation: wp.quat, offset: wp.vec3, cinert_bar: vec10):
  return wp.dot(smooth.inert_com(mass, inertia, math.quat_to_mat(orientation), offset), cinert_bar)


@cache_kernel
def _rne_body_vjp(mass_only: bool, deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    module_options["deterministic_max_records"] = 1

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    opt_gravity: wp.array[wp.vec3],
    body_parentid: wp.array[int],
    body_rootid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_mass: wp.array2d[float],
    body_inertia: wp.array2d[wp.vec3],
    body_gravcomp: wp.array2d[float],
    flg_gravcomp: wp.array[int],
    # Data in:
    qvel_in: wp.array2d[float],
    xfrc_applied_in: wp.array2d[wp.spatial_vector],
    qacc_in: wp.array2d[float],
    xquat_in: wp.array2d[wp.quat],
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
    # Out:
    body_ipos_grad_out: wp.array2d[wp.vec3],
    body_iquat_grad_out: wp.array2d[wp.quat],
    body_mass_grad_out: wp.array2d[float],
    body_inertia_grad_out: wp.array2d[wp.vec3],
    adj_cvel_out: wp.array2d[wp.spatial_vector],
    adj_xipos_out: wp.array2d[wp.vec3],
    adj_xiquat_out: wp.array2d[wp.quat],
    body_force_out: wp.array2d[wp.spatial_vector],
    body_ca_bar_out: wp.array2d[wp.spatial_vector],
  ):
    worldid, bodyid = wp.tid()
    if bodyid == 0:
      if wp.static(not mass_only):
        adj_cvel_out[worldid, 0] = wp.spatial_vector()
        adj_xipos_out[worldid, 0] = wp.vec3()
        adj_xiquat_out[worldid, 0] = wp.quat()
      body_force_out[worldid, 0] = wp.spatial_vector()
      body_ca_bar_out[worldid, 0] = wp.spatial_vector()
      return

    # Accumulate body spatial acceleration and force cotangent along the ancestor chain.
    ca, force_bar = wp.spatial_vector(), wp.spatial_vector()
    lam_sign = -1.0 if wp.static(mass_only) else 1.0
    ancestor = bodyid
    while ancestor > 0:
      start = body_dofadr[ancestor]
      for dofid in range(start, start + body_dofnum[ancestor]):
        S = cdof_in[worldid, dofid]
        ca += qacc_in[worldid, dofid] * S
        if wp.static(not mass_only):
          ca += cdof_dot_in[worldid, dofid] * qvel_in[worldid, dofid]
        force_bar += (lam_sign * lam[worldid, dofid]) * S
      ancestor = body_parentid[ancestor]
    if wp.static(not mass_only) and gravity_enabled:
      gravity = opt_gravity[worldid % opt_gravity.shape[0]]
      if body_gravcomp and flg_gravcomp[0] != 0:
        gravity *= 1.0 - body_gravcomp[worldid % body_gravcomp.shape[0], bodyid]
      ca -= wp.spatial_vector(wp.vec3(), gravity)

    cv = wp.spatial_vector() if wp.static(mass_only) else cvel_in[worldid, bodyid]
    ci_bar, cv_bar, ca_bar, force = wp.grad(_rne_force_contract)(cinert_in[worldid, bodyid], cv, ca, force_bar)
    root = body_rootid[bodyid]
    mass_bar, inertia_bar, orientation_bar, offset_bar, _ = wp.grad(_cinert_contract)(
      body_mass[worldid % body_mass.shape[0], bodyid],
      body_inertia[worldid % body_inertia.shape[0], bodyid],
      xiquat_in[worldid, bodyid],
      xipos_in[worldid, bodyid] - subtree_com_in[worldid, root],
      ci_bar,
    )
    # The residual enters the parameter gradient with a minus sign. Common spatial
    # origin shifts cancel between inertia and motion, including the applied wrench.
    if body_mass_grad_out:
      wp.atomic_sub(body_mass_grad_out, worldid % body_mass.shape[0], bodyid, mass_bar)
    if body_inertia_grad_out:
      wp.atomic_sub(body_inertia_grad_out, worldid % body_inertia.shape[0], bodyid, inertia_bar)
    if body_ipos_grad_out or body_iquat_grad_out:
      inv = math.quat_inv(xquat_in[worldid, bodyid])
      if body_ipos_grad_out:
        pos_bar = offset_bar
        if wp.static(not mass_only):
          # The applied force acts at the inertial origin.
          pos_bar -= wp.cross(wp.spatial_top(xfrc_applied_in[worldid, bodyid]), wp.spatial_top(force_bar))
        wp.atomic_sub(body_ipos_grad_out, worldid % body_ipos_grad_out.shape[0], bodyid, math.rot_vec_quat(pos_bar, inv))
      if body_iquat_grad_out:
        wp.atomic_sub(body_iquat_grad_out, worldid % body_iquat_grad_out.shape[0], bodyid, math.mul_quat(inv, orientation_bar))

    if wp.static(mass_only):
      adj_xipos_out[worldid, bodyid] += offset_bar
      adj_xiquat_out[worldid, bodyid] += orientation_bar
    else:
      adj_cvel_out[worldid, bodyid] = cv_bar
      adj_xipos_out[worldid, bodyid] = offset_bar
      adj_xiquat_out[worldid, bodyid] = orientation_bar
    body_force_out[worldid, bodyid] = force
    body_ca_bar_out[worldid, bodyid] = ca_bar

  return kernel


@cache_kernel
def _rne_dof_vjp(mass_only: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    dof_bodyid: wp.array[int],
    body_subtreenum: wp.array[int],
    # Data in:
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    cdof_dot_in: wp.array2d[wp.spatial_vector],
    # In:
    lam: wp.array2d[float],
    body_force: wp.array2d[wp.spatial_vector],
    body_ca_bar: wp.array2d[wp.spatial_vector],
    # Out:
    res_qvel_out: wp.array2d[float],
    adj_cdof_out: wp.array2d[wp.spatial_vector],
    adj_cdof_dot_out: wp.array2d[wp.spatial_vector],
  ):
    worldid, dofid = wp.tid()
    bodyid = dof_bodyid[dofid]
    acc_force, acc_ca_bar = wp.spatial_vector(), wp.spatial_vector()
    for descendant in range(bodyid, bodyid + body_subtreenum[bodyid]):
      acc_force += body_force[worldid, descendant]
      acc_ca_bar += body_ca_bar[worldid, descendant]
    if wp.static(mass_only):
      adj_cdof_out[worldid, dofid] += -lam[worldid, dofid] * acc_force + qacc_in[worldid, dofid] * acc_ca_bar
    else:
      res_qvel_out[worldid, dofid] += wp.dot(acc_ca_bar, cdof_dot_in[worldid, dofid])
      adj_cdof_dot_out[worldid, dofid] = qvel_in[worldid, dofid] * acc_ca_bar
      adj_cdof_out[worldid, dofid] = lam[worldid, dofid] * acc_force + qacc_in[worldid, dofid] * acc_ca_bar

  return kernel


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
  """Velocity cotangent passed from each non-root body to its parent."""
  w, b = wp.tid()
  if body_parentid[b] > 0:
    total = wp.spatial_vector()
    first = body_dofadr[b]
    for i in range(first, first + body_dofnum[b]):
      total += math.motion_cross_force(cdof_in[w, i], adj_cdof_dot[w, i])
    children_out[w, b] = adj_cvel[w, b] + total


@wp.kernel(enable_backward=False)
def _comvel_vjp(
  # Model:
  body_parentid: wp.array[int],
  body_jntnum: wp.array[int],
  body_jntadr: wp.array[int],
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
  w, b = wp.tid()
  njnt = body_jntnum[b]
  if njnt == 0:
    return
  # Only descendants contribute here. The reverse joint scan adds the body's own terms.
  t = adj_cvel[w, b]
  for child in range(b + 1, b + body_subtreenum[b]):
    t += children[w, child]
  for j in range(njnt):
    joint = body_jntadr[b] + njnt - 1 - j
    kind = jnt_type[joint]
    first = jnt_dofadr[joint]
    angular = first + 3 if kind == JointType.FREE else first
    # Rebuild the pre-joint velocity from the body's earlier DOFs (at most five).
    u = cvel_in[w, body_parentid[b]]
    for i in range(body_dofadr[b], angular):
      u += cdof_in[w, i] * qvel_in[w, i]
    count = 3 if kind == JointType.FREE or kind == JointType.BALL else 1
    for axis in range(count):
      _cv_scatter(qvel_in, cdof_in, w, angular + count - 1 - axis, t, res_qvel_out, adj_cdof_out)
    for axis in range(count):
      i = angular + count - 1 - axis
      g = adj_cdof_dot[w, i]
      t += math.motion_cross_force(cdof_in[w, i], g)
      adj_cdof_out[w, i] -= math.motion_cross_force(u, g)
    if kind == JointType.FREE:
      for axis in range(3):
        _cv_scatter(qvel_in, cdof_in, w, first + 2 - axis, t, res_qvel_out, adj_cdof_out)


@event_scope
def _com_vel_backward(m: Model, d: Data, bc: BackwardContext, adj_cvel: wp.array, adj_cdof_dot: wp.array, adj_cdof: wp.array):
  """Adds the com-velocity reverse to res_qvel and its cdof cotangent."""
  children = wp.empty_like(d.cvel, requires_grad=False)
  wp.launch(
    _comvel_children,
    dim=(d.nworld, m.nbody),
    inputs=[m.body_parentid, m.body_dofnum, m.body_dofadr, d.cdof, adj_cvel, adj_cdof_dot],
    outputs=[children],
  )
  wp.launch(
    _comvel_vjp,
    dim=(d.nworld, m.nbody),
    inputs=[
      m.body_parentid,
      m.body_jntnum,
      m.body_jntadr,
      m.body_dofadr,
      m.jnt_type,
      m.jnt_dofadr,
      m.body_subtreenum,
      d.qvel,
      d.cdof,
      d.cvel,
      adj_cvel,
      adj_cdof_dot,
      children,
    ],
    outputs=[bc.res_qvel, adj_cdof],
  )


@event_scope
def _rne_backward(m: Model, d: Data, bc: BackwardContext, *, uses_velocity_solve: bool):
  """Contract inverse dynamics with lambda, including -adj_efc_Ma' * M * qacc_delta."""
  passive = (m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER)) != (DisableBit.SPRING | DisableBit.DAMPER)
  det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  adj_cdof = wp.empty_like(d.cdof, requires_grad=False)
  adj_cdof_dot = wp.empty_like(d.cdof_dot, requires_grad=False)
  adj_cvel = wp.empty_like(d.cvel, requires_grad=False)
  adj_xipos = wp.empty_like(d.xipos, requires_grad=False)
  adj_xiquat = wp.empty_like(d.xiquat, requires_grad=False)
  body_force = wp.empty_like(d.cfrc_int, requires_grad=False)
  body_ca_bar = wp.empty_like(d.cfrc_int, requires_grad=False)

  # Reuse the RNE adjoint with zero velocity/gravity for -adj_efc_Ma' * dM * qacc_delta.
  for mass_only in (False, True) if uses_velocity_solve else (False,):
    wp.launch(
      _rne_body_vjp(mass_only, det_atomics),
      dim=(d.nworld, m.nbody),
      inputs=[
        m.opt.gravity,
        m.body_parentid,
        m.body_rootid,
        m.body_dofnum,
        m.body_dofadr,
        m.body_mass,
        m.body_inertia,
        m.body_gravcomp if passive else None,
        m.flg_gravcomp,
        d.qvel,
        d.xfrc_applied,
        bc.qacc_delta if mass_only else d.qacc,
        d.xquat,
        d.xipos,
        d.xiquat,
        d.subtree_com,
        d.cdof,
        d.cinert,
        d.cvel,
        d.cdof_dot,
        not bool(m.opt.disableflags & DisableBit.GRAVITY),
        bc.adj_efc_Ma if mass_only else bc.lam,
      ],
      outputs=[
        m.body_ipos.grad,
        m.body_iquat.grad,
        m.body_mass.grad,
        m.body_inertia.grad,
        adj_cvel,
        adj_xipos,
        adj_xiquat,
        body_force,
        body_ca_bar,
      ],
    )
    wp.launch(
      _rne_dof_vjp(mass_only),
      dim=(d.nworld, m.nv),
      inputs=[
        m.dof_bodyid,
        m.body_subtreenum,
        d.qvel,
        bc.qacc_delta if mass_only else d.qacc,
        d.cdof_dot,
        bc.adj_efc_Ma if mass_only else bc.lam,
        body_force,
        body_ca_bar,
      ],
      outputs=[bc.res_qvel, adj_cdof, adj_cdof_dot],
    )
  _com_vel_backward(m, d, bc, adj_cvel, adj_cdof_dot, adj_cdof)
  # Accumulate the kinematic VJP of -lam' * J(q)' * xfrc_applied.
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
    outputs=[adj_xipos, adj_cdof],
  )
  # Spatial origin shifts cancel between cdof and inertias, including mass and applied wrenches.
  kinematics_qpos_vjp(m, d, adj_xipos, adj_xiquat, adj_cdof, bc.res_qpos, translation_invariant=True)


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
def _damping_contract(velocity: float, damping: float, poly: wp.vec2, dt: float, acceleration: float, solve_bar: float):
  """Contracts the velocity-dependent integration matrix with its solve cotangent."""
  phi = dt * util_misc._poly_force_deriv(damping, poly, velocity, 1) * acceleration
  return solve_bar * phi


@wp.func
def _dof_param_vjp(
  # In:
  dt: float,
  flags: int,
  velocity: float,
  acceleration: float,
  step_acceleration: float,
  lam: float,
  solve_bar: float,
  qacc_delta: float,
) -> tuple[float, float, wp.vec2]:
  """Differentiate armature and damping in both the force balance and velocity solve."""
  armature = solve_bar * qacc_delta - lam * acceleration
  if flags & DisableBit.DAMPER:
    return armature, 0.0, wp.vec2()
  # Damping multiplies velocity in the force and its derivative enters the solve.
  force = -lam * velocity
  slope = -dt * solve_bar * step_acceleration
  speed = wp.abs(velocity)
  poly = wp.vec2((force + 2.0 * slope) * speed, (force + 3.0 * slope) * speed * speed)
  return armature, force + slope, poly


@cache_kernel
def _joint_forces(deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    # A free joint writes seven spring reference coordinates.
    module_options["deterministic_max_records"] = 7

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
    jnt_stiffness: wp.array2d[float],
    jnt_stiffnesspoly: wp.array2d[wp.vec2],
    dof_jntid: wp.array[int],
    dof_damping: wp.array2d[float],
    dof_dampingpoly: wp.array2d[wp.vec2],
    actuator_trntype: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_damping: wp.array2d[float],
    actuator_dampingpoly: wp.array2d[wp.vec2],
    actuator_gear: wp.array2d[wp.spatial_vector],
    # Data in:
    qpos_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    # In:
    lam: wp.array2d[float],
    qacc_step_in: wp.array2d[float],
    adj_efc_Ma: wp.array2d[float],
    qacc_delta: wp.array2d[float],
    # Out:
    qpos_spring_grad_out: wp.array2d[float],
    jnt_stiffness_grad_out: wp.array2d[float],
    jnt_stiffnesspoly_grad_out: wp.array2d[wp.vec2],
    dof_armature_grad_out: wp.array2d[float],
    dof_damping_grad_out: wp.array2d[float],
    dof_dampingpoly_grad_out: wp.array2d[wp.vec2],
    adj_qpos_out: wp.array2d[float],
    adj_qvel_out: wp.array2d[float],
  ):
    w, i = wp.tid()
    joint = dof_jntid[i]
    # First DOF of each joint handles the whole joint spring.
    if i == jnt_dofadr[joint] and not (opt_disableflags & DisableBit.SPRING):
      stiffness = jnt_stiffness[w % jnt_stiffness.shape[0], joint]
      poly = jnt_stiffnesspoly[w % jnt_stiffnesspoly.shape[0], joint]
      # Zero spring coefficients can still have nonzero derivatives.
      if stiffness != 0.0 or not (poly == wp.vec2()) or jnt_stiffness_grad_out or jnt_stiffnesspoly_grad_out:
        stiffness_bar, poly_bar = float(0.0), wp.vec2()
        jnttype = jnt_type[joint]
        qposid = jnt_qposadr[joint]
        dofid = i
        spring_w = w % qpos_spring.shape[0]
        if jnttype == JointType.HINGE or jnttype == JointType.SLIDE:
          scalar_grad = wp.grad(_spring_contract)(
            stiffness, poly, qpos_in[w, qposid] - qpos_spring[spring_w, qposid], lam[w, dofid]
          )
          stiffness_bar, poly_bar = scalar_grad[0], scalar_grad[1]
          adj_qpos_out[w, qposid] += scalar_grad[2]
          if qpos_spring_grad_out:
            wp.atomic_sub(qpos_spring_grad_out, spring_w, qposid, scalar_grad[2])
        else:
          if jnttype == JointType.FREE:
            pos = wp.vec3(qpos_in[w, qposid], qpos_in[w, qposid + 1], qpos_in[w, qposid + 2])
            ref_pos = wp.vec3(
              qpos_spring[spring_w, qposid], qpos_spring[spring_w, qposid + 1], qpos_spring[spring_w, qposid + 2]
            )
            force_bar = wp.vec3(lam[w, dofid], lam[w, dofid + 1], lam[w, dofid + 2])
            linear_grad = wp.grad(_spring_contract)(stiffness, poly, pos - ref_pos, force_bar)
            stiffness_bar, poly_bar, pos_grad = linear_grad[0], linear_grad[1], linear_grad[2]
            for k in range(3):
              adj_qpos_out[w, qposid + k] += pos_grad[k]
              if qpos_spring_grad_out:
                wp.atomic_sub(qpos_spring_grad_out, spring_w, qposid + k, pos_grad[k])
            qposid += 3
            dofid += 3
          rot = wp.quat(qpos_in[w, qposid], qpos_in[w, qposid + 1], qpos_in[w, qposid + 2], qpos_in[w, qposid + 3])
          ref_rot = wp.quat(
            qpos_spring[spring_w, qposid],
            qpos_spring[spring_w, qposid + 1],
            qpos_spring[spring_w, qposid + 2],
            qpos_spring[spring_w, qposid + 3],
          )
          force_bar = wp.vec3(lam[w, dofid], lam[w, dofid + 1], lam[w, dofid + 2])
          rotation_grad = wp.grad(_spring_contract)(stiffness, poly, rot, ref_rot, force_bar)
          stiffness_bar += rotation_grad[0]
          poly_bar += rotation_grad[1]
          rot_grad, ref_bar = rotation_grad[2], rotation_grad[3]
          for k in range(4):
            adj_qpos_out[w, qposid + k] += rot_grad[k]
            if qpos_spring_grad_out:
              wp.atomic_add(qpos_spring_grad_out, spring_w, qposid + k, ref_bar[k])
        if jnt_stiffness_grad_out:
          wp.atomic_add(jnt_stiffness_grad_out, w % jnt_stiffness.shape[0], joint, stiffness_bar)
        if jnt_stiffnesspoly_grad_out:
          wp.atomic_add(jnt_stiffnesspoly_grad_out, w % jnt_stiffnesspoly.shape[0], joint, poly_bar)

    if dof_armature_grad_out or dof_damping_grad_out or dof_dampingpoly_grad_out:
      armature_bar, damping_bar, dpoly_bar = _dof_param_vjp(
        opt_timestep[w % opt_timestep.shape[0]],
        opt_disableflags,
        qvel_in[w, i],
        qacc_in[w, i],
        qacc_step_in[w, i],
        lam[w, i],
        adj_efc_Ma[w, i],
        qacc_delta[w, i],
      )
      if dof_armature_grad_out:
        wp.atomic_add(dof_armature_grad_out, w % dof_armature_grad_out.shape[0], i, armature_bar)
      if dof_damping_grad_out:
        wp.atomic_add(dof_damping_grad_out, w % dof_damping.shape[0], i, damping_bar)
      if dof_dampingpoly_grad_out:
        wp.atomic_add(dof_dampingpoly_grad_out, w % dof_dampingpoly.shape[0], i, dpoly_bar)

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
      # The same coefficients enter passive force and Q; poly terms make Q velocity-dependent.
      dv = -lam[w, i] * damping
      if not (poly == wp.vec2()):
        velocity = qvel_in[w, i]
        dt = opt_timestep[w % opt_timestep.shape[0]]
        deriv = wp.grad(_damping_contract)(velocity, damping, poly, dt, qacc_step_in[w, i], -adj_efc_Ma[w, i])
        dv = deriv[0] - lam[w, i] * util_misc._poly_force_deriv(damping, poly, velocity, 1)
    adj_qvel_out[w, i] += dv

  return kernel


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


@wp.func
def _actuator_contract(
  # In:
  position: float,
  joint_velocity: float,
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
  gear: float,
  actrange: wp.vec2,
  actlimited: bool,
  actearly: bool,
  ctrlrange: wp.vec2,
  ctrllimited: bool,
  forcerange: wp.vec2,
  forcelimited: bool,
  force_bar: float,
  slope_bar: float,
  state_bar: float,
  rate_bar: float,
  velocity_matrix: bool,
):
  """Contracts force, activation and the optional implicit velocity derivative."""
  # The supported hinge and slide transmissions have one scalar moment, equal to gear.
  length, velocity = gear * position, gear * joint_velocity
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
    bias, bias_velocity = float(0.0), float(0.0)
    if biastype == BiasType.AFFINE:
      bias = biasprm[0] + biasprm[1] * length + biasprm[2] * velocity
      if velocity_matrix:
        bias_velocity = biasprm[2]
    force = gain * signal + bias
    slope = gain_velocity * signal + bias_velocity
    if forcelimited:
      if force <= forcerange[0]:
        force = forcerange[0]
        slope = 0.0
      elif force >= forcerange[1]:
        force = forcerange[1]
        slope = 0.0
  # Transmitted force has one factor of gear, its velocity derivative has two.
  return force_bar * gear * force + slope_bar * gear * gear * slope + state_bar * next_activation + rate_bar * rate


@cache_kernel
def _actuator_vjp(deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    # Joint transmissions have one moment entry per scalar joint.
    module_options["deterministic_max_records"] = 1

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_actfrclimited: wp.array[bool],
    jnt_actfrcrange: wp.array2d[wp.vec2],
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
    actuator_damping: wp.array2d[float],
    actuator_dampingpoly: wp.array2d[wp.vec2],
    actuator_armature: wp.array2d[float],
    actuator_forcelimited: wp.array[bool],
    actuator_forcerange: wp.array2d[wp.vec2],
    actuator_ctrllimited: wp.array[bool],
    actuator_ctrlrange: wp.array2d[wp.vec2],
    actuator_gear: wp.array2d[wp.spatial_vector],
    # Data in:
    qpos_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    act_in: wp.array2d[float],
    ctrl_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    qfrc_actuator_in: wp.array2d[float],
    # In:
    lam: wp.array2d[float],
    qacc_step_in: wp.array2d[float],
    adj_efc_Ma: wp.array2d[float],
    qacc_delta: wp.array2d[float],
    state_bar: wp.array2d[float],
    rate_bar: wp.array2d[float],
    implicitfast: bool,
    # Out:
    actuator_dynprm_grad_out: wp.array2d[vec10],
    actuator_gainprm_grad_out: wp.array2d[vec10],
    actuator_biasprm_grad_out: wp.array2d[vec10],
    actuator_damping_grad_out: wp.array2d[float],
    actuator_dampingpoly_grad_out: wp.array2d[wp.vec2],
    actuator_armature_grad_out: wp.array2d[float],
    actuator_gear_grad_out: wp.array2d[wp.spatial_vector],
    adj_act_out: wp.array2d[float],
    adj_ctrl_out: wp.array2d[float],
    adj_qvel_out: wp.array2d[float],
    adj_qpos_out: wp.array2d[float],
  ):
    w, uid = wp.tid()
    adr = actuator_actadr[uid]
    dt = opt_timestep[w % opt_timestep.shape[0]]
    clamped = derivative._jnt_actfrc_clamped(
      jnt_dofadr, jnt_actfrclimited, jnt_actfrcrange, actuator_trntype, actuator_trnid, qfrc_actuator_in, w, uid
    )
    joint = actuator_trnid[uid][0]
    dof, qadr = jnt_dofadr[joint], jnt_qposadr[joint]
    gear = actuator_gear[w % actuator_gear.shape[0], uid][0]
    velocity = qvel_in[w, dof]
    matrix_active = implicitfast and not clamped and not (opt_disableflags & DisableBit.ACTUATION)
    force_bar = 0.0 if clamped else lam[w, dof]
    slope_bar = dt * adj_efc_Ma[w, dof] * qacc_step_in[w, dof] if matrix_active else 0.0
    grads = wp.grad(_actuator_contract)(
      qpos_in[w, qadr],
      velocity,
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
      gear,
      actuator_actrange[w % actuator_actrange.shape[0], uid],
      actuator_actlimited[uid],
      actuator_actearly[uid],
      actuator_ctrlrange[w % actuator_ctrlrange.shape[0], uid],
      actuator_ctrllimited[uid],
      actuator_forcerange[w % actuator_forcerange.shape[0], uid],
      actuator_forcelimited[uid],
      force_bar,
      slope_bar,
      state_bar[w, adr] if adr >= 0 and state_bar else 0.0,
      rate_bar[w, adr] if adr >= 0 and rate_bar else 0.0,
      matrix_active,
    )
    wp.atomic_add(adj_qpos_out, w, qadr, grads[0])
    wp.atomic_add(adj_qvel_out, w, dof, grads[1])
    if adj_ctrl_out:
      adj_ctrl_out[w, uid] += grads[2]
    if adj_act_out and adr >= 0:
      adj_act_out[w, adr] = grads[3]
    if actuator_dynprm_grad_out:
      wp.atomic_add(actuator_dynprm_grad_out, w % actuator_dynprm.shape[0], uid, grads[10])
    if actuator_gainprm_grad_out:
      wp.atomic_add(actuator_gainprm_grad_out, w % actuator_gainprm.shape[0], uid, grads[11])
    if actuator_biasprm_grad_out:
      wp.atomic_add(actuator_biasprm_grad_out, w % actuator_biasprm.shape[0], uid, grads[12])

    # Actuator armature and damping contribute to the joint even when actuation is disabled.
    if actuator_armature_grad_out or actuator_damping_grad_out or actuator_dampingpoly_grad_out or actuator_gear_grad_out:
      armature_bar, damping_bar, poly_bar = _dof_param_vjp(
        dt,
        opt_disableflags,
        velocity,
        qacc_in[w, dof],
        qacc_step_in[w, dof],
        lam[w, dof],
        adj_efc_Ma[w, dof],
        qacc_delta[w, dof],
      )
      armature_w = w % actuator_armature.shape[0]
      damping_w = w % actuator_damping.shape[0]
      poly_w = w % actuator_dampingpoly.shape[0]
      gear2 = gear * gear
      if actuator_armature_grad_out:
        wp.atomic_add(actuator_armature_grad_out, armature_w, uid, gear2 * armature_bar)
      if actuator_damping_grad_out:
        wp.atomic_add(actuator_damping_grad_out, damping_w, uid, gear2 * damping_bar)
      if actuator_dampingpoly_grad_out:
        wp.atomic_add(actuator_dampingpoly_grad_out, poly_w, uid, gear2 * poly_bar)
      if actuator_gear_grad_out:
        gear2_bar = (
          armature_bar * actuator_armature[armature_w, uid]
          + damping_bar * actuator_damping[damping_w, uid]
          + wp.dot(poly_bar, actuator_dampingpoly[poly_w, uid])
        )
        gear_bar = wp.spatial_vector()
        gear_bar[0] = grads[13] + 2.0 * gear * gear2_bar
        wp.atomic_add(actuator_gear_grad_out, w % actuator_gear.shape[0], uid, gear_bar)

  return kernel


@event_scope
def _actuation_backward(m: Model, d_in: Data, d_out: Data, d_bwd: Data, qacc_step: wp.array, bc: BackwardContext):
  """Differentiates actuator force, activation dynamics and the implicit velocity matrix."""
  wp.launch(
    _actuator_vjp(bool(m.opt.deterministic & DeterminismType.ATOMICS)),
    dim=(d_bwd.nworld, m.nactuator),
    inputs=[
      m.opt.timestep,
      m.opt.disableflags,
      m.jnt_qposadr,
      m.jnt_dofadr,
      m.jnt_actfrclimited,
      m.jnt_actfrcrange,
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
      m.actuator_damping,
      m.actuator_dampingpoly,
      m.actuator_armature,
      m.actuator_forcelimited,
      m.actuator_forcerange,
      m.actuator_ctrllimited,
      m.actuator_ctrlrange,
      m.actuator_gear,
      d_bwd.qpos,
      d_bwd.qvel,
      d_bwd.act,
      d_bwd.ctrl,
      d_bwd.qacc,
      d_bwd.qfrc_actuator,
      bc.lam,
      qacc_step,
      bc.adj_efc_Ma,
      bc.qacc_delta,
      d_out.act.grad,
      d_out.act_dot.grad,
      m.opt.integrator == IntegratorType.IMPLICITFAST,
    ],
    outputs=[
      m.actuator_dynprm.grad,
      m.actuator_gainprm.grad,
      m.actuator_biasprm.grad,
      m.actuator_damping.grad,
      m.actuator_dampingpoly.grad,
      m.actuator_armature.grad,
      m.actuator_gear.grad,
      d_out.act.grad,
      d_in.ctrl.grad,
      bc.adj_qvel,
      bc.adj_qpos,
    ],
  )


def smooth_backward(
  m: Model, d_in: Data, d_out: Data, d_bwd: Data, qacc_step: wp.array, bc: BackwardContext, *, uses_velocity_solve: bool
):
  """Contract smooth forces and inverse dynamics with the implicit multiplier.

  The integrator also contributes a direct mass derivative from
  adj_efc_Ma' * M * (qacc - qacc_step), where Q' * adj_efc_Ma is the integration seed.
  """
  # Joint springs and damping.
  wp.launch(
    _joint_forces(bool(m.opt.deterministic & DeterminismType.ATOMICS)),
    dim=(d_bwd.nworld, m.nv),
    inputs=[
      m.opt.timestep,
      m.opt.disableflags,
      m.qpos_spring,
      m.jnt_type,
      m.jnt_qposadr,
      m.jnt_dofadr,
      m.jnt_actuatorid,
      m.jnt_stiffness,
      m.jnt_stiffnesspoly,
      m.dof_jntid,
      m.dof_damping,
      m.dof_dampingpoly,
      m.actuator_trntype,
      m.actuator_trnid,
      m.actuator_damping,
      m.actuator_dampingpoly,
      m.actuator_gear,
      d_bwd.qpos,
      d_bwd.qvel,
      d_bwd.qacc,
      bc.lam,
      qacc_step,
      bc.adj_efc_Ma,
      bc.qacc_delta,
    ],
    outputs=[
      m.qpos_spring.grad,
      m.jnt_stiffness.grad,
      m.jnt_stiffnesspoly.grad,
      m.dof_armature.grad,
      m.dof_damping.grad,
      m.dof_dampingpoly.grad,
      bc.adj_qpos,
      bc.adj_qvel,
    ],
  )

  # Actuation forces, activation dynamics, and implicit velocity derivatives.
  _actuation_backward(m, d_in, d_out, d_bwd, qacc_step, bc)

  # Applied generalized and Cartesian forces.
  if d_in.qfrc_applied.requires_grad:
    wp.launch(math_bwd.accum_cols(float), dim=(d_bwd.nworld, m.nv), inputs=[bc.lam], outputs=[d_in.qfrc_applied.grad])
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
        bc.lam,
      ],
      outputs=[d_in.xfrc_applied.grad],
    )

  # Inverse dynamics and velocity kinematics.
  _rne_backward(m, d_bwd, bc, uses_velocity_solve=uses_velocity_solve)
