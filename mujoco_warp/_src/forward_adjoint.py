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
"""VJPs for time integration, smooth dynamics, and forward kinematics."""

import warp as wp

from mujoco_warp._src import adjoint_util
from mujoco_warp._src import forward
from mujoco_warp._src import math
from mujoco_warp._src import model_adjoint
from mujoco_warp._src import smooth
from mujoco_warp._src import smooth_adjoint
from mujoco_warp._src import smooth_flex_adjoint
from mujoco_warp._src import smooth_kinematics_adjoint
from mujoco_warp._src import smooth_tendon_adjoint
from mujoco_warp._src import support
from mujoco_warp._src import util_misc
from mujoco_warp._src.types import BackwardContext
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import IntegratorType
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import mat66
from mujoco_warp._src.types import vec6
from mujoco_warp._src.types import vec10
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

# Adjoint reductions use unordered atomics; deterministic backward execution is deferred.
wp.set_module_options({"enable_backward": True})


@wp.func
def _next_velocity3(
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  # In:
  worldid: int,
  dofadr: int,
  timestep: float,
  # Data out:
  qvel_out: wp.array2d[float],
) -> wp.vec3:
  """Writes and returns the next velocities of three consecutive dofs."""
  return wp.vec3(
    forward.next_velocity(qvel_in, worldid, dofadr, timestep, qacc_in[worldid, dofadr], 1.0, qvel_out),
    forward.next_velocity(qvel_in, worldid, dofadr + 1, timestep, qacc_in[worldid, dofadr + 1], 1.0, qvel_out),
    forward.next_velocity(qvel_in, worldid, dofadr + 2, timestep, qacc_in[worldid, dofadr + 2], 1.0, qvel_out),
  )


@wp.kernel
def _advance_state(
  # Model:
  opt_timestep: wp.array[float],
  jnt_type: wp.array[int],
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
  # Data in:
  qpos_in: wp.array2d[float],
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  # Data out:
  qpos_out: wp.array2d[float],
  qvel_out: wp.array2d[float],
):
  """Replays forward state integration; launched with adjoint=True for its VJP."""
  worldid, jntid = wp.tid()
  dt = opt_timestep[worldid % opt_timestep.shape[0]]
  jnttype = jnt_type[jntid]
  qadr = jnt_qposadr[jntid]
  dadr = jnt_dofadr[jntid]
  qvel_lin = wp.vec3(0.0, 0.0, 0.0)
  qvel_ang = wp.vec3(0.0, 0.0, 0.0)

  if jnttype == JointType.FREE:
    qvel_lin = _next_velocity3(qvel_in, qacc_in, worldid, dadr, dt, qvel_out)
    qvel_ang = _next_velocity3(qvel_in, qacc_in, worldid, dadr + 3, dt, qvel_out)
  elif jnttype == JointType.BALL:
    qvel_ang = _next_velocity3(qvel_in, qacc_in, worldid, dadr, dt, qvel_out)
  else:
    v = forward.next_velocity(qvel_in, worldid, dadr, dt, qacc_in[worldid, dadr], 1.0, qvel_out)
    qvel_lin = wp.vec3(v, 0.0, 0.0)

  forward.next_position(qpos_in, jnttype, qadr, dt, worldid, qvel_lin, qvel_ang, qpos_out)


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
  copied_wrench_grad: wp.array2d[wp.spatial_vector],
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
  # A held wrench also has a direct path through the state copy, even on fixed bodies.
  if copied_wrench_grad:
    bar += copied_wrench_grad[worldid, bodyid]
  adj_xfrc_applied_out[worldid, bodyid] = bar


@wp.func
def _damping_contract(velocity: float, damping: float, poly: wp.vec2, dt: float, acceleration: float, solve_bar: float):
  """Contracts the velocity-dependent integration matrix with its solve cotangent."""
  phi = dt * util_misc._poly_force_deriv(damping, poly, velocity, 1) * acceleration
  return solve_bar * phi


@wp.kernel(enable_backward=False)
def _damping_vjp(
  # Model:
  opt_timestep: wp.array[float],
  jnt_actuatorid: wp.array[int],
  dof_jntid: wp.array[int],
  dof_damping: wp.array2d[float],
  dof_dampingpoly: wp.array2d[wp.vec2],
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  actuator_damping: wp.array2d[float],
  actuator_dampingpoly: wp.array2d[wp.vec2],
  actuator_gear: wp.array2d[wp.spatial_vector],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  # In:
  y: wp.array2d[float],
  # Out:
  adj_qvel_out: wp.array2d[float],
  dof_damping_grad_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  dt = opt_timestep[worldid % opt_timestep.shape[0]]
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
    worldid,
    dofid,
  )
  derivatives = wp.grad(_damping_contract)(
    qvel_in[worldid, dofid], damping, poly, dt, qacc_in[worldid, dofid], -y[worldid, dofid]
  )
  adj_qvel_out[worldid, dofid] += derivatives[0]
  if dof_damping_grad_out:
    # dof_damping_total adds the DOF coefficient to the actuator contribution.
    wp.atomic_add(
      dof_damping_grad_out, worldid % dof_damping.shape[0], dofid, derivatives[1]
    )  # kernel_analyzer: ignore[atomic]


@wp.kernel(enable_backward=False)
def _implicit_free_body_backward(
  # Model:
  opt_timestep: wp.array[float],
  body_dofadr: wp.array[int],
  body_freeadr: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  xpos_in: wp.array2d[wp.vec3],
  xquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  crb_in: wp.array2d[vec10],
  # In:
  free_block: wp.array2d[mat66],
  qacc_advance: wp.array2d[float],
  adj_qacc: wp.array2d[float],
  # Out:
  y_out: wp.array2d[float],
  adj_qvel_out: wp.array2d[float],
  adj_dof_out: wp.array2d[float],
):
  """Transposes the free-body solve and contracts its gyroscopic state derivatives."""
  worldid, freeid = wp.tid()
  bodyid = body_freeadr[freeid]
  dofadr = body_dofadr[bodyid]
  dt = opt_timestep[worldid % opt_timestep.shape[0]]
  R = math.quat_to_mat(xquat_in[worldid, bodyid])
  crb = crb_in[worldid, bodyid]
  mass = crb[9]
  Iw = wp.mat33(crb[0], crb[3], crb[4], crb[3], crb[1], crb[5], crb[4], crb[5], crb[2])
  s = subtree_com_in[worldid, bodyid] - xpos_in[worldid, bodyid]
  velocity = wp.vec3(qvel_in[worldid, dofadr + 3], qvel_in[worldid, dofadr + 4], qvel_in[worldid, dofadr + 5])
  lin, rot = math.free_bias_vel_blocks(mass, R, Iw, s, velocity)

  # Match forward._implicit_free_body. Fluid forces and sleep are rejected before backward.
  A = free_block[worldid, freeid]
  for r in range(3):
    for c in range(3):
      A[r, 3 + c] += -dt * mass * lin[r, c]
      A[3 + r, 3 + c] += dt * rot[r, c]

  factor, pivot, ok = math.lu_factor_6x6(wp.transpose(A))
  if not ok:
    return
  qacc_bar = vec6(0.0)
  for r in range(6):
    qacc_bar[r] = adj_qacc[worldid, dofadr + r]
  y = math.lu_solve_6x6(factor, pivot, qacc_bar)
  for r in range(6):
    y_out[worldid, dofadr + r] = y[r]

  y_lin = wp.vec3(y[0], y[1], y[2])
  y_rot = wp.vec3(y[3], y[4], y[5])
  acceleration = wp.vec3(
    qacc_advance[worldid, dofadr + 3], qacc_advance[worldid, dofadr + 4], qacc_advance[worldid, dofadr + 5]
  )
  # Bias is quadratic in velocity, so d(B(v)*a)/dv = B(a).
  lin_acc, rot_acc = math.free_bias_vel_blocks(mass, R, Iw, s, acceleration)
  velocity_bar = dt * (mass * (wp.transpose(lin_acc) @ y_lin) - wp.transpose(rot_acc) @ y_rot)
  # R, Iw and s rotate together for a rigid subtree. Only the linear block changes
  # in world coordinates; the angular block is invariant in the body's frame.
  rotation_bar = wp.transpose(R) @ wp.cross(y_lin, -dt * mass * (lin @ acceleration))
  for r in range(3):
    adj_qvel_out[worldid, dofadr + 3 + r] += velocity_bar[r]
    adj_dof_out[worldid, dofadr + 3 + r] += rotation_bar[r]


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
    torque = adjoint_util.adj_quat_rotation(rotation, adj_xquat[worldid, bodyid])
  return wp.spatial_vector(torque, force)


@cache_kernel
def _kinematics_vjp(nbody: int):
  """Projects joint and mocap subtree wrenches in bounded body chunks."""
  tile_size = adjoint_util.body_tile_size(nbody, smooth.WORLD_SUM_CHUNK)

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
    adj_site_xpos: wp.array2d[wp.vec3],
    adj_xpos: wp.array2d[wp.vec3],
    adj_xquat: wp.array2d[wp.quat],
    # Out:
    adj_qpos_out: wp.array2d[float],
    adj_mocap_pos_out: wp.array2d[wp.vec3],
    adj_mocap_quat_out: wp.array2d[wp.quat],
  ):
    worldid, lane = wp.tid()
    # Taping enables pose gradients even for a state-only loss. Check the seeds
    # per world on every graph replay before doing the subtree projections.
    seeded = int(0)
    for body in range(lane, wp.static(nbody), wp.block_dim()):
      if adj_xpos and not (adj_xpos[worldid, body] == wp.vec3()):
        seeded = 1
      if adj_xquat and not (adj_xquat[worldid, body] == wp.quat()):
        seeded = 1
    if adj_site_xpos:
      for siteid in range(lane, nsite, wp.block_dim()):
        if not (adj_site_xpos[worldid, siteid] == wp.vec3()):
          seeded = 1
    if wp.tile_sum(wp.tile(seeded))[0] == 0:
      for i in range(lane, adj_qpos_out.shape[1], wp.block_dim()):
        adj_qpos_out[worldid, i] = 0.0
      for i in range(lane, ninput - njnt, wp.block_dim()):
        adj_mocap_pos_out[worldid, i] = wp.vec3()
        adj_mocap_quat_out[worldid, i] = wp.quat()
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
          wrench = _body_wrench(rotation, adj_xpos, adj_xquat, worldid, body)
          if adj_site_xpos:
            for siteid in range(nsite):
              if site_bodyid[siteid] == body:
                pos_bar = adj_site_xpos[worldid, siteid]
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
                if body_start > 0:
                  value += adj_qpos_out[worldid, qposadr + i]
                adj_qpos_out[worldid, qposadr + i] = value
              qposadr += 3
            torque_local = math.rot_vec_quat(torque, math.quat_inv(xquat_in[worldid, bodyid]))
            qpos_quat = wp.quat(
              qpos_in[worldid, qposadr],
              qpos_in[worldid, qposadr + 1],
              qpos_in[worldid, qposadr + 2],
              qpos_in[worldid, qposadr + 3],
            )
            quat_grad = smooth_kinematics_adjoint.joint_quat_vjp(qpos_quat, torque_local)
            for i in range(4):
              value = quat_grad[i]
              if body_start > 0:
                value += adj_qpos_out[worldid, qposadr + i]
              adj_qpos_out[worldid, qposadr + i] = value
          else:
            value = wp.dot(xaxis_in[worldid, inputid], torque)
            if jnttype == JointType.SLIDE:
              value = wp.dot(xaxis_in[worldid, inputid], force)
            if body_start > 0:
              value += adj_qpos_out[worldid, qposadr]
            adj_qpos_out[worldid, qposadr] = value
        else:
          mocapid = inputid - njnt
          quat_grad = smooth_kinematics_adjoint.mocap_quat_vjp(mocap_quat_in[worldid, mocapid], torque)
          if body_start > 0:
            force += adj_mocap_pos_out[worldid, mocapid]
            quat_grad += adj_mocap_quat_out[worldid, mocapid]
          adj_mocap_pos_out[worldid, mocapid] = force
          adj_mocap_quat_out[worldid, mocapid] = quat_grad
      if wp.static(nbody > tile_size):
        # Self-copy synchronizes all readers before the next chunk overwrites shared tiles.
        wp.tile_assign(positions, positions)

  return kernel


def implicit_solve(m: Model) -> bool:
  """Returns whether the integrator advances with Q^-1 M qacc for Q = M - dt * dforce/dqvel."""
  if m.opt.integrator == IntegratorType.EULER:
    return not (m.opt.disableflags & (DisableBit.EULERDAMP | DisableBit.DAMPER))
  if m.opt.integrator == IntegratorType.IMPLICITFAST:
    flags = DisableBit.ACTUATION | DisableBit.SPRING | DisableBit.DAMPER
    return (m.opt.disableflags & flags) != flags
  return False


@cache_kernel
def _integration_solve_block(size: int):
  """Solves both integration systems before discarding the shared Cholesky factor."""
  area = size * size

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # In:
    block_elemid: wp.array[int],
    block_dof: wp.array[int],
    qderiv: wp.array2d[float],
    Ma: wp.array2d[float],
    adj_qacc: wp.array2d[float],
    # Out:
    qacc_advance_out: wp.array2d[float],
    y_out: wp.array2d[float],
  ):
    worldid, blk = wp.tid()
    start = block_dof[blk]
    # Match smooth._tile_cholesky_factorize_solve_block, including its unpadded gather.
    idx = wp.tile_load(block_elemid, shape=(area,), offset=(blk * area,), storage="shared", bounds_check=False)
    block = wp.tile_load_indexed(qderiv[worldid], idx, shape=(area,), storage="shared")
    factor = wp.tile_reshape(block, (size, size))
    wp.tile_cholesky_inplace(factor, fill_mode="upper")
    # Keep each right-hand side contiguous and solve both columns in one substitution.
    rhs = wp.tile_empty(shape=(2, size), dtype=float, storage="shared")
    wp.tile_assign(rhs, wp.tile_load(Ma, shape=(1, size), offset=(worldid, start), bounds_check=False), offset=(0, 0))
    wp.tile_assign(rhs, wp.tile_load(adj_qacc, shape=(1, size), offset=(worldid, start), bounds_check=False), offset=(1, 0))
    wp.tile_cholesky_solve_inplace(factor, wp.tile_transpose(rhs), fill_mode="upper")
    acc = wp.tile_view(rhs, shape=(1, size), offset=(0, 0))
    y = wp.tile_view(rhs, shape=(1, size), offset=(1, 0))
    wp.tile_store(qacc_advance_out, acc, offset=(worldid, start), bounds_check=False)
    wp.tile_store(y_out, y, offset=(worldid, start), bounds_check=False)

  return kernel


def _integration_solve(m: Model, d: Data, Ma: wp.array, adj_qacc: wp.array, bc: BackwardContext):
  """Computes Q^-1 Ma and Q^-T adj_qacc for the symmetric integration blocks."""
  # Scalar and sparse blocks use the stored factor as workspace across launches.
  if bc.qLD.shape[1] > m.qLD_block_total or any(not tile.elemid.size for tile in m.M_tiles):
    smooth.factor_solve_i(m, d, bc.qDeriv, bc.qLD, bc.qLDiagInv, bc.qacc_advance, Ma, store_factor=True)
    smooth.solve_LD(m, d, bc.qLD, bc.qLDiagInv, bc.y_remap, adj_qacc)
    return
  for tile in m.M_tiles:
    wp.launch_tiled(
      _integration_solve_block(tile.size),
      dim=(d.nworld, tile.adr.size),
      inputs=[tile.elemid, tile.adr, bc.qDeriv, Ma, adj_qacc],
      outputs=[bc.qacc_advance, bc.y_remap],
      block_dim=m.block_dim.cholesky_factorize_solve,
    )


@wp.kernel(enable_backward=False)
def _advance_acceleration(
  # Model:
  opt_timestep: wp.array[float],
  # Data in:
  qvel_in: wp.array2d[float],
  # In:
  next_velocity: wp.array2d[float],
  # Out:
  acceleration_out: wp.array2d[float],
):
  w, i = wp.tid()
  dt = opt_timestep[w % opt_timestep.shape[0]]
  acceleration_out[w, i] = (next_velocity[w, i] - qvel_in[w, i]) / dt


@event_scope
def advance_backward(m: Model, d_out: Data, d_bwd: Data, bc: BackwardContext, *, checkpoint: bool = False):
  """Propagates state cotangents, using the preserved output velocity for implicit integration."""
  Ma = d_out.efc.Ma
  nworld, nv = d_bwd.nworld, m.nv
  adj_qpos, adj_qvel, adj_qacc = bc.adj_qpos, bc.adj_qvel, bc.adj_qacc
  use_implicit_solve = implicit_solve(m)
  implicitfast = use_implicit_solve and m.opt.integrator == IntegratorType.IMPLICITFAST
  eulerdamp = use_implicit_solve and m.opt.integrator == IntegratorType.EULER
  qacc_advance = d_bwd.qacc
  qvel = d_bwd.qvel

  if use_implicit_solve:
    # The state VJP depends on qvel + dt*qacc only through the next velocity.
    # Replay it at (d_out.qvel, 0) to use the recorded forward velocity.
    qvel, qacc_advance = d_out.qvel, bc.qacc_advance
    qacc_advance.zero_()

  wp.launch(
    _advance_state,
    dim=(nworld, m.njnt),
    inputs=[m.opt.timestep, m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d_bwd.qpos, qvel, qacc_advance],
    # next_position writes through its output array during the reverse replay.
    outputs=[bc.qpos, bc.qvel],
    adj_inputs=[None, None, None, None, adj_qpos, adj_qvel, adj_qacc],
    adj_outputs=[d_out.qpos.grad, d_out.qvel.grad],
    adjoint=True,
  )

  if implicitfast:
    wp.launch(
      forward._implicit_free_body_reset_m(),
      dim=(nworld, m.body_freeadr.size),
      inputs=[m.body_dofadr, m.body_treeid, m.M_rownnz, m.M_rowadr, m.body_freeadr, d_bwd.M, d_bwd.tree_awake],
      outputs=[bc.qDeriv],
    )
  elif eulerdamp:
    # implicitfast already includes damping in deriv_smooth_vel.
    wp.launch(
      forward._compute_damping_deriv(),
      dim=(nworld, nv),
      inputs=[
        m.jnt_actuatorid,
        m.dof_jntid,
        m.dof_treeid,
        m.dof_damping,
        m.dof_dampingpoly,
        m.actuator_trntype,
        m.actuator_trnid,
        m.actuator_damping,
        m.actuator_dampingpoly,
        m.actuator_gear,
        d_bwd.qvel,
        d_bwd.tree_awake,
      ],
      outputs=[bc.damp_deriv],
    )

    wp.copy(bc.qDeriv, d_bwd.M)
    wp.launch(
      forward._euler_damp_qfrc(),
      dim=(nworld, nv),
      inputs=[m.opt.timestep, m.dof_treeid, m.M_rownnz, m.M_rowadr, d_bwd.tree_awake, bc.damp_deriv],
      outputs=[bc.qDeriv],
    )
    support.mul_m(m, d_bwd, bc.Ma, d_bwd.qacc)
    Ma = bc.Ma

  if use_implicit_solve:
    if checkpoint and implicitfast:
      # Checkpoints omit Newton's incrementally updated Ma. Recover the integration
      # acceleration from the recorded velocity update, including any free-body solve.
      # This incurs float32 subtraction error. Retained steps use the original Ma.
      wp.launch(
        _advance_acceleration, dim=(nworld, nv), inputs=[m.opt.timestep, d_bwd.qvel, d_out.qvel], outputs=[qacc_advance]
      )
      smooth.factor_solve_i(m, d_bwd, bc.qDeriv, bc.qLD, bc.qLDiagInv, bc.y_remap, adj_qacc, store_factor=False)
    else:
      _integration_solve(m, d_bwd, Ma, adj_qacc, bc)
      if implicitfast:
        forward.implicit_free_body(m, d_bwd, bc.free_block, Ma, qacc_advance, solve=True)
    if implicitfast:
      wp.launch(
        _implicit_free_body_backward,
        dim=(nworld, m.body_freeadr.size),
        inputs=[
          m.opt.timestep,
          m.body_dofadr,
          m.body_freeadr,
          d_bwd.qvel,
          d_bwd.xpos,
          d_bwd.xquat,
          d_bwd.subtree_com,
          d_bwd.crb,
          bc.free_block,
          qacc_advance,
          adj_qacc,
        ],
        outputs=[bc.y_remap, adj_qvel, bc.adj_dof],
      )
      model_adjoint.free_gyro_vjp(m, d_bwd, qacc_advance, bc.y_remap)
      if m.body_freeadr.size:
        wp.launch(
          smooth_kinematics_adjoint.dof_to_qpos,
          dim=(nworld, m.njnt),
          inputs=[m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d_bwd.qpos, bc.adj_dof],
          outputs=[adj_qpos],
        )
    support.mul_m(m, d_bwd, bc.adj_qacc_root, bc.y_remap)

    # For a_int = Q^-1 M a, the direct mass VJP is y.T @ dM @ (a - a_int).
    # Position and parameter reverses consume this for both implicitfast and Euler damping.
    wp.launch(adjoint_util.sub_cols, dim=(nworld, nv), inputs=[d_bwd.qacc, qacc_advance], outputs=[bc.w_dir])

    if not (m.opt.disableflags & DisableBit.DAMPER):
      # Q = M + dt*D, where D = -d(force_damper)/dv. Its VJP affects velocity and,
      # when optimized, damping itself. Use a negative cotangent because qacc = Q^-1 Ma.
      wp.launch(
        _damping_vjp,
        dim=(nworld, nv),
        inputs=[
          m.opt.timestep,
          m.jnt_actuatorid,
          m.dof_jntid,
          m.dof_damping,
          m.dof_dampingpoly,
          m.actuator_trntype,
          m.actuator_trnid,
          m.actuator_damping,
          m.actuator_dampingpoly,
          m.actuator_gear,
          d_bwd.qvel,
          qacc_advance,
          bc.y_remap,
        ],
        outputs=[adj_qvel, m.dof_damping.grad if m.dof_damping.requires_grad else None],
      )

    adj_qacc = bc.adj_qacc_root
  else:
    # Later VJPs have no direct integration-mass contribution without a solve.
    bc.y_remap.zero_()
    bc.w_dir.zero_()

  if d_out.qacc.grad is not None:
    wp.launch(adjoint_util.accum_cols, dim=(nworld, nv), inputs=[d_out.qacc.grad], outputs=[adj_qacc])
  return adj_qpos, adj_qvel, adj_qacc


@event_scope
def smooth_qvel_backward(
  m: Model,
  d: Data,
  d_bwd: Data,
  lam: wp.array,
  adj_qvel: wp.array,
  bc: BackwardContext,
  *,
  copied_wrench_grad: wp.array | None = None,
):
  """Accumulates damping, passive-force and applied-force VJPs."""
  nworld = d.nworld
  smooth_adjoint.damping_velocity_backward(m, d, lam, adj_qvel)
  smooth_tendon_adjoint.forces_backward(m, d, d_bwd, lam, adj_qvel, bc)
  if d.qfrc_applied.requires_grad:
    # fwd_acceleration adds qfrc_applied directly to qfrc_smooth.
    wp.launch(adjoint_util.accum_cols, dim=(nworld, m.nv), inputs=[lam], outputs=[d.qfrc_applied.grad])
  if d.xfrc_applied.requires_grad:
    wp.launch(
      _xfrc_applied_vjp,
      dim=(nworld, m.nbody),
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
        copied_wrench_grad,
      ],
      outputs=[d.xfrc_applied.grad],
    )


@event_scope
def smooth_qpos_backward(
  m: Model, d: Data, d_bwd: Data, lam: wp.array, res_qpos: wp.array, res_qvel: wp.array, bc: BackwardContext
):
  """Accumulates RNE, spring, and actuator residual VJPs, with inertial and mocap gradients."""
  mocap_grad = d.mocap_pos.grad is not None or d.mocap_quat.grad is not None
  use_implicit_solve = implicit_solve(m)
  passive_enabled = (m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER)) != (DisableBit.SPRING | DisableBit.DAMPER)
  smooth_adjoint.rne_backward(
    m,
    d_bwd,
    lam,
    bc.y_remap if use_implicit_solve else None,
    bc.w_dir if use_implicit_solve else None,
    res_qpos,
    res_qvel,
    bc,
    xfrc_applied=d.xfrc_applied,
    body_gravcomp=m.body_gravcomp if passive_enabled else None,
    store_com=mocap_grad,
  )
  if mocap_grad:
    smooth_kinematics_adjoint.kinematics_mocap_backward(m, d_bwd, bc)
  model_adjoint.inertia_vjp(m, d_bwd, bc)
  smooth_adjoint.spring_qpos_vjp(m, d_bwd, lam, res_qpos)
  if m.ntendon:
    smooth_tendon_adjoint.kinematics_backward(m, d_bwd, bc)


@event_scope
def kinematics_backward(m: Model, d_out: Data, d_bwd: Data, bc: BackwardContext, *, tendons: bool = True):
  """Maps kinematic output gradients to qpos and mocap inputs."""
  mocap_grad = d_bwd.mocap_pos.grad is not None or d_bwd.mocap_quat.grad is not None
  ninput = m.njnt + (m.nmocap if mocap_grad else 0)
  block_dim = adjoint_util.body_tile_size(m.nbody, smooth.WORLD_SUM_CHUNK)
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
      d_out.site_xpos.grad,
      d_out.xpos.grad,
      d_out.xquat.grad,
    ],
    outputs=[bc.adj_qpos, bc.adj_mocap_pos, bc.adj_mocap_quat],
  )
  if tendons and m.ntendon:
    smooth_tendon_adjoint.kinematics_vjp(m, d_bwd, d_out.ten_length.grad, d_out.ten_J.grad, bc.adj_qpos, bc)
  if m.nflex and d_out.flexvert_xpos.grad is not None:
    smooth_flex_adjoint.scatter_vertex_gradients(m, d_bwd, d_out.flexvert_xpos.grad, bc.adj_qpos, bc=bc)
  if m.nflexnode and d_out.flexnode_xpos.grad is not None:
    smooth_flex_adjoint.scatter_vertex_gradients(m, d_bwd, d_out.flexnode_xpos.grad, bc.adj_qpos, bc=bc, nodes=True)
