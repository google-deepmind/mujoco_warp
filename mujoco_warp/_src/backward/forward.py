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

import weakref

import numpy as np
import warp as wp

from mujoco_warp._src import forward
from mujoco_warp._src import math
from mujoco_warp._src import smooth
from mujoco_warp._src import support
from mujoco_warp._src.backward import model
from mujoco_warp._src.backward import smooth as smooth_bwd
from mujoco_warp._src.backward import smooth_flex as smooth_flex_bwd
from mujoco_warp._src.backward import smooth_tendon as smooth_tendon_bwd
from mujoco_warp._src.backward import util as util_bwd
from mujoco_warp._src.backward.types import BackwardContext
from mujoco_warp._src.backward.types import ModelInfo
from mujoco_warp._src.types import BiasType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import DynType
from mujoco_warp._src.types import GainType
from mujoco_warp._src.types import IntegratorType
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import TrnType
from mujoco_warp._src.types import WrapType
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


_MODEL_CACHE: dict[int, ModelInfo] = {}


def _model_info(m: Model) -> ModelInfo:
  """Validate the compiled model once and cache its read-only indices."""
  key = id(m)
  cached = _MODEL_CACHE.get(key)
  if cached is not None and cached.m_ref() is m:
    return cached
  if wp.get_device().is_capturing:
    raise NotImplementedError("run a taped step with this model before CUDA graph capture")

  reasons = []
  actuator = None
  unsupported_parameters = set()
  if m.nflex:
    reasons.extend(smooth_flex_bwd.model_reasons(m))
  if (
    m.nu != m.nactuator
    or np.any(m.actuator_ctrlnum.numpy() != 1)
    or not np.array_equal(m.actuator_ctrladr.numpy(), np.arange(m.nactuator))
  ):
    reasons.append("non-identity actuator/control mapping (requires one control per actuator in actuator order)")
  if m.ntendon:
    wrapping = m.wrap_type.numpy()
    if np.any(wrapping == WrapType.SPOOL):
      reasons.append("spool tendon wrapping")
    wrapped = np.isin(wrapping, (WrapType.SPHERE, WrapType.CYLINDER))
    if np.any(wrapped[:-1] & wrapped[1:]):
      reasons.append("multi-geom tendon wrapping")
    if np.any(m.tendon_armature.numpy() != 0.0):
      reasons.append("tendon armature")
    if np.any(m.tendon_actfrclimited.numpy()):
      reasons.append("aggregate tendon actuator force limits")
    tendon_actuators = m.actuator_trntype.numpy() == TrnType.TENDON
    if np.any(m.actuator_armature.numpy()[:, tendon_actuators] != 0.0):
      reasons.append("tendon actuator armature")
  if m.nplastic:
    reasons.append("plastic joint state")
  if m.has_fluid:
    reasons.append("fluid-capable models")
  if np.any(m.jnt_actgravcomp.numpy() != 0):
    reasons.append("gravity compensation routed to an actuator (jnt_actgravcomp)")
  if m.body_freeadr.size:
    dofadr = m.body_dofadr.numpy()[m.body_freeadr.numpy()]
    rowadr, rownnz, colind = m.M_rowadr.numpy(), m.M_rownnz.numpy(), m.M_colind.numpy()
    for adr in dofadr:
      for row in range(adr + 3, adr + 6):
        columns = colind[rowadr[row] : rowadr[row] + rownnz[row]]
        if not np.isin(np.arange(adr, adr + 3), columns).all():
          unsupported_parameters.add("body_ipos")
        if not np.isin(np.arange(adr + 3, row + 1), columns).all():
          unsupported_parameters.add("body_iquat")
  if m.nu:
    trntype = m.actuator_trntype.numpy()
    gaintype = m.actuator_gaintype.numpy()
    biastype = m.actuator_biastype.numpy()
    dyntype = m.actuator_dyntype.numpy()
    stateful = m.actuator_actadr.numpy() >= 0
    jnt_type = m.jnt_type.numpy()
    if not np.isin(trntype, (TrnType.JOINT, TrnType.TENDON)).all():
      reasons.append("actuator transmission other than joint or tendon")
    if (
      not np.isin(gaintype, (GainType.FIXED, GainType.AFFINE, GainType.MUSCLE)).all()
      or not np.isin(biastype, (BiasType.NONE, BiasType.AFFINE, BiasType.MUSCLE)).all()
    ):
      reasons.append("unsupported actuator gain/bias (DC-motor/user)")
    jnt_ids = m.actuator_trnid.numpy()[:, 0][trntype == TrnType.JOINT]
    if jnt_ids.size and np.any((jnt_type[jnt_ids] == JointType.FREE) | (jnt_type[jnt_ids] == JointType.BALL)):
      reasons.append("actuator on a FREE/BALL joint (quaternion-dependent transmission length)")

    # A stateless affine servo has constant velocity slope between clamp
    # boundaries. A one-to-one transmission lets the joint own all writes.
    if (
      m.na == 0
      and np.all(trntype == TrnType.JOINT)
      and np.all(gaintype == GainType.FIXED)
      and np.all(biastype != BiasType.MUSCLE)
      and len(np.unique(jnt_ids)) == m.nu
    ):
      ids = np.full(m.njnt, -1, np.int32)
      ids[jnt_ids] = np.arange(m.nu)
      actuator = wp.array(ids, device=m.body_parentid.device)
    scalar_dynamics = np.isin(dyntype, (DynType.INTEGRATOR, DynType.FILTER, DynType.FILTEREXACT, DynType.MUSCLE))
    if np.any(stateful & (~scalar_dynamics | (m.actuator_actnum.numpy() != 1))):
      reasons.append("non-scalar or user/DC-motor activation dynamics")
    if m.nhistory and np.any(m.actuator_history.numpy()[..., 0] > 0):
      reasons.append("actuator control history/delay")
  if reasons:
    raise NotImplementedError("unsupported model features: " + ", ".join(reasons))

  reference = weakref.ref(m, lambda _: _MODEL_CACHE.pop(key, None))
  info = ModelInfo(reference, frozenset(unsupported_parameters), actuator)
  _MODEL_CACHE[key] = info
  return info


def _check_parameter_layout(m: Model, info: ModelInfo):
  # Requested parameters may change after the topology check.
  unsupported = sorted(name for name in info.limitations if vars(m)[name].requires_grad)
  if unsupported:
    names = ", ".join(unsupported)
    raise NotImplementedError(f"{names} gradients require a free-body mass layout without missing couplings")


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


@event_scope
def advance_backward(m: Model, d_out: Data, d_bwd: Data, bc: BackwardContext):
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
      model.free_gyro_vjp(m, d_bwd, qacc_advance, bc.y_remap)
      if m.body_freeadr.size:
        wp.launch(
          smooth_bwd.dof_to_qpos,
          dim=(nworld, m.njnt),
          inputs=[m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d_bwd.qpos, bc.adj_dof],
          outputs=[adj_qpos],
        )
    support.mul_m(m, d_bwd, bc.adj_qacc_root, bc.y_remap)

    # For a_int = Q^-1 M a, the direct mass VJP is y.T @ dM @ (a - a_int).
    # Position and parameter reverses consume this for both implicitfast and Euler damping.
    wp.launch(util_bwd.sub_cols, dim=(nworld, nv), inputs=[d_bwd.qacc, qacc_advance], outputs=[bc.w_dir])

    adj_qacc = bc.adj_qacc_root
  else:
    # Later VJPs have no direct integration-mass contribution without a solve.
    bc.y_remap.zero_()
    bc.w_dir.zero_()

  if d_out.qacc.grad is not None:
    wp.launch(util_bwd.accum_cols, dim=(nworld, nv), inputs=[d_out.qacc.grad], outputs=[adj_qacc])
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
  """Accumulate tendon and applied force derivatives."""
  nworld = d.nworld
  smooth_tendon_bwd.forces_backward(m, d, d_bwd, lam, adj_qvel, bc)
  if d.qfrc_applied.requires_grad:
    # fwd_acceleration adds qfrc_applied directly to qfrc_smooth.
    wp.launch(util_bwd.accum_cols, dim=(nworld, m.nv), inputs=[lam], outputs=[d.qfrc_applied.grad])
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
  """Accumulate inverse dynamics and tendon pose derivatives."""
  mocap_grad = d.mocap_pos.grad is not None or d.mocap_quat.grad is not None
  use_implicit_solve = implicit_solve(m)
  passive_enabled = (m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER)) != (DisableBit.SPRING | DisableBit.DAMPER)
  smooth_bwd.rne_backward(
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
    smooth_bwd.kinematics_mocap_backward(m, d_bwd, bc)
  model.inertia_vjp(m, d_bwd, bc)
  if m.ntendon:
    smooth_tendon_bwd.kinematics_backward(m, d_bwd, bc)


def kinematics_backward(m: Model, d_in: Data, d_out: Data, d_bwd: Data, bc: BackwardContext, *, step: bool = False):
  """Map the recorded pose, tendon and flex gradients to configuration and mocap inputs."""
  smooth_bwd.kinematics_backward(m, d_in, d_out, d_bwd)
  if m.ntendon:
    if step:
      # Combine output and constraint seeds in one tendon geometry reverse.
      # The final writeback subtracts residual gradients.
      for field, residual in ((d_out.ten_length, bc.res_ten_length), (d_out.ten_J, bc.res_ten_J)):
        if field.grad is not None:
          wp.launch(util_bwd.sub_cols, dim=field.shape, inputs=[residual, field.grad], outputs=[residual])
    else:
      smooth_tendon_bwd.kinematics_vjp(m, d_bwd, d_out.ten_length.grad, d_out.ten_J.grad, d_in.qpos.grad, bc)
    for field in (d_out.ten_length, d_out.ten_J):
      if field.grad is not None:
        field.grad.zero_()
  if m.nflex:
    for field, nodes in ((d_out.flexvert_xpos, False), (d_out.flexnode_xpos, True)):
      if field.grad is not None and field.size:
        smooth_flex_bwd.scatter_vertex_gradients(m, d_bwd, field.grad, d_in.qpos.grad, bc=bc, nodes=nodes)
        field.grad.zero_()
