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
"""Analytic backward for step() via hybrid analytic differentiability.

This module uses implicit differentiation, auto-differentiation, and custom analytic
derivatives to compute analytic gradients. For the stationarity residual r(qacc, theta) = 0,
reverse mode solves H * lam = adj_qacc and accumulates adj_theta = -(dr/dtheta)^T * lam.
"""

import dataclasses
import itertools
from collections.abc import Iterable
from collections.abc import Iterator

import numpy as np
import warp as wp

from mujoco_warp._src import derivative
from mujoco_warp._src import diff
from mujoco_warp._src import forward
from mujoco_warp._src import passive
from mujoco_warp._src import smooth
from mujoco_warp._src import solver
from mujoco_warp._src import support
from mujoco_warp._src.backward import collision_primitive as collision_primitive_bwd
from mujoco_warp._src.backward import constraint as constraint_bwd
from mujoco_warp._src.backward import flex as flex_bwd
from mujoco_warp._src.backward import math as math_bwd
from mujoco_warp._src.backward import smooth as smooth_bwd
from mujoco_warp._src.backward import solver as solver_bwd
from mujoco_warp._src.backward.types import BackwardContext
from mujoco_warp._src.types import BiasType
from mujoco_warp._src.types import ConeType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import DynType
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import GainType
from mujoco_warp._src.types import IntegratorType
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import SolverType
from mujoco_warp._src.types import TrnType
from mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": True})

_STATE_FIELDS = ("time", "qpos", "qvel", "act", "qacc_warmstart")
# Shared arrays are held constant across steps; distinct arrays are copied to d_out.
_USER_FIELDS = ("ctrl", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat")
_REPLAY_POSE_FIELDS = (
  "xpos",
  "xquat",
  "xanchor",
  "xaxis",
  "xipos",
  "xiquat",
  "geom_xpos",
  "geom_xquat",
  "site_xpos",
  "site_xquat",
  "subtree_com",
  "cinert",
  "cdof",
)
_REPLAY_FLEX_FIELDS = (
  "flex_hessian_valid",
  "flexnode_xpos",
  "flexvert_xpos",
  "flexedge_J",
  "flexedge_length",
  "flexedge_velocity",
)
# 1D rod reference frames of smooth.flex and the chain cache of passive.eval_rod_chains.
_REPLAY_ROD_FIELDS = (
  "flex_rod_chain_valid",
  "flex_rod_ref_ok",
  "flex_rod_frame0_loc",
  "flex_rod_frame0_ref",
  "flex_rod_tail_loc",
  "flex_rodhinge_om0",
  "flex_rod_chain_ok",
  "flex_rodhinge_g",
  "flex_rodhinge_Wk",
  "flex_rodhinge_Wd",
  "flex_rodedge_ktheta",
  "flex_rodedge_grad",
  "flex_rodedge_frc",
  "flex_rod_end_torque",
)

KINEMATICS_IN_FIELDS = ("qpos",)
KINEMATICS_OUT_FIELDS = ("site_xpos", "xpos", "xquat")
STEP_IN_FIELDS = ("qpos", "qvel", "act", "plastic", "ctrl", "qfrc_applied", "xfrc_applied")
STEP_OUT_FIELDS = (*STEP_IN_FIELDS, "act_dot", "qacc", *KINEMATICS_OUT_FIELDS)
_REPLAY_FIELDS = ("qpos", "qvel", "act", "plastic", *_USER_FIELDS)


@wp.kernel(enable_backward=False)
def _copy_step_inputs(
  # Data in:
  time_in: wp.array[float],
  qpos_in: wp.array2d[float],
  qvel_in: wp.array2d[float],
  act_in: wp.array2d[float],
  qacc_warmstart_in: wp.array2d[float],
  ctrl_in: wp.array2d[float],
  qfrc_applied_in: wp.array2d[float],
  xfrc_applied_in: wp.array2d[wp.spatial_vector],
  mocap_pos_in: wp.array2d[wp.vec3],
  mocap_quat_in: wp.array2d[wp.quat],
  overflow_in: wp.array[int],
  # Data out:
  time_out: wp.array[float],
  qpos_out: wp.array2d[float],
  qvel_out: wp.array2d[float],
  act_out: wp.array2d[float],
  qacc_warmstart_out: wp.array2d[float],
  ctrl_out: wp.array2d[float],
  qfrc_applied_out: wp.array2d[float],
  xfrc_applied_out: wp.array2d[wp.spatial_vector],
  mocap_pos_out: wp.array2d[wp.vec3],
  mocap_quat_out: wp.array2d[wp.quat],
  overflow_out: wp.array[int],
):
  worldid, i = wp.tid()
  if i == 0:
    time_out[worldid] = time_in[worldid]
    overflow_out[worldid] = overflow_in[worldid]
  if i < qpos_in.shape[1]:
    qpos_out[worldid, i] = qpos_in[worldid, i]
  if i < qvel_in.shape[1]:
    qvel_out[worldid, i] = qvel_in[worldid, i]
    qacc_warmstart_out[worldid, i] = qacc_warmstart_in[worldid, i]
  if i < act_in.shape[1]:
    act_out[worldid, i] = act_in[worldid, i]
  if ctrl_out and i < ctrl_in.shape[1]:
    ctrl_out[worldid, i] = ctrl_in[worldid, i]
  if qfrc_applied_out and i < qfrc_applied_in.shape[1]:
    qfrc_applied_out[worldid, i] = qfrc_applied_in[worldid, i]
  if xfrc_applied_out and i < xfrc_applied_in.shape[1]:
    xfrc_applied_out[worldid, i] = xfrc_applied_in[worldid, i]
  if mocap_pos_out and i < mocap_pos_in.shape[1]:
    mocap_pos_out[worldid, i] = mocap_pos_in[worldid, i]
  if mocap_quat_out and i < mocap_quat_in.shape[1]:
    mocap_quat_out[worldid, i] = mocap_quat_in[worldid, i]


def _array_bounds(a: wp.array) -> tuple[int, int]:
  """Return the enclosing half-open byte range of a nonempty array, without reading it."""
  if a.is_contiguous:
    return a.ptr, a.ptr + a.capacity
  lo = hi = a.ptr
  for n, stride in zip(a.shape, a.strides):
    offset = (n - 1) * stride
    lo += min(0, offset)
    hi += max(0, offset)
  return lo, hi + wp.types.type_size_in_bytes(a.dtype)


def _byte_spans(a: wp.array) -> Iterator[tuple[int, int]]:
  """Iterate the contiguous runs of a sliced or transposed array in address order."""
  start, end = _array_bounds(a)
  if a.is_contiguous:
    yield start, end
    return
  width = wp.types.type_size_in_bytes(a.dtype)
  axes = []
  for stride, n in sorted((abs(s), n) for n, s in zip(a.shape, a.strides) if n > 1 and s):
    if stride == width:
      width *= n
    else:
      axes.append(range(0, n * stride, stride))
  for offsets in itertools.product(*reversed(axes)):
    addr = start + sum(offsets)
    yield addr, addr + width


def _step_buffers(d: Data, *, source: Data | None = None):
  """Yield byte ranges with a field name for writes and an empty name for reads."""
  for obj in (d, d.contact, d.efc, d.island_groups):
    for name, array in vars(obj).items():
      if not isinstance(array, wp.array) or not array.size:
        continue
      if source is not None and name in _USER_FIELDS and array is vars(source)[name]:
        continue  # Held inputs are read through source but never written.
      yield (*_array_bounds(array), name if source is not None else "", array)


def _step_overlap(d: Data, d_out: Data, protected: Iterable[tuple[int, int, str, wp.array]]) -> str | None:
  """Return the first step output overlapping a protected array or another output."""
  active: list[tuple[int, str, wp.array]] = []
  for lo, hi, name, array in sorted(itertools.chain(_step_buffers(d_out, source=d), protected), key=lambda x: x[0]):
    if active:
      active = [entry for entry in active if entry[0] > lo]
    for _, field, other in active:
      if not (name or field) or array.device != other.device:
        continue
      if array.ptr == other.ptr or (array.is_contiguous and other.is_contiguous):
        return name or field
      # Interleaved views can have overlapping bounds without sharing elements.
      left, right = _byte_spans(array), _byte_spans(other)
      x, y = next(left), next(right)
      while x is not None and y is not None:
        if x[1] <= y[0]:
          x = next(left, None)
        elif y[1] <= x[0]:
          y = next(right, None)
        else:
          return name or field
    active.append((hi, name, array))
  return None


def copy_state_step(m: Model, d: Data, d_out: Data):
  """Validate output storage and copy step inputs and retained caches to d_out."""
  if m.opt.enableflags & EnableBit.SLEEP:
    raise NotImplementedError("out-of-place step does not support sleep")
  if m.opt.enableflags & EnableBit.IPC:
    raise NotImplementedError("out-of-place step does not support IPC")
  if not m.opt.run_collision_detection:
    raise NotImplementedError("out-of-place step does not support run_collision_detection=False")
  for name in ("nworld", "naconmax", "njmax", "njmax_nnz"):
    if vars(d)[name] != vars(d_out)[name]:
      raise ValueError(f"step requires matching {name}")
  for name in (*_STATE_FIELDS, "qacc", *_USER_FIELDS, *KINEMATICS_OUT_FIELDS, "act_dot"):
    src, dst = vars(d)[name], vars(d_out)[name]
    if dst.device != src.device or dst.shape != src.shape or dst.dtype != src.dtype:
      raise ValueError(f"step requires matching {name} arrays")
  overlap = _step_overlap(d, d_out, _step_buffers(d))
  if overlap in ("M", "J", "dist"):
    raise ValueError("step requires distinct dynamics and contact buffers")
  if overlap:
    raise ValueError(f"step requires distinct {overlap} buffers")
  if d.ctrl is d_out.ctrl and d.ctrl.size and m.callback.control and not (m.opt.disableflags & DisableBit.ACTUATION):
    raise ValueError("step requires distinct ctrl buffers when a control callback is enabled")
  # Reject overwriting states still needed by earlier calls recorded on the same tape.
  prior = {id(prev): prev for prev in diff.recorded_data(("step", "fwd_kinematics")) if prev is not d}
  if prior and _step_overlap(d, d_out, itertools.chain.from_iterable(_step_buffers(p) for p in prior.values())):
    raise ValueError("step must preserve earlier states on the tape")

  width = max(
    1,
    m.nq,
    m.nv,
    m.na,
    *(vars(d)[name].shape[1] for name in _USER_FIELDS if vars(d)[name] is not vars(d_out)[name]),
  )
  wp.launch(
    _copy_step_inputs,
    dim=(d.nworld, width),
    inputs=[
      d.time,
      d.qpos,
      d.qvel,
      d.act,
      d.qacc_warmstart,
      d.ctrl,
      d.qfrc_applied,
      d.xfrc_applied,
      d.mocap_pos,
      d.mocap_quat,
      d.overflow,
    ],
    outputs=[
      d_out.time,
      d_out.qpos,
      d_out.qvel,
      d_out.act,
      d_out.qacc_warmstart,
      d_out.ctrl if d_out.ctrl is not d.ctrl else None,
      d_out.qfrc_applied if d_out.qfrc_applied is not d.qfrc_applied else None,
      d_out.xfrc_applied if d_out.xfrc_applied is not d.xfrc_applied else None,
      d_out.mocap_pos if d_out.mocap_pos is not d.mocap_pos else None,
      d_out.mocap_quat if d_out.mocap_quat is not d.mocap_quat else None,
      d_out.overflow,
    ],
  )

  # Carry state that enabled forward stages may leave untouched.
  fields = ["history", "plastic", "eq_active", "userdata"]
  if m.has_sensor_history or m.sensor_user_stages or m.opt.disableflags & DisableBit.SENSOR:
    fields.append("sensordata")
  if smooth.skip_qacc_smooth(m, d_out):
    # Skipped smooth solves keep the previous solution and factorization.
    fields += ["qacc_smooth", "qLD", "qLDiagInv"]
    if m.opt.integrator == IntegratorType.DISCRETE:
      fields += ["qHLD", "qHDiagInv"]
      if m.efm_chol_active:
        fields.append("efm_L_val")
  for name in fields:
    src, dst = vars(d)[name], vars(d_out)[name]
    if src.size and src is not dst:
      wp.copy(dst, src)


def _accumulate_copies(d_in: Data, d_out: Data, fields: tuple[str, ...]):
  """Accumulate cotangents of copied fields into d_in and zero d_out gradients."""
  for name in fields:
    src, dst = vars(d_in)[name].grad, vars(d_out)[name].grad
    if src is None or dst is None or src.ptr == dst.ptr:
      continue
    wp.launch(math_bwd.accum_cols(src.dtype, True), dim=src.shape, outputs=[dst, src])


def _create_backward_context(m: Model, d: Data) -> BackwardContext:
  """Allocate inline cross-stage workspace for a single backward pass."""
  # The discrete Newton solve includes the effective metric even without constraint rows.
  need_newton = m.opt.solver == SolverType.NEWTON and (
    not (m.opt.disableflags & DisableBit.CONSTRAINT) or m.opt.integrator == IntegratorType.DISCRETE
  )
  solver_ctx = solver.create_solver_context(m, d) if d.njmax and m.nv and need_newton else None
  return BackwardContext(
    adj_qpos=wp.zeros_like(d.qpos, requires_grad=False),
    adj_qvel=wp.zeros_like(d.qvel, requires_grad=False),
    adj_efc_Ma=wp.empty_like(d.qvel, requires_grad=False),
    qacc_delta=wp.empty_like(d.qvel, requires_grad=False),
    qLD=wp.empty_like(d.qLD, requires_grad=False),
    qLDiagInv=wp.empty_like(d.qLDiagInv, requires_grad=False),
    solver_ctx=solver_ctx,
    lam=solver_ctx.search if solver_ctx is not None else wp.empty_like(d.qvel, requires_grad=False),
    res_qpos=wp.zeros_like(d.qpos, requires_grad=False),
    res_qvel=wp.zeros_like(d.qvel, requires_grad=False),
  )


def _replay_kinematics(m: Model, d_bwd: Data) -> Data:
  """Recompute pre-integration poses in scratch so d_out stays untouched."""
  poses = dataclasses.replace(
    d_bwd, **{name: wp.empty_like(vars(d_bwd)[name], requires_grad=False) for name in _REPLAY_POSE_FIELDS}
  )
  # Preserve world-body and static geom poses from d_out (the Data stepped by forward).
  for name in ("xpos", "xquat", "geom_xpos", "geom_xquat"):
    src = vars(d_bwd)[name]
    if src.size:
      wp.copy(vars(poses)[name], src)
  smooth.kinematics(m, poses)
  smooth.com_pos(m, poses)
  if m.nflex:
    names = _REPLAY_FLEX_FIELDS + (_REPLAY_ROD_FIELDS if m.nflexrodedge else ())
    poses = dataclasses.replace(poses, **{name: wp.empty_like(vars(poses)[name], requires_grad=False) for name in names})
    smooth.flex(m, poses)
    if m.nflexrodedge:
      passive.eval_rod_chains(m, poses)
  return poses


@wp.func
def _next_velocity3(
  # Data in:
  qvel_in: wp.array2d[float],
  # In:
  qacc_step_in: wp.array2d[float],
  worldid: int,
  dofadr: int,
  timestep: float,
  # Data out:
  qvel_out: wp.array2d[float],
) -> wp.vec3:
  """Writes and returns the next velocities of three consecutive dofs."""
  return wp.vec3(
    forward.next_velocity(qvel_in, worldid, dofadr, timestep, qacc_step_in[worldid, dofadr], 1.0, qvel_out),
    forward.next_velocity(qvel_in, worldid, dofadr + 1, timestep, qacc_step_in[worldid, dofadr + 1], 1.0, qvel_out),
    forward.next_velocity(qvel_in, worldid, dofadr + 2, timestep, qacc_step_in[worldid, dofadr + 2], 1.0, qvel_out),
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
  # In:
  qacc_step_in: wp.array2d[float],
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
  qvel_lin, qvel_ang = wp.vec3(), wp.vec3()

  if jnttype == JointType.FREE:
    qvel_lin = _next_velocity3(qvel_in, qacc_step_in, worldid, dadr, dt, qvel_out)
    qvel_ang = _next_velocity3(qvel_in, qacc_step_in, worldid, dadr + 3, dt, qvel_out)
  elif jnttype == JointType.BALL:
    qvel_ang = _next_velocity3(qvel_in, qacc_step_in, worldid, dadr, dt, qvel_out)
  else:
    v = forward.next_velocity(qvel_in, worldid, dadr, dt, qacc_step_in[worldid, dadr], 1.0, qvel_out)
    qvel_lin = wp.vec3(v, 0.0, 0.0)

  forward.next_position(qpos_in, jnttype, qadr, dt, worldid, qvel_lin, qvel_ang, qpos_out)


@wp.kernel(enable_backward=False)
def _sub_cols(a: wp.array2d[float], b: wp.array2d[float], out: wp.array2d[float]):
  w, i = wp.tid()
  out[w, i] = a[w, i] - b[w, i]


@wp.kernel(enable_backward=False)
def _acceleration_seed(
  # Data in:
  nefc_in: wp.array[int],
  # In:
  uses_velocity_solve: bool,
  # Out:
  qacc_grad_out: wp.array2d[float],
  hessian_rhs_out: wp.array2d[float],
):
  w, i = wp.tid()
  value = qacc_grad_out[w, i]
  if not uses_velocity_solve or (nefc_in and nefc_in[w] > 0):
    value += hessian_rhs_out[w, i]
  hessian_rhs_out[w, i] = value
  qacc_grad_out[w, i] = 0.0


@event_scope
def _advance_backward(
  m: Model,
  d_out: Data,
  d_bwd: Data,
  bc: BackwardContext,
  Q: wp.array | None,
  qacc_step: wp.array,
) -> wp.array:
  """Reverse integration and return the right-hand side for the Hessian solve.

  Reverse the position update into adj_qvel. An explicit velocity update contributes
  dt * adj_qvel to the seed on the solver's qacc. For Q * qacc_step = efc.Ma, solve
  Q' * adj_efc_Ma = dt * adj_qvel and propagate M' * adj_efc_Ma to qacc.
  """
  qpos_scratch = wp.empty_like(d_bwd.qpos, requires_grad=False)
  qvel_scratch = wp.empty_like(d_bwd.qvel, requires_grad=False)
  adj_qacc_step = wp.zeros_like(d_bwd.qacc, requires_grad=False)
  wp.launch(
    _advance_state,
    dim=(d_bwd.nworld, m.njnt),
    inputs=[m.opt.timestep, m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d_bwd.qpos, d_bwd.qvel, qacc_step],
    # next_position writes through its output array during reverse replay.
    outputs=[qpos_scratch, qvel_scratch],
    adj_inputs=[None, None, None, None, bc.adj_qpos, bc.adj_qvel, adj_qacc_step],
    adj_outputs=[d_out.qpos.grad, d_out.qvel.grad],
    adjoint=True,
  )

  if Q is not None:
    smooth.factor_solve_i(m, d_bwd, Q, bc.qLD, bc.qLDiagInv, bc.adj_efc_Ma, adj_qacc_step, store_factor=False)
    hessian_rhs = wp.empty_like(d_bwd.qacc, requires_grad=False)
    if d_bwd.njmax:
      support.mul_m(m, d_bwd, hessian_rhs, bc.adj_efc_Ma)
    # The direct mass VJP is adj_efc_Ma' * dM * (qacc - qacc_step).
    wp.launch(_sub_cols, dim=(d_bwd.nworld, m.nv), inputs=[d_bwd.qacc, qacc_step], outputs=[bc.qacc_delta])
  else:
    hessian_rhs = adj_qacc_step
    bc.adj_efc_Ma.zero_()
    bc.qacc_delta.zero_()

  wp.launch(
    _acceleration_seed,
    dim=(d_bwd.nworld, m.nv),
    inputs=[d_bwd.nefc if d_bwd.njmax else None, Q is not None],
    outputs=[d_out.qacc.grad, hessian_rhs],
  )
  return hessian_rhs


def kinematics_supported(m: Model, d: Data) -> tuple[str, ...]:
  if m.opt.enableflags & EnableBit.SLEEP:
    return ("sleep",)
  if m.nflex:
    return ("flex kinematics",)
  return ()


def step_supported(m: Model, d: Data, d_out: Data | None = None) -> tuple[str, ...]:
  """Reject features whose contribution to the residual is not yet differentiated."""
  if d_out is None or d_out is d:
    return ("pass a separate d_out for each recorded step",)
  if m.opt.integrator == IntegratorType.DISCRETE:
    return flex_bwd.step_supported(m, d)
  checks = (
    (m.nflex, "deformable bodies"),
    (m.opt.solver != SolverType.NEWTON, "step supports only the Newton solver"),
    (m.opt.iterations <= 0, "step requires solver iterations > 0"),
    (m.opt.noslip_iterations > 0, "step does not support the noslip solver"),
    (m.opt.enableflags & EnableBit.SLEEP, "step does not support sleep"),
    (m.opt.enableflags & EnableBit.IPC, "step does not support IPC"),
    (m.opt.enableflags & EnableBit.PRIMALNOSLIP, "step does not support primal noslip"),
    (m.nactuator and m.opt.disableactuator, "step does not support disabled actuator groups"),
    (m.opt.integrator not in (IntegratorType.EULER, IntegratorType.IMPLICITFAST), "step supports only Euler and implicitfast"),
    (
      m.opt.integrator == IntegratorType.IMPLICITFAST and m.body_freeadr.size,
      "step does not support implicitfast on free bodies",
    ),
    (m.opt.cone not in (ConeType.ELLIPTIC, ConeType.PYRAMIDAL), "step supports only elliptic and pyramidal cones"),
    (m.flg_adhesion, "step does not support adhesion"),
    (m.flg_surfacevel, "step does not support surface velocity"),
    (smooth.skip_qacc_smooth(m, d), "step does not support skipping qacc_smooth (run_qacc_smooth=False)"),
    (not m.opt.run_collision_detection, "step does not support caller-supplied contacts (run_collision_detection=False)"),
    (m.eq_connect_adr.size or m.eq_wld_adr.size, "step does not support connect/weld equality"),
    (m.ntendon, "tendons"),
    (m.nplastic, "plastic joint state"),
    (m.has_fluid, "fluid-capable models"),
  )
  for unsupported_flag, reason in checks:
    if unsupported_flag:
      return (reason,)
  # The step rule lists these fields for the discrete flex path, so diff does not flag them here.
  params = [name for name in flex_bwd.STEP_MODEL_FIELDS if vars(m)[name].size and vars(m)[name].requires_grad]
  if params:
    return (f"model parameter gradients ({', '.join(params)}) are only supported for discrete flex steps",)

  callbacks = []
  if not (m.opt.disableflags & DisableBit.ACTUATION):
    callbacks.append("control")
    if m.nactuator:
      callbacks.extend(("act_dyn", "act_gain", "act_bias"))
  if (m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER)) != (DisableBit.SPRING | DisableBit.DAMPER):
    callbacks.append("passive")
  for name in callbacks:
    if vars(m.callback)[name]:
      return (f"step does not support the {name} callback",)

  if (
    m.nu != m.nactuator
    or np.any(m.actuator_ctrlnum.numpy() != 1)
    or not np.array_equal(m.actuator_ctrladr.numpy(), np.arange(m.nactuator))
  ):
    return ("non-identity actuator/control mapping (requires one control per actuator in actuator order)",)
  if np.any(m.jnt_actgravcomp.numpy() != 0):
    return ("gravity compensation routed to an actuator (jnt_actgravcomp)",)

  if m.nu:
    trntype = m.actuator_trntype.numpy()
    gaintype = m.actuator_gaintype.numpy()
    biastype = m.actuator_biastype.numpy()
    dyntype = m.actuator_dyntype.numpy()
    stateful = m.actuator_actadr.numpy() >= 0
    jnt_type = m.jnt_type.numpy()
    if not np.all(trntype == TrnType.JOINT):
      return ("non-joint actuator transmission",)
    if (
      not ((gaintype == GainType.FIXED) | (gaintype == GainType.AFFINE)).all()
      or not ((biastype == BiasType.NONE) | (biastype == BiasType.AFFINE)).all()
    ):
      return ("non-affine actuator gain/bias (muscle/DC-motor/user)",)
    jnt_ids = m.actuator_trnid.numpy()[:, 0]
    if jnt_ids.size and np.any((jnt_type[jnt_ids] == JointType.FREE) | (jnt_type[jnt_ids] == JointType.BALL)):
      return ("actuator on a FREE/BALL joint (quaternion-dependent transmission length)",)
    scalar_dynamics = np.isin(dyntype, (DynType.INTEGRATOR, DynType.FILTER, DynType.FILTEREXACT))
    if np.any(stateful & (~scalar_dynamics | (m.actuator_actnum.numpy() != 1))):
      return ("non-scalar or muscle/user/DC-motor activation dynamics",)
    if m.nhistory and np.any(m.actuator_history.numpy()[..., 0] > 0):
      return ("actuator control history/delay",)

  if d.naconmax and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT)):
    if (m.opt.enableflags & EnableBit.SPECULATIVE) and not (m.opt.disableflags & DisableBit.NATIVECCD):
      return ("speculative contacts",)
    if m.callback.contactfilter:
      return ("contactfilter callback",)
    return collision_primitive_bwd.unsupported_collisions(m)
  return ()


@wp.kernel(enable_backward=False)
def _write_state(
  # In:
  adj_qpos: wp.array2d[float],
  adj_qvel: wp.array2d[float],
  res_qpos: wp.array2d[float],
  res_qvel: wp.array2d[float],
  # Out:
  qpos_grad_out: wp.array2d[float],
  qvel_grad_out: wp.array2d[float],
  next_qpos_grad_out: wp.array2d[float],
  next_qvel_grad_out: wp.array2d[float],
):
  w, i = wp.tid()
  next_qpos_grad_out[w, i] = 0.0
  qpos_grad_out[w, i] += adj_qpos[w, i] - res_qpos[w, i]
  if i < adj_qvel.shape[1]:
    next_qvel_grad_out[w, i] = 0.0
    qvel_grad_out[w, i] += adj_qvel[w, i] - res_qvel[w, i]


def fwd_kinematics_backward(m: Model, d: Data):
  """Project body and site seeds at the configuration used for forward kinematics."""
  smooth_bwd.kinematics_backward(m, d, d, d)


def step_backward(m: Model, d: Data, d_out: Data | None = None):
  """Differentiate the step at its recorded solution without replaying Newton iterations.

  For inputs theta and acceleration a = qacc, the stationarity condition is
  g(a, theta) = M * a + c - tau - J' * f = 0. Reverse integration to get direct
  input gradients and acceleration cotangent a_bar, solve H * lam = a_bar, then
  add -d(lam' * g)/dtheta at fixed a and lam.
  """
  bc = _create_backward_context(m, d_out)
  d_bwd = dataclasses.replace(d_out, **{name: vars(d)[name] for name in _REPLAY_FIELDS})
  # Recompute pre-step poses in scratch using d_out's fixed geom poses.
  d_bwd = _replay_kinematics(m, d_bwd)
  d_bwd = solver_bwd.solver_data(d_bwd, bc)

  # Rebuild the implicit integration matrix and step acceleration from pre-step state.
  Q = None
  qacc_step = d_bwd.qacc
  if m.nv:
    if m.opt.integrator == IntegratorType.EULER:
      if not (m.opt.disableflags & (DisableBit.EULERDAMP | DisableBit.DAMPER)):
        Q = wp.clone(d_bwd.M, requires_grad=False)
        wp.launch(
          forward._euler_damp_qfrc(False),
          dim=(d_bwd.nworld, m.nv),
          inputs=[
            m.opt.timestep,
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
            m.M_rownnz,
            m.M_rowadr,
            d_bwd.qvel,
            d_bwd.tree_awake,
          ],
          outputs=[Q],
        )
    elif m.opt.integrator == IntegratorType.IMPLICITFAST:
      flags = DisableBit.ACTUATION | DisableBit.SPRING | DisableBit.DAMPER
      if (m.opt.disableflags & flags) != flags:
        Q = wp.empty((d_bwd.nworld, m.nC), dtype=float, requires_grad=False)
        derivative.deriv_smooth_vel(m, d_bwd, Q, None)
    if Q is not None:
      qacc_step = wp.empty((d_bwd.nworld, m.nv), dtype=float, requires_grad=False)
      smooth.factor_solve_i(m, d_bwd, Q, bc.qLD, bc.qLDiagInv, qacc_step, d_bwd.efc.Ma, store_factor=False)
  uses_velocity_solve = Q is not None

  hessian_rhs = _advance_backward(m, d_out, d_bwd, bc, Q, qacc_step)
  is_discrete = m.opt.integrator == IntegratorType.DISCRETE
  if is_discrete and bc.solver_ctx is None:
    flex_bwd.solve_backward(m, d_bwd, hessian_rhs, bc.lam, d_out.overflow)
  else:
    solver_bwd.solve_backward(m, d_bwd, hessian_rhs, bc, adj_efc_Ma=bc.adj_efc_Ma if uses_velocity_solve else None)

  smooth_bwd.kinematics_backward(m, d, d_out, d_bwd)
  _accumulate_copies(d, d_out, ("ctrl", "qfrc_applied", "xfrc_applied"))

  if is_discrete:
    flex_bwd.flex_backward(m, d_out, d_bwd, bc)
    smooth_bwd.applied_forces_backward(m, d, d_bwd, bc.lam)
  else:
    constraint_bwd.constraint_backward(m, d_bwd, bc)
    smooth_bwd.smooth_backward(m, d, d_out, d_bwd, qacc_step, bc, uses_velocity_solve=uses_velocity_solve)

  # Consume output state gradients and propagate accumulated cotangents to input state.
  wp.launch(
    _write_state,
    dim=d.qpos.shape,
    inputs=[bc.adj_qpos, bc.adj_qvel, bc.res_qpos, bc.res_qvel],
    outputs=[d.qpos.grad, d.qvel.grad, d_out.qpos.grad, d_out.qvel.grad],
  )
  if d_out.act_dot.grad is not None:
    d_out.act_dot.grad.zero_()
  _accumulate_copies(d, d_out, ("act",))
