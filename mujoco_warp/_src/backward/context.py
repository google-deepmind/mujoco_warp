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
"""Analytic backward for step() via hybrid analytic differentiability.

This module uses implicit differentiation, auto-differentiation, and custom analytic
derivatives to compute analytic gradients. For the stationarity residual r(qacc, theta) = 0,
reverse mode solves H * lam = adj_qacc and accumulates adj_theta = -(dr/dtheta)^T * lam.
"""

import dataclasses

import warp as wp

from mujoco_warp._src import derivative
from mujoco_warp._src import diff
from mujoco_warp._src import forward
from mujoco_warp._src import smooth
from mujoco_warp._src import solver
from mujoco_warp._src.backward import collision_convex as collision_convex_bwd
from mujoco_warp._src.backward import collision_flex as collision_flex_bwd
from mujoco_warp._src.backward import collision_primitive as collision_primitive_bwd
from mujoco_warp._src.backward import constraint as constraint_bwd
from mujoco_warp._src.backward import forward as forward_bwd
from mujoco_warp._src.backward import io as io_bwd
from mujoco_warp._src.backward import smooth as smooth_bwd
from mujoco_warp._src.backward import smooth_flex as smooth_flex_bwd
from mujoco_warp._src.backward import smooth_tendon as smooth_tendon_bwd
from mujoco_warp._src.backward import solver as solver_bwd
from mujoco_warp._src.backward import util as util_bwd
from mujoco_warp._src.backward.types import BackwardContext
from mujoco_warp._src.backward.types import SavedKinematics
from mujoco_warp._src.backward.types import SavedStep
from mujoco_warp._src.types import ConeType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import FricMix
from mujoco_warp._src.types import IntegratorType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.types import SolverType
from mujoco_warp._src.warp_util import event_scope
from mujoco_warp._src.warp_util import is_array_spec

# These kernels differentiate through @wp.funcs defined in other modules.
wp.set_module_options({"enable_backward": True})


@wp.kernel(enable_backward=False)
def _copy_retained_poses(
  # Model:
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_mocapid: wp.array[int],
  geom_bodyid: wp.array[int],
  # Data in:
  xpos_in: wp.array2d[wp.vec3],
  xquat_in: wp.array2d[wp.quat],
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  # Data out:
  xpos_out: wp.array2d[wp.vec3],
  xquat_out: wp.array2d[wp.quat],
  geom_xpos_out: wp.array2d[wp.vec3],
  geom_xquat_out: wp.array2d[wp.quat],
):
  worldid, geomid = wp.tid()
  if geomid == 0:
    xpos_out[worldid, 0] = xpos_in[worldid, 0]
    xquat_out[worldid, 0] = xquat_in[worldid, 0]
  if geom_xpos_out and geomid < geom_bodyid.shape[0]:
    bodyid = geom_bodyid[geomid]
    if body_weldid[bodyid] == 0 and body_mocapid[body_rootid[bodyid]] == -1:
      geom_xpos_out[worldid, geomid] = geom_xpos_in[worldid, geomid]
      geom_xquat_out[worldid, geomid] = geom_xquat_in[worldid, geomid]


def _prepare_poses(m: Model, d: Data, bc: BackwardContext):
  """Copies the poses skipped by kinematics from this call's Data, including on graph replay."""
  wp.launch(
    _copy_retained_poses,
    dim=(d.nworld, max(1, m.ngeom)),
    inputs=[m.body_rootid, m.body_weldid, m.body_mocapid, m.geom_bodyid, d.xpos, d.xquat, d.geom_xpos, d.geom_xquat],
    outputs=[bc.scratch["xpos"], bc.scratch["xquat"], bc.scratch.get("geom_xpos"), bc.scratch.get("geom_xquat")],
  )


# Data fields overwritten during kinematic replay.
_BODY_FIELDS = ("xpos", "xquat", "xanchor", "xaxis")
_POSE_FIELDS = ("xipos", "xiquat", "geom_xpos", "geom_xquat", "site_xpos", "site_xquat", "subtree_com", "cinert", "cdof")
_TENDON_FIELDS = ("ten_length", "ten_J", "ten_velocity", "ten_wrapnum", "ten_wrapadr", "wrap_obj", "wrap_xpos")
_FLEX_FIELDS = (
  "flexnode_xpos",
  "flexvert_xpos",
  "flexedge_J",
  "flexedge_length",
  "flexedge_velocity",
  "face_xpos",
  "face_quat",
  "flex_hessian_valid",
  "flex_rod_chain_valid",
  "flex_rod_ref_ok",
  "flex_rod_frame0_loc",
  "flex_rod_frame0_ref",
  "flex_rod_tail_loc",
  "flex_rodhinge_om0",
)


# FK assigns the input cotangents in full. Tendons also use the pose and Jacobian reverse.
_FK_FIELDS = ("adj_qpos", "adj_mocap_pos", "adj_mocap_quat")
_TENDON_FK_FIELDS = (
  "res_ten_length",
  "res_ten_J",
  "adj_xipos",
  "adj_xiquat",
  "adj_subtree_com",
  "adj_cdof",
)


def _allocate_backward_context(m: Model, d: Data, bc: BackwardContext, *, kinematics_only: bool):
  """Allocates missing buffers, keeping any storage already bound to an FK call."""
  replay = _BODY_FIELDS
  if not kinematics_only or m.ntendon or m.nflex:
    replay += _POSE_FIELDS
  if m.ntendon:
    replay += _TENDON_FIELDS
  if m.nflex:
    replay += _FLEX_FIELDS
  for name in replay:
    if name not in bc.scratch:
      bc.scratch[name] = wp.empty_like(getattr(d, name), requires_grad=False)

  sizes = dict(
    vars(m),
    nworld=d.nworld,
    njmax=d.njmax,
    njmax_pad=d.njmax_pad,
    naconmax=d.naconmax,
    qld_total=d.qLD.shape[1],
    nbodyfree=m.body_freeadr.size,
  )
  fk_fields = _FK_FIELDS
  if m.ntendon or m.nflex:
    fk_fields += ("ceff", "kinematic_res_dof")
  if m.ntendon:
    fk_fields += _TENDON_FK_FIELDS
  for field in dataclasses.fields(bc):
    if kinematics_only and field.name not in fk_fields:
      continue
    if field.name == "smooth_children" and m.nbody <= smooth.WORLD_SUM_BLOCK:
      continue
    if is_array_spec(field.type) and getattr(bc, field.name) is None:
      shape = tuple(sizes[dim] if isinstance(dim, str) else dim for dim in field.type.shape)
      setattr(bc, field.name, wp.empty(shape, dtype=field.type.dtype))

  if not kinematics_only:
    if d.njmax and m.nv:
      if solver_bwd.use_tiled_solve(m, d):
        bc.solver_ctx = solver.create_inverse_context(m, d)
        bc.lam = wp.empty_like(d.qvel, requires_grad=False)
      else:
        bc.solver_ctx = solver.create_solver_context(m, d, hessian_only=True)
        bc.lam = bc.solver_ctx.search
    else:
      # The unconstrained mass solve needs no Newton Hessian or line-search buffers.
      bc.lam = wp.empty_like(d.qvel, requires_grad=False)
    if d.naconmax:
      bc.collision_ctx = collision_convex_bwd.create_collision_backward_context(m, d)
    if any(p.requires_grad for p in smooth_bwd.inertial_parameters(m)):
      bc.adj_cinert = wp.empty_like(d.cinert, requires_grad=False)
      bc.adj_cfrc_body = wp.empty_like(d.cfrc_int, requires_grad=False)
    for name in constraint_bwd.ROW_PARAMETERS:
      setattr(bc, "res_" + name, wp.empty_like(getattr(m, name), requires_grad=False))


def create_backward_context(m: Model, d: Data) -> BackwardContext:
  """Allocates a standalone context for internal adjoint helpers."""
  bc = BackwardContext()
  _allocate_backward_context(m, d, bc, kinematics_only=False)
  return bc


def get_backward_context(tape: wp.Tape, m: Model, d: Data, d_out: Data | None = None) -> BackwardContext:
  """Binds one context per model and compatible layout to the recorded callbacks.

  Warp executes the callbacks sequentially. Only the callbacks own the buffers, so resetting
  the tape releases them and an independent recording cannot reuse them accidentally.
  """
  kinematics_only = d_out is None
  if not kinematics_only:
    d = d_out
  # Snapshots keep the topology array alive even if Python recycles the original model id.
  # The solver layout also depends on whether determinism disables island rows.
  key = (
    id(m),
    m.body_parentid,
    d.qpos.device.alias,
    d.nworld,
    d.naconmax,
    d.naccdmax,
    d.njmax,
    d.njmax_pad,
    d.qLD.shape,
    m.is_sparse,
    m.opt.cone,
    m.opt.integrator,
    m.opt.solver,
    m.opt.disableflags,
    m.opt.deterministic,
    m.opt.ccd_iterations,
    tuple((a.shape, a.requires_grad) for a in smooth_bwd.inertial_parameters(m)),
    tuple(vars(m)[name].shape for name in constraint_bwd.ROW_PARAMETERS),
  )
  for _, state in diff.recorded_states(tape):
    if isinstance(state, (SavedStep, SavedKinematics)) and state.context.layout == key:
      bc = state.context
      if not kinematics_only and bc.qpos is None:
        _allocate_backward_context(m, d, bc, kinematics_only=False)
      return bc
  bc = BackwardContext(layout=key)
  _allocate_backward_context(m, d, bc, kinematics_only=kinematics_only)
  return bc


def _assert_step_supported(m: Model):
  """Rejects configurations without a complete analytic backward."""
  if m.opt.solver != SolverType.NEWTON:
    raise NotImplementedError("adjoint.step_backward supports only the Newton solver")
  if m.opt.iterations <= 0:
    raise NotImplementedError("adjoint.step_backward requires solver iterations > 0")
  if m.opt.noslip_iterations > 0:
    raise NotImplementedError("adjoint.step_backward does not support the noslip solver")
  if m.opt.enableflags & EnableBit.PRIMALNOSLIP:
    raise NotImplementedError("adjoint.step_backward does not support primal noslip")
  if m.nactuator and m.opt.disableactuator:
    raise NotImplementedError("adjoint.step_backward does not support disabled actuator groups")
  if m.geom_friction.requires_grad and m.opt.fricmix != FricMix.MAX:
    raise NotImplementedError("geom_friction gradients require maximum friction mixing")
  if m.opt.integrator not in (IntegratorType.EULER, IntegratorType.IMPLICITFAST):
    raise NotImplementedError("adjoint.step_backward supports only Euler and implicitfast")
  if m.opt.cone not in (ConeType.ELLIPTIC, ConeType.PYRAMIDAL):
    raise NotImplementedError("adjoint.step_backward supports only elliptic and pyramidal cones")
  if m.flg_adhesion:
    raise NotImplementedError("adjoint.step_backward does not support adhesion")
  if m.flg_surfacevel:
    raise NotImplementedError("adjoint.step_backward does not support surface velocity")
  if not m.opt.run_collision_detection:
    raise NotImplementedError("adjoint.step_backward does not support caller-supplied contacts (run_collision_detection=False)")
  if m.opt.enableflags & EnableBit.SLEEP:
    raise NotImplementedError("adjoint.step_backward does not support sleep")
  if m.eq_connect_adr.size or m.eq_wld_adr.size:
    raise NotImplementedError("adjoint.step_backward does not support connect/weld equality")
  callbacks = []
  if not (m.opt.disableflags & DisableBit.ACTUATION):
    callbacks.append("control")
    if m.nactuator:
      callbacks.extend(("act_dyn", "act_gain", "act_bias"))
  if (m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER)) != (DisableBit.SPRING | DisableBit.DAMPER):
    callbacks.append("passive")
  for name in callbacks:
    if getattr(m.callback, name):
      raise NotImplementedError(f"adjoint.step_backward does not support the {name} callback")


_STEP_FIELDS = ("qpos", "qvel", "act", *io_bwd.USER_FIELDS)
_STEP_MODEL_FIELDS = (
  (
    "body_mass",
    "body_inertia",
    "body_ipos",
    "body_iquat",
    "dof_armature",
    "dof_damping",
    "jnt_stiffness",
    "jnt_stiffnesspoly",
    "qpos_spring",
    "tendon_stiffness",
    "tendon_stiffnesspoly",
    "tendon_damping",
    "tendon_dampingpoly",
    "tendon_lengthspring",
    "tendon_solref_lim",
    "tendon_solimp_lim",
    "tendon_solref_fri",
    "tendon_solimp_fri",
    "tendon_frictionloss",
    "jnt_solref",
    "jnt_solimp",
    "dof_solref",
    "dof_solimp",
    "dof_frictionloss",
    "eq_solref",
    "eq_solimp",
    "geom_friction",
    "pair_friction",
  )
  + smooth_flex_bwd.PARAMETER_FIELDS
  + collision_flex_bwd.PARAMETER_FIELDS
)
_KINEMATICS_IN_FIELDS = ("qpos", "qvel", "mocap_pos", "mocap_quat")


def _fwd_kinematics_supported(m: Model, d: Data) -> tuple[str, ...]:
  """Rejects skipped sleeping-body updates that have no kinematics adjoint."""
  if m.opt.enableflags & EnableBit.SLEEP:
    return ("fwd_kinematics() differentiation does not support sleep",)
  return ()


def step_supported(m: Model, d: Data, d_out: Data | None = None) -> tuple[str, ...]:
  """Returns unsupported-step reasons using the diff API's callback signature."""
  if d_out is None or d_out is d:
    return ("pass a separate d_out for each recorded step",)
  try:
    _assert_step_supported(m)
    forward_bwd._check_parameter_layout(m, forward_bwd._model_info(m))
    if d.naconmax and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT)):
      if (m.opt.enableflags & EnableBit.SPECULATIVE) and not (m.opt.disableflags & DisableBit.NATIVECCD):
        raise NotImplementedError("adjoint.step_backward does not support speculative contacts")
      if m.callback.contactfilter:
        raise NotImplementedError("adjoint.step_backward does not support the contactfilter callback")
      collision_primitive_bwd.assert_collision_supported(m)
  except NotImplementedError as error:
    return (str(error),)
  return ()


def step_backward_scratch(m: Model, d: Data, d_out: Data, bc: BackwardContext, *, replay_poses: bool = True) -> Data:
  """Prepares backward inputs, replayed kinematics and velocity matrices."""
  # Euler and implicitfast leave body and flex poses at the input state unless FK refreshed them.
  replay = m.ntendon or replay_poses
  d_bwd = dataclasses.replace(
    d_out,
    qpos=d.qpos,
    qvel=d.qvel,
    act=d.act,
    ctrl=d.ctrl,
    efc=dataclasses.replace(d_out.efc, force=bc.efc_force, state=bc.efc_state),
    **(bc.scratch if replay else {}),
  )
  if replay:
    _prepare_poses(m, d_out, bc)
    smooth.kinematics(m, d_bwd)
    smooth.com_pos(m, d_bwd)
  if m.ntendon:
    smooth.tendon(m, d_bwd)
    wp.launch(
      forward._tendon_velocity,
      dim=(d_bwd.nworld, m.ntendon),
      inputs=[m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind, d.qvel, d_bwd.ten_J],
      outputs=[d_bwd.ten_velocity],
    )
  if replay and m.nflex:
    smooth.flex(m, d_bwd)
  return d_bwd


def _uses_velocity_solve(m: Model) -> bool:
  """Whether the integrator uses a velocity solve, including Euler damping."""
  if m.opt.integrator == IntegratorType.EULER:
    return not (m.opt.disableflags & (DisableBit.EULERDAMP | DisableBit.DAMPER))
  if m.opt.integrator == IntegratorType.IMPLICITFAST:
    flags = DisableBit.ACTUATION | DisableBit.SPRING | DisableBit.DAMPER
    return (m.opt.disableflags & flags) != flags
  return False


def _step_callbacks(step: SavedStep):
  """Borrow integration arrays at the forward kernels that produce or consume them."""
  m, d, integration = step.m, step.d_out, step.integration
  if not m.nv or not _uses_velocity_solve(m):
    return {}

  def save_qacc_step(args):
    integration.qacc_step = args["qacc_step_in"]

  def save_euler(args):
    integration.Q = args["M_integration_out"]

  def save_implicit(args):
    integration.Q = args["qDeriv_out"]

  def save_free_block(args):
    integration.free_block = args["block_in"]

  warn = bool(int(m.opt.warn_overflow) & OverflowType.BADQACC)
  # Match forward.advance. It checks the solver's qacc for bad values
  # and advances with the separate acceleration from the velocity solve.
  callbacks = {forward._next_velocity(False, True, warn, True): save_qacc_step}
  if m.opt.integrator == IntegratorType.EULER:
    callbacks[forward._euler_damp_qfrc(False)] = save_euler
  else:
    flags = m.opt.disableflags
    actuator = m.nactuator and not (flags & DisableBit.ACTUATION)
    if actuator or not (flags & DisableBit.DAMPER):
      callbacks[derivative._qderiv_actuator_passive(False)] = save_implicit
    else:
      integration.Q = d.M
    if m.body_freeadr.size:
      callbacks[forward._implicit_free_body] = save_free_block
  return callbacks


def _record_step(tape: wp.Tape | None, m: Model, d: Data, d_out: Data | None = None) -> diff.Recording | None:
  """Save a new step or refresh the steps that share these buffers."""
  if tape is None:
    steps = io_bwd.step_replays(m, d, d_out)
    if not steps:
      return None
  else:
    if wp.get_device().is_capturing:
      reasons = step_supported(m, d, d_out)
      if reasons:
        raise NotImplementedError(", ".join(reasons))
    bc = get_backward_context(tape, m, d, d_out)
    bc.model_info = forward_bwd._model_info(m)
    steps = (io_bwd.save_step_inputs(tape, m, d, d_out, bc, _STEP_MODEL_FIELDS),)
  return diff.Recording(steps, _step_callbacks, io_bwd.save_step_outputs)


def _record_kinematics(tape: wp.Tape | None, m: Model, d: Data) -> diff.Recording | None:
  if tape is None:
    return None
  if m.opt.enableflags & EnableBit.SLEEP:
    raise NotImplementedError("fwd_kinematics does not support sleep")
  bc = get_backward_context(tape, m, d)
  fk = io_bwd.save_kinematics_inputs(tape, m, d, bc)
  return diff.Recording((fk,), save_outputs=io_bwd.save_kinematics_outputs)


@diff.register_backward(
  "step",
  in_fields=(*_STEP_FIELDS, *io_bwd.POSE_FIELDS),
  out_fields=(*_STEP_FIELDS, "act_dot", "qacc", *io_bwd.POSE_FIELDS),
  model_fields=_STEP_MODEL_FIELDS,
  supported=step_supported,
  record=_record_step,
)
@event_scope
def step_backward(step: SavedStep):
  """Differentiate the step at its recorded solution without replaying Newton iterations.

  For inputs theta and acceleration a = qacc, the stationarity condition is
  g(a, theta) = M @ a + c - tau - J.T @ f = 0. Reverse integration to get
  the direct input gradients and the acceleration cotangent a_bar. Solve
  H @ lambda = a_bar, then add -d(lambda.T @ g)/dtheta at fixed a and lambda.

  d_bwd pairs the input configuration with the solver and contact data
  from d_out. The original d_in and d_out own the gradients.
  """
  if any(a.requires_grad for a in step.inactive):
    raise RuntimeError("Enable model gradients before recording step.")

  m, bc = step.m, step.context
  d_in, d_out, d_bwd = step.d_in, step.d_out, step.d_bwd
  integration = step.integration
  d_bwd = step_backward_scratch(m, d_in, d_bwd, bc, replay_poses=step.replay_poses)
  hessian_rhs = forward_bwd.advance_backward(m, d_out, d_bwd, bc, integration)
  uses_velocity_solve = integration.Q is not None
  solver_bwd.solve_backward(m, d_bwd, hessian_rhs, bc, adj_efc_Ma=bc.adj_efc_Ma if uses_velocity_solve else None)

  if m.nmocap:
    bc.adj_mocap_pos.zero_()
    bc.adj_mocap_quat.zero_()
  if m.ntendon:
    bc.res_ten_length.zero_()
    bc.res_ten_J.zero_()
  if m.nflex:
    bc.res_flexvert_xpos.zero_()
  if step.poses_used:
    forward_bwd.kinematics_backward(m, d_in, d_out, d_bwd, bc, step=True)
  io_bwd.accumulate_copies(d_in, d_out, io_bwd.USER_FIELDS)

  constraint_bwd.constraint_backward(m, d_bwd, bc)
  smooth_bwd.smooth_backward(m, d_in, d_out, d_bwd, integration.qacc_step, bc, uses_velocity_solve=uses_velocity_solve)
  if m.ntendon:
    smooth_tendon_bwd.forces_backward(m, d_bwd, integration.qacc_step, bc)
    smooth_tendon_bwd.kinematics_backward(m, d_bwd, bc)
  if m.nflex:
    smooth_flex_bwd.backward(m, d_bwd, bc.lam, bc)
  forward_bwd.write_inputs(m, d_in, d_out, bc)


@diff.register_backward(
  "fwd_kinematics",
  in_fields=_KINEMATICS_IN_FIELDS,
  out_fields=io_bwd.POSE_FIELDS,
  # These fields affect inertial caches, but not the differentiated body and site poses.
  model_fields=("body_mass", "body_inertia", "body_ipos", "body_iquat"),
  supported=_fwd_kinematics_supported,
  record=_record_kinematics,
)
@event_scope
def fwd_kinematics_backward(fk: SavedKinematics):
  """Maps body, site and tendon cotangents to qpos and mocap inputs."""
  m, d, bc = fk.m, fk.d_out, fk.context
  if m.nmocap:
    bc.adj_mocap_pos.zero_()
    bc.adj_mocap_quat.zero_()
  forward_bwd.kinematics_backward(m, d, d, fk.d_bwd, bc)
  if m.nmocap:
    wp.launch(util_bwd.accum_cols, dim=d.mocap_pos.shape, inputs=[bc.adj_mocap_pos], outputs=[d.mocap_pos.grad])
    wp.launch(util_bwd.accum_cols, dim=d.mocap_quat.shape, inputs=[bc.adj_mocap_quat], outputs=[d.mocap_quat.grad])


def can_replay_step(m: Model) -> bool:
  """Whether the demo checkpoints contain all state needed by the rigid step adjoint."""
  return not (
    m.na
    or m.ntendon
    or m.nflex
    or m.nmocap
    or m.nhistory
    or m.opt.enableflags & EnableBit.SLEEP
    or m.opt.disableflags & DisableBit.WARMSTART
    or not m.opt.run_collision_detection
  )


def _checkpoint_step(m: Model, d: Data, d_out: Data):
  """Reconstruct the intermediates of a previously simulated step for its VJP.

  The caller restores the original inputs in d and the two vectors qacc
  and efc.Ma in d_out before replay. Newton updates Ma incrementally, so
  computing M @ qacc again can change the implicit velocity update.

  This computes the integrated state and the caches used by the adjoint.
  Sensors, solver statistics and other forward outputs are not refreshed.
  """
  if not can_replay_step(m):
    raise NotImplementedError("Incomplete state for checkpoint replay. Replay the full step instead.")
  if m.opt.integrator not in (IntegratorType.EULER, IntegratorType.IMPLICITFAST):
    raise NotImplementedError("Checkpoint replay supports Euler and implicitfast.")
  if d is d_out:
    raise ValueError("Checkpoint replay requires a separate output Data.")

  io_bwd.copy_state_step(m, d, d_out)
  forward.fwd_position(m, d_out, factorize=False)
  forward.fwd_velocity(m, d_out)
  forward.fwd_actuation(m, d_out)
  if m.opt.integrator == IntegratorType.EULER:
    forward.euler(m, d_out)
  else:
    forward.implicit(m, d_out)


checkpoint_step = diff._wrap(_checkpoint_step, rule_name="step")
