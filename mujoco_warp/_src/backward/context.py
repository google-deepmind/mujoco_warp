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
import weakref
from typing import Any

import numpy as np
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
from mujoco_warp._src.backward import kinematics
from mujoco_warp._src.backward import math as math_bwd
from mujoco_warp._src.backward import model
from mujoco_warp._src.backward import smooth as smooth_bwd
from mujoco_warp._src.backward import smooth_flex as smooth_flex_bwd
from mujoco_warp._src.backward.types import BackwardContext
from mujoco_warp._src.backward.types import SavedKinematics
from mujoco_warp._src.backward.types import SavedStep
from mujoco_warp._src.types import BiasType
from mujoco_warp._src.types import ConeType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import DynType
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import FricMix
from mujoco_warp._src.types import GainType
from mujoco_warp._src.types import IntegratorType
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import SolverType
from mujoco_warp._src.types import TrnType
from mujoco_warp._src.types import WrapType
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


# Cache by identity without retaining models or their device buffers.
_SUPPORTED_CACHE: dict[int, tuple[weakref.ReferenceType[Model], frozenset[str]]] = {}


def _model_supported(m: Model) -> tuple[tuple[str, ...], frozenset[str]]:
  """Inspects fixed smooth features and caches supported models' parameter limitations."""
  key = id(m)
  cached = _SUPPORTED_CACHE.get(key)
  if cached is not None and cached[0]() is m:
    return (), cached[1]
  if wp.get_device().is_capturing:
    raise NotImplementedError("record a supported step before CUDA graph capture")

  reasons = []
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
  if m.flg_adhesion:
    reasons.append("passive adhesion (m.flg_adhesion: qpos-dependent qfrc_adhesion has no VJP leaf)")
  if np.any(m.jnt_actgravcomp.numpy() != 0):
    reasons.append("gravcomp routed to an actuator (jnt_actgravcomp; force-limit clamp); passive-bucket gravcomp is supported")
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
    scalar_dynamics = np.isin(dyntype, (DynType.INTEGRATOR, DynType.FILTER, DynType.FILTEREXACT, DynType.MUSCLE))
    if np.any(stateful & (~scalar_dynamics | (m.actuator_actnum.numpy() != 1))):
      reasons.append("non-scalar or user/DC-motor activation dynamics")
    if m.nhistory and np.any(m.actuator_history.numpy()[..., 0] > 0):
      reasons.append("actuator control history/delay")
  limitations = frozenset(unsupported_parameters)
  if not reasons:
    _SUPPORTED_CACHE[key] = (weakref.ref(m, lambda _: _SUPPORTED_CACHE.pop(key, None)), limitations)
  return tuple(reasons), limitations


def _assert_model_supported(m: Model):
  """Rejects unsupported model capabilities and requested parameter gradients."""
  reasons, limitations = _model_supported(m)
  if reasons:
    raise NotImplementedError("adjoint.step_backward does not support: " + "; ".join(reasons))
  # Gradient requests can change; cached parameter-layout limitations do not.
  unsupported = sorted(name for name in limitations if getattr(m, name).requires_grad)
  if unsupported:
    raise NotImplementedError(
      "adjoint.step_backward does not support: "
      + "; ".join(f"{name} gradients with a compiled free-body mass layout missing couplings" for name in unsupported)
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
_CONSTRAINT_PARAMS = ("dof_frictionloss", "dof_solref", "dof_solimp", "eq_solref", "eq_solimp", "jnt_solref", "jnt_solimp")
_PARAMS = _CONSTRAINT_PARAMS + ("body_mass", "body_inertia")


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
      bc.solver_ctx = solver.create_solver_context(m, d, hessian_only=True)
      bc.lam = bc.solver_ctx.search
    else:
      # The unconstrained mass solve needs no Newton Hessian or line-search buffers.
      bc.lam = wp.empty_like(d.qvel, requires_grad=False)
    if d.naconmax:
      bc.collision_ctx = collision_convex_bwd.create_collision_backward_context(m, d)
    for name in _PARAMS:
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
    tuple(getattr(m, name).shape for name in _PARAMS),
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


def _reset_backward_context(m: Model, d: Data, bc: BackwardContext):
  """Clears step accumulators. Kinematics assigns qpos and mocap cotangents in full."""
  bc.adj_qvel.zero_()
  bc.adj_qacc.zero_()
  bc.res_qpos.zero_()
  bc.res_qvel.zero_()
  bc.res_ten_length.zero_()
  bc.res_ten_J.zero_()
  bc.res_flexvert_xpos.zero_()
  if m.body_freeadr.size:
    bc.adj_dof.zero_()
  if d.njmax:
    bc.res_dof.zero_()
    for name in _CONSTRAINT_PARAMS:
      if getattr(m, name).requires_grad:
        getattr(bc, "res_" + name).zero_()
    if d.naconmax:
      bc.adj_subtree_com.zero_()
      bc.adj_cdof.zero_()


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


@wp.kernel(enable_backward=False)
def _load_rhs(nv: int, adj_qacc: wp.array2d[float], grad_out: wp.array2d[float]):
  worldid, i = wp.tid()
  grad_out[worldid, i] = -adj_qacc[worldid, i] if i < nv else 0.0


@event_scope
def solve_backward(m: Model, d_bwd: Data, adj_qacc: wp.array, bc: BackwardContext):
  """Solves ``H * bc.lam = adj_qacc`` at the converged acceleration."""
  solver_ctx = bc.solver_ctx
  if solver_ctx is None:
    if m.nv:
      if any(tile.elemid.size for tile in m.M_tiles):
        # Newton's forward smooth solve no longer stores dense inertia factors.
        smooth.factor_solve_i(m, d_bwd, d_bwd.M, bc.qLD, bc.qLDiagInv, bc.lam, adj_qacc, store_factor=False)
      else:
        smooth.solve_m(m, d_bwd, bc.lam, adj_qacc)
    return
  # Recompute constraint forces and states in private scratch, leaving the forward data intact.
  constraint_bwd.prepare_rows(m, d_bwd, bc)
  # The forward helper solves H * search = -grad and handles internal Hessian permutations.
  wp.launch(_load_rhs, dim=(d_bwd.nworld, m.nv_pad), inputs=[m.nv, adj_qacc], outputs=[solver_ctx.grad])
  solver.solve_hessian(m, d_bwd, solver_ctx)


@event_scope
def _residual_constraint(
  m: Model,
  d: Data,
  d_bwd: Data,
  ctx_Jaref: wp.array,
  lam: wp.array,
  res_qvel: wp.array,
  res_dof: wp.array,
  bc: BackwardContext,
):
  """Contracts active non-contact rows and scatters their state and parameter cotangents."""
  params = model.constraint_param_pairs(m, bc)
  wp.launch(
    constraint_bwd.constraint_residual(m.is_sparse, any(param.requires_grad for param, _ in params)),
    dim=(d_bwd.nworld, d_bwd.efc.type.shape[1]),
    inputs=[
      m.nv,
      m.opt.timestep,
      m.opt.disableflags,
      m.qpos0,
      m.jnt_type,
      m.jnt_qposadr,
      m.jnt_dofadr,
      m.jnt_solref,
      m.jnt_solimp,
      m.dof_solref,
      m.dof_solimp,
      m.dof_frictionloss,
      m.dof_invweight0,
      m.eq_type,
      m.eq_obj1id,
      m.eq_obj2id,
      m.eq_solref,
      m.eq_solimp,
      m.eq_data,
      d_bwd.nefc,
      d.qpos,
      d.qvel,
      d_bwd.qacc,
      d_bwd.efc.type,
      d_bwd.efc.id,
      d_bwd.efc.J_rownnz,
      d_bwd.efc.J_rowadr,
      d_bwd.efc.J_colind,
      d_bwd.efc.J,
      d_bwd.efc.pos,
      d_bwd.efc.margin,
      d_bwd.efc.D,
      d_bwd.efc.vel,
      d_bwd.efc.aref,
      d_bwd.efc.force,
      d_bwd.efc.state,
      d_bwd.map_idof2dof,
      d_bwd.island_groups.group_idofadr,
      d_bwd.island_groups.group_dense,
      d_bwd.island_groups.efc_group if d_bwd.island_order else None,
      lam,
      ctx_Jaref,
    ],
    outputs=[res_qvel, res_dof, *(residual if param.requires_grad else None for param, residual in params)],
  )
  model.constraint_params_backward(m, bc)


@event_scope
def noncontact_constraint_backward(
  m: Model,
  d: Data,
  d_bwd: Data,
  lam: wp.array,
  res_qpos: wp.array,
  res_qvel: wp.array,
  ctx_Jaref: wp.array,
  bc: BackwardContext,
):
  """Accumulates non-contact residuals in input position and velocity space."""
  _residual_constraint(m, d, d_bwd, ctx_Jaref, lam, res_qvel, bc.res_dof, bc)
  if m.ntendon:
    constraint_bwd.tendon_constraint_backward(m, d_bwd, lam, ctx_Jaref, bc)
  wp.launch(
    kinematics.dof_to_qpos,
    dim=(d.nworld, m.njnt),
    inputs=[m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d.qpos, bc.res_dof],
    outputs=[res_qpos],
  )


def _residual_contact(
  m: Model,
  d: Data,
  d_bwd: Data,
  lam: wp.array,
  res_qvel: wp.array,
  bc: BackwardContext,
):
  """Accumulates contact residual VJPs without staging per-contact spatial adjoints."""
  wp.launch(
    constraint_bwd.contact_residual(int(m.opt.cone), m.geom_friction.requires_grad, m.pair_friction.requires_grad),
    dim=d_bwd.naconmax,
    # A warp per block spreads sparse contact batches across more SMs.
    block_dim=32,
    inputs=[
      m.ngeom,
      m.opt.timestep,
      m.opt.disableflags,
      m.opt.impratio_invsqrt,
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_invweight0,
      m.dof_parentid,
      m.geom_bodyid,
      m.geom_priority,
      m.geom_friction,
      m.pair_friction,
      m.nxn_pairid,
      d.qvel,
      d_bwd.qacc,
      d_bwd.subtree_com,
      d_bwd.cdof,
      d_bwd.contact.pos,
      d_bwd.contact.frame,
      d_bwd.contact.friction,
      d_bwd.contact.solref,
      d_bwd.contact.solreffriction,
      d_bwd.contact.solimp,
      d_bwd.contact.dim,
      d_bwd.contact.geom,
      d_bwd.contact.efc_address,
      d_bwd.contact.worldid,
      d_bwd.efc.pos,
      d_bwd.efc.margin,
      d_bwd.efc.force,
      d_bwd.efc.state,
      d_bwd.nacon,
      lam,
    ],
    outputs=[
      res_qvel,
      bc.adj_cdof,
      bc.adj_subtree_com,
      bc.adj_contact_pos,
      bc.adj_contact_frame,
      bc.adj_efc_pos,
      m.geom_friction.grad,
      m.pair_friction.grad,
    ],
  )


@event_scope
def contact_constraint_backward(
  m: Model,
  d: Data,
  d_bwd: Data,
  lam: wp.array,
  res_qpos: wp.array,
  res_qvel: wp.array,
  bc: BackwardContext,
):
  """Accumulates the contact residual VJP in input position and velocity space."""
  _residual_contact(m, d, d_bwd, lam, res_qvel, bc)
  if m.nflex:
    collision_flex_bwd.residual(m, d_bwd, lam, bc)
  collision_primitive_bwd.contact_qpos_vjp(
    m,
    d_bwd,
    d.qpos,
    bc.adj_contact_pos,
    bc.adj_contact_frame,
    bc.adj_efc_pos,
    bc.adj_subtree_com,
    bc.adj_cdof,
    res_qpos,
    bc,
    from_contact_jacobian=True,
  )
  if d.mocap_pos.grad is not None or d.mocap_quat.grad is not None:
    kinematics.kinematics_mocap_backward(m, d_bwd, bc, contact=True)


@event_scope
def smooth_params_backward(m: Model, d: Data, d_bwd: Data, lam: wp.array, bc: BackwardContext):
  """Accumulates smooth Model parameter gradients."""
  if m.dof_armature.requires_grad or m.dof_damping.requires_grad:
    wp.launch(
      model.smooth_param_vjp,
      dim=(d.nworld, m.nv),
      inputs=[m.opt.disableflags, m.dof_armature, m.dof_damping, d.qvel, d_bwd.qacc, lam, bc.y_remap, bc.w_dir],
      outputs=[
        m.dof_armature.grad if m.dof_armature.requires_grad else None,
        m.dof_damping.grad if m.dof_damping.requires_grad else None,
      ],
    )


@wp.kernel(enable_backward=False)
def _accum_input_adjoint(direct: wp.array2d[float], residual: wp.array2d[float], adj_out: wp.array2d[float]):
  w, i = wp.tid()
  adj_out[w, i] += direct[w, i] - residual[w, i]


def _write_input_adjoints(d: Data, bc: BackwardContext):
  """Combines direct state adjoints with implicit residual VJPs."""
  if d.qpos.grad is not None:
    wp.launch(_accum_input_adjoint, dim=d.qpos.shape, inputs=[bc.adj_qpos, bc.res_qpos], outputs=[d.qpos.grad])
  if d.qvel.grad is not None:
    wp.launch(_accum_input_adjoint, dim=d.qvel.shape, inputs=[bc.adj_qvel, bc.res_qvel], outputs=[d.qvel.grad])


@event_scope
def _forward_backward_ift(m: Model, d: Data, d_out: Data, d_bwd: Data, adj_qacc: wp.array, bc: BackwardContext):
  """Differentiates forward dynamics at the converged acceleration."""
  solve_backward(m, d_bwd, adj_qacc, bc)
  lam = bc.lam
  if bc.solver_ctx is not None:
    if d_bwd.naconmax:
      contact_constraint_backward(m, d, d_bwd, lam, bc.res_qpos, bc.res_qvel, bc)
    noncontact_constraint_backward(m, d, d_bwd, lam, bc.res_qpos, bc.res_qvel, bc.solver_ctx.Jaref, bc)
  forward_bwd.smooth_qvel_backward(
    m, d, d_bwd, lam, bc.adj_qvel, bc, copied_wrench_grad=_copied_grad(d.xfrc_applied, d_out.xfrc_applied)
  )
  smooth_bwd.actuation_backward(m, d, d_out, d_bwd, lam, bc.adj_qvel, bc)
  forward_bwd.smooth_qpos_backward(m, d, d_bwd, lam, bc.res_qpos, bc.res_qvel, bc)
  smooth_params_backward(m, d, d_bwd, lam, bc)
  if m.nflex:
    smooth_flex_bwd.backward(m, d_bwd, lam, bc)


_STEP_IN_FIELDS = (
  "qpos",
  "qvel",
  "act",
)
_STEP_OUT_FIELDS = (
  "qpos",
  "qvel",
  "qacc",
  "act",
  "act_dot",
)
# Supported differentiable mjSTATE_USER inputs, including copies to the output Data.
_STEP_USER_FIELDS = (
  "ctrl",
  "qfrc_applied",
  "xfrc_applied",
  "mocap_pos",
  "mocap_quat",
)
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
_KINEMATICS_OUT_FIELDS = ("site_xpos", "xpos", "xquat", "ten_length", "ten_J", "flexvert_xpos", "flexnode_xpos")


def _shares_memory(a: wp.array, b: wp.array) -> bool:
  """Returns whether two nonempty arrays share any memory."""
  return bool(a.size and b.size) and a.ptr < b.ptr + b.capacity and b.ptr < a.ptr + a.capacity


def _fwd_kinematics_supported(m: Model, d: Data) -> tuple[str, ...]:
  """Rejects skipped sleeping-body updates that have no kinematics adjoint."""
  if m.opt.enableflags & EnableBit.SLEEP:
    return ("fwd_kinematics() differentiation does not support sleep",)
  return ()


def step_supported(m: Model, d: Data, d_out: Data | None = None) -> tuple[str, ...]:
  """Returns unsupported-step reasons using the diff API's callback signature."""
  if d_out is None or d_out is d:
    return ("step() differentiation requires distinct input and output Data; in-place is unsupported",)
  for name in ("nworld", "naconmax", "njmax"):
    if getattr(d, name) != getattr(d_out, name):
      return (f"step() differentiation expected matching {name}",)
  # The backward linearizes at the input state, so the step must not overwrite it.
  for name in _STEP_IN_FIELDS:
    if any(_shares_memory(getattr(d, name), getattr(d_out, out)) for out in _STEP_OUT_FIELDS):
      return (f"step() differentiation requires distinct state buffers; input {name} aliases output state",)
  try:
    _assert_step_supported(m)
    _assert_model_supported(m)
    if d.naconmax and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT)):
      if (m.opt.enableflags & EnableBit.SPECULATIVE) and not (m.opt.disableflags & DisableBit.NATIVECCD):
        raise NotImplementedError("adjoint.step_backward does not support speculative contacts")
      if m.callback.contactfilter:
        raise NotImplementedError("adjoint.step_backward does not support the contactfilter callback")
      collision_primitive_bwd.assert_collision_supported(m)
  except NotImplementedError as error:
    return (str(error),)
  return ()


@wp.kernel(enable_backward=False)
def _accum_user_adjoint(adj_in: wp.array2d[Any], adj_out: wp.array2d[Any]):
  w, i = wp.tid()
  adj_out[w, i] += adj_in[w, i]


def _copied_grad(src: wp.array, dst: wp.array) -> wp.array | None:
  """Shared gradient storage already contains downstream uses of the held input."""
  if src.grad is not None and dst.grad is not None and src.grad.ptr != dst.grad.ptr:
    return dst.grad
  return None


def _write_user_adjoints(d: Data, d_out: Data, bc: BackwardContext):
  """Accumulates user-input scratch contributions and gradients through copied inputs."""
  direct = {"mocap_pos": bc.adj_mocap_pos, "mocap_quat": bc.adj_mocap_quat}
  for name in _STEP_USER_FIELDS:
    src, dst = getattr(d, name), getattr(d_out, name)
    if src.grad is None or name == "xfrc_applied":  # The wrench VJP already added the copy.
      continue
    if name in direct:
      wp.launch(_accum_user_adjoint, dim=(d.nworld, src.shape[1]), inputs=[direct[name]], outputs=[src.grad])
    copied = _copied_grad(src, dst)
    if copied is not None:
      wp.launch(_accum_user_adjoint, dim=src.shape, inputs=[copied], outputs=[src.grad])


@wp.kernel(enable_backward=False)
def _accum_kinematics_adjoints(
  # In:
  adj_qpos: wp.array2d[float],
  adj_mocap_pos: wp.array2d[wp.vec3],
  adj_mocap_quat: wp.array2d[wp.quat],
  # Out:
  adj_qpos_out: wp.array2d[float],
  adj_mocap_pos_out: wp.array2d[wp.vec3],
  adj_mocap_quat_out: wp.array2d[wp.quat],
  adj_site_xpos_out: wp.array2d[wp.vec3],
  adj_xpos_out: wp.array2d[wp.vec3],
  adj_xquat_out: wp.array2d[wp.quat],
  adj_ten_length_out: wp.array2d[float],
  adj_ten_J_out: wp.array2d[float],
  adj_flexvert_xpos_out: wp.array2d[wp.vec3],
  adj_flexnode_xpos_out: wp.array2d[wp.vec3],
):
  w, i = wp.tid()
  if adj_qpos_out and i < adj_qpos_out.shape[1]:
    adj_qpos_out[w, i] += adj_qpos[w, i]
  if adj_mocap_pos_out and i < adj_mocap_pos_out.shape[1]:
    adj_mocap_pos_out[w, i] += adj_mocap_pos[w, i]
  if adj_mocap_quat_out and i < adj_mocap_quat_out.shape[1]:
    adj_mocap_quat_out[w, i] += adj_mocap_quat[w, i]
  if adj_site_xpos_out and i < adj_site_xpos_out.shape[1]:
    adj_site_xpos_out[w, i] = wp.vec3()
  if adj_xpos_out and i < adj_xpos_out.shape[1]:
    adj_xpos_out[w, i] = wp.vec3()
  if adj_xquat_out and i < adj_xquat_out.shape[1]:
    adj_xquat_out[w, i] = wp.quat(0.0, 0.0, 0.0, 0.0)
  if adj_ten_length_out and i < adj_ten_length_out.shape[1]:
    adj_ten_length_out[w, i] = 0.0
  if adj_ten_J_out and i < adj_ten_J_out.shape[1]:
    adj_ten_J_out[w, i] = 0.0
  if adj_flexvert_xpos_out and i < adj_flexvert_xpos_out.shape[1]:
    adj_flexvert_xpos_out[w, i] = wp.vec3()
  if adj_flexnode_xpos_out and i < adj_flexnode_xpos_out.shape[1]:
    adj_flexnode_xpos_out[w, i] = wp.vec3()


def _write_kinematics_adjoints(d: Data, bc: BackwardContext):
  """Accumulates FK input gradients and consumes its overwritten output cotangents."""
  grads = [
    d.qpos.grad,
    d.mocap_pos.grad,
    d.mocap_quat.grad,
    d.site_xpos.grad,
    d.xpos.grad,
    d.xquat.grad,
    d.ten_length.grad,
    d.ten_J.grad,
    d.flexvert_xpos.grad,
    d.flexnode_xpos.grad,
  ]
  wp.launch(
    _accum_kinematics_adjoints,
    dim=(d.nworld, max((grad.shape[1] for grad in grads if grad is not None), default=0)),
    inputs=[bc.adj_qpos, bc.adj_mocap_pos, bc.adj_mocap_quat],
    outputs=grads,
  )


def _clear_kinematics_adjoints(d: Data):
  """Clears kinematic output gradients after step backward."""
  grads = [getattr(d, name).grad for name in _KINEMATICS_OUT_FIELDS]
  wp.launch(
    _accum_kinematics_adjoints,
    dim=(d.nworld, max((grad.shape[1] for grad in grads if grad is not None), default=0)),
    inputs=[None, None, None],
    outputs=[None, None, None, *grads],
  )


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
    mocap_pos=d.mocap_pos,
    mocap_quat=d.mocap_quat,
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
  if m.opt.integrator == IntegratorType.IMPLICITFAST and forward_bwd.implicit_solve(m):
    derivative.deriv_smooth_vel(m, d_bwd, bc.qDeriv, bc.free_block)
  return d_bwd


def _record_step(tape: wp.Tape | None, m: Model, d: Data, d_out: Data | None = None) -> diff.Recording | None:
  if tape is None:
    return None
  if wp.get_device().is_capturing:
    reasons = step_supported(m, d, d_out)
    if reasons:
      raise NotImplementedError(", ".join(reasons))
  bc = get_backward_context(tape, m, d, d_out)
  step = SavedStep(diff.snapshot(m), diff.snapshot(d), d_out, bc)
  return diff.Recording((step,), save_outputs=_save_step_outputs)


def _save_step_outputs(step: SavedStep):
  step.d_out = diff.snapshot(step.d_out)


def _record_kinematics(tape: wp.Tape | None, m: Model, d: Data) -> diff.Recording | None:
  if tape is None:
    return None
  if m.opt.enableflags & EnableBit.SLEEP:
    raise NotImplementedError("fwd_kinematics does not support sleep")
  for _, state in diff.recorded_states(tape):
    if isinstance(state, SavedStep) and diff.overlaps(state.d_out.xpos, d.xpos):
      state.replay_poses = True
  fk = SavedKinematics(diff.snapshot(m), diff.snapshot(d), get_backward_context(tape, m, d))
  return diff.Recording((fk,))


@diff.register_backward(
  "step",
  in_fields=_STEP_IN_FIELDS + _STEP_USER_FIELDS,
  out_fields=_STEP_OUT_FIELDS + _STEP_USER_FIELDS + _KINEMATICS_OUT_FIELDS,
  model_fields=_STEP_MODEL_FIELDS,
  supported=step_supported,
  record=_record_step,
)
@event_scope
def step_backward(step: SavedStep):
  """Computes the step adjoint after support validation."""
  m, d, d_out, bc = step.m, step.d_in, step.d_out, step.context
  _reset_backward_context(m, d_out, bc)
  d_bwd = step_backward_scratch(m, d, d_out, bc, replay_poses=step.replay_poses)
  if any(getattr(d_out, name).grad is not None for name in _KINEMATICS_OUT_FIELDS):
    forward_bwd.kinematics_backward(m, d_out, d_bwd, bc, tendons=False)
  else:
    bc.adj_qpos.zero_()
    if m.nmocap:
      bc.adj_mocap_pos.zero_()
      bc.adj_mocap_quat.zero_()
  # Combine direct tendon outputs with residual cotangents before the single geometry reverse.
  # Residual writeback subtracts these buffers, so direct output seeds enter with a minus sign.
  for field, residual in ((d_out.ten_length, bc.res_ten_length), (d_out.ten_J, bc.res_ten_J)):
    if field.grad is not None:
      wp.launch(math_bwd.sub_cols, dim=field.shape, inputs=[residual, field.grad], outputs=[residual])
  _, _, adj_qacc = forward_bwd.advance_backward(m, d_out, d_bwd, bc)
  _forward_backward_ift(m, d, d_out, d_bwd, adj_qacc, bc)
  _write_input_adjoints(d, bc)
  _write_user_adjoints(d, d_out, bc)
  _clear_kinematics_adjoints(d_out)
  # These values overwrite their output buffers. Shared user inputs keep their accumulated
  # cotangents; distinct copies must be consumed before an earlier call receives them.
  for name in _STEP_OUT_FIELDS + _STEP_USER_FIELDS:
    output = getattr(d_out, name)
    source = getattr(d, name)
    if output.grad is not None and (source.grad is None or output.grad.ptr != source.grad.ptr):
      output.grad.zero_()


@diff.register_backward(
  "fwd_kinematics",
  in_fields=_KINEMATICS_IN_FIELDS,
  out_fields=_KINEMATICS_OUT_FIELDS,
  # These fields affect inertial caches, but not the differentiated body and site poses.
  model_fields=("body_mass", "body_inertia", "body_ipos", "body_iquat"),
  supported=_fwd_kinematics_supported,
  record=_record_kinematics,
)
@event_scope
def fwd_kinematics_backward(fk: SavedKinematics):
  """Maps body, site and tendon cotangents to qpos and mocap inputs."""
  m, d, bc = fk.m, fk.d_out, fk.context
  _prepare_poses(m, d, bc)
  d_bwd = dataclasses.replace(d, **bc.scratch)
  if m.ntendon or m.nflex:
    smooth.kinematics(m, d_bwd)
    smooth.com_pos(m, d_bwd)
  else:
    smooth.kinematics1(m, d_bwd)
  if m.nflex:
    smooth.flex(m, d_bwd)
  forward_bwd.kinematics_backward(m, d, d_bwd, bc)
  _write_kinematics_adjoints(d, bc)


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

  forward._copy_state(m, d, d_out)
  forward.fwd_position(m, d_out, factorize=not d_out.njmax)
  forward.fwd_velocity(m, d_out)
  forward.fwd_actuation(m, d_out)
  if m.opt.integrator == IntegratorType.EULER:
    forward.euler(m, d_out)
  else:
    forward.implicit(m, d_out)


checkpoint_step = diff._wrap(_checkpoint_step, rule_name="step")
