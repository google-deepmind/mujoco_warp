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

from mujoco_warp._src import adjoint_util
from mujoco_warp._src import collision_adjoint
from mujoco_warp._src import collision_convex_adjoint
from mujoco_warp._src import collision_flex_adjoint
from mujoco_warp._src import constraint_adjoint
from mujoco_warp._src import derivative
from mujoco_warp._src import diff
from mujoco_warp._src import forward
from mujoco_warp._src import forward_adjoint
from mujoco_warp._src import io
from mujoco_warp._src import math
from mujoco_warp._src import model_adjoint
from mujoco_warp._src import smooth
from mujoco_warp._src import smooth_adjoint
from mujoco_warp._src import smooth_flex_adjoint
from mujoco_warp._src import smooth_kinematics_adjoint
from mujoco_warp._src import solver
from mujoco_warp._src.types import H_ONE_TILE_MAX
from mujoco_warp._src.types import TILE_SIZE_JTDAJ_DENSE
from mujoco_warp._src.types import BackwardContext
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
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope
from mujoco_warp._src.warp_util import is_array_spec

# These kernels differentiate through @wp.funcs defined in other modules.
wp.set_module_options({"enable_backward": True})

# BackwardContext scratch accumulators; helper-local buffers are initialized by their producers.
_SCRATCH_FIELDS_TO_ZERO = (
  # State and residual accumulators.
  "adj_qpos",
  "adj_qvel",
  "adj_qacc",
  "adj_mocap_pos",
  "adj_mocap_quat",
  "res_qpos",
  "res_qvel",
  "res_ten_length",
  "res_ten_J",
  "adj_dof",
  "res_dof",
  # Contact accumulators.
  "adj_efc_pos",
  "adj_contact_pos",
  "adj_contact_frame",
  "res_flexvert_xpos",
  "adj_subtree_com",
  "adj_cdof",
  # Constraint-parameter accumulators.
  "res_dof_frictionloss",
  "res_dof_solref",
  "res_dof_solimp",
  "res_eq_solref",
  "res_eq_solimp",
  "res_jnt_solref",
  "res_jnt_solimp",
)


def _reset_backward_context(bc: BackwardContext):
  """Resets accumulators, leaving producer-initialized scratch for its next use."""
  for field in dataclasses.fields(bc):
    value = getattr(bc, field.name)
    if isinstance(value, wp.array):
      if field.name in _SCRATCH_FIELDS_TO_ZERO:
        value.zero_()
      if value.grad is not None:
        value.grad.zero_()


# Cache by identity without retaining models or their device buffers.
_SUPPORTED_CACHE: dict[int, tuple[weakref.ReferenceType[Model], frozenset[str]]] = {}


def _model_supported(m: Model) -> tuple[tuple[str, ...], frozenset[str]]:
  """Inspects fixed smooth features and caches supported models' parameter limitations."""
  key = id(m)
  cached = _SUPPORTED_CACHE.get(key)
  if cached is not None and cached[0]() is m:
    return (), cached[1]
  if wp.get_device().is_capturing:
    raise NotImplementedError("call create_backward_context or record a supported step before CUDA graph capture")

  reasons = []
  unsupported_parameters = set()
  if m.nflex:
    reasons.extend(smooth_flex_adjoint.model_reasons(m))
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


def create_backward_context(m: Model, d: Data) -> BackwardContext:
  """Initializes analytic differentiation and allocates backward workspace for ``(m, d)``.

  Create the context before recording a tape or capturing a CUDA graph. Declared Data fields
  receive gradient buffers automatically; Model parameters remain opt-in via requires_grad.
  """
  _register_adjoints()
  # Cache fixed model metadata before CUDA capture.
  _model_supported(m)
  return _create_backward_context(m, d)


def _create_backward_context(m: Model, d: Data) -> BackwardContext:
  """Allocates backward scratch without inspecting model support."""
  sizes = {field.name: getattr(m, field.name) for field in dataclasses.fields(Model) if field.type is int}
  sizes.update(
    nworld=d.nworld,
    njmax=d.efc.type.shape[1],
    naconmax=d.contact.pos.shape[0],
    qld_total=d.qLD.shape[1],
    nbodyfree=m.body_freeadr.size,
  )
  arrays = {
    field.name: io._create_array(None, field.type, sizes)
    for field in dataclasses.fields(BackwardContext)
    if is_array_spec(field.type)
  }
  arrays.update(
    res_dof_frictionloss=wp.zeros_like(m.dof_frictionloss, requires_grad=False),
    res_dof_solref=wp.zeros_like(m.dof_solref, requires_grad=False),
    res_dof_solimp=wp.zeros_like(m.dof_solimp, requires_grad=False),
    res_eq_solref=wp.zeros_like(m.eq_solref, requires_grad=False),
    res_eq_solimp=wp.zeros_like(m.eq_solimp, requires_grad=False),
    res_jnt_solref=wp.zeros_like(m.jnt_solref, requires_grad=False),
    res_jnt_solimp=wp.zeros_like(m.jnt_solimp, requires_grad=False),
    res_body_mass=wp.zeros_like(m.body_mass, requires_grad=False),
    res_body_inertia=wp.zeros_like(m.body_inertia, requires_grad=False),
  )
  return BackwardContext(
    solver_ctx=solver.create_solver_context(m, d),
    scratch=adjoint_util.clone_nograd(d),
    collision_ctx=collision_convex_adjoint.create_collision_backward_context(m, d),
    **arrays,
  )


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
  grad_out[worldid, i] = adj_qacc[worldid, i] if i < nv else 0.0


@cache_kernel
def _solve_adjoint_cholesky(nv: int):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(h_in: wp.array3d[float], rhs_in: wp.array2d[float], solution_out: wp.array2d[float]):
    w = wp.tid()
    h = wp.tile_load(h_in[w], shape=(nv, nv))
    wp.tile_cholesky_inplace(h, fill_mode="upper")
    rhs = wp.tile_load(rhs_in[w], shape=nv, bounds_check=True)
    solution = wp.tile_cholesky_solve(h, rhs, fill_mode="upper")
    wp.tile_store(solution_out[w], solution)

  return kernel


@event_scope
def solve_backward(m: Model, d_bwd: Data, adj_qacc: wp.array, bc: BackwardContext):
  """Solves ``H * lam = adj_qacc`` at the converged acceleration."""
  solver_ctx = bc.solver_ctx
  if d_bwd.njmax == 0 or m.nv == 0:
    if m.nv:
      if any(tile.elemid.size for tile in m.M_tiles):
        # Newton's forward smooth solve no longer stores dense inertia factors.
        smooth.factor_solve_i(m, d_bwd, d_bwd.M, bc.qLD, bc.qLDiagInv, solver_ctx.search, adj_qacc, store_factor=False)
      else:
        smooth.solve_m(m, d_bwd, solver_ctx.search, adj_qacc)
    return solver_ctx
  # Recompute constraint forces and states in private scratch, leaving the forward data intact.
  solver.prepare_hessian(m, d_bwd, solver_ctx)
  if m.nv <= H_ONE_TILE_MAX:
    wp.launch_tiled(
      _solve_adjoint_cholesky(m.nv_pad),
      dim=d_bwd.nworld,
      inputs=[solver_ctx.h, adj_qacc],
      outputs=[solver_ctx.search],
      block_dim=m.block_dim.update_gradient_cholesky,
    )
  else:
    wp.launch(_load_rhs, dim=(d_bwd.nworld, m.nv_pad), inputs=[m.nv, adj_qacc], outputs=[solver_ctx.grad])
    # _update_hessian initializes the padded block to the identity.
    rhs = solver_ctx.grad.reshape((d_bwd.nworld, m.nv_pad, 1))
    # This helper loads the entire RHS before storing its solution, so reuse the padded buffer.
    wp.launch_tiled(
      solver._cholesky_factorize_solve_blocked(TILE_SIZE_JTDAJ_DENSE, m.nv_pad),
      dim=d_bwd.nworld,
      inputs=[solver_ctx.h, rhs],
      outputs=[solver_ctx.hfactor, rhs],
      block_dim=m.block_dim.update_gradient_cholesky_blocked,
    )
    wp.launch(_load_rhs, dim=(d_bwd.nworld, m.nv), inputs=[m.nv, solver_ctx.grad], outputs=[solver_ctx.search])
  return solver_ctx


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
  params = model_adjoint.constraint_param_pairs(m, bc)
  wp.launch(
    constraint_adjoint.constraint_residual(m.is_sparse, any(param.requires_grad for param, _ in params)),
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
      lam,
      ctx_Jaref,
    ],
    outputs=[res_qvel, res_dof, *(residual if param.requires_grad else None for param, residual in params)],
  )
  model_adjoint.constraint_params_backward(m, bc)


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
    constraint_adjoint.tendon_constraint_backward(m, d_bwd, lam, ctx_Jaref, bc)
  wp.launch(
    smooth_kinematics_adjoint.dof_to_qpos,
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
    constraint_adjoint.contact_residual(int(m.opt.cone), m.geom_friction.requires_grad, m.pair_friction.requires_grad),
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
    collision_flex_adjoint.residual(m, d_bwd, lam, bc)
  collision_adjoint.contact_qpos_vjp(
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
  )
  if d.mocap_pos.grad is not None or d.mocap_quat.grad is not None:
    smooth_kinematics_adjoint.kinematics_mocap_backward(m, d_bwd, bc, contact=True)


@event_scope
def smooth_params_backward(m: Model, d: Data, d_bwd: Data, lam: wp.array, bc: BackwardContext):
  """Accumulates smooth Model parameter gradients."""
  if m.dof_armature.requires_grad or m.dof_damping.requires_grad:
    wp.launch(
      model_adjoint.smooth_param_vjp,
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
  solver_ctx = solve_backward(m, d_bwd, adj_qacc, bc)
  lam = solver_ctx.search
  if d_bwd.njmax and m.nv:
    if d_bwd.naconmax:
      contact_constraint_backward(m, d, d_bwd, lam, bc.res_qpos, bc.res_qvel, bc)
    noncontact_constraint_backward(m, d, d_bwd, lam, bc.res_qpos, bc.res_qvel, solver_ctx.Jaref, bc)
  forward_adjoint.smooth_qvel_backward(m, d, d_bwd, lam, bc.adj_qvel, bc)
  smooth_adjoint.actuation_backward(m, d, d_out, d_bwd, lam, bc.adj_qvel, bc)
  forward_adjoint.smooth_qpos_backward(m, d, d_bwd, lam, bc.res_qpos, bc.res_qvel, bc)
  smooth_params_backward(m, d, d_bwd, lam, bc)
  if m.nflex:
    smooth_flex_adjoint.backward(m, d_bwd, lam, bc)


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
  + smooth_flex_adjoint.PARAMETER_FIELDS
  + collision_flex_adjoint.PARAMETER_FIELDS
)
_KINEMATICS_IN_FIELDS = ("qpos", "qvel", "mocap_pos", "mocap_quat")
_KINEMATICS_OUT_FIELDS = ("site_xpos", "xpos", "xquat", "ten_length", "ten_J", "flexvert_xpos", "flexnode_xpos")


def _has_kinematics_grad(d: Data) -> bool:
  """Returns whether a nonempty kinematic output has a gradient buffer."""
  return any(getattr(d, name).size and getattr(d, name).requires_grad for name in _KINEMATICS_OUT_FIELDS)


def _shares_memory(a: wp.array, b: wp.array) -> bool:
  """Returns whether two nonempty arrays share any memory."""
  return bool(a.size and b.size) and a.ptr < b.ptr + b.capacity and b.ptr < a.ptr + a.capacity


def _context_supported(m: Model, d: Data, *, bc: BackwardContext | None = None) -> tuple[str, ...]:
  """Checks that an explicitly supplied workspace fits the model and data."""
  if bc is None:
    return ()
  if bc.qDeriv.shape != (d.nworld, m.nC):
    return ("backward context has an incompatible velocity-matrix shape",)
  for name in ("qpos", "qvel", "act", "xpos", "geom_xpos", "site_xpos", "qLD"):
    if getattr(bc.scratch, name).shape != getattr(d, name).shape:
      return (f"backward context has an incompatible {name} shape",)
  for name in ("naconmax", "njmax"):
    if getattr(bc.scratch, name) != getattr(d, name):
      return (f"backward context has an incompatible {name}",)
  return ()


def step_supported(m: Model, d: Data, d_out: Data | None = None, *, bc: BackwardContext | None = None) -> tuple[str, ...]:
  """Returns unsupported-step reasons using the diff API's callback signature."""
  if d_out is None or d_out is d:
    return ("step() differentiation requires distinct input and output Data; in-place is unsupported",)
  for name in ("nworld", "naconmax", "njmax"):
    if getattr(d, name) != getattr(d_out, name):
      return (f"step() differentiation expected matching {name}",)
  reasons = _context_supported(m, d, bc=bc)
  if reasons:
    return reasons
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
      collision_adjoint.assert_collision_supported(m)
  except NotImplementedError as error:
    return (str(error),)
  return ()


@wp.kernel(enable_backward=False)
def _accum_user_adjoint(adj_in: wp.array2d[Any], adj_out: wp.array2d[Any]):
  w, i = wp.tid()
  adj_out[w, i] += adj_in[w, i]


def _write_user_adjoints(d: Data, d_out: Data, bc: BackwardContext):
  """Accumulates user-input scratch contributions and gradients through copied inputs."""
  direct = {"mocap_pos": bc.adj_mocap_pos, "mocap_quat": bc.adj_mocap_quat}
  for name in _STEP_USER_FIELDS:
    src, dst = getattr(d, name), getattr(d_out, name)
    if src.grad is None:
      continue
    if name in direct:
      wp.launch(_accum_user_adjoint, dim=(d.nworld, src.shape[1]), inputs=[direct[name]], outputs=[src.grad])
    # Shared gradient storage already contains downstream uses of the held input.
    if dst.grad is not None and src.grad.ptr != dst.grad.ptr:
      wp.launch(_accum_user_adjoint, dim=src.shape, inputs=[dst.grad], outputs=[src.grad])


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


def step_backward_scratch(m: Model, d: Data, d_out: Data, bc: BackwardContext) -> Data:
  """Prepares backward inputs, replayed kinematics and velocity matrices."""
  kinematics_grad = _has_kinematics_grad(d_out)
  d_kin = bc.scratch if kinematics_grad else d_out
  # Borrow only read-only state and forward caches; all other fields remain backward scratch.
  d_bwd = dataclasses.replace(
    bc.scratch,
    nworld=d_out.nworld,
    naconmax=d_out.naconmax,
    njmax=d_out.njmax,
    ne=d_out.ne,
    nf=d_out.nf,
    nefc=d_out.nefc,
    nacon=d_out.nacon,
    qpos=d.qpos,
    qvel=d.qvel,
    eq_active=d.eq_active,
    ctrl=d.ctrl,
    mocap_pos=d.mocap_pos,
    mocap_quat=d.mocap_quat,
    act=d.act,
    act_dot=d_out.act_dot,
    qacc=d_out.qacc,
    xpos=d_kin.xpos,
    xquat=d_kin.xquat,
    xipos=d_kin.xipos,
    xiquat=d_kin.xiquat,
    xanchor=d_kin.xanchor,
    geom_xpos=d_kin.geom_xpos,
    geom_xquat=d_kin.geom_xquat,
    site_xpos=d_kin.site_xpos,
    subtree_com=d_kin.subtree_com,
    cdof=d_kin.cdof,
    cinert=d_kin.cinert,
    crb=d_out.crb,
    M=d_out.M,
    qLD=d_out.qLD,
    qLDiagInv=d_out.qLDiagInv,
    tree_awake=d_out.tree_awake,
    cvel=d_out.cvel,
    cdof_dot=d_out.cdof_dot,
    cfrc_ext=d_out.cfrc_ext,
    actuator_length=d_out.actuator_length,
    actuator_velocity=d_out.actuator_velocity,
    actuator_force=d_out.actuator_force,
    moment_rownnz=d_out.moment_rownnz,
    moment_rowadr=d_out.moment_rowadr,
    moment_colind=d_out.moment_colind,
    actuator_moment=d_out.actuator_moment,
    qfrc_actuator=d_out.qfrc_actuator,
    qfrc_smooth=d_out.qfrc_smooth,
    dof_frictionadr=d_out.dof_frictionadr,
    dof_cdof=d_out.dof_cdof,
    cdof_dof=d_out.cdof_dof,
    ten_J=d_kin.ten_J,
    ten_length=d_kin.ten_length,
    ten_velocity=d_kin.ten_velocity,
    contact=dataclasses.replace(
      bc.scratch.contact,
      dist=d_out.contact.dist,
      pos=d_out.contact.pos,
      frame=d_out.contact.frame,
      includemargin=d_out.contact.includemargin,
      friction=d_out.contact.friction,
      solref=d_out.contact.solref,
      solreffriction=d_out.contact.solreffriction,
      solimp=d_out.contact.solimp,
      dim=d_out.contact.dim,
      geom=d_out.contact.geom,
      flex=d_out.contact.flex,
      elem=d_out.contact.elem,
      vert=d_out.contact.vert,
      efc_address=d_out.contact.efc_address,
      worldid=d_out.contact.worldid,
      geomcollisionid=d_out.contact.geomcollisionid,
    ),
    efc=dataclasses.replace(
      bc.scratch.efc,
      type=d_out.efc.type,
      id=d_out.efc.id,
      J_rownnz=d_out.efc.J_rownnz,
      J_rowadr=d_out.efc.J_rowadr,
      J_colind=d_out.efc.J_colind,
      J=d_out.efc.J,
      pos=d_out.efc.pos,
      margin=d_out.efc.margin,
      D=d_out.efc.D,
      vel=d_out.efc.vel,
      aref=d_out.efc.aref,
      frictionloss=d_out.efc.frictionloss,
      jtdaj_adr=d_out.efc.jtdaj_adr,
      jtdaj_nrow=d_out.efc.jtdaj_nrow,
      jtdaj_nblock=d_out.efc.jtdaj_nblock,
    ),
  )
  if kinematics_grad:
    # A later fwd_kinematics call may recompute d_out using d_out.qpos.
    # Step backward needs kinematics and COM values computed from d.qpos.
    smooth.kinematics(m, d_bwd)
    smooth.com_pos(m, d_bwd)
    smooth.tendon(m, d_bwd)
    wp.launch(
      forward._tendon_velocity,
      dim=(d_bwd.nworld, m.ntendon),
      inputs=[m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind, d.qvel, d_bwd.ten_J],
      outputs=[d_bwd.ten_velocity],
    )
  if m.nflex:
    smooth.flex(m, d_bwd)
  if m.opt.integrator == IntegratorType.IMPLICITFAST and forward_adjoint.implicit_solve(m):
    derivative.deriv_smooth_vel(m, d_bwd, bc.qDeriv, bc.free_block)
  return d_bwd


@event_scope
def step_backward(m: Model, d: Data, d_out: Data, bc: BackwardContext | None = None):
  """Computes the step adjoint after support validation."""
  bc = bc or _create_backward_context(m, d)
  _reset_backward_context(bc)
  d_bwd = step_backward_scratch(m, d, d_out, bc)
  kinematics_grad = _has_kinematics_grad(d_out)
  if kinematics_grad:
    forward_adjoint.kinematics_backward(m, d_out, d_bwd, bc, tendons=False)
  # Combine direct tendon outputs with residual cotangents before the single geometry reverse.
  # Residual writeback subtracts these buffers, so direct output seeds enter with a minus sign.
  for field, residual in ((d_out.ten_length, bc.res_ten_length), (d_out.ten_J, bc.res_ten_J)):
    if field.grad is not None:
      wp.launch(adjoint_util.sub_cols, dim=field.shape, inputs=[residual, field.grad], outputs=[residual])
  _, _, adj_qacc = forward_adjoint.advance_backward(m, d_out, d_bwd, bc)
  _forward_backward_ift(m, d, d_out, d_bwd, adj_qacc, bc)
  _write_input_adjoints(d, bc)
  _write_user_adjoints(d, d_out, bc)
  if kinematics_grad:
    _clear_kinematics_adjoints(d_out)
  # These values overwrite their output buffers. Shared user inputs keep their accumulated
  # cotangents; distinct copies must be consumed before an earlier call receives them.
  for name in _STEP_OUT_FIELDS + _STEP_USER_FIELDS:
    output = getattr(d_out, name)
    source = getattr(d, name)
    if output.grad is not None and (source.grad is None or output.grad.ptr != source.grad.ptr):
      output.grad.zero_()


def fwd_kinematics_backward_scratch(d: Data, bc: BackwardContext) -> Data:
  """Borrows FK inputs while retaining private storage for recomputed poses."""
  return dataclasses.replace(bc.scratch, nworld=d.nworld, qpos=d.qpos, mocap_pos=d.mocap_pos, mocap_quat=d.mocap_quat)


@event_scope
def fwd_kinematics_backward(m: Model, d: Data, bc: BackwardContext | None = None):
  """Maps body, site and tendon cotangents to qpos and mocap inputs."""
  kinematics_grad = _has_kinematics_grad(d)
  if not kinematics_grad:
    return
  bc = bc or _create_backward_context(m, d)
  d_bwd = fwd_kinematics_backward_scratch(d, bc)
  if m.ntendon or m.nflex:
    smooth.kinematics(m, d_bwd)
    smooth.com_pos(m, d_bwd)
  else:
    smooth.kinematics1(m, d_bwd)
  if m.nflex:
    smooth.flex(m, d_bwd)
  forward_adjoint.kinematics_backward(m, d, d_bwd, bc)
  _write_kinematics_adjoints(d, bc)


def _register_adjoints() -> None:
  """Installs numerical gradient rules and analytic step/kinematics adjoints."""
  # TODO(etaoxing): Remove the numerical workarounds once the upstream Warp fixes land.
  wp.sqrt = adjoint_util.safe_sqrt
  wp.func_grad(math.quat_integrate)(adjoint_util.adj_quat_integrate)
  wp.func_grad(math.quat_to_vel)(adjoint_util.adj_quat_to_vel)
  diff.register_adjoint(
    "step",
    step_backward,
    in_fields=_STEP_IN_FIELDS + _STEP_USER_FIELDS,
    out_fields=_STEP_OUT_FIELDS + _STEP_USER_FIELDS + _KINEMATICS_OUT_FIELDS,
    model_fields=_STEP_MODEL_FIELDS,
    supported=step_supported,
  )
  diff.register_adjoint(
    "fwd_kinematics",
    fwd_kinematics_backward,
    in_fields=_KINEMATICS_IN_FIELDS,
    out_fields=_KINEMATICS_OUT_FIELDS,
    # These fields affect inertial caches, but not the differentiated body and site poses.
    model_fields=("body_mass", "body_inertia", "body_ipos", "body_iquat"),
    supported=_context_supported,
  )
