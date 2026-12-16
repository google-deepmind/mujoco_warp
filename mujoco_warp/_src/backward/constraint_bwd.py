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
"""Backward pass for contact and noncontact constraint residuals."""

import warp as wp

from mujoco_warp._src import constraint
from mujoco_warp._src import island
from mujoco_warp._src import math
from mujoco_warp._src import solver
from mujoco_warp._src import util_misc
from mujoco_warp._src.backward import collision_primitive_bwd
from mujoco_warp._src.backward import smooth_bwd
from mujoco_warp._src.backward.types_bwd import BackwardContext
from mujoco_warp._src.types import MJ_MINMU
from mujoco_warp._src.types import MJ_MINVAL
from mujoco_warp._src.types import ConeType
from mujoco_warp._src.types import ConstraintState
from mujoco_warp._src.types import ConstraintType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import EqType
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import vec5
from mujoco_warp._src.types import vec10
from mujoco_warp._src.types import vec12
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": True})
_MAXCONDIM = 6
_MAX_PYRAMID_EDGES = 10


@wp.func
def _geom_friction_vjp(
  # Model:
  geom_priority: wp.array[int],
  geom_friction: wp.array2d[wp.vec3],
  # In:
  geom: wp.vec2i,
  worldid: int,
  friction_bar: vec5,
) -> tuple[wp.vec3, wp.vec3]:
  """Returns both geoms' friction gradients for a contact friction cotangent, with the IFT sign."""
  geom1 = geom[0]
  geom2 = geom[1]
  geom_friction_bar = wp.vec3(friction_bar[0] + friction_bar[1], friction_bar[2], friction_bar[3] + friction_bar[4])
  model_worldid = worldid % geom_friction.shape[0]
  priority1 = geom_priority[geom1]
  priority2 = geom_priority[geom2]
  friction1 = geom_friction[model_worldid, geom1]
  friction2 = geom_friction[model_worldid, geom2]
  grad1 = wp.vec3(0.0)
  grad2 = wp.vec3(0.0)
  for i in range(3):
    if priority1 > priority2 or (priority1 == priority2 and friction1[i] >= friction2[i]):
      if friction1[i] > MJ_MINMU:
        grad1[i] = geom_friction_bar[i]
    else:
      if friction2[i] > MJ_MINMU:
        grad2[i] = geom_friction_bar[i]
  return -grad1, -grad2


@wp.func
def _constraint_contract(
  # In:
  pos: float,
  Jv: float,
  Jlam: float,
  solref: wp.vec2,
  solimp: vec5,
  frictionloss: float,
  invweight: float,
  timestep: float,
  disableflags: int,
  constraint_type: int,
  state: int,
  aref: float,
  force: float,
  D_ref: float,
  Jaref_ref: float,
):
  """Contract -(J * lambda) with a noncontact row's force at the recorded solution."""
  is_friction = constraint_type == ConstraintType.FRICTION_DOF
  if is_friction:
    if state == ConstraintState.LINEARNEG:
      return -Jlam * frictionloss
    if state == ConstraintState.LINEARPOS:
      return Jlam * frictionloss
  kbi = constraint._contact_kbimp(disableflags, timestep, solref, solimp, pos, False)
  k = 0.0 if is_friction else kbi[0]
  b, imp = kbi[1], kbi[2]
  g = k * imp * pos + b * Jv
  jaref = Jaref_ref + aref + g
  D = constraint._efc_D(invweight, imp)
  force_eval = -D * jaref
  force_ref = -D_ref * Jaref_ref
  # Keep the recorded force value and differentiate the local force law.
  f = force + (force_eval - force_ref)
  return -Jlam * f


@wp.func
def _joint_jacobian_contract(x: float, data: vec12, jacobian_bar: float):
  _, slope = util_misc.equality_polynomial(data, x)
  return -jacobian_bar * slope


@wp.func
def _ball_jacobian_contract(delta: wp.vec3, quat: wp.quat, axis_bar: wp.vec3):
  rotated = math.quat_integrate(quat, delta, 1.0)
  axis, _ = math.normalize_with_norm(math.quat_to_vel(wp.normalize(rotated)))
  return -wp.dot(axis, axis_bar)


@wp.func
def _row_dof(
  # Data in:
  efc_J_colind_in: wp.array3d[int],
  map_idof2dof_in: wp.array2d[int],
  # In:
  worldid: int,
  start: int,
  idofadr: int,
  k: int,
) -> int:
  if idofadr >= 0:
    return map_idof2dof_in[worldid, idofadr + k]
  return efc_J_colind_in[worldid, 0, start + k]


@cache_kernel
def _constraint_residual(is_sparse: bool, grouped: bool, max_records: int, deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    module_options["deterministic_max_records"] = max_records

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    nv: int,
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    qpos0: wp.array2d[float],
    jnt_type: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    jnt_solref: wp.array2d[wp.vec2],
    jnt_solimp: wp.array2d[vec5],
    dof_jntid: wp.array[int],
    dof_solref: wp.array2d[wp.vec2],
    dof_solimp: wp.array2d[vec5],
    dof_frictionloss: wp.array2d[float],
    dof_invweight0: wp.array2d[float],
    eq_type: wp.array[int],
    eq_obj1id: wp.array[int],
    eq_obj2id: wp.array[int],
    eq_solref: wp.array2d[wp.vec2],
    eq_solimp: wp.array2d[vec5],
    eq_data: wp.array2d[vec12],
    # Data in:
    ne_in: wp.array[int],
    nf_in: wp.array[int],
    nl_in: wp.array[int],
    nefc_in: wp.array[int],
    qpos_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    efc_type_in: wp.array2d[int],
    efc_id_in: wp.array2d[int],
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    efc_J_colind_in: wp.array3d[int],
    efc_J_in: wp.array3d[float],
    efc_pos_in: wp.array2d[float],
    efc_margin_in: wp.array2d[float],
    efc_D_in: wp.array2d[float],
    efc_vel_in: wp.array2d[float],
    efc_aref_in: wp.array2d[float],
    efc_force_in: wp.array2d[float],
    efc_state_in: wp.array2d[int],
    map_idof2dof_in: wp.array2d[int],
    # In:
    group_idofadr_in: wp.array2d[int],
    group_dense_in: wp.array2d[wp.vec4i],
    efc_group_in: wp.array2d[int],
    stride: int,
    lam: wp.array2d[float],
    ctx_Jaref: wp.array2d[float],
    # Out:
    jnt_solref_grad_out: wp.array2d[wp.vec2],
    jnt_solimp_grad_out: wp.array2d[vec5],
    dof_solref_grad_out: wp.array2d[wp.vec2],
    dof_solimp_grad_out: wp.array2d[vec5],
    dof_frictionloss_grad_out: wp.array2d[float],
    eq_solref_grad_out: wp.array2d[wp.vec2],
    eq_solimp_grad_out: wp.array2d[vec5],
    res_qvel_out: wp.array2d[float],
    res_qpos_out: wp.array2d[float],
  ):
    worldid, lane = wp.tid()
    # With world ordering all non-contact rows precede contacts; island groups interleave them.
    stop = wp.min(nefc_in[worldid], efc_type_in.shape[1])
    if wp.static(not grouped):
      stop = wp.min(stop, ne_in[worldid] + nf_in[worldid] + nl_in[worldid])
    for row in range(lane, stop, stride):
      row_type = efc_type_in[worldid, row]
      if row_type == ConstraintType.EQUALITY and eq_type[efc_id_in[worldid, row]] != EqType.JOINT:
        continue
      if (
        row_type != ConstraintType.EQUALITY
        and row_type != ConstraintType.LIMIT_JOINT
        and row_type != ConstraintType.FRICTION_DOF
      ):
        continue
      state = efc_state_in[worldid, row]
      if state == ConstraintState.SATISFIED:
        continue

      # Island groups may store a dense block inside the sparse Jacobian.
      count, start, idofadr = nv, int(0), int(-1)
      if wp.static(is_sparse):
        count = efc_J_rownnz_in[worldid, row]
        start = efc_J_rowadr_in[worldid, row]
        if efc_group_in:
          group = efc_group_in[worldid, row]
          block = group_dense_in[worldid, group]
          if block[0] > 0:
            count = block[0]
            start = block[1] + (row - block[3]) * island.dense_stride(block[0])
            idofadr = group_idofadr_in[worldid, group]

      # Gather the projected multiplier for the scalar row contraction.
      Jlam = float(0.0)
      for k in range(count):
        dofid, jac = k, float(0.0)
        if wp.static(is_sparse):
          dofid = _row_dof(efc_J_colind_in, map_idof2dof_in, worldid, start, idofadr, k)
          jac = efc_J_in[worldid, 0, start + k]
        else:
          jac = efc_J_in[worldid, row, dofid]
        Jlam += jac * lam[worldid, dofid]

      objid = efc_id_in[worldid, row]
      model_worldid = worldid % dof_invweight0.shape[0]
      invweight = float(0.0)
      solref, solimp, frictionloss = wp.vec2(), vec5(), float(0.0)
      if row_type == ConstraintType.FRICTION_DOF:
        invweight = dof_invweight0[model_worldid, objid]
        solref = dof_solref[worldid % dof_solref.shape[0], objid]
        solimp = dof_solimp[worldid % dof_solimp.shape[0], objid]
        frictionloss = dof_frictionloss[worldid % dof_frictionloss.shape[0], objid]
      elif row_type == ConstraintType.LIMIT_JOINT:
        invweight = dof_invweight0[model_worldid, jnt_dofadr[objid]]
        solref = jnt_solref[worldid % jnt_solref.shape[0], objid]
        solimp = jnt_solimp[worldid % jnt_solimp.shape[0], objid]
      else:
        invweight = dof_invweight0[model_worldid, jnt_dofadr[eq_obj1id[objid]]]
        joint2 = eq_obj2id[objid]
        if joint2 >= 0:
          invweight += dof_invweight0[model_worldid, jnt_dofadr[joint2]]
        solref = eq_solref[worldid % eq_solref.shape[0], objid]
        solimp = eq_solimp[worldid % eq_solimp.shape[0], objid]

      # Differentiate the force law at fixed acceleration and multiplier.
      derivatives = wp.grad(_constraint_contract)(
        efc_pos_in[worldid, row] - efc_margin_in[worldid, row],
        efc_vel_in[worldid, row],
        Jlam,
        solref,
        solimp,
        frictionloss,
        invweight,
        opt_timestep[worldid % opt_timestep.shape[0]],
        opt_disableflags,
        row_type,
        state,
        efc_aref_in[worldid, row],
        efc_force_in[worldid, row],
        efc_D_in[worldid, row],
        ctx_Jaref[worldid, row],
      )
      pos_bar, Jv_bar, Jlam_bar = derivatives[0], derivatives[1], derivatives[2]

      # Subtract the multiplier-weighted residual derivative for each active row.
      solref_bar, solimp_bar, frictionloss_bar = derivatives[3], derivatives[4], derivatives[5]
      if row_type == ConstraintType.FRICTION_DOF:
        if dof_solref_grad_out:
          wp.atomic_sub(dof_solref_grad_out, worldid % dof_solref.shape[0], objid, solref_bar)
        if dof_solimp_grad_out:
          wp.atomic_sub(dof_solimp_grad_out, worldid % dof_solimp.shape[0], objid, solimp_bar)
        if dof_frictionloss_grad_out:
          wp.atomic_sub(dof_frictionloss_grad_out, worldid % dof_frictionloss.shape[0], objid, frictionloss_bar)
      elif row_type == ConstraintType.LIMIT_JOINT:
        if jnt_solref_grad_out:
          wp.atomic_sub(jnt_solref_grad_out, worldid % jnt_solref.shape[0], objid, solref_bar)
        if jnt_solimp_grad_out:
          wp.atomic_sub(jnt_solimp_grad_out, worldid % jnt_solimp.shape[0], objid, solimp_bar)
      elif row_type == ConstraintType.EQUALITY:
        if eq_solref_grad_out:
          wp.atomic_sub(eq_solref_grad_out, worldid % eq_solref.shape[0], objid, solref_bar)
        if eq_solimp_grad_out:
          wp.atomic_sub(eq_solimp_grad_out, worldid % eq_solimp.shape[0], objid, solimp_bar)

      # Scatter position and velocity cotangents with J'; friction rows have no position term.
      has_position = row_type == ConstraintType.LIMIT_JOINT or row_type == ConstraintType.EQUALITY
      ball = row_type == ConstraintType.LIMIT_JOINT and jnt_type[objid] == JointType.BALL
      tangent = wp.vec3()
      for k in range(count):
        dofid, jac = k, float(0.0)
        if wp.static(is_sparse):
          dofid = _row_dof(efc_J_colind_in, map_idof2dof_in, worldid, start, idofadr, k)
          jac = efc_J_in[worldid, 0, start + k]
        else:
          jac = efc_J_in[worldid, row, dofid]
        if jac != 0.0:
          wp.atomic_add(res_qvel_out, worldid, dofid, jac * Jv_bar)
          if ball:
            tangent[dofid - jnt_dofadr[objid]] = jac * pos_bar
          elif has_position:
            qposadr = jnt_qposadr[dof_jntid[dofid]]
            wp.atomic_add(res_qpos_out, worldid, qposadr, jac * pos_bar)
      if not has_position:
        continue
      jointid = objid
      if row_type == ConstraintType.EQUALITY:
        jointid = eq_obj2id[objid]
        if jointid < 0:
          continue
      elif jnt_type[jointid] != JointType.BALL:
        continue
      qadr, dadr = jnt_qposadr[jointid], jnt_dofadr[jointid]
      # When J depends on position, differentiate J * lambda, J * v, and J * a.
      Ja_bar = efc_D_in[worldid, row] * Jlam
      if row_type == ConstraintType.EQUALITY:
        jacobian_bar = Jlam_bar * lam[worldid, dadr] + Jv_bar * qvel_in[worldid, dadr] + Ja_bar * qacc_in[worldid, dadr]
        x = qpos_in[worldid, qadr] - qpos0[worldid % qpos0.shape[0], qadr]
        jacobian_grad = wp.grad(_joint_jacobian_contract)(x, eq_data[worldid % eq_data.shape[0], objid], jacobian_bar)[0]
        wp.atomic_add(res_qpos_out, worldid, qadr, jacobian_grad)
      else:
        axis_bar = wp.vec3()
        for i in range(3):
          dof = dadr + i
          axis_bar[i] = Jlam_bar * lam[worldid, dof] + Jv_bar * qvel_in[worldid, dof] + Ja_bar * qacc_in[worldid, dof]
        quat = wp.quat(
          qpos_in[worldid, qadr], qpos_in[worldid, qadr + 1], qpos_in[worldid, qadr + 2], qpos_in[worldid, qadr + 3]
        )
        rotation_grad = wp.grad(_ball_jacobian_contract)(wp.vec3(), quat, axis_bar)[0]
        quat_grad = smooth_bwd.joint_quat_vjp(quat, tangent + rotation_grad)
        for i in range(4):
          wp.atomic_add(res_qpos_out, worldid, qadr + i, quat_grad[i])

  return kernel


@wp.func
def _friction(friction: vec5, i: int) -> float:
  # Static branches avoid a corrupt Warp adjoint from a runtime vector index.
  if i == 0:
    return friction[0]
  if i == 1:
    return friction[1]
  if i == 2:
    return friction[2]
  if i == 3:
    return friction[3]
  return friction[4]


@wp.func
def _row_jaref(Jqa: float, Jqv: float, k: float, b: float, imp: float, pos: float) -> float:
  return Jqa + k * imp * pos + b * Jqv


@wp.func
def _proj_row_spatial(Vsp: wp.spatial_vector, fm: wp.mat33, dimid: int) -> float:
  if dimid < 3:
    return wp.dot(fm[dimid], wp.spatial_bottom(Vsp))
  return wp.dot(fm[dimid - 3], wp.spatial_top(Vsp))


@wp.func
def _row_jaref_spatial(
  A: wp.spatial_vector, V: wp.spatial_vector, fm: wp.mat33, dimid: int, k: float, b: float, imp: float, pos: float
) -> float:
  """Returns a contact row's Jaref from contact-point spatial acceleration and velocity."""
  return _row_jaref(_proj_row_spatial(A, fm, dimid), _proj_row_spatial(V, fm, dimid), k, b, imp, pos)


@wp.func
def _proj_edge_spatial(Vsp: wp.spatial_vector, fm: wp.mat33, fric: vec5, e: int, condim: int) -> float:
  """Projects a contact-point spatial motion onto pyramidal edge e."""
  c = _proj_row_spatial(Vsp, fm, 0)
  if condim > 1:
    dimid2 = e / 2 + 1
    fs = _friction(fric, dimid2 - 1) * (1.0 - 2.0 * float(e % 2))
    c += fs * _proj_row_spatial(Vsp, fm, dimid2)
  return c


@wp.func
def _contact_force_contract(
  # In:
  fm: wp.mat33,
  fric: vec5,
  V: wp.spatial_vector,
  A: wp.spatial_vector,
  pos: float,
  dt: float,
  imp_isq: float,
  invweight: float,
  solref: wp.vec2,
  solreffriction: wp.vec2,
  solimp: vec5,
  disableflags: int,
  condim: int,
  state: int,
  active_edges: int,
  force_bar: vec10,
  is_elliptic: bool,
):
  """Contract the local force law with a fixed row cotangent, preserving the forward branch."""
  if is_elliptic and state == ConstraintState.SATISFIED:
    return 0.0
  kbimp = constraint._contact_kbimp(disableflags, dt, solref, solimp, pos, False)
  k, b, imp = kbimp[0], kbimp[1], kbimp[2]
  phi = float(0.0)

  if is_elliptic:
    D0 = constraint._efc_D(invweight, imp)
    b_t = b
    if solreffriction[0] != 0.0 or solreffriction[1] != 0.0:
      b_t = constraint._contact_kbimp(disableflags, dt, solreffriction, solimp, pos, False)[1]
    mu = fric[0] * imp_isq

    if (condim > 1) and (state == ConstraintState.CONE):  # middle zone: cone-coupled forces, shared N/T
      N = _row_jaref_spatial(A, V, fm, 0, k, b, imp, pos) * mu
      TT = float(0.0)
      for j in range(1, _MAXCONDIM):
        if j < condim:
          tj = _row_jaref_spatial(A, V, fm, j, 0.0, b_t, 0.0, 0.0) * _friction(fric, j - 1)
          TT += tj * tj
      T = math.safe_sqrt(wp.max(TT, MJ_MINVAL * MJ_MINVAL))
      fn = solver.eval_elliptic_middle(N, T, D0, mu, 0.0, True)[0]
      phi += fn * force_bar[0]
      for j in range(1, _MAXCONDIM):
        if j < condim:
          frij = _friction(fric, j - 1)
          uj = _row_jaref_spatial(A, V, fm, j, 0.0, b_t, 0.0, 0.0)
          fj = solver.eval_elliptic_middle(N, T, D0, mu, uj * frij * frij, False)[0]
          phi += fj * force_bar[j]
    else:  # bottom zone / frictionless: each row force = -D_row * Jaref_row
      phi += -D0 * _row_jaref_spatial(A, V, fm, 0, k, b, imp, pos) * force_bar[0]
      imp_isq2 = imp_isq * imp_isq
      for j in range(1, _MAXCONDIM):
        if j < condim:
          scale = imp_isq2
          if j > 1:
            frij = _friction(fric, j - 1)
            scale *= math.safe_div(fric[0] * fric[0], frij * frij)
          Dj = D0 / scale
          phi += -Dj * _row_jaref_spatial(A, V, fm, j, 0.0, b_t, 0.0, 0.0) * force_bar[j]
  else:  # pyramidal: 2*(condim-1) edges (1 if condim==1); each edge an independent force
    if condim > 1:
      fri0 = fric[0]
      invweight = (invweight + fri0 * fri0 * invweight) * 2.0 * fri0 * fri0 * imp_isq * imp_isq
    D = constraint._efc_D(invweight, imp)
    for e in range(_MAX_PYRAMID_EDGES):
      # The caller sets bits only for this contact's active edges.
      if (active_edges & (1 << e)) != 0:
        Jqve = _proj_edge_spatial(V, fm, fric, e, condim)
        Jqae = _proj_edge_spatial(A, fm, fric, e, condim)
        phi += -D * _row_jaref(Jqae, Jqve, k, b, imp, pos) * force_bar[e]

  return phi


@wp.func
def _contact_jacobian_contract(
  # In:
  fm: wp.mat33,
  fric: vec5,
  Z: wp.spatial_vector,
  force: vec10,
  condim: int,
  is_elliptic: bool,
):
  """Contract J * lambda with the recorded force, which is zero on inactive rows."""
  phi = float(0.0)
  if is_elliptic:
    for i in range(_MAXCONDIM):
      if i < condim:
        phi -= force[i] * _proj_row_spatial(Z, fm, i)
  else:
    rows = 1 if condim == 1 else 2 * (condim - 1)
    for i in range(_MAX_PYRAMID_EDGES):
      if i < rows:
        phi -= force[i] * _proj_edge_spatial(Z, fm, fric, i, condim)
  return phi


@wp.func
def _contact_dof(
  # Data in:
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  worldid: int,
  d0: int,
  d1: int,
  offset0: wp.vec3,
  offset1: wp.vec3,
):
  """Return the next DOF, side, COM offset and motion axis at the contact point."""
  dofid = wp.max(d0, d1)
  side = wp.where(d0 > d1, -1.0, 1.0)
  offset = wp.where(d0 > d1, offset0, offset1)
  axis = cdof_in[worldid, dofid]
  angular = wp.spatial_top(axis)
  return dofid, side, offset, wp.spatial_vector(angular, wp.spatial_bottom(axis) + wp.cross(angular, offset))


@cache_kernel
def _contact_residual(
  cone_type: int,
  nv: int,
  deterministic: bool = False,
):
  """Gathers, differentiates and scatters one contact with scalar generated adjoints."""
  IS_ELLIPTIC = cone_type == ConeType.ELLIPTIC

  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    # The two chains visit each DOF at most once and touch at most two geoms or roots.
    module_options["deterministic_max_records"] = max(nv, 2)

  @wp.kernel(module="unique", module_options=module_options, grid_stride=False)
  def kernel(
    # Model:
    ngeom: int,
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    opt_impratio_invsqrt: wp.array[float],
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    body_invweight0: wp.array2d[wp.vec2],
    dof_parentid: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_priority: wp.array[int],
    geom_friction: wp.array2d[wp.vec3],
    pair_friction: wp.array2d[vec5],
    nxn_pairid: wp.array[wp.vec2i],
    # Data in:
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_friction_in: wp.array[vec5],
    contact_solref_in: wp.array[wp.vec2],
    contact_solreffriction_in: wp.array[wp.vec2],
    contact_solimp_in: wp.array[vec5],
    contact_dim_in: wp.array[int],
    contact_geom_in: wp.array[wp.vec2i],
    contact_efc_address_in: wp.array2d[int],
    contact_worldid_in: wp.array[int],
    efc_pos_in: wp.array2d[float],
    efc_margin_in: wp.array2d[float],
    efc_force_in: wp.array2d[float],
    efc_state_in: wp.array2d[int],
    nacon_in: wp.array[int],
    # In:
    lam: wp.array2d[float],
    # Out:
    res_qvel_out: wp.array2d[float],
    res_cdof_out: wp.array2d[wp.spatial_vector],
    res_subtree_com_out: wp.array2d[wp.vec3],
    res_contact_pos_out: wp.array[wp.vec3],
    res_contact_frame_out: wp.array[wp.mat33],
    res_efc_pos_out: wp.array2d[float],
    geom_friction_grad_out: wp.array2d[wp.vec3],
    pair_friction_grad_out: wp.array2d[vec5],
  ):
    contactid = wp.tid()
    if contactid >= nacon_in[0]:
      return
    # Initialize even inactive contacts before the geometry reverse reads them.
    res_contact_pos_out[contactid] = wp.vec3()
    res_contact_frame_out[contactid] = wp.mat33()
    worldid = contact_worldid_in[contactid]
    first_row = contact_efc_address_in[contactid, 0]
    if first_row < 0:
      return
    res_efc_pos_out[worldid, first_row] = 0.0
    geom = contact_geom_in[contactid]
    if geom[0] < 0 or geom[1] < 0:
      return
    state = efc_state_in[worldid, first_row]
    condim = contact_dim_in[contactid]
    if wp.static(IS_ELLIPTIC):
      if state == ConstraintState.SATISFIED:
        return
      nrow = condim
    else:
      nrow = 1 if condim == 1 else 2 * (condim - 1)

    # Gather forces while checking the active set before walking either chain.
    force_ref = vec10()
    active_edges = int(0)
    for edge in range(wp.static(_MAXCONDIM if IS_ELLIPTIC else _MAX_PYRAMID_EDGES)):
      if edge < nrow:
        row = contact_efc_address_in[contactid, edge]
        if row >= 0 and (wp.static(IS_ELLIPTIC) or efc_state_in[worldid, row] != ConstraintState.SATISFIED):
          active_edges = active_edges | (1 << edge)
          force_ref[edge] = efc_force_in[worldid, row]
    if active_edges == 0:
      return

    # Gather motions at contact point; projecting into contact frame gives J * (qvel, qacc, lam).
    b0 = body_weldid[geom_bodyid[geom[0]]]
    b1 = body_weldid[geom_bodyid[geom[1]]]
    p = contact_pos_in[contactid]
    V, A, Z = wp.spatial_vector(), wp.spatial_vector(), wp.spatial_vector()
    d0 = body_dofadr[b0] + body_dofnum[b0] - 1
    d1 = body_dofadr[b1] + body_dofnum[b1] - 1
    offset0 = p - subtree_com_in[worldid, body_rootid[b0]]
    offset1 = p - subtree_com_in[worldid, body_rootid[b1]]

    while wp.max(d0, d1) >= 0 and d0 != d1:
      dofid, side, _, column = _contact_dof(cdof_in, worldid, d0, d1, offset0, offset1)
      h = side * column
      V += h * qvel_in[worldid, dofid]
      A += h * qacc_in[worldid, dofid]
      Z += h * lam[worldid, dofid]
      d0, d1 = constraint._dof_chain_advance(dof_parentid, d0, d1, 1)

    dt = opt_timestep[worldid % opt_timestep.shape[0]]
    imp_isq = opt_impratio_invsqrt[worldid % opt_impratio_invsqrt.shape[0]]
    model_worldid = worldid % body_invweight0.shape[0]
    invweight = (
      body_invweight0[model_worldid, geom_bodyid[geom[0]]][0] + body_invweight0[model_worldid, geom_bodyid[geom[1]]][0]
    )
    # Differentiate -(J * lambda)' * f along both paths of the product rule.
    frame = contact_frame_in[contactid]
    friction = contact_friction_in[contactid]
    jacobian_derivatives = wp.grad(_contact_jacobian_contract)(frame, friction, Z, force_ref, condim, wp.static(IS_ELLIPTIC))
    force_bar = jacobian_derivatives[3]  # -J * lambda
    force_derivatives = wp.grad(_contact_force_contract)(
      frame,
      friction,
      V,
      A,
      efc_pos_in[worldid, first_row] - efc_margin_in[worldid, first_row],
      dt,
      imp_isq,
      invweight,
      contact_solref_in[contactid],
      contact_solreffriction_in[contactid],
      contact_solimp_in[contactid],
      opt_disableflags,
      condim,
      state,
      active_edges,
      force_bar,
      wp.static(IS_ELLIPTIC),
    )
    frame_bar = force_derivatives[0] + jacobian_derivatives[0]
    V_bar, A_bar, dist_bar = force_derivatives[2], force_derivatives[3], force_derivatives[4]
    Z_bar = jacobian_derivatives[2]
    res_contact_frame_out[contactid] = frame_bar
    res_efc_pos_out[worldid, first_row] = dist_bar

    if geom_friction_grad_out or pair_friction_grad_out:
      # Explicit pairs replace both geom materials. Pyramidal friction also changes J.
      pair = nxn_pairid[math.upper_tri_index(ngeom, wp.min(geom[0], geom[1]), wp.max(geom[0], geom[1]))][0]
      friction_bar = force_derivatives[1] + jacobian_derivatives[1]
      if pair >= 0:
        if pair_friction_grad_out:
          pair_world = worldid % pair_friction.shape[0]
          coeff = pair_friction[pair_world, pair]
          grad = vec5()
          for i in range(5):
            if coeff[i] > MJ_MINMU:
              grad[i] = -friction_bar[i]
          wp.atomic_add(pair_friction_grad_out, pair_world, pair, grad)
      elif geom_friction_grad_out:
        grad0, grad1 = _geom_friction_vjp(geom_priority, geom_friction, geom, worldid, friction_bar)
        geom_world = worldid % geom_friction.shape[0]
        wp.atomic_add(geom_friction_grad_out, geom_world, geom[0], grad0)
        wp.atomic_add(geom_friction_grad_out, geom_world, geom[1], grad1)

    # Scatter motion and origin cotangents back along the two DOF chains.
    root0, root1 = body_rootid[b0], body_rootid[b1]
    offset0_bar, offset1_bar = wp.vec3(), wp.vec3()
    d0 = body_dofadr[b0] + body_dofnum[b0] - 1
    d1 = body_dofadr[b1] + body_dofnum[b1] - 1
    while wp.max(d0, d1) >= 0 and d0 != d1:
      dofid, side, offset, column = _contact_dof(cdof_in, worldid, d0, d1, offset0, offset1)
      angular = wp.spatial_top(column)
      h = side * column
      wp.atomic_add(res_qvel_out, worldid, dofid, wp.dot(h, V_bar))
      column_bar = side * (qvel_in[worldid, dofid] * V_bar + qacc_in[worldid, dofid] * A_bar + lam[worldid, dofid] * Z_bar)
      angular_bar = wp.spatial_top(column_bar)
      linear_bar = wp.spatial_bottom(column_bar)
      wp.atomic_add(res_cdof_out, worldid, dofid, wp.spatial_vector(angular_bar + wp.cross(offset, linear_bar), linear_bar))
      # For offset = p - com, each root receives the opposite of its contribution to p.
      offset_bar = wp.cross(linear_bar, angular)
      if d0 > d1 or root0 == root1:
        offset0_bar += offset_bar
      else:
        offset1_bar += offset_bar
      d0, d1 = constraint._dof_chain_advance(dof_parentid, d0, d1, 1)
    if root0 != 0:
      wp.atomic_sub(res_subtree_com_out, worldid, root0, offset0_bar)
    if root1 != 0 and root1 != root0:
      wp.atomic_sub(res_subtree_com_out, worldid, root1, offset1_bar)
    res_contact_pos_out[contactid] = offset0_bar + offset1_bar

  return kernel


@event_scope
def constraint_backward(m: Model, d: Data, bc: BackwardContext):
  """Contract contact and noncontact constraint forces with the implicit multiplier."""
  if bc.solver_ctx is None:
    return
  det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)

  if d.naconmax and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT)):
    adj_cdof = wp.zeros_like(d.cdof, requires_grad=False)
    adj_subtree_com = wp.zeros_like(d.subtree_com, requires_grad=False)
    adj_contact_pos = wp.empty_like(d.contact.pos, requires_grad=False)
    adj_contact_frame = wp.empty_like(d.contact.frame, requires_grad=False)
    adj_efc_pos = wp.empty_like(d.efc.pos, requires_grad=False)
    wp.launch(
      _contact_residual(
        int(m.opt.cone),
        m.nv if det_atomics else 0,
        det_atomics,
      ),
      dim=d.naconmax,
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
        d.qacc,
        d.subtree_com,
        d.cdof,
        d.contact.pos,
        d.contact.frame,
        d.contact.friction,
        d.contact.solref,
        d.contact.solreffriction,
        d.contact.solimp,
        d.contact.dim,
        d.contact.geom,
        d.contact.efc_address,
        d.contact.worldid,
        d.efc.pos,
        d.efc.margin,
        d.efc.force,
        d.efc.state,
        d.nacon,
        bc.lam,
      ],
      outputs=[
        bc.res_qvel,
        adj_cdof,
        adj_subtree_com,
        adj_contact_pos,
        adj_contact_frame,
        adj_efc_pos,
        m.geom_friction.grad,
        m.pair_friction.grad,
      ],
    )
    collision_primitive_bwd.contact_qpos_vjp(
      m, d, adj_contact_pos, adj_contact_frame, adj_efc_pos, adj_cdof, adj_subtree_com, bc.res_qpos
    )

  # Contract joint limits, joint equalities, and DOF friction rows.
  stride = min(d.njmax, max(1, (32768 + d.nworld - 1) // d.nworld))
  # A ball limit writes four quaternion components per row.
  max_records = 4 * ((d.njmax + stride - 1) // stride) if det_atomics else 0
  wp.launch(
    _constraint_residual(m.is_sparse, d.island_order, max_records, det_atomics),
    dim=(d.nworld, stride),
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
      m.dof_jntid,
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
      d.ne,
      d.nf,
      d.nl,
      d.nefc,
      d.qpos,
      d.qvel,
      d.qacc,
      d.efc.type,
      d.efc.id,
      d.efc.J_rownnz,
      d.efc.J_rowadr,
      d.efc.J_colind,
      d.efc.J,
      d.efc.pos,
      d.efc.margin,
      d.efc.D,
      d.efc.vel,
      d.efc.aref,
      d.efc.force,
      d.efc.state,
      d.map_idof2dof,
      d.island_groups.group_idofadr,
      d.island_groups.group_dense,
      d.island_groups.efc_group if d.island_order else None,
      stride,
      bc.lam,
      bc.solver_ctx.Jaref,
    ],
    outputs=[
      m.jnt_solref.grad,
      m.jnt_solimp.grad,
      m.dof_solref.grad,
      m.dof_solimp.grad,
      m.dof_frictionloss.grad,
      m.eq_solref.grad,
      m.eq_solimp.grad,
      bc.res_qvel,
      bc.res_qpos,
    ],
  )
