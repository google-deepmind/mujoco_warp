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
"""Backward pass for tendon geometry, wrapping and passive forces."""

from typing import Any

import warp as wp

from mujoco_warp._src import derivative
from mujoco_warp._src import math
from mujoco_warp._src import smooth
from mujoco_warp._src import util_misc
from mujoco_warp._src.backward import math as math_bwd
from mujoco_warp._src.backward import smooth as smooth_bwd
from mujoco_warp._src.backward import util as util_bwd
from mujoco_warp._src.backward.types import BackwardContext
from mujoco_warp._src.types import MJ_MAXVAL
from mujoco_warp._src.types import MJ_MINVAL
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import IntegratorType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import TendonType
from mujoco_warp._src.types import WrapType
from mujoco_warp._src.warp_util import cache_kernel

wp.set_module_options({"enable_backward": True})


@wp.func_grad(util_misc.wrap_inside)
def _wrap_inside_vjp(end: wp.vec4, radius: float, length_bar: float, point0_bar: wp.vec2, point1_bar: wp.vec2):
  # At p = r*u(theta) the tangential components of the two segment directions cancel.
  # Differentiate this stationarity condition at the converged angle.
  length, point, _, converged = util_misc._wrap_inside(end, radius)
  if length < 0.0:
    return
  a, b = wp.vec2(end[0], end[1]), wp.vec2(end[2], end[3])
  u = point / radius
  t = wp.vec2(-u[1], u[0])
  da, la = math.normalize_with_norm(point - a)
  db, lb = math.normalize_with_norm(point - b)
  ha = (t - da * wp.dot(da, t)) / wp.max(la, MJ_MINVAL)
  hb = (t - db * wp.dot(db, t)) / wp.max(lb, MJ_MINVAL)
  curvature = radius * wp.dot(t, ha + hb) - wp.dot(u, da + db)
  point_bar = point0_bar + point1_bar
  if not converged:
    # The forward numerical fallback is the normalized mean of the endpoints.
    mean, norm = math.normalize_with_norm(a + b)
    grad = radius * (point_bar - mean * wp.dot(mean, point_bar)) / wp.max(norm, MJ_MINVAL)
    wp.adjoint[end] += wp.vec4(grad[0], grad[1], grad[0], grad[1])
    wp.adjoint[radius] += wp.dot(mean, point_bar)
  else:
    theta_bar = radius * wp.dot(t, point_bar) / curvature
    ga, gb = theta_bar * ha, theta_bar * hb
    wp.adjoint[end] += wp.vec4(ga[0], ga[1], gb[0], gb[1])
    wp.adjoint[radius] += wp.dot(u, point_bar) - theta_bar * wp.dot(u, ha + hb)


@wp.func
def _wrap_contract(
  # In:
  a: wp.vec3,
  b: wp.vec3,
  pos: wp.vec3,
  quat: wp.quat,
  radius: float,
  kind: int,
  side: wp.vec3,
  length_bar: float,
  point0_bar: wp.vec3,
  point1_bar: wp.vec3,
):
  length, point0, point1 = util_misc.wrap(a, b, pos, math.quat_to_mat(quat), radius, kind, side)
  return length_bar * length + wp.dot(point0_bar, point0) + wp.dot(point1_bar, point1)


@wp.func
def _segment_contract(
  # In:
  a: wp.vec3,
  b: wp.vec3,
  com0: wp.vec3,
  com1: wp.vec3,
  motion0: wp.spatial_vector,
  motion1: wp.spatial_vector,
  length_bar: float,
):
  direction, length = math.normalize_with_norm(b - a)
  if length < MJ_MINVAL:
    direction = wp.vec3(1.0, 0.0, 0.0)
  v0 = wp.spatial_bottom(motion0) + wp.cross(wp.spatial_top(motion0), a - com0)
  v1 = wp.spatial_bottom(motion1) + wp.cross(wp.spatial_top(motion1), b - com1)
  return length_bar * length + wp.dot(direction, v1 - v0)


@wp.func
def _body_motion(
  # Model:
  dof_bodyid: wp.array[int],
  ten_J_colind: wp.array[int],
  body_subtreenum: wp.array[int],
  # Data in:
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  jacobian_bar: wp.array2d[float],
  worldid: int,
  body: int,
  start: int,
  count: int,
):
  motion = wp.spatial_vector()
  for k in range(start, start + count):
    dof = ten_J_colind[k]
    ancestor = dof_bodyid[dof]
    if body >= ancestor and body < ancestor + body_subtreenum[ancestor]:
      motion += jacobian_bar[worldid, k] * cdof_in[worldid, dof]
  return motion


def _lanes(count: int, deterministic: bool) -> int:
  """Use one writer per world for ordered sums and one per contributor otherwise."""
  return min(count, 1) if deterministic else count


@wp.func
def _accumulate(
  # In:
  w: int,
  i: int,
  value: Any,
  deterministic: bool,
  # Out:
  grad_out: wp.array2d[Any],
):
  if deterministic:
    grad_out[w, i] = grad_out[w, i] + value
  else:
    # Only the non-deterministic branch uses atomics, so no scatter records are needed.
    wp.atomic_add(grad_out, w, i, value)  # kernel_analyzer: ignore[atomic]


@wp.func
def _segment_vjp(
  # Model:
  body_rootid: wp.array[int],
  dof_bodyid: wp.array[int],
  ten_J_colind: wp.array[int],
  body_subtreenum: wp.array[int],
  # Data in:
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  # In:
  jacobian_bar: wp.array2d[float],
  worldid: int,
  body0: int,
  body1: int,
  start: int,
  count: int,
  a: wp.vec3,
  b: wp.vec3,
  length_bar: float,
  scale: float,
  deterministic: bool,
  # Out:
  adj_com_out: wp.array2d[wp.vec3],
  adj_cdof_out: wp.array2d[wp.spatial_vector],
):
  motion0, motion1 = wp.spatial_vector(), wp.spatial_vector()
  root0 = body_rootid[body0]
  root1 = body_rootid[body1]
  if body0 != body1:
    motion0 = _body_motion(dof_bodyid, ten_J_colind, body_subtreenum, cdof_in, jacobian_bar, worldid, body0, start, count)
    motion1 = _body_motion(dof_bodyid, ten_J_colind, body_subtreenum, cdof_in, jacobian_bar, worldid, body1, start, count)
  grads = wp.grad(_segment_contract)(
    a, b, subtree_com_in[worldid, root0], subtree_com_in[worldid, root1], scale * motion0, scale * motion1, scale * length_bar
  )
  if body0 != body1:
    _accumulate(worldid, root0, grads[2], deterministic, adj_com_out)
    _accumulate(worldid, root1, grads[3], deterministic, adj_com_out)
    for k in range(start, start + count):
      dof = ten_J_colind[k]
      ancestor = dof_bodyid[dof]
      value = wp.spatial_vector()
      if body0 >= ancestor and body0 < ancestor + body_subtreenum[ancestor]:
        value += grads[4]
      if body1 >= ancestor and body1 < ancestor + body_subtreenum[ancestor]:
        value += grads[5]
      _accumulate(worldid, dof, scale * jacobian_bar[worldid, k] * value, deterministic, adj_cdof_out)
  return grads[0], grads[1]


@wp.func
def _point_vjp(
  # Data in:
  xipos_in: wp.array2d[wp.vec3],
  xiquat_in: wp.array2d[wp.quat],
  # In:
  worldid: int,
  body: int,
  point: wp.vec3,
  force: wp.vec3,
  torque: wp.vec3,
  deterministic: bool,
  # Out:
  adj_pos_out: wp.array2d[wp.vec3],
  adj_quat_out: wp.array2d[wp.quat],
):
  moment = torque + wp.cross(point - xipos_in[worldid, body], force)
  _accumulate(worldid, body, force, deterministic, adj_pos_out)
  _accumulate(worldid, body, smooth_bwd.mocap_quat_vjp(xiquat_in[worldid, body], moment), deterministic, adj_quat_out)


@cache_kernel
def _fixed_vjp(deterministic: bool = False):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    jnt_qposadr: wp.array[int],
    wrap_objid: wp.array[int],
    wrap_prm: wp.array2d[float],
    tendon_jnt_adr: wp.array[int],
    wrap_jnt_adr: wp.array[int],
    # In:
    length_bar: wp.array2d[float],
    # Out:
    res_qpos_out: wp.array2d[float],
  ):
    worldid, lane = wp.tid()
    stop = wrap_jnt_adr.shape[0] if wp.static(deterministic) else lane + 1
    for element in range(lane, stop):
      wrap = wrap_jnt_adr[element]
      value = wrap_prm[worldid % wrap_prm.shape[0], wrap] * length_bar[worldid, tendon_jnt_adr[element]]
      _accumulate(worldid, jnt_qposadr[wrap_objid[wrap]], value, wp.static(deterministic), res_qpos_out)

  return kernel


@cache_kernel
def _spatial_vjp(wrapped: bool, deterministic: bool = False):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    body_rootid: wp.array[int],
    dof_bodyid: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_size: wp.array2d[wp.vec3],
    site_bodyid: wp.array[int],
    tendon_adr: wp.array[int],
    ten_J_rownnz: wp.array[int],
    ten_J_rowadr: wp.array[int],
    ten_J_colind: wp.array[int],
    wrap_type: wp.array[int],
    wrap_objid: wp.array[int],
    wrap_prm: wp.array2d[float],
    body_subtreenum: wp.array[int],
    wrap_pulley_adr: wp.array[int],
    # Data in:
    xipos_in: wp.array2d[wp.vec3],
    xiquat_in: wp.array2d[wp.quat],
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    site_xpos_in: wp.array2d[wp.vec3],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    # In:
    wrap_adr: wp.array[int],
    length_bar: wp.array2d[float],
    jacobian_bar: wp.array2d[float],
    # Out:
    adj_pos_out: wp.array2d[wp.vec3],
    adj_quat_out: wp.array2d[wp.quat],
    adj_com_out: wp.array2d[wp.vec3],
    adj_cdof_out: wp.array2d[wp.spatial_vector],
  ):
    worldid, lane = wp.tid()
    stop = wrap_adr.shape[0] if wp.static(deterministic) else lane + 1
    for element in range(lane, stop):
      adr = wrap_adr[element]
      tendon = tendon_adr[element]
      start = ten_J_rowadr[tendon]
      count = ten_J_rownnz[tendon]
      pulley = wrap_pulley_adr[adr]
      scale = float(1.0)
      if pulley >= 0:
        scale = math.safe_div(1.0, wrap_prm[worldid % wrap_prm.shape[0], pulley])
      site0 = wrap_objid[adr - 1] if wp.static(wrapped) else wrap_objid[adr]
      site1 = wrap_objid[adr + 1]
      body0 = site_bodyid[site0]
      body1 = site_bodyid[site1]
      a = site_xpos_in[worldid, site0]
      b = site_xpos_in[worldid, site1]
      lb = length_bar[worldid, tendon]
      length = float(-1.0)
      c0, c1, side, pos = wp.vec3(), wp.vec3(), wp.vec3(MJ_MAXVAL), wp.vec3()
      quat, radius, geom, sideid = wp.quat(), float(0.0), int(0), int(-1)
      if wp.static(wrapped):
        geom = wrap_objid[adr]
        pos = geom_xpos_in[worldid, geom]
        quat = geom_xquat_in[worldid, geom]
        radius = geom_size[worldid % geom_size.shape[0], geom][0]
        sideid = int(wp.round(wrap_prm[worldid % wrap_prm.shape[0], adr]))
        if sideid >= 0:
          side = site_xpos_in[worldid, sideid]
        length, c0, c1 = util_misc.wrap(a, b, pos, math.quat_to_mat(quat), radius, wrap_type[adr], side)
      if length < 0.0:
        ga, gb = _segment_vjp(
          body_rootid,
          dof_bodyid,
          ten_J_colind,
          body_subtreenum,
          subtree_com_in,
          cdof_in,
          jacobian_bar,
          worldid,
          body0,
          body1,
          start,
          count,
          a,
          b,
          lb,
          scale,
          wp.static(deterministic),
          adj_com_out,
          adj_cdof_out,
        )
      else:
        bodyg = geom_bodyid[geom]
        # At external tangencies the total length is stationary with respect to
        # sliding either wrap point along the surface. Differentiate the length
        # at fixed local wrap points, avoiding cancellation with the arc VJP.
        # Inside wraps use one point and retain the implicit derivative.
        point_seed = lb if length == 0.0 else 0.0
        ga, gc0 = _segment_vjp(
          body_rootid,
          dof_bodyid,
          ten_J_colind,
          body_subtreenum,
          subtree_com_in,
          cdof_in,
          jacobian_bar,
          worldid,
          body0,
          bodyg,
          start,
          count,
          a,
          c0,
          point_seed,
          scale,
          wp.static(deterministic),
          adj_com_out,
          adj_cdof_out,
        )
        gc1, gb = _segment_vjp(
          body_rootid,
          dof_bodyid,
          ten_J_colind,
          body_subtreenum,
          subtree_com_in,
          cdof_in,
          jacobian_bar,
          worldid,
          bodyg,
          body1,
          start,
          count,
          c1,
          b,
          point_seed,
          scale,
          wp.static(deterministic),
          adj_com_out,
          adj_cdof_out,
        )
        grads = wp.grad(_wrap_contract)(a, b, pos, quat, radius, wrap_type[adr], side, scale * point_seed, gc0, gc1)
        ga += grads[0]
        gb += grads[1]
        force = grads[2]
        torque = math_bwd.adj_quat_rotation(quat, grads[3])
        if length > 0.0:
          da = (scale * lb) * wp.normalize(a - c0)
          db = (scale * lb) * wp.normalize(b - c1)
          ga += da
          gb += db
          force -= da + db
          torque -= wp.cross(c0 - pos, da) + wp.cross(c1 - pos, db)
        _point_vjp(
          xipos_in,
          xiquat_in,
          worldid,
          bodyg,
          pos,
          force,
          torque,
          wp.static(deterministic),
          adj_pos_out,
          adj_quat_out,
        )
        if sideid >= 0:
          _point_vjp(
            xipos_in,
            xiquat_in,
            worldid,
            site_bodyid[sideid],
            side,
            grads[6],
            wp.vec3(),
            wp.static(deterministic),
            adj_pos_out,
            adj_quat_out,
          )
      _point_vjp(xipos_in, xiquat_in, worldid, body0, a, ga, wp.vec3(), wp.static(deterministic), adj_pos_out, adj_quat_out)
      _point_vjp(xipos_in, xiquat_in, worldid, body1, b, gb, wp.vec3(), wp.static(deterministic), adj_pos_out, adj_quat_out)

  return kernel


@wp.func
def _tendon_projection(
  # Model:
  ten_J_colind: wp.array[int],
  # Data in:
  ten_J_in: wp.array2d[float],
  # In:
  w: int,
  start: int,
  end: int,
  lam: wp.array2d[float],
) -> float:
  # Warp replays this function call in reverse. An inline loop's accumulator
  # would still be zero when differentiating its product with the tendon bias.
  total = float(0.0)
  for k in range(start, end):
    total += ten_J_in[w, k] * lam[w, ten_J_colind[k]]
  return total


@wp.kernel
def _armature_contract(
  # Model:
  body_rootid: wp.array[int],
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  dof_bodyid: wp.array[int],
  dof_jntid: wp.array[int],
  site_bodyid: wp.array[int],
  tendon_type: wp.array[int],
  tendon_adr: wp.array[int],
  tendon_num: wp.array[int],
  tendon_actuatorid: wp.array[int],
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  tendon_armature: wp.array2d[float],
  wrap_type: wp.array[int],
  wrap_objid: wp.array[int],
  wrap_prm: wp.array2d[float],
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  actuator_armature: wp.array2d[float],
  actuator_gear: wp.array2d[wp.spatial_vector],
  body_isdofancestor: wp.array2d[int],
  tendon_geom_wrapadr: wp.array[int],
  wrap_geom_adr: wp.array[int],
  wrap_pulley_adr: wp.array[int],
  M_elemid: wp.array2d[int],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  site_xpos_in: wp.array2d[wp.vec3],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  ten_J_in: wp.array2d[float],
  cvel_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  # In:
  lam: wp.array2d[float],
  y: wp.array2d[float],
  delta: wp.array2d[float],
  stride: int,
  # Out:
  phi_out: wp.array2d[float],
):
  """Contract the spatial tendon's inertia and bias with the step adjoint."""
  w, lane = wp.tid()
  for t in range(lane, tendon_type.shape[0], stride):
    if tendon_type[t] == TendonType.FIXED:
      continue
    armature = util_misc.tendon_armature_total(
      tendon_actuatorid, tendon_armature, actuator_trntype, actuator_trnid, actuator_armature, actuator_gear, w, t
    )
    if armature == 0.0:
      continue
    start = ten_J_rowadr[t]
    end = start + ten_J_rownnz[t]
    # Contract lam.T dM qacc - y.T dM (qacc - qacc_step) on the stored mass layout.
    mass = float(0.0)
    for k in range(start, end):
      i = ten_J_colind[k]
      ji = ten_J_in[w, k]
      for l in range(start, end):
        j = ten_J_colind[l]
        if M_elemid[wp.max(i, j), wp.min(i, j)] >= 0:
          mass += ji * ten_J_in[w, l] * (lam[w, i] * qacc_in[w, j] - y[w, i] * delta[w, j])

    # Like smooth._tendon_dot, stop at the first wrap. Traverse the sparse row
    # directly so Warp can reverse the chain without replaying a mutable cursor.
    first = tendon_adr[t]
    last = first + tendon_num[t]
    geom = tendon_geom_wrapadr[t]
    if geom < wrap_geom_adr.shape[0]:
      last = wp.min(last, wrap_geom_adr[geom])
    jlam = _tendon_projection(ten_J_colind, ten_J_in, w, start, end, lam)
    bias = float(0.0)
    for adr in range(first, last - 1):
      if wrap_type[adr] != WrapType.SITE or wrap_type[adr + 1] != WrapType.SITE:
        continue
      s0, s1 = wrap_objid[adr], wrap_objid[adr + 1]
      b0, b1 = site_bodyid[s0], site_bodyid[s1]
      if b0 == b1:
        continue
      a, b = site_xpos_in[w, s0], site_xpos_in[w, s1]
      r0 = a - subtree_com_in[w, body_rootid[b0]]
      r1 = b - subtree_com_in[w, body_rootid[b1]]
      v0, v1 = cvel_in[w, b0], cvel_in[w, b1]
      va, vb, direction, rate = smooth.tendon_segment_motion(b - a, r0, r1, v0, v1)
      pulley = wrap_pulley_adr[adr]
      scale = float(1.0)
      if pulley >= 0:
        scale = math.safe_div(1.0, wrap_prm[w % wrap_prm.shape[0], pulley])
      for k in range(start, end):
        i = ten_J_colind[k]
        side = body_isdofancestor[b1, i] - body_isdofancestor[b0, i]
        if side:
          r, v = wp.where(side > 0, r1, r0), wp.where(side > 0, vb, va)
          Jdot = smooth.tendon_jac_dot(
            jnt_type, jnt_dofadr, dof_jntid, cdof_in, cvel_in, cdof_dot_in, w, dof_bodyid[i], i, r, v, direction, rate
          )
          bias += jlam * float(side) * scale * qvel_in[w, i] * Jdot
    phi_out[w, t] = armature * (mass + bias)


@cache_kernel
def _armature_sites(deterministic: bool = False):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    site_bodyid: wp.array[int],
    # Data in:
    xipos_in: wp.array2d[wp.vec3],
    xiquat_in: wp.array2d[wp.quat],
    site_xpos_in: wp.array2d[wp.vec3],
    # In:
    site_bar: wp.array2d[wp.vec3],
    # Out:
    adj_pos_out: wp.array2d[wp.vec3],
    adj_quat_out: wp.array2d[wp.quat],
  ):
    w, lane = wp.tid()
    stop = site_bodyid.shape[0] if wp.static(deterministic) else lane + 1
    for site in range(lane, stop):
      bar = site_bar[w, site]
      if bar == wp.vec3():
        continue
      _point_vjp(
        xipos_in,
        xiquat_in,
        w,
        site_bodyid[site],
        site_xpos_in[w, site],
        bar,
        wp.vec3(),
        wp.static(deterministic),
        adj_pos_out,
        adj_quat_out,
      )

  return kernel


def _armature_backward(m: Model, d: Data, bc: BackwardContext):
  bc.adj_cvel.zero_()
  bc.adj_cdof_dot.zero_()
  bc.adj_site_xpos.zero_()
  bc.armature_seed.fill_(1.0)
  # Warp's generated reverse scatters into shared site and DOF gradients.
  # Give each world one writer when the reduction order must be fixed.
  det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  stride = _lanes(m.ntendon, det_atomics)
  pairs = [
    (field, None)
    for field in (
      m.body_rootid,
      m.jnt_type,
      m.jnt_dofadr,
      m.dof_bodyid,
      m.dof_jntid,
      m.site_bodyid,
      m.tendon_type,
      m.tendon_adr,
      m.tendon_num,
      m.tendon_actuatorid,
      m.ten_J_rownnz,
      m.ten_J_rowadr,
      m.ten_J_colind,
      m.tendon_armature,
      m.wrap_type,
      m.wrap_objid,
      m.wrap_prm,
      m.actuator_trntype,
      m.actuator_trnid,
      m.actuator_armature,
      m.actuator_gear,
      m.body_isdofancestor,
      m.tendon_geom_wrapadr,
      m.wrap_geom_adr,
      m.wrap_pulley_adr,
      m.M_elemid,
    )
  ]
  pairs += [
    (d.qvel, bc.res_qvel),
    (d.qacc, None),
    (d.site_xpos, bc.adj_site_xpos),
    (d.subtree_com, bc.adj_subtree_com),
    (d.cdof, bc.adj_cdof),
    (d.ten_J, bc.res_ten_J),
    (d.cvel, bc.adj_cvel),
    (d.cdof_dot, bc.adj_cdof_dot),
    (bc.lam, None),
    (bc.adj_efc_Ma, None),
    (bc.qacc_delta, None),
    (stride, None),
  ]

  util_bwd.launch_vjp(_armature_contract, (d.nworld, stride), pairs, [bc.armature_cost], [bc.armature_seed])
  wp.launch(
    _armature_sites(det_atomics),
    dim=(d.nworld, _lanes(m.nsite, det_atomics)),
    inputs=[m.site_bodyid, d.xipos, d.xiquat, d.site_xpos, bc.adj_site_xpos],
    outputs=[bc.adj_xipos, bc.adj_xiquat],
  )
  smooth_bwd.com_vel_backward(m, d, bc)


def kinematics_vjp(
  m: Model,
  d: Data,
  length_bar: wp.array | None,
  jacobian_bar: wp.array | None,
  qpos_bar: wp.array,
  bc: BackwardContext,
  *,
  step: bool = False,
  has_armature: wp.array | None = None,
):
  """Propagates tendon cotangents through attachment poses, CDOFs and root COMs."""
  if length_bar is None:
    length_bar = bc.res_ten_length
    length_bar.zero_()
  if jacobian_bar is None:
    jacobian_bar = bc.res_ten_J
    jacobian_bar.zero_()
  det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  wp.launch(
    _fixed_vjp(det_atomics),
    (d.nworld, _lanes(m.wrap_jnt_adr.size, det_atomics)),
    inputs=[
      m.jnt_qposadr,
      m.wrap_objid,
      m.wrap_prm,
      m.tendon_jnt_adr,
      m.wrap_jnt_adr,
      length_bar,
    ],
    outputs=[qpos_bar],
  )
  if not (m.wrap_site_pair_adr.size or m.wrap_geom_adr.size):
    return
  smooth_bwd.clear_kinematic_grads(bc)
  if step:
    if has_armature is None:
      _armature_backward(m, d, bc)
    else:
      wp.capture_if(has_armature, on_true=_armature_backward, m=m, d=d, bc=bc)
  for wrapped, tendon_adr, wrap_adr in (
    (False, m.tendon_site_pair_adr, m.wrap_site_pair_adr),
    (True, m.tendon_geom_adr, m.wrap_geom_adr),
  ):
    wp.launch(
      _spatial_vjp(wrapped, det_atomics),
      (d.nworld, _lanes(wrap_adr.size, det_atomics)),
      inputs=[
        m.body_rootid,
        m.dof_bodyid,
        m.geom_bodyid,
        m.geom_size,
        m.site_bodyid,
        tendon_adr,
        m.ten_J_rownnz,
        m.ten_J_rowadr,
        m.ten_J_colind,
        m.wrap_type,
        m.wrap_objid,
        m.wrap_prm,
        m.body_subtreenum,
        m.wrap_pulley_adr,
        d.xipos,
        d.xiquat,
        d.geom_xpos,
        d.geom_xquat,
        d.site_xpos,
        d.subtree_com,
        d.cdof,
        wrap_adr,
        length_bar,
        jacobian_bar,
      ],
      outputs=[bc.adj_xipos, bc.adj_xiquat, bc.adj_subtree_com, bc.adj_cdof],
    )
  smooth_bwd.kinematics_qpos_vjp(m, d, bc, qpos_bar)
  smooth_bwd.kinematics_mocap_backward(m, d, bc, scale=-1.0 if step else 1.0)


@wp.func
def _passive_contract(
  # In:
  length: float,
  velocity: float,
  stiffness: float,
  spoly: wp.vec2,
  damping: float,
  dpoly: wp.vec2,
  spring: wp.vec2,
  kind: int,
  flags: int,
  force_bar: float,
  slope_bar: float,
):
  dsbl_spring = bool(flags & DisableBit.SPRING)
  dsbl_damper = bool(flags & DisableBit.DAMPER)
  cable, force, elastic, _, _, dTdv = util_misc.tendon_cable(
    kind, spring[0], spring[1], length, velocity, stiffness, spoly, damping, dpoly, dsbl_spring, dsbl_damper
  )
  if not cable and not dsbl_spring:
    displacement = length - wp.clamp(length, spring[0], spring[1])
    force -= displacement * util_misc._poly_force(stiffness, spoly, displacement, 0)
  # For a taut cable dT/dD = 1 at D = 0. The forward skips the damper
  # there, but its zero coefficients can still receive gradients.
  undamped_taut = elastic < 0.0 and damping == 0.0 and dpoly == wp.vec2()
  if not dsbl_damper and (not cable or undamped_taut):
    force -= velocity * util_misc._poly_force(damping, dpoly, velocity, 1)
    dTdv = util_misc._poly_force_deriv(damping, dpoly, velocity, 1)
  return force_bar * force - slope_bar * dTdv


@cache_kernel
def _passive_vjp(deterministic: bool = False):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    opt_timestep: wp.array[float],
    opt_disableflags: int,
    dof_bodyid: wp.array[int],
    dof_parentid: wp.array[int],
    tendon_type: wp.array[int],
    tendon_actuatorid: wp.array[int],
    ten_J_rownnz: wp.array[int],
    ten_J_rowadr: wp.array[int],
    ten_J_colind: wp.array[int],
    tendon_stiffness: wp.array2d[float],
    tendon_stiffnesspoly: wp.array2d[wp.vec2],
    tendon_damping: wp.array2d[float],
    tendon_dampingpoly: wp.array2d[wp.vec2],
    tendon_armature: wp.array2d[float],
    tendon_lengthspring: wp.array2d[wp.vec2],
    actuator_trntype: wp.array[int],
    actuator_trnid: wp.array[wp.vec2i],
    actuator_damping: wp.array2d[float],
    actuator_dampingpoly: wp.array2d[wp.vec2],
    actuator_armature: wp.array2d[float],
    actuator_gear: wp.array2d[wp.spatial_vector],
    body_is_free: wp.array[bool],
    M_elemid: wp.array2d[int],
    # Data in:
    qvel_in: wp.array2d[float],
    ten_J_in: wp.array2d[float],
    ten_length_in: wp.array2d[float],
    ten_velocity_in: wp.array2d[float],
    # In:
    lam: wp.array2d[float],
    acceleration: wp.array2d[float],
    y: wp.array2d[float],
    implicitfast: bool,
    # Out:
    res_length_out: wp.array2d[float],
    res_J_out: wp.array2d[float],
    adj_qvel_out: wp.array2d[float],
    stiffness_grad_out: wp.array2d[float],
    spoly_grad_out: wp.array2d[wp.vec2],
    damping_grad_out: wp.array2d[float],
    dpoly_grad_out: wp.array2d[wp.vec2],
    spring_grad_out: wp.array2d[wp.vec2],
    has_armature_out: wp.array[int],
  ):
    w, lane = wp.tid()
    stop = tendon_type.shape[0] if wp.static(deterministic) else lane + 1
    for tendon in range(lane, stop):
      if has_armature_out and tendon_type[tendon] == TendonType.SPATIAL:
        armature = util_misc.tendon_armature_total(
          tendon_actuatorid, tendon_armature, actuator_trntype, actuator_trnid, actuator_armature, actuator_gear, w, tendon
        )
        if armature != 0.0:
          has_armature_out[0] = 1
      stiffness = tendon_stiffness[w % tendon_stiffness.shape[0], tendon]
      spoly = tendon_stiffnesspoly[w % tendon_stiffnesspoly.shape[0], tendon]
      damping, dpoly = util_misc.tendon_damping_total(
        tendon_actuatorid,
        tendon_damping,
        tendon_dampingpoly,
        actuator_trntype,
        actuator_trnid,
        actuator_damping,
        actuator_dampingpoly,
        actuator_gear,
        w,
        tendon,
      )
      spring_active = stiffness != 0.0 or spoly[0] != 0.0 or spoly[1] != 0.0
      damper_active = damping != 0.0 or dpoly[0] != 0.0 or dpoly[1] != 0.0
      # Zero coefficients can still have nonzero parameter derivatives. Skip a force only
      # when both its value and every requested parameter derivative are absent.
      if stiffness_grad_out or spoly_grad_out or spring_grad_out:
        spring_active = True
      if damping_grad_out or dpoly_grad_out:
        damper_active = True
      spring_active = spring_active and not (opt_disableflags & DisableBit.SPRING)
      damper_active = damper_active and not (opt_disableflags & DisableBit.DAMPER)
      if not (spring_active or damper_active):
        continue
      start = ten_J_rowadr[tendon]
      count = ten_J_rownnz[tendon]
      dt = opt_timestep[w % opt_timestep.shape[0]]
      matrix_active = implicitfast and damper_active
      # Sorted columns all on one ancestor chain form a complete mass-matrix block:
      # y^T (J^T J) a = (J y) (J a). Branched tendons retain the masked contraction.
      last_dof = ten_J_colind[start + count - 1] if count else 0
      complete_chain = bool(True)
      moment_y, moment_acceleration = float(0.0), float(0.0)
      force_bar, slope_bar = float(0.0), float(0.0)
      for k in range(start, start + count):
        i = ten_J_colind[k]
        Ji = ten_J_in[w, k]
        force_bar += Ji * lam[w, i]
        if matrix_active:
          complete_chain = complete_chain and util_bwd.implicit_pair(dof_bodyid, body_is_free, M_elemid, last_dof, i)
          moment_y += Ji * y[w, i]
          moment_acceleration += Ji * acceleration[w, i]
      if matrix_active and not complete_chain:
        matrix_active = derivative.is_single_chain(dof_parentid, ten_J_colind, start, count)
      if matrix_active and complete_chain:
        slope_bar = dt * moment_y * moment_acceleration
      elif matrix_active:
        # The forward solve includes full tendon couplings within standalone free-body blocks.
        for k in range(start, start + count):
          i = ten_J_colind[k]
          weighted_moment = dt * y[w, i] * ten_J_in[w, k]
          for l in range(start, start + count):
            j = ten_J_colind[l]
            if util_bwd.implicit_pair(dof_bodyid, body_is_free, M_elemid, i, j):
              slope_bar += weighted_moment * ten_J_in[w, l] * acceleration[w, j]
      (
        length_grad,
        velocity_grad,
        stiffness_grad,
        spoly_grad,
        damping_grad,
        dpoly_grad,
        spring_grad,
        _kind,
        _flags,
        force,
        force_velocity,
      ) = wp.grad(_passive_contract)(
        ten_length_in[w, tendon],
        ten_velocity_in[w, tendon],
        stiffness,
        spoly,
        damping,
        dpoly,
        tendon_lengthspring[w % tendon_lengthspring.shape[0], tendon],
        tendon_type[tendon],
        opt_disableflags,
        force_bar,
        slope_bar,
      )
      res_length_out[w, tendon] -= length_grad
      matrix_scale = dt * force_velocity
      for k in range(start, start + count):
        i = ten_J_colind[k]
        Ji = ten_J_in[w, k]
        moment_bar = force * lam[w, i] + velocity_grad * qvel_in[w, i]
        if matrix_active and complete_chain:
          moment_bar += matrix_scale * (y[w, i] * moment_acceleration + acceleration[w, i] * moment_y)
        elif matrix_active:
          y_i, acceleration_i = y[w, i], acceleration[w, i]
          for l in range(start, start + count):
            j = ten_J_colind[l]
            if util_bwd.implicit_pair(dof_bodyid, body_is_free, M_elemid, i, j):
              moment_bar += matrix_scale * ten_J_in[w, l] * (y_i * acceleration[w, j] + y[w, j] * acceleration_i)
        res_J_out[w, k] -= moment_bar
        _accumulate(w, i, velocity_grad * Ji, wp.static(deterministic), adj_qvel_out)
      if stiffness_grad_out:
        _accumulate(w % stiffness_grad_out.shape[0], tendon, stiffness_grad, wp.static(deterministic), stiffness_grad_out)
      if spoly_grad_out:
        _accumulate(w % spoly_grad_out.shape[0], tendon, spoly_grad, wp.static(deterministic), spoly_grad_out)
      if damping_grad_out:
        _accumulate(w % damping_grad_out.shape[0], tendon, damping_grad, wp.static(deterministic), damping_grad_out)
      if dpoly_grad_out:
        _accumulate(w % dpoly_grad_out.shape[0], tendon, dpoly_grad, wp.static(deterministic), dpoly_grad_out)
      if spring_grad_out:
        _accumulate(w % spring_grad_out.shape[0], tendon, spring_grad, wp.static(deterministic), spring_grad_out)

  return kernel


@cache_kernel
def _sum_worlds(dtype: type):
  """Reduce worlds sharing a parameter row in a fixed order."""

  # TODO(team): Use one kernel when Warp fixes CPU replay of mixed scalar and vec2 sums.
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # In:
    values: wp.array2d[dtype],
    # Out:
    grad_out: wp.array2d[dtype],
  ):
    batch, tendon, lane = wp.tid()
    size = grad_out.shape[0]
    total = dtype(0.0)
    for w in range(batch + lane * size, values.shape[0], wp.block_dim() * size):
      total += values[w, tendon]
    summed = wp.tile_sum(wp.tile(total, preserve_type=True))[0]
    if lane == 0:
      grad_out[batch, tendon] = grad_out[batch, tendon] + summed

  return kernel


def tendon_backward(m: Model, d: Data, qacc_step: wp.array, bc: BackwardContext):
  """Differentiate tendon forces and project the combined moment and length gradients."""
  implicitfast = m.opt.integrator == IntegratorType.IMPLICITFAST
  # Test live coefficients on the device. Eager execution skips the graph
  # predicate so it never has to read the result back to the host.
  has_armature = bc.has_armature if m.opt.graph_conditional and d.qpos.device.is_capturing else None
  if has_armature is not None:
    has_armature.zero_()
  det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  grads = (
    m.tendon_stiffness.grad,
    m.tendon_stiffnesspoly.grad,
    m.tendon_damping.grad,
    m.tendon_dampingpoly.grad,
    m.tendon_lengthspring.grad,
  )
  # Only broadcast parameters need per-world partials. Each tile sums one batch row.
  outputs = grads
  if det_atomics:
    outputs = tuple(
      wp.zeros(d.ten_length.shape, dtype=a.dtype) if a is not None and a.shape[0] < d.nworld else a for a in grads
    )
  wp.launch(
    _passive_vjp(det_atomics),
    (d.nworld, _lanes(m.ntendon, det_atomics)),
    inputs=[
      m.opt.timestep,
      m.opt.disableflags,
      m.dof_bodyid,
      m.dof_parentid,
      m.tendon_type,
      m.tendon_actuatorid,
      m.ten_J_rownnz,
      m.ten_J_rowadr,
      m.ten_J_colind,
      m.tendon_stiffness,
      m.tendon_stiffnesspoly,
      m.tendon_damping,
      m.tendon_dampingpoly,
      m.tendon_armature,
      m.tendon_lengthspring,
      m.actuator_trntype,
      m.actuator_trnid,
      m.actuator_damping,
      m.actuator_dampingpoly,
      m.actuator_armature,
      m.actuator_gear,
      m.body_is_free,
      m.M_elemid,
      d.qvel,
      d.ten_J,
      d.ten_length,
      d.ten_velocity,
      bc.lam,
      qacc_step,
      bc.adj_efc_Ma,
      implicitfast,
    ],
    outputs=[
      bc.res_ten_length,
      bc.res_ten_J,
      bc.adj_qvel,
      *outputs,
      has_armature,
    ],
  )
  if det_atomics:
    for grad, partial in zip(grads, outputs, strict=True):
      if grad is not partial:
        wp.launch_tiled(_sum_worlds(grad.dtype), dim=grad.shape, inputs=[partial], outputs=[grad], block_dim=128)
  kinematics_vjp(m, d, bc.res_ten_length, bc.res_ten_J, bc.res_qpos, bc, step=True, has_armature=has_armature)
