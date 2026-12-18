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
"""Analytic backward for the discrete step on stock 1D rod flexes.

Extends backward/flex.py to centerline rods (single hinges and hinge pairs) and to open discrete
elastic rod (DER) chains with twist joints. A chain also carries the reference directors and
unwrapped twist angles of forward._next_rod_twist in d.plastic, so the step maps

  (q, v, p) -> (q+, v+, p+),  p+ = T(q, p)

and rod_backward contracts the rod terms of b - A * a with lam and p+ with its cotangent by
differentiating one scalar per hinge. Besides rooted 3-slider bodies, a moving body may be the
rooted twist hinge body of a chain edge, whose mass matrix, gravity and axis do not depend on qpos.

Notes:
  - The reverse differentiates the branch the forward takes: the PSD clamps of curved rods, the
    max(0, .) of the twist bending stiffness, the 2 * pi unwrapping of the reference twist and
    the single-hinge fallback of a chain that passive.eval_rod_chains skips. On a boundary it
    returns a one-sided derivative: the right-hand one at DER kt == 0 and at DER dk == 0 where the
    rest and current curvature are orthogonal (every straight hinge), and the midpoint of the two
    at a hinge pair with (tc, ts) == (0, 0).
  - A straight rod at exact rest with flex_damping > 0 is a point discontinuity of the forward
    (the damping weight switches from isotropic to rank one), so qpos derivatives are not defined
    there. An exactly folded hinge is singular in qpos.
  - flex_bending packs stiffness and rest curvature next to indices. Differentiated slots are
    4 (k1), 5 (dk), 6 (kb0, fallback only) and 8 (kt) on a chain, 4 (k) and 6 (kb0) on a single
    hinge, and 4, 5 (ka, kb), 6, 7 (r0a, r0b) and 8, 9 (tc, ts) on a hinge pair. The header and
    the index and switch slots have zero gradient. rod_reason rejects edits to the header, the
    switch slots and chain indices, and centerline indices that leave the compiled metric pattern.
"""

import numpy as np
import warp as wp

from mujoco_warp._src import math
from mujoco_warp._src import passive
from mujoco_warp._src import support
from mujoco_warp._src.backward.types import BackwardContext
from mujoco_warp._src.types import MJ_MINVAL
from mujoco_warp._src.types import ROD_HINGE_SIZE
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import Model
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": True})

# Relative tolerance on the box half-width stored in the first hinge record.
_BOX_SIZE_TOL = 1.0e-5


@wp.func
def _rod_hinge_weights_diff(kb: wp.vec3, k: float, kb0: float) -> tuple[wp.vec3, wp.mat33, wp.mat33]:
  """passive._rod_hinge_weights in rs = kb0 * rho, whose reverse stays finite as kb0 -> 0."""
  r = wp.length(kb)
  I3 = wp.identity(n=3, dtype=float)
  Wd = (2.0 * k) * I3
  nn = wp.mat33(0.0)
  if r >= MJ_MINVAL:
    n = kb / r
    nn = wp.outer(n, n)
    Wd = (2.0 * k) * nn

  if kb0 == 0.0:
    return (2.0 * k) * kb, (2.0 * k) * I3, Wd

  e = wp.static(passive._ROD_SMOOTH)
  gam = wp.static((1.0 + passive._ROD_SMOOTH * passive._ROD_SMOOTH) ** 0.5)
  if r == 0.0:
    return (2.0 * k * (1.0 - gam / e)) * kb, wp.mat33(0.0), Wd

  # rs = sqrt(r^2 + (e * kb0)^2) does not overflow (r / kb0)^2 for small kb0:
  er0 = e * kb0
  rs = wp.length(wp.vec2(r, er0))
  s = 1.0 - gam * kb0 / rs
  g = (2.0 * k * s) * kb

  Wk = wp.mat33(0.0)
  if r >= MJ_MINVAL:
    u = er0 / rs
    tang = wp.max(0.0, s)
    rad = wp.max(0.0, 1.0 - (gam / e) * (u * u * u))
    Wk = (2.0 * k) * (tang * (I3 - nn) + rad * nn)
  return g, Wk, Wd


@wp.func
def _rod_pair_weights_diff(
  om: wp.vec4, w0: float, w1: float, r0a: float, r0b: float, tc: float, ts: float
) -> tuple[wp.vec4, wp.mat44, wp.mat44]:
  """passive._rod_pair_weights in rs = r0 * rho, with branches where wp.where divides by r0 = 0."""
  kt = wp.length(wp.vec2(tc, ts))

  eps_root = wp.static(passive._ROD_SMOOTH)
  gam = wp.static((1.0 + passive._ROD_SMOOTH * passive._ROD_SMOOTH) ** 0.5)
  gam_over_e = wp.static(((1.0 + passive._ROD_SMOOTH * passive._ROD_SMOOTH) ** 0.5) / passive._ROD_SMOOTH)

  ra = wp.length(wp.vec2(om[0], om[1]))
  has_ra = ra >= MJ_MINVAL
  na0 = float(0.0)
  na1 = float(0.0)
  if has_ra:
    na = wp.normalize(wp.vec2(om[0], om[1]))
    na0 = na[0]
    na1 = na[1]
  sa = float(1.0)
  alpa = float(0.0)
  ua = float(1.0)
  cs_a = float(0.0)
  if r0a > 0.0:
    if ra > 0.0:
      er0a = eps_root * r0a
      rsa = wp.length(wp.vec2(ra, er0a))
      inv_rsa = 1.0 / rsa
      sa = 1.0 - (gam * r0a) * inv_rsa
      alpa = gam * inv_rsa
      ua = er0a * inv_rsa
      cs_a = ra * inv_rsa
    else:
      sa = 1.0 - gam_over_e
      alpa = gam_over_e / r0a

  rb = wp.length(wp.vec2(om[2], om[3]))
  has_rb = rb >= MJ_MINVAL
  nb0 = float(0.0)
  nb1 = float(0.0)
  if has_rb:
    nb = wp.normalize(wp.vec2(om[2], om[3]))
    nb0 = nb[0]
    nb1 = nb[1]
  sb = float(1.0)
  alpb = float(0.0)
  ub = float(1.0)
  cs_b = float(0.0)
  if r0b > 0.0:
    if rb > 0.0:
      er0b = eps_root * r0b
      rsb = wp.length(wp.vec2(rb, er0b))
      inv_rsb = 1.0 / rsb
      sb = 1.0 - (gam * r0b) * inv_rsb
      alpb = gam * inv_rsb
      ub = er0b * inv_rsb
      cs_b = rb * inv_rsb
    else:
      sb = 1.0 - gam_over_e
      alpb = gam_over_e / r0b

  nta0 = alpa * om[0]
  nta1 = alpa * om[1]
  ntb0 = alpb * om[2]
  ntb1 = alpb * om[3]

  rad_ma = float(1.0)
  na_perp0 = float(1.0)
  na_perp1 = float(1.0)
  if has_ra:
    rad_ma = ua * ua
    na_perp0 = na1 * na1
    na_perp1 = na0 * na0
  Ma00 = alpa * (na_perp0 + rad_ma * na0 * na0)
  Ma01 = alpa * (rad_ma - 1.0) * na0 * na1
  Ma11 = alpa * (na_perp1 + rad_ma * na1 * na1)

  rad_mb = float(1.0)
  nb_perp0 = float(1.0)
  nb_perp1 = float(1.0)
  if has_rb:
    rad_mb = ub * ub
    nb_perp0 = nb1 * nb1
    nb_perp1 = nb0 * nb0
  Mb00 = alpb * (nb_perp0 + rad_mb * nb0 * nb0)
  Mb01 = alpb * (rad_mb - 1.0) * nb0 * nb1
  Mb11 = alpb * (nb_perp1 + rad_mb * nb1 * nb1)

  tba0 = tc * ntb0 + ts * ntb1
  tba1 = -ts * ntb0 + tc * ntb1
  tab0 = tc * nta0 - ts * nta1
  tab1 = ts * nta0 + tc * nta1
  da0 = kt * nta0 - tba0
  da1 = kt * nta1 - tba1
  db0 = kt * ntb0 - tab0
  db1 = kt * ntb1 - tab1

  if has_ra:
    Mada0 = alpa * ((-na1 * tba0 + na0 * tba1) * na1 + rad_ma * (na0 * da0 + na1 * da1) * na0)
    Mada1 = alpa * ((na1 * tba0 - na0 * tba1) * na0 + rad_ma * (na0 * da0 + na1 * da1) * na1)
  else:
    Mada0 = Ma00 * da0 + Ma01 * da1
    Mada1 = Ma01 * da0 + Ma11 * da1

  if has_rb:
    Mbdb0 = alpb * ((-nb1 * tab0 + nb0 * tab1) * nb1 + rad_mb * (nb0 * db0 + nb1 * db1) * nb0)
    Mbdb1 = alpb * ((nb1 * tab0 - nb0 * tab1) * nb0 + rad_mb * (nb0 * db0 + nb1 * db1) * nb1)
  else:
    Mbdb0 = Mb00 * db0 + Mb01 * db1
    Mbdb1 = Mb01 * db0 + Mb11 * db1

  g = wp.vec4(
    2.0 * w0 * sa * om[0] + 2.0 * Mada0,
    2.0 * w0 * sa * om[1] + 2.0 * Mada1,
    2.0 * w1 * sb * om[2] + 2.0 * Mbdb0,
    2.0 * w1 * sb * om[3] + 2.0 * Mbdb1,
  )

  tanga = float(1.0)
  rada = float(1.0)
  if r0a > 0.0:
    if has_ra:
      tanga = wp.max(0.0, sa)
      rada = wp.max(0.0, 1.0 - gam_over_e * (ua * ua * ua))
    else:
      tanga = float(0.0)
      rada = float(0.0)
  tangb = float(1.0)
  radb = float(1.0)
  if r0b > 0.0:
    if has_rb:
      tangb = wp.max(0.0, sb)
      radb = wp.max(0.0, 1.0 - gam_over_e * (ub * ub * ub))
    else:
      tangb = float(0.0)
      radb = float(0.0)

  Wka00 = 2.0 * w0 * (tanga * na_perp0 + rada * na0 * na0)
  Wka01 = 2.0 * w0 * (rada - tanga) * na0 * na1
  Wka11 = 2.0 * w0 * (tanga * na_perp1 + rada * na1 * na1)

  Wkb00 = 2.0 * w1 * (tangb * nb_perp0 + radb * nb0 * nb0)
  Wkb01 = 2.0 * w1 * (radb - tangb) * nb0 * nb1
  Wkb11 = 2.0 * w1 * (tangb * nb_perp1 + radb * nb1 * nb1)

  MaTt00 = Ma00 * tc - Ma01 * ts
  MaTt01 = Ma00 * ts + Ma01 * tc
  MaTt10 = Ma01 * tc - Ma11 * ts
  MaTt11 = Ma01 * ts + Ma11 * tc

  Kab00 = -2.0 * (MaTt00 * Mb00 + MaTt01 * Mb01)
  Kab01 = -2.0 * (MaTt00 * Mb01 + MaTt01 * Mb11)
  Kab10 = -2.0 * (MaTt10 * Mb00 + MaTt11 * Mb01)
  Kab11 = -2.0 * (MaTt10 * Mb01 + MaTt11 * Mb11)

  if kt > 0.0:
    Ma2_00 = Ma00 * Ma00 + Ma01 * Ma01
    Ma2_01 = Ma00 * Ma01 + Ma01 * Ma11
    Ma2_11 = Ma01 * Ma01 + Ma11 * Ma11

    Mb2_00 = Mb00 * Mb00 + Mb01 * Mb01
    Mb2_01 = Mb00 * Mb01 + Mb01 * Mb11
    Mb2_11 = Mb01 * Mb01 + Mb11 * Mb11

    Wk = wp.mat44(
      Wka00 + 2.0 * kt * Ma2_00,
      Wka01 + 2.0 * kt * Ma2_01,
      Kab00,
      Kab01,
      Wka01 + 2.0 * kt * Ma2_01,
      Wka11 + 2.0 * kt * Ma2_11,
      Kab10,
      Kab11,
      Kab00,
      Kab10,
      Wkb00 + 2.0 * kt * Mb2_00,
      Wkb01 + 2.0 * kt * Mb2_01,
      Kab01,
      Kab11,
      Wkb01 + 2.0 * kt * Mb2_01,
      Wkb11 + 2.0 * kt * Mb2_11,
    )
  else:
    Wk = wp.mat44(
      Wka00,
      Wka01,
      Kab00,
      Kab01,
      Wka01,
      Wka11,
      Kab10,
      Kab11,
      Kab00,
      Kab10,
      Wkb00,
      Wkb01,
      Kab01,
      Kab11,
      Wkb01,
      Wkb11,
    )

  if not has_ra:
    Wda00 = 2.0 * w0
    Wda01 = float(0.0)
    Wda11 = 2.0 * w0
  else:
    Wda00 = 2.0 * w0 * na0 * na0
    Wda01 = 2.0 * w0 * na0 * na1
    Wda11 = 2.0 * w0 * na1 * na1

  if not has_rb:
    Wdb00 = 2.0 * w1
    Wdb01 = float(0.0)
    Wdb11 = 2.0 * w1
  else:
    Wdb00 = 2.0 * w1 * nb0 * nb0
    Wdb01 = 2.0 * w1 * nb0 * nb1
    Wdb11 = 2.0 * w1 * nb1 * nb1

  Wd = wp.mat44(
    Wda00,
    Wda01,
    0.0,
    0.0,
    Wda01,
    Wda11,
    0.0,
    0.0,
    0.0,
    0.0,
    Wdb00,
    Wdb01,
    0.0,
    0.0,
    Wdb01,
    Wdb11,
  )
  if kt > 0.0 and has_ra and has_rb and r0a > 0.0 and r0b > 0.0:
    scla_d = alpa * cs_b
    sclb_d = alpb * cs_a
    qd = wp.vec4(scla_d * na1, -scla_d * na0, -sclb_d * nb1, sclb_d * nb0)
    Wd = Wd + (2.0 * kt) * wp.outer(qd, qd)

  return g, Wk, Wd


@cache_kernel
def _flex1d_centerline_phi(deterministic: bool = False):
  module_options = {"enable_backward": True}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    opt_timestep: wp.array[float],
    flex_vertadr: wp.array[int],
    flex_bending: wp.array[float],
    flex_damping: wp.array[float],
    flex_rigid: wp.array[bool],
    flex_rodhinge_map: wp.array[wp.vec2i],
    flex_rod_is_chain: wp.array[bool],
    # In:
    vert_pos: wp.array2d[wp.vec3],
    vert_vel: wp.array2d[wp.vec3],
    vert_lam: wp.array2d[wp.vec3],
    vert_acc: wp.array2d[wp.vec3],
    # Out:
    phi_out: wp.array2d[float],
  ):
    """Contract lam' * (b_h - A_h * a) for the single hinges and hinge pairs of centerline rods."""
    worldid, hingeid = wp.tid()
    mapping = flex_rodhinge_map[hingeid]
    f = mapping[0]
    adr = mapping[1]
    if flex_rigid[f] or flex_rod_is_chain[f]:
      return

    h = opt_timestep[worldid % opt_timestep.shape[0]]
    d = flex_damping[f]
    # Metric kernels clamp damping at 0 while explicit damping uses raw flex_damping[f].
    d_pos = float(0.0)
    if d >= 0.0:
      d_pos = d
    vbase = flex_vertadr[f]
    v0 = vbase + int(flex_bending[adr + 0])
    v1 = vbase + int(flex_bending[adr + 1])
    v2 = vbase + int(flex_bending[adr + 2])
    v3_raw = int(flex_bending[adr + 3])

    x0 = vert_pos[worldid, v0]
    x1 = vert_pos[worldid, v1]
    x2 = vert_pos[worldid, v2]
    xv0 = vert_vel[worldid, v0]
    xv1 = vert_vel[worldid, v1]
    xv2 = vert_vel[worldid, v2]
    xl0 = vert_lam[worldid, v0]
    xl1 = vert_lam[worldid, v1]
    xl2 = vert_lam[worldid, v2]
    xa0 = vert_acc[worldid, v0]
    xa1 = vert_acc[worldid, v1]
    xa2 = vert_acc[worldid, v2]

    if v3_raw < 0:
      ok, kb, A0, A1 = passive._rod_hinge(x0, x1, x2)
      if not ok:
        return
      k = flex_bending[adr + 4]
      kb0 = flex_bending[adr + 6]
      g, Wk, Wd = _rod_hinge_weights_diff(kb, k, kb0)
      u_vel = A0 * (xv1 - xv0) + A1 * (xv2 - xv1)
      u_acc = A0 * (xa1 - xa0) + A1 * (xa2 - xa1)
      u_lam = A0 * (xl1 - xl0) + A1 * (xl2 - xl1)
      phi_out[worldid, hingeid] = -wp.dot(u_lam, g + (h * Wk + d * Wd) * u_vel + (h * h * Wk + h * d_pos * Wd) * u_acc)
      return

    v3 = vbase + v3_raw
    x3 = vert_pos[worldid, v3]
    ok, om, J0, J1, J2, J3 = passive._rod_pair(x0, x1, x2, x3)
    if not ok:
      return
    w0 = flex_bending[adr + 4]
    w1 = flex_bending[adr + 5]
    r0a = flex_bending[adr + 6]
    r0b = flex_bending[adr + 7]
    tc = flex_bending[adr + 8]
    ts = flex_bending[adr + 9]
    g4, Wk4, Wd4 = _rod_pair_weights_diff(om, w0, w1, r0a, r0b, tc, ts)
    xv3 = vert_vel[worldid, v3]
    xl3 = vert_lam[worldid, v3]
    xa3 = vert_acc[worldid, v3]
    u_vel4 = J0 * xv0 + J1 * xv1 + J2 * xv2 + J3 * xv3
    u_acc4 = J0 * xa0 + J1 * xa1 + J2 * xa2 + J3 * xa3
    u_lam4 = J0 * xl0 + J1 * xl1 + J2 * xl2 + J3 * xl3
    phi_out[worldid, hingeid] = -wp.dot(u_lam4, g4 + (h * Wk4 + d * Wd4) * u_vel4 + (h * h * Wk4 + h * d_pos * Wd4) * u_acc4)

  return kernel


@wp.func
def _adj_rod_pt(
  t_from: wp.vec3, t_to: wp.vec3, u_in: wp.vec3, u_val: wp.vec3, u_bar: wp.vec3
) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
  """Analytic VJP of support.rod_parallel_transport(t_from, t_to, u_in) -> u_val."""
  denom = 1.0 + wp.dot(t_from, t_to)
  if denom < MJ_MINVAL:
    return wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
  alpha = wp.dot(t_to, u_in) / denom
  s = t_from + t_to
  u_raw = u_in - alpha * s
  nu2 = wp.dot(u_raw, u_raw)
  if nu2 < MJ_MINVAL * MJ_MINVAL:
    return wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
  nu = wp.sqrt(nu2)
  u_raw_bar = (u_bar - wp.dot(u_bar, u_val) * u_val) / nu
  alpha_bar = -wp.dot(u_raw_bar, s)
  num_bar = alpha_bar / denom
  denom_bar = -alpha_bar * alpha / denom
  s_bar = -alpha * u_raw_bar
  t_from_bar = s_bar + denom_bar * t_to
  t_to_bar = s_bar + num_bar * u_in + denom_bar * t_from
  u_in_bar = u_raw_bar + num_bar * t_to
  return t_from_bar, t_to_bar, u_in_bar


@wp.func
def _rod_ktheta_diff(k1: float, dk: float, w1_s: float, w2_s: float, w1_0: float, w2_0: float, dw2: float) -> float:
  """Per-edge twist-angle bending stiffness ktheta with right-hand D_+ at dk == 0."""
  # Substituting k2 = k1 + dk into k1*(w2_s^2 - dw1*w1_s) + k2*(w1_s^2 - dw2*w2_s) cancels
  # +-k1*(w1_s^2 - w2_s^2), leaving k1*(w1_0*w1_s + w2_0*w2_s) + dk*(w1_s^2 - dw2*w2_s).
  # Factoring preserves tiny |dk| <= ulp(k1), and checking p1 == -p2 avoids CUDA FMA noise
  # when om0 . omega_s == 0 (straight hinges and orthogonal bends of curved hinges).
  p1 = w1_0 * w1_s
  p2 = w2_0 * w2_s
  s_dk = w1_s * w1_s - dw2 * w2_s
  if p1 == -p2:
    if dk == 0.0:
      if s_dk > 0.0:
        return dk * s_dk
      return 0.0
    if (dk > 0.0 and s_dk > 0.0) or (dk < 0.0 and s_dk < 0.0):
      # p1 + p2 == 0 in value, but keeps its (k1 * w1_0, k1 * w2_0) state derivatives.
      return k1 * (p1 + p2) + dk * s_dk
    return 0.0
  in_val = k1 * (p1 + p2) + dk * s_dk
  if in_val > 0.0:
    return in_val
  return 0.0


@wp.func
def _adj_orthogonals_u(a: wp.vec3, b_val: wp.vec3, b_bar: wp.vec3) -> wp.vec3:
  """Analytic VJP of math.orthogonals(a)[0] -> b_val for unit vector a."""
  ref = wp.vec3(0.0, 1.0, 0.0)
  if not (-0.5 < a[1] and a[1] < 0.5):
    ref = wp.vec3(0.0, 0.0, 1.0)
  b_raw = ref - a * wp.dot(a, ref)
  nb = wp.sqrt(wp.dot(b_raw, b_raw))
  b_raw_bar = (b_bar - wp.dot(b_bar, b_val) * b_val) / nb
  return -wp.dot(b_raw_bar, a) * ref - wp.dot(a, ref) * b_raw_bar


@wp.kernel(enable_backward=False)
def _flex1d_chain_replay(
  # Model:
  flex_vertadr: wp.array[int],
  flex_bendingadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_rigid: wp.array[bool],
  flex_rod_is_chain: wp.array[bool],
  flex_rod_root_clamped: wp.array[bool],
  flex_rod_tail_clamped: wp.array[bool],
  flex_rod_hingeadr: wp.array[int],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_rodedge_vert: wp.array[wp.vec2i],
  # Data in:
  plastic_in: wp.array2d[float],
  xquat_in: wp.array2d[wp.quat],
  flexvert_xpos_in: wp.array2d[wp.vec3],
  flex_rod_ref_ok_in: wp.array2d[bool],
  flex_rod_frame0_loc_in: wp.array3d[wp.vec3],
  flex_rod_frame0_ref_in: wp.array3d[wp.vec3],
  flex_rod_tail_loc_in: wp.array3d[wp.vec3],
  # Out:
  edge_t_out: wp.array2d[wp.vec3],
  edge_u_out: wp.array2d[wp.vec3],
  edge_tp_out: wp.array2d[wp.vec3],
  edge_l_out: wp.array2d[float],
  edge_mode_out: wp.array2d[int],
  edge_anchored_out: wp.array2d[bool],
  eval_chain_ok_out: wp.array2d[bool],
  ref_chain_ok_out: wp.array2d[bool],
  hinge_dpsi_shift_out: wp.array2d[float],
):
  """Replays forward 1D DER rod director propagation and caches per-edge states and modes."""
  worldid, f = wp.tid()
  eval_chain_ok_out[worldid, f] = False
  ref_chain_ok_out[worldid, f] = False
  if flex_rigid[f] or not flex_rod_is_chain[f] or not flex_rod_ref_ok_in[worldid, f]:
    return

  bendingadr = flex_bendingadr[f]
  hadr = flex_rod_hingeadr[f]
  eadr = flex_rod_edgeadr[f]
  nedge = flex_rod_edgenum[f]
  nhinge = nedge - 1
  if eadr < 0 or nhinge <= 0:
    return

  padr = flex_plasticadr[f]
  t_prev = wp.vec3(0.0)
  u_prev = wp.vec3(0.0)
  l_prev = float(0.0)
  anc_prev = bool(False)
  all_ok_kb = bendingadr >= 0 and hadr >= 0

  for e in range(nedge):
    eid = eadr + e
    ok, anc, tp, te, ue, _ve, le = support.rod_chain_edge_director(
      flex_vertadr,
      flex_plasticadr,
      flex_vertbodyid,
      flex_rod_root_clamped,
      flex_rod_tail_clamped,
      flex_rod_edgeadr,
      flex_rod_edgenum,
      flex_rodedge_vert,
      plastic_in,
      xquat_in,
      flexvert_xpos_in,
      flex_rod_frame0_loc_in,
      flex_rod_frame0_ref_in,
      flex_rod_tail_loc_in,
      worldid,
      f,
      e,
      t_prev,
      u_prev,
    )
    if not ok:
      return

    # The branch that gave ue: 0 = clamped end, 1 = plastic frame, 2 = previous edge (the hinge
    # check below returns otherwise), 3 = qpos0 root frame, 4 = math.orthogonals.
    mode = int(2)
    if (e == 0 and flex_rod_root_clamped[f]) or (e == nhinge and flex_rod_tail_clamped[f]):
      mode = 0
    elif anc:
      mode = 1
    elif e == 0:
      mode = 4
      t0_ref = flex_rod_frame0_ref_in[worldid, f, 0]
      if wp.dot(t0_ref, t0_ref) > 0.25:
        ok_ref, _u_ref, _v_ref = support.rod_parallel_transport(t0_ref, te, flex_rod_frame0_ref_in[worldid, f, 1])
        if ok_ref:
          mode = 3

    if e > 0:
      h = e - 1
      ok_pth, u_trans, v_trans = support.rod_parallel_transport(t_prev, te, u_prev)
      if not ok_pth:
        return
      dpsi_raw = wp.atan2(wp.dot(ue, v_trans), wp.dot(ue, u_trans))
      shift = float(0.0)
      if padr >= 0 and anc_prev and anc:
        psi_prev = plastic_in[worldid, padr + 6 * nedge + h]
        shift = -2.0 * wp.pi * wp.round((dpsi_raw - psi_prev) / (2.0 * wp.pi))
      if hadr >= 0:
        hinge_dpsi_shift_out[worldid, hadr + h] = shift
      denom_t = 1.0 + wp.dot(t_prev, te)
      if denom_t < MJ_MINVAL or l_prev * le * denom_t < MJ_MINVAL:
        all_ok_kb = False

    edge_t_out[worldid, eid] = te
    edge_u_out[worldid, eid] = ue
    edge_tp_out[worldid, eid] = tp
    edge_l_out[worldid, eid] = le
    edge_mode_out[worldid, eid] = mode
    edge_anchored_out[worldid, eid] = anc
    t_prev = te
    u_prev = ue
    l_prev = le
    anc_prev = anc

  if padr >= 0:
    ref_chain_ok_out[worldid, f] = True
  if all_ok_kb:
    eval_chain_ok_out[worldid, f] = True


@cache_kernel
def _flex1d_chain_phi(deterministic: bool = False):
  module_options = {"enable_backward": True}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    opt_timestep: wp.array[float],
    qpos0: wp.array2d[float],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_plasticadr: wp.array[int],
    flex_bending: wp.array[float],
    flex_damping: wp.array[float],
    flex_rigid: wp.array[bool],
    flex_rodhinge_map: wp.array[wp.vec2i],
    flex_rod_is_chain: wp.array[bool],
    flex_rod_has_twist: wp.array[bool],
    flex_rod_hingeadr: wp.array[int],
    flex_rod_edgeadr: wp.array[int],
    flex_rod_edgenum: wp.array[int],
    flex_rodedge_jnt: wp.array[int],
    # Data in:
    qpos_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    qacc_in: wp.array2d[float],
    flex_rodhinge_om0_in: wp.array2d[wp.vec2],
    # In:
    lam: wp.array2d[float],
    vert_pos: wp.array2d[wp.vec3],
    vert_vel: wp.array2d[wp.vec3],
    vert_lam: wp.array2d[wp.vec3],
    vert_acc: wp.array2d[wp.vec3],
    edge_t: wp.array2d[wp.vec3],
    edge_u: wp.array2d[wp.vec3],
    edge_tp: wp.array2d[wp.vec3],
    edge_anchored: wp.array2d[bool],
    eval_chain_ok: wp.array2d[bool],
    ref_chain_ok: wp.array2d[bool],
    hinge_dpsi_shift: wp.array2d[float],
    adj_plastic_next: wp.array2d[float],
    # Out:
    phi_out: wp.array2d[float],
  ):
    """Contract lam' * (b_h - A_h * a) and the next twist increments with their cotangent.

    Every per-edge force (ge, -grad, ktheta) splits additively across its incident hinges, so one
    adjoint launch gives the state, twist, director and parameter gradients of DER chains.
    """
    worldid, hingeid = wp.tid()
    mapping = flex_rodhinge_map[hingeid]
    f = mapping[0]
    adr = mapping[1]
    if flex_rigid[f] or not flex_rod_is_chain[f]:
      return

    h = opt_timestep[worldid % opt_timestep.shape[0]]
    q0_id = worldid % qpos0.shape[0]
    d = flex_damping[f]
    # Metric kernels clamp damping at 0 while explicit damping uses raw flex_damping[f].
    d_pos = float(0.0)
    if d >= 0.0:
      d_pos = d
    h_idx = hingeid - flex_rod_hingeadr[f]
    eadr = flex_rod_edgeadr[f]
    nedge = flex_rod_edgenum[f]
    e0_id = eadr + h_idx
    e1_id = e0_id + 1

    jnt0 = flex_rodedge_jnt[e0_id]
    jnt1 = flex_rodedge_jnt[e1_id]
    dof0 = jnt_dofadr[jnt0] if jnt0 >= 0 else -1
    dof1 = jnt_dofadr[jnt1] if jnt1 >= 0 else -1
    qadr0 = jnt_qposadr[jnt0] if jnt0 >= 0 else -1
    qadr1 = jnt_qposadr[jnt1] if jnt1 >= 0 else -1
    theta0 = (qpos_in[worldid, qadr0] - qpos0[q0_id, qadr0]) if qadr0 >= 0 else 0.0
    theta1 = (qpos_in[worldid, qadr1] - qpos0[q0_id, qadr1]) if qadr1 >= 0 else 0.0
    w0_tw = qvel_in[worldid, dof0] if dof0 >= 0 else 0.0
    w1_tw = qvel_in[worldid, dof1] if dof1 >= 0 else 0.0
    a0_tw = qacc_in[worldid, dof0] if dof0 >= 0 else 0.0
    a1_tw = qacc_in[worldid, dof1] if dof1 >= 0 else 0.0
    lam0_tw = lam[worldid, dof0] if dof0 >= 0 else 0.0
    lam1_tw = lam[worldid, dof1] if dof1 >= 0 else 0.0

    k1 = flex_bending[adr + 4]
    dk = flex_bending[adr + 5]
    k2 = k1 + dk
    kt = flex_bending[adr + 8]

    phi = float(0.0)
    # Torsional coupling velocity shift and metric (derivative._eff_rod_twist_shift /
    # _eff_mul_add_rod_twist / _eff_twist_solve / solver._add_rod_twist_metric_dense) apply
    # whenever flex_rod_has_twist[f], independent of eval_chain_ok. Using kt >= 0 gives the
    # inward right-hand derivative D_+ at the admitted boundary kt == 0.
    if flex_rod_has_twist[f] and kt >= 0.0 and (dof0 >= 0 or dof1 >= 0):
      phi -= (lam1_tw - lam0_tw) * (2.0 * kt) * h * (w1_tw - w0_tw)
      scale_f = h * h + h * d_pos
      if scale_f > 0.0:
        phi -= (lam1_tw - lam0_tw) * (2.0 * kt) * scale_f * (a1_tw - a0_tw)

    eval_ok = eval_chain_ok[worldid, f]
    ref_ok = ref_chain_ok[worldid, f]
    vbase = flex_vertadr[f]
    v0 = vbase + int(flex_bending[adr + 0])
    v1 = vbase + int(flex_bending[adr + 1])
    v2 = vbase + int(flex_bending[adr + 2])
    x0 = vert_pos[worldid, v0]
    x1 = vert_pos[worldid, v1]
    x2 = vert_pos[worldid, v2]
    xv0 = vert_vel[worldid, v0]
    xv1 = vert_vel[worldid, v1]
    xv2 = vert_vel[worldid, v2]
    xl0 = vert_lam[worldid, v0]
    xl1 = vert_lam[worldid, v1]
    xl2 = vert_lam[worldid, v2]
    xa0 = vert_acc[worldid, v0]
    xa1 = vert_acc[worldid, v1]
    xa2 = vert_acc[worldid, v2]

    if eval_ok or ref_ok:
      t0 = edge_t[worldid, e0_id]
      u0 = edge_u[worldid, e0_id]
      t1 = edge_t[worldid, e1_id]
      u1 = edge_u[worldid, e1_id]
      _ok_pt, u_trans, v_trans = support.rod_parallel_transport(t0, t1, u0)
      dpsi_raw = float(0.0)
      if _ok_pt:
        dpsi_raw = wp.atan2(wp.dot(u1, v_trans), wp.dot(u1, u_trans))

      # Cotangent of the unwrapped dpsi_h that forward._next_rod_twist writes to d_out.plastic.
      padr = flex_plasticadr[f]
      if adj_plastic_next and ref_ok and padr >= 0:
        psi_bar = adj_plastic_next[worldid, padr + 6 * nedge + h_idx]
        if psi_bar != 0.0:
          phi += psi_bar * dpsi_raw

    if not eval_ok:
      # When eval_rod_chains skips a chain (e.g. a 180-deg fold), passive._flex_rod_bending and
      # _flex_rod_mul fall back to the single-hinge rod_stencil on the remaining valid hinges.
      ok_fb, kb_fb, A0_fb, A1_fb = passive._rod_hinge(x0, x1, x2)
      if ok_fb:
        g_fb, Wk_fb, Wd_fb = _rod_hinge_weights_diff(kb_fb, flex_bending[adr + 4], flex_bending[adr + 6])
        u_vel_fb = A0_fb * (xv1 - xv0) + A1_fb * (xv2 - xv1)
        u_acc_fb = A0_fb * (xa1 - xa0) + A1_fb * (xa2 - xa1)
        u_lam_fb = A0_fb * (xl1 - xl0) + A1_fb * (xl2 - xl1)
        phi -= wp.dot(
          u_lam_fb,
          g_fb + (h * Wk_fb + d * Wd_fb) * u_vel_fb + (h * h * Wk_fb + h * d_pos * Wd_fb) * u_acc_fb,
        )
      phi_out[worldid, hingeid] = phi
      return

    dpsi_h = dpsi_raw + hinge_dpsi_shift[worldid, hingeid]

    _ok_kb, kb, A0, A1 = passive._rod_hinge(x0, x1, x2)
    e0_vec = x1 - x0
    e1_vec = x2 - x1
    l0 = wp.length(e0_vec)
    l1 = wp.length(e1_vec)

    v0_dir = wp.cross(t0, u0)
    v1_dir = wp.cross(t1, u1)
    om0_h = flex_rodhinge_om0_in[worldid, hingeid]
    w1_0 = om0_h[0]
    w2_0 = om0_h[1]

    c0 = wp.cos(theta0)
    s0 = wp.sin(theta0)
    m1_0 = c0 * u0 + s0 * v0_dir
    m2_0 = -s0 * u0 + c0 * v0_dir
    om0_0 = wp.dot(kb, u0)
    om0_1 = wp.dot(kb, v0_dir)
    w1_s0 = c0 * om0_0 + s0 * om0_1
    w2_s0 = -s0 * om0_0 + c0 * om0_1
    dw1_0 = w1_s0 - w1_0
    dw2_0 = w2_s0 - w2_0
    g0_h = k1 * dw1_0 * w2_s0 - k2 * dw2_0 * w1_s0
    kth0_h = _rod_ktheta_diff(k1, dk, w1_s0, w2_s0, w1_0, w2_0, dw2_0)

    c1 = wp.cos(theta1)
    s1 = wp.sin(theta1)
    m1_1 = c1 * u1 + s1 * v1_dir
    m2_1 = -s1 * u1 + c1 * v1_dir
    om1_0 = wp.dot(kb, u1)
    om1_1 = wp.dot(kb, v1_dir)
    w1_s1 = c1 * om1_0 + s1 * om1_1
    w2_s1 = -s1 * om1_0 + c1 * om1_1
    dw1_1 = w1_s1 - w1_0
    dw2_1 = w2_s1 - w2_0
    g1_h = k1 * dw1_1 * w2_s1 - k2 * dw2_1 * w1_s1
    kth1_h = _rod_ktheta_diff(k1, dk, w1_s1, w2_s1, w1_0, w2_0, dw2_1)

    dtheta = theta1 - theta0 + dpsi_h
    tau_h = 2.0 * kt * dtheta
    g0_h = g0_h - tau_h
    g1_h = g1_h + tau_h

    # Bending force, Rayleigh damping, velocity shift, and metric.
    g_kb = (k1 * dw1_0) * m1_0 + (k2 * dw2_0) * m2_0 + (k1 * dw1_1) * m1_1 + (k2 * dw2_1) * m2_1
    Wk_h = k1 * (wp.outer(m1_0, m1_0) + wp.outer(m1_1, m1_1)) + k2 * (wp.outer(m2_0, m2_0) + wp.outer(m2_1, m2_1))
    k1k2 = k1 * k2
    kd1 = float(0.0)
    if k1k2 > 0.0:
      kd1 = wp.sqrt(k1k2)
    Wd_iso = kd1 * (wp.outer(m1_0, m1_0) + wp.outer(m1_1, m1_1)) + k2 * (wp.outer(m2_0, m2_0) + wp.outer(m2_1, m2_1))
    r_kb2 = wp.dot(kb, kb)
    if r_kb2 < MJ_MINVAL * MJ_MINVAL:
      Wd_h = Wd_iso
    else:
      n_kb = wp.normalize(kb)
      Wd_h = wp.dot(n_kb, Wd_iso * n_kb) * wp.outer(n_kb, n_kb)

    u_vel = A0 * (xv1 - xv0) + A1 * (xv2 - xv1)
    u_acc = A0 * (xa1 - xa0) + A1 * (xa2 - xa1)
    u_lam = A0 * (xl1 - xl0) + A1 * (xl2 - xl1)
    phi -= wp.dot(u_lam, g_kb + (h * Wk_h + d * Wd_h) * u_vel + (h * h * Wk_h + h * d_pos * Wd_h) * u_acc)

    # Material-frame twist spring force (-grad) on twist DOFs.
    if dof0 >= 0:
      phi -= lam0_tw * g0_h
    if dof1 >= 0:
      phi -= lam1_tw * g1_h

    # Edge holonomy and parallel-transport vertex forces (ge0 on v0->v1, ge1 on v1->v2).
    ge0_h = (tau_h / (2.0 * l0)) * kb
    if edge_anchored[worldid, e0_id]:
      tp0 = edge_tp[worldid, e0_id]
      denom0 = l0 * (1.0 + wp.dot(tp0, t0))
      if denom0 >= MJ_MINVAL:
        ge0_h += (-g0_h / denom0) * wp.cross(tp0, t0)

    ge1_h = (tau_h / (2.0 * l1)) * kb
    if edge_anchored[worldid, e1_id]:
      tp1 = edge_tp[worldid, e1_id]
      denom1 = l1 * (1.0 + wp.dot(tp1, t1))
      if denom1 >= MJ_MINVAL:
        ge1_h += (-g1_h / denom1) * wp.cross(tp1, t1)

    phi += wp.dot(xl0 - xl1, ge0_h) + wp.dot(xl1 - xl2, ge1_h)

    # Twist-angle bending stiffness shift and metric (derivative._eff_rod_ktheta_stiff).
    # _rod_ktheta_diff returns exact 0, with the right-hand D_+ in dk, when dk == 0 and om0 == 0.
    if flex_rod_has_twist[f]:
      if dof0 >= 0:
        phi -= lam0_tw * h * kth0_h * (w0_tw + h * a0_tw)
      if dof1 >= 0:
        phi -= lam1_tw * h * kth1_h * (w1_tw + h * a1_tw)

    # Frame-indifferent torsional Rayleigh damper (passive._flex_rod_bending).
    if kt >= 0.0 and (jnt0 >= 0 or jnt1 >= 0):
      gamma_dot = (w1_tw - w0_tw) + wp.dot(kb, xv1 - xv0) / (2.0 * l0) + wp.dot(kb, xv2 - xv1) / (2.0 * l1)
      gamma_lam = (lam1_tw - lam0_tw) + wp.dot(kb, xl1 - xl0) / (2.0 * l0) + wp.dot(kb, xl2 - xl1) / (2.0 * l1)
      phi -= d * (2.0 * kt) * gamma_lam * gamma_dot

    # Vertex j_psi torsional metric term (passive._flex_rod_mul / derivative._eff_flex_rod_stiff).
    if kt >= 0.0 and (h * h + h * d_pos) > 0.0:
      wt_jpsi = (h * h + h * d_pos) * (2.0 * kt)
      jpsi_acc = wp.dot(kb, xa1 - xa0) / (2.0 * l0) + wp.dot(kb, xa2 - xa1) / (2.0 * l1)
      jpsi_lam = wp.dot(kb, xl1 - xl0) / (2.0 * l0) + wp.dot(kb, xl2 - xl1) / (2.0 * l1)
      phi -= wt_jpsi * jpsi_lam * jpsi_acc

    phi_out[worldid, hingeid] = phi

  return kernel


@wp.kernel(enable_backward=False)
def _flex1d_chain_director_vjp(
  # Model:
  flex_vertadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_rigid: wp.array[bool],
  flex_rod_is_chain: wp.array[bool],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_rodedge_vert: wp.array[wp.vec2i],
  # Data in:
  plastic_in: wp.array2d[float],
  xquat_in: wp.array2d[wp.quat],
  flex_rod_frame0_loc_in: wp.array3d[wp.vec3],
  flex_rod_frame0_ref_in: wp.array3d[wp.vec3],
  flex_rod_tail_loc_in: wp.array3d[wp.vec3],
  # In:
  edge_t: wp.array2d[wp.vec3],
  edge_u: wp.array2d[wp.vec3],
  edge_l: wp.array2d[float],
  edge_mode: wp.array2d[int],
  eval_chain_ok: wp.array2d[bool],
  ref_chain_ok: wp.array2d[bool],
  adj_edge_tp: wp.array2d[wp.vec3],
  adj_plastic_next: wp.array2d[float],
  # Out:
  adj_edge_t_out: wp.array2d[wp.vec3],
  adj_edge_u_out: wp.array2d[wp.vec3],
  adj_xpos_out: wp.array2d[wp.vec3],
  adj_plastic_out: wp.array2d[float],
):
  """Reverse sweep over DER chain edges from director and next plastic cotangents."""
  worldid, f = wp.tid()
  if flex_rigid[f] or not flex_rod_is_chain[f]:
    return
  eadr = flex_rod_edgeadr[f]
  nedge = flex_rod_edgenum[f]
  nhinge = nedge - 1
  if eadr < 0 or nhinge <= 0:
    return
  padr = flex_plasticadr[f]
  ref_ok = ref_chain_ok[worldid, f]
  eval_ok = eval_chain_ok[worldid, f]

  # When forward._next_rod_twist exited early, d_out.plastic == d.plastic unchanged.
  # Still run the reverse director sweep when eval_ok is True (e.g. plastic-less anisotropic chain).
  if not ref_ok:
    if padr >= 0 and adj_plastic_next and adj_plastic_out:
      size_f = 6 * nedge + nhinge
      for k in range(size_f):
        adj_plastic_out[worldid, padr + k] += adj_plastic_next[worldid, padr + k]
    if not eval_ok:
      return
  elif padr >= 0 and adj_plastic_next:
    for e in range(nedge):
      eid = eadr + e
      base = padr + 6 * e
      adj_edge_t_out[worldid, eid] += wp.vec3(
        adj_plastic_next[worldid, base + 0],
        adj_plastic_next[worldid, base + 1],
        adj_plastic_next[worldid, base + 2],
      )
      adj_edge_u_out[worldid, eid] += wp.vec3(
        adj_plastic_next[worldid, base + 3],
        adj_plastic_next[worldid, base + 4],
        adj_plastic_next[worldid, base + 5],
      )

  if not eval_ok and not (ref_ok and padr >= 0 and adj_plastic_next):
    return

  va = flex_vertadr[f]
  for rev in range(nedge):
    e = nedge - 1 - rev
    eid = eadr + e
    t_e = edge_t[worldid, eid]
    u_e = edge_u[worldid, eid]
    l_e = edge_l[worldid, eid]
    mode = edge_mode[worldid, eid]
    t_bar = adj_edge_t_out[worldid, eid]
    u_bar = adj_edge_u_out[worldid, eid]
    tp_bar = adj_edge_tp[worldid, eid]
    verts_e = flex_rodedge_vert[eid]

    if mode == 0:
      # Clamped static root or tail end: (tc, uc) does not depend on qpos.
      if e == 0:
        bodyid = flex_vertbodyid[va + verts_e[0]]
        R_body = math.quat_to_mat(xquat_in[worldid, bodyid])
        tc = R_body @ flex_rod_frame0_loc_in[worldid, f, 0]
        uc = R_body @ flex_rod_frame0_loc_in[worldid, f, 1]
      else:
        bodyid = flex_vertbodyid[va + verts_e[1]]
        R_body = math.quat_to_mat(xquat_in[worldid, bodyid])
        tc = R_body @ flex_rod_tail_loc_in[worldid, f, 0]
        uc = R_body @ flex_rod_tail_loc_in[worldid, f, 1]
      _tf_bar, tt_bar, _ui_bar = _adj_rod_pt(tc, t_e, uc, u_e, u_bar)
      t_bar += tt_bar
    elif mode == 1:
      # Anchored on d.plastic[padr + 6*e : +6].
      base = padr + 6 * e
      t_s = wp.vec3(plastic_in[worldid, base + 0], plastic_in[worldid, base + 1], plastic_in[worldid, base + 2])
      u_s = wp.vec3(plastic_in[worldid, base + 3], plastic_in[worldid, base + 4], plastic_in[worldid, base + 5])
      tf_bar, tt_bar, ui_bar = _adj_rod_pt(t_s, t_e, u_s, u_e, u_bar)
      t_bar += tt_bar
      if adj_plastic_out:
        ts_bar = tf_bar + tp_bar
        adj_plastic_out[worldid, base + 0] += ts_bar[0]
        adj_plastic_out[worldid, base + 1] += ts_bar[1]
        adj_plastic_out[worldid, base + 2] += ts_bar[2]
        adj_plastic_out[worldid, base + 3] += ui_bar[0]
        adj_plastic_out[worldid, base + 4] += ui_bar[1]
        adj_plastic_out[worldid, base + 5] += ui_bar[2]
    elif mode == 2:
      # Unanchored spatial transport from edge e - 1.
      t_prev = edge_t[worldid, eid - 1]
      u_prev = edge_u[worldid, eid - 1]
      tf_bar, tt_bar, ui_bar = _adj_rod_pt(t_prev, t_e, u_prev, u_e, u_bar)
      t_bar += tt_bar
      adj_edge_t_out[worldid, eid - 1] += tf_bar
      adj_edge_u_out[worldid, eid - 1] += ui_bar
    elif mode == 3:
      # Unanchored root transport from static qpos0 reference frame.
      t0_ref = flex_rod_frame0_ref_in[worldid, f, 0]
      u0_ref = flex_rod_frame0_ref_in[worldid, f, 1]
      _tf_bar, tt_bar, _ui_bar = _adj_rod_pt(t0_ref, t_e, u0_ref, u_e, u_bar)
      t_bar += tt_bar
    else:
      # Fallback math.orthogonals(t_e).
      t_bar += _adj_orthogonals_u(t_e, u_e, u_bar)

    de_bar = (t_bar - wp.dot(t_bar, t_e) * t_e) / l_e
    adj_xpos_out[worldid, va + verts_e[1]] += de_bar
    adj_xpos_out[worldid, va + verts_e[0]] -= de_bar


def twist_joints(m: Model) -> np.ndarray:
  """Return the twist hinge joint ids of DER chain edges, with repeats."""
  chains = np.flatnonzero(m.flex_rod_is_chain.numpy() & ~m.flex_rigid.numpy() & (m.flex_dim.numpy() == 1))
  nedge = np.maximum(m.flex_rod_edgenum.numpy()[chains], 0)
  local = np.arange(nedge.sum()) - np.repeat(np.cumsum(nedge) - nedge, nedge)
  jnt = m.flex_rodedge_jnt.numpy()[np.repeat(m.flex_rod_edgeadr.numpy()[chains], nedge) + local]
  return jnt[jnt >= 0]


def rod_reason(m: Model) -> str | None:
  """Check rod topology, twist joints, the plastic layout and flex_bending."""
  rod = m.flex_dim.numpy() == 1
  rigid = m.flex_rigid.numpy()
  is_chain = m.flex_rod_is_chain.numpy()
  plasticadr = m.flex_plasticadr.numpy()
  chains = np.flatnonzero(is_chain & ~rigid & rod)
  nedge = np.maximum(m.flex_rod_edgenum.numpy()[chains], 0)
  size = np.where(plasticadr[chains] >= 0, 6 * nedge + np.maximum(nedge - 1, 0), 0)
  checks = (
    (np.any(rod & (m.flex_stiffnessadr.numpy() >= 0)), "1D flexes with stretch stiffness"),
    (np.any(~is_chain & (plasticadr >= 0)), "plasticity on flexes other than 1D DER chains"),
    (np.any(rod & ~rigid & m.flex_rod_has_twist.numpy() & ~is_chain), "1D rod twist outside an open DER chain"),
    (np.any(m.jnt_plasticadr.numpy() >= 0), "joint plasticity"),
    (m.nplastic != int(np.sum(size)), "plasticity other than 1D DER chain reference frames"),
  )
  for unsupported_flag, reason in checks:
    if unsupported_flag:
      return reason

  if chains.size:
    order = np.argsort(plasticadr[chains], kind="stable")
    start, stop = plasticadr[chains][order], (plasticadr[chains] + size)[order]
    if np.any(stop > m.nplastic) or np.any((start[1:] < stop[:-1]) & (size[order][1:] > 0)):
      return "1D DER chains with an overlapping plastic layout"

  jnt = twist_joints(m)
  if np.unique(jnt).size != jnt.size:
    return "1D rod twist joints shared between chain edges"
  if jnt.size:
    body = m.jnt_bodyid.numpy()[jnt]
    twist_body = np.zeros(m.nbody, dtype=bool)
    twist_body[body] = True
    weldid = m.body_weldid.numpy()
    # The twist body must spin about an axis through its own center of mass.
    if (
      np.any(m.jnt_type.numpy()[jnt] != JointType.HINGE)
      or np.any(m.body_dofnum.numpy()[body] != 1)
      or np.any(m.dof_parentid.numpy()[m.jnt_dofadr.numpy()[jnt]] != -1)
      or np.any(m.body_parentid.numpy()[body] != 0)
      or np.any(m.body_rootid.numpy()[body] != body)
      or np.any(m.jnt_pos.numpy()[:, jnt] != 0.0)
      or np.any(m.body_ipos.numpy()[:, body] != 0.0)
    ):
      return "1D rod twist joints that are not centered hinges of a body attached to the world"
    if np.any(twist_body[weldid] & ~twist_body):
      return "bodies welded to a 1D rod twist body"

  if m.nflexrodhinge == 0:
    return None
  bending = m.flex_bending.numpy().astype(np.float64)
  flexid, adr = m.flex_rodhinge_map.numpy().T
  keep = ~rigid[flexid]
  flexid, adr = flexid[keep], adr[keep]
  local = np.flatnonzero(keep) - m.flex_rod_hingeadr.numpy()[flexid]
  bendingadr = m.flex_bendingadr.numpy()[flexid]
  if np.any(bendingadr < 0) or np.any(adr < 0) or np.any(adr + ROD_HINGE_SIZE > bending.size):
    return "1D rods with a flex_bending record outside the array"
  record = bending[adr[:, None] + np.arange(ROD_HINGE_SIZE)]
  header = bending[bendingadr]
  if not (np.all(np.isfinite(record)) and np.all(np.isfinite(header))):
    return "1D rods with non-finite flex_bending"

  chain = is_chain[flexid]
  vert, v3 = record[:, :3], record[:, 3]
  nvert = m.flex_vertnum.numpy()[flexid]
  pair = ~chain & (v3 != -1.0)
  structure = header != np.bincount(flexid, minlength=m.nflex)[flexid]
  structure |= np.any((vert != np.floor(vert)) | (vert < 0.0) | (vert >= nvert[:, None]), axis=1)
  structure |= pair & ((v3 != np.floor(v3)) | (v3 < 0.0) | (v3 >= nvert))
  # Hinges follow edited indices, but derivative._eff_flex_rod_stiff drops metric blocks outside
  # the compiled efm_K pattern, which the backward still differentiates:
  stencil = np.concatenate([vert, np.where(pair, v3, -1.0)[:, None]], axis=1)
  stencil = np.where(structure[:, None], -1, stencil).astype(int)
  body = m.body_weldid.numpy()[m.flex_vertbodyid.numpy()[m.flex_vertadr.numpy()[flexid][:, None] + np.maximum(stencil, 0)]]
  dof = np.where((stencil >= 0) & (m.body_dofnum.numpy()[body] == 3), m.body_dofadr.numpy()[body], -1)
  rownnz, rowadr = m.efm_K_rownnz.numpy(), m.efm_K_rowadr.numpy()
  start = np.repeat(np.cumsum(rownnz) - rownnz, rownnz)
  entry = np.repeat(rowadr, rownnz) + np.arange(start.size) - start
  pattern = np.repeat(np.arange(rownnz.size), rownnz) * m.nv + m.efm_K_colind.numpy()[entry]
  # The 3x3 block of a vertex pair has rows dof_i + r and starts at column dof_j:
  row, col = dof[:, :, None, None] + np.arange(3), dof[:, None, :, None]
  needed = (dof[:, :, None, None] >= 0) & (col >= 0)
  structure |= np.any(needed & ~np.isin(row * m.nv + col, pattern), axis=(1, 2, 3))
  meta = np.zeros(flexid.size, dtype=bool)
  if np.any(chain):
    edge = (m.flex_rod_edgeadr.numpy()[flexid] + local)[chain]
    # A chain hinge joins two consecutive edges; a mismatch also catches an edited v3.
    last = np.minimum(edge + 1, m.nflexrodedge - 1)
    edgevert = m.flex_rodedge_vert.numpy()
    expected = np.concatenate([edgevert[edge], edgevert[last][:, 1:], np.full((edge.size, 1), -1)], axis=1)
    structure[chain] |= (edge + 1 >= m.nflexrodedge) | np.any(record[chain, :4] != expected, axis=1)
    twist = m.flex_rodedge_jnt.numpy()[last]
    meta[chain] = record[chain, 7] != np.where(twist >= 0, twist, -1)
    # Slot 9 switches the box section on and carries its half-width in the first record.
    box = m.flex_rod_is_box.numpy()[flexid][chain]
    half = m.flex_rod_box_size.numpy()[flexid][chain, 1].astype(np.float64)
    slot9 = record[chain, 9]
    first = local[chain] == 0
    meta[chain] |= ~box & (slot9 != 0.0)
    meta[chain] |= box & first & ((slot9 == 0.0) | (np.abs(np.abs(slot9) - half) > _BOX_SIZE_TOL * np.maximum(1.0, half)))
  single = ~chain & ~pair
  open_single = single & (m.flex_rod_edgenum.numpy()[flexid] > 0)
  meta |= open_single & ((record[:, 5] != 0.0) | (record[:, 7] != -1.0) | (record[:, 9] != 0.0))

  k1, k2 = record[:, 4], record[:, 4] + record[:, 5]
  checks = (
    (np.any(structure), "1D rods with an edited flex_bending hinge count or vertex index"),
    (np.any(meta), "1D rods with an edited flex_bending twist joint or box section slot"),
    (
      np.any(chain & ((k1 <= 0.0) | (k2 <= 0.0))),
      "1D DER chains with non-positive bending stiffness (k1 <= 0 or k1 + dk <= 0)",
    ),
    (np.any(chain & (record[:, 8] < 0.0)), "1D DER chains with negative torsional stiffness (kt < 0)"),
    (
      np.any((chain | single) & (record[:, 6] < 0.0))
      or np.any(single & (k1 < 0.0))
      or np.any(pair & np.any(record[:, 4:8] < 0.0, axis=1)),
      "1D rods with negative bending stiffness or rest curvature",
    ),
  )
  for unsupported_flag, reason in checks:
    if unsupported_flag:
      return reason
  return None


@event_scope
def rod_backward(
  m: Model,
  d_out: Data,
  d_bwd: Data,
  bc: BackwardContext,
  xvel: wp.array,
  xlam: wp.array,
  xacc: wp.array,
  adj_xpos: wp.array,
  adj_xvel: wp.array,
):
  """Contract rod bending and twist forces with the implicit multiplier.

  Accumulates the vertex derivatives of phi = -lam' * g into adj_xpos and adj_xvel, the twist
  joint derivatives into bc.adj_qpos and bc.adj_qvel, and the gradients of flex_bending and
  flex_damping. For DER chains it also maps the d_out.plastic gradient to vertices and to
  d_bwd.plastic, the plastic state the step started from, and consumes it.
  """
  nworld = d_bwd.nworld
  det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  hinge_shape = (nworld, m.nflexrodhinge)
  phi = wp.empty(hinge_shape, dtype=float, requires_grad=False)
  adj_phi = wp.ones_like(phi, requires_grad=False)

  # Each kernel skips the hinges of the other rod type.
  wp.launch(
    _flex1d_centerline_phi(det_atomics),
    dim=hinge_shape,
    inputs=[
      m.opt.timestep,
      m.flex_vertadr,
      m.flex_bending,
      m.flex_damping,
      m.flex_rigid,
      m.flex_rodhinge_map,
      m.flex_rod_is_chain,
      d_bwd.flexvert_xpos,
      xvel,
      xlam,
      xacc,
    ],
    outputs=[phi],
    adj_inputs=[None, None, m.flex_bending.grad, m.flex_damping.grad, None, None, None, adj_xpos, adj_xvel, None, None],
    adj_outputs=[adj_phi],
    adjoint=True,
  )
  if m.nflexrodedge == 0:
    return

  # Replay the director propagation of support.rod_chain_edge_director once per chain.
  edge_shape = (nworld, m.nflexrodedge)
  edge_t = wp.zeros(edge_shape, dtype=wp.vec3, requires_grad=False)
  edge_u = wp.zeros(edge_shape, dtype=wp.vec3, requires_grad=False)
  edge_tp = wp.zeros(edge_shape, dtype=wp.vec3, requires_grad=False)
  edge_l = wp.zeros(edge_shape, dtype=float, requires_grad=False)
  edge_mode = wp.zeros(edge_shape, dtype=int)
  edge_anchored = wp.zeros(edge_shape, dtype=bool)
  eval_chain_ok = wp.zeros((nworld, m.nflex), dtype=bool)
  ref_chain_ok = wp.zeros((nworld, m.nflex), dtype=bool)
  hinge_dpsi_shift = wp.zeros(hinge_shape, dtype=float, requires_grad=False)
  wp.launch(
    _flex1d_chain_replay,
    dim=(nworld, m.nflex),
    inputs=[
      m.flex_vertadr,
      m.flex_bendingadr,
      m.flex_plasticadr,
      m.flex_vertbodyid,
      m.flex_rigid,
      m.flex_rod_is_chain,
      m.flex_rod_root_clamped,
      m.flex_rod_tail_clamped,
      m.flex_rod_hingeadr,
      m.flex_rod_edgeadr,
      m.flex_rod_edgenum,
      m.flex_rodedge_vert,
      d_bwd.plastic,
      d_bwd.xquat,
      d_bwd.flexvert_xpos,
      d_bwd.flex_rod_ref_ok,
      d_bwd.flex_rod_frame0_loc,
      d_bwd.flex_rod_frame0_ref,
      d_bwd.flex_rod_tail_loc,
    ],
    outputs=[edge_t, edge_u, edge_tp, edge_l, edge_mode, edge_anchored, eval_chain_ok, ref_chain_ok, hinge_dpsi_shift],
  )

  adj_edge_t = wp.zeros(edge_shape, dtype=wp.vec3, requires_grad=False)
  adj_edge_u = wp.zeros(edge_shape, dtype=wp.vec3, requires_grad=False)
  adj_edge_tp = wp.zeros(edge_shape, dtype=wp.vec3, requires_grad=False)
  # Frozen inputs must not alias an array whose gradient Warp would pick up implicitly.
  qacc = wp.clone(d_bwd.qacc, requires_grad=False)
  # None without plastic frames:
  adj_plastic_next = d_out.plastic.grad
  wp.launch(
    _flex1d_chain_phi(det_atomics),
    dim=hinge_shape,
    inputs=[
      m.opt.timestep,
      m.qpos0,
      m.jnt_qposadr,
      m.jnt_dofadr,
      m.flex_vertadr,
      m.flex_plasticadr,
      m.flex_bending,
      m.flex_damping,
      m.flex_rigid,
      m.flex_rodhinge_map,
      m.flex_rod_is_chain,
      m.flex_rod_has_twist,
      m.flex_rod_hingeadr,
      m.flex_rod_edgeadr,
      m.flex_rod_edgenum,
      m.flex_rodedge_jnt,
      d_bwd.qpos,
      d_bwd.qvel,
      qacc,
      d_bwd.flex_rodhinge_om0,
      bc.lam,
      d_bwd.flexvert_xpos,
      xvel,
      xlam,
      xacc,
      edge_t,
      edge_u,
      edge_tp,
      edge_anchored,
      eval_chain_ok,
      ref_chain_ok,
      hinge_dpsi_shift,
      adj_plastic_next,
    ],
    outputs=[phi],
    adj_inputs=[
      *[None] * 6,
      m.flex_bending.grad,
      m.flex_damping.grad,
      *[None] * 8,
      bc.adj_qpos,
      bc.adj_qvel,
      None,
      None,
      None,
      adj_xpos,
      adj_xvel,
      None,
      None,
      adj_edge_t,
      adj_edge_u,
      adj_edge_tp,
      *[None] * 5,
    ],
    adj_outputs=[adj_phi],
    adjoint=True,
  )

  wp.launch(
    _flex1d_chain_director_vjp,
    dim=(nworld, m.nflex),
    inputs=[
      m.flex_vertadr,
      m.flex_plasticadr,
      m.flex_vertbodyid,
      m.flex_rigid,
      m.flex_rod_is_chain,
      m.flex_rod_edgeadr,
      m.flex_rod_edgenum,
      m.flex_rodedge_vert,
      d_bwd.plastic,
      d_bwd.xquat,
      d_bwd.flex_rod_frame0_loc,
      d_bwd.flex_rod_frame0_ref,
      d_bwd.flex_rod_tail_loc,
      edge_t,
      edge_u,
      edge_l,
      edge_mode,
      eval_chain_ok,
      ref_chain_ok,
      adj_edge_tp,
      adj_plastic_next,
    ],
    outputs=[adj_edge_t, adj_edge_u, adj_xpos, d_bwd.plastic.grad],
  )
  if adj_plastic_next is not None:
    adj_plastic_next.zero_()
