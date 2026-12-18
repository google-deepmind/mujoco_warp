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
"""Analytic backward for the discrete step on stock 1D and 3D flexes and flex edge equalities.

The discrete step solves, per world,

  A(q) * a - b(q, v) - J(q)' * f(q, v, a) = 0,  v+ = v + h * a,  q+ = q + h * v+

with the effective metric A = M + h^2 * K(q) + h * max(0, d) * D(q), where d is flex_damping,
K and D are the stretch Hessian of passive.flex_hessian and the bending and twist weights of 1D
rods, and J' * f are the regularized flex edge equality forces. backward/forward.py reverses the
integrator and solves H * lam = adj_a; flex_backward then contracts lam with the parameter and
state derivatives of b - A * a + J' * f by differentiating one scalar per element, per rod hinge
(backward/flex_rod.py) and per active edge equality.

Every moving DOF must belong to a rooted 3-slider body or to the twist hinge body of a 1D rod, so
the mass matrix, gravity and vertex Jacobians do not depend on qpos.

Notes:
  - H is not the force Jacobian: the default law clamps the tension in H only, and stable
    Neo-Hookean (SNH) elements project H to the PSD cone. The reverse differentiates the branch
    the forward takes and returns a one-sided derivative on a boundary; at flex_damping == 0
    that is the right-hand derivative.
  - The SNH projection is differentiated through its analytic eigensystem, which requires an
    isotropic element metric, flexedge_length0 equal to a uniform scale of the flex_vert0 /
    flex_size rest edges, and flex_stiffness[..., 23] == 1 / det(rest0, rest1, rest2).
    step_supported rejects other SNH models; flexedge_length0 is freely differentiable per edge
    on default-law flexes and edge equalities.
  - Accuracy follows the forward: float32 with iterative solves stopped at their tolerances.
  - diff skips step_supported during CUDA graph capture.
"""

import dataclasses

import numpy as np
import warp as wp

from mujoco_warp._src import constraint
from mujoco_warp._src import derivative
from mujoco_warp._src import passive
from mujoco_warp._src import smooth
from mujoco_warp._src import solver
from mujoco_warp._src.backward import flex_rod
from mujoco_warp._src.backward.types import BackwardContext
from mujoco_warp._src.types import FLEX_STIFFNESS_3D
from mujoco_warp._src.types import MJ_MAXIMP
from mujoco_warp._src.types import MJ_MINVAL
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import EqType
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.types import SolverType
from mujoco_warp._src.types import mat43
from mujoco_warp._src.types import mat63
from mujoco_warp._src.types import mat66
from mujoco_warp._src.types import vec5
from mujoco_warp._src.types import vec6
from mujoco_warp._src.types import vec9
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

# The element kernels differentiate through @wp.funcs defined here and in passive.
wp.set_module_options({"enable_backward": True})

# eff_solve stops at a relative residual of 1e-5. One refinement pass reaches the float32 floor.
_SOLVE_REFINEMENTS = 1
# Minimum relative residual tolerance for adjoint PCG convergence checks (above float32 noise).
_PCG_CONV_TOL_FLOOR = 1.0e-4
# Eigen-directions of an element Hessian: three stretch modes and three symmetric and skew pairs.
_SNH_MODES = 9
# Relative tolerances of the SNH gate, above the float32 noise of compiled flex_stiffness,
# flex_vert0 and flexedge_length0: residual of the isotropic fit of the element metric, residual of
# squared rest lengths against a uniform scale of the rest edges, and
# |k23 * det(rest0, rest1, rest2) - 1|.
_SNH_ISOTROPY_TOL = 1.0e-4
_SNH_LENGTH0_TOL = 1.0e-4
_SNH_VOLUME_TOL = 1.0e-4

STEP_MODEL_FIELDS = ("flex_stiffness", "flex_bending", "flex_damping", "flexedge_length0", "eq_solref", "eq_solimp")


@wp.func
def _edges(v: mat43) -> mat63:
  """Edge differences of per-vertex vectors, in passive.stretch_edge_endpoints(3) order."""
  return wp.matrix_from_rows(v[0] - v[1], v[1] - v[2], v[2] - v[0], v[2] - v[3], v[0] - v[3], v[1] - v[3])


@wp.func
def _edge_dot(a: mat63, b: mat63) -> vec6:
  return vec6(
    wp.dot(a[0], b[0]), wp.dot(a[1], b[1]), wp.dot(a[2], b[2]), wp.dot(a[3], b[3]), wp.dot(a[4], b[4]), wp.dot(a[5], b[5])
  )


@wp.func
def _metric6(
  # Model:
  flex_stiffness: wp.array[float],
  # In:
  stiffness_adr: int,
) -> mat66:
  """Edge metric of passive.stretch_metric, unpacked without loops so the reverse is exact."""
  k00 = flex_stiffness[stiffness_adr]
  k01 = flex_stiffness[stiffness_adr + 1]
  k02 = flex_stiffness[stiffness_adr + 2]
  k03 = flex_stiffness[stiffness_adr + 3]
  k04 = flex_stiffness[stiffness_adr + 4]
  k05 = flex_stiffness[stiffness_adr + 5]
  k11 = flex_stiffness[stiffness_adr + 6]
  k12 = flex_stiffness[stiffness_adr + 7]
  k13 = flex_stiffness[stiffness_adr + 8]
  k14 = flex_stiffness[stiffness_adr + 9]
  k15 = flex_stiffness[stiffness_adr + 10]
  k22 = flex_stiffness[stiffness_adr + 11]
  k23 = flex_stiffness[stiffness_adr + 12]
  k24 = flex_stiffness[stiffness_adr + 13]
  k25 = flex_stiffness[stiffness_adr + 14]
  k33 = flex_stiffness[stiffness_adr + 15]
  k34 = flex_stiffness[stiffness_adr + 16]
  k35 = flex_stiffness[stiffness_adr + 17]
  k44 = flex_stiffness[stiffness_adr + 18]
  k45 = flex_stiffness[stiffness_adr + 19]
  k55 = flex_stiffness[stiffness_adr + 20]
  return mat66(
    k00, k01, k02, k03, k04, k05,
    k01, k11, k12, k13, k14, k15,
    k02, k12, k22, k23, k24, k25,
    k03, k13, k23, k33, k34, k35,
    k04, k14, k24, k34, k44, k45,
    k05, k15, k25, k35, k45, k55,
  )  # fmt: skip


@wp.func
def _det3(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> float:
  return wp.dot(a, wp.cross(b, c))


@wp.func
def _snh_cubic_jvp(s: vec6, w: vec6, gamma: float) -> vec6:
  """Derivative of passive._snh_cubic along w, the column action of passive._snh_cubic_metric."""
  a = s[0]
  b = s[2]
  c = s[4]
  d = 0.5 * (s[0] + s[2] - s[1])
  e = 0.5 * (s[0] + s[4] - s[5])
  f = 0.5 * (s[2] + s[4] - s[3])
  h0 = w[0]
  h1 = w[2]
  h2 = w[4]
  h3 = 0.5 * (w[0] + w[2] - w[1])
  h4 = 0.5 * (w[0] + w[4] - w[5])
  h5 = 0.5 * (w[2] + w[4] - w[3])
  dc0 = h1 * c + b * h2 - 2.0 * f * h5
  dc1 = h0 * c + a * h2 - 2.0 * e * h4
  dc2 = h0 * b + a * h1 - 2.0 * d * h3
  dc3 = h4 * f + e * h5 - h2 * d - c * h3
  dc4 = h3 * f + d * h5 - h1 * e - b * h4
  dc5 = h3 * e + d * h4 - h0 * f - a * h5
  scale = 2.0 * gamma
  return vec6(
    scale * (dc0 + dc3 + dc4),
    -scale * dc3,
    scale * (dc1 + dc3 + dc5),
    -scale * dc5,
    scale * (dc2 + dc4 + dc5),
    -scale * dc4,
  )


@wp.func
def _snh_tension(metric: mat66, s: vec6, gamma: float) -> vec6:
  return passive._snh_cubic(metric * s, s, gamma)


@wp.func
def _snh_metric_mul(metric: mat66, s: vec6, gamma: float, w: vec6) -> vec6:
  """Applies d(tension)/d(elongation), the edge metric plus the cubic term."""
  return metric * w + _snh_cubic_jvp(s, w, gamma)


@wp.func
def _vol_d1(g: mat63, da: mat63) -> float:
  """First directional derivative of det(x1 - x0, x2 - x0, x3 - x0)."""
  a = -g[0]
  b = g[2]
  c = -g[4]
  return _det3(-da[0], b, c) + _det3(a, da[2], c) + _det3(a, b, -da[4])


@wp.func
def _vol_d2(g: mat63, da: mat63, db: mat63) -> float:
  """Second directional derivative of det(x1 - x0, x2 - x0, x3 - x0)."""
  a = -g[0]
  b = g[2]
  c = -g[4]
  aa = -da[0]
  ba = da[2]
  ca = -da[4]
  ab = -db[0]
  bb = db[2]
  cb = -db[4]
  return _det3(aa, bb, c) + _det3(aa, b, cb) + _det3(ab, ba, c) + _det3(a, ba, cb) + _det3(ab, b, ca) + _det3(a, bb, ca)


@wp.func
def _snh_energy_d2(metric: mat66, gamma: float, k22: float, k23: float, g: mat63, s: vec6, da: mat63, db: mat63) -> float:
  """Second directional derivative of the SNH energy, i.e. minus the spring force Jacobian."""
  tension = _snh_tension(metric, s, gamma)
  ga = _edge_dot(g, da)
  gb = _edge_dot(g, db)
  val = 2.0 * wp.dot(ga, _snh_metric_mul(metric, s, gamma, gb)) + wp.dot(tension, _edge_dot(da, db))
  volume = k23 * _det3(-g[0], g[2], -g[4])
  dva = k23 * _vol_d1(g, da)
  dvb = k23 * _vol_d1(g, db)
  return val + 2.0 * k22 * (dva * dvb + (volume - 1.0) * k23 * _vol_d2(g, da, db))


@wp.func
def _snh_spectrum(
  metric: mat66, gamma: float, k22: float, s: vec6, sigma: wp.vec3, r: mat63
) -> tuple[wp.mat33, wp.vec3, wp.vec3]:
  """Unclamped stretch block and twist/flip eigenvalues of passive.snh_project.

  r holds the rest edges in the frame of the right singular vectors.
  """
  tension = _snh_tension(metric, s, gamma)
  sq0 = wp.cw_mul(r[:, 0], r[:, 0])
  sq1 = wp.cw_mul(r[:, 1], r[:, 1])
  sq2 = wp.cw_mul(r[:, 2], r[:, 2])
  prod0 = _snh_metric_mul(metric, s, gamma, sq0)
  prod1 = _snh_metric_mul(metric, s, gamma, sq1)
  prod2 = _snh_metric_mul(metric, s, gamma, sq2)
  geo = wp.vec3(wp.dot(tension, sq0), wp.dot(tension, sq1), wp.dot(tension, sq2))

  volume_stiffness = 2.0 * k22
  pressure = volume_stiffness * (sigma[0] * sigma[1] * sigma[2] - 1.0)
  cof = wp.vec3(sigma[1] * sigma[2], sigma[0] * sigma[2], sigma[0] * sigma[1])

  a00 = 2.0 * sigma[0] * sigma[0] * wp.dot(sq0, prod0) + volume_stiffness * cof[0] * cof[0] + geo[0]
  a11 = 2.0 * sigma[1] * sigma[1] * wp.dot(sq1, prod1) + volume_stiffness * cof[1] * cof[1] + geo[1]
  a22 = 2.0 * sigma[2] * sigma[2] * wp.dot(sq2, prod2) + volume_stiffness * cof[2] * cof[2] + geo[2]
  a01 = 2.0 * sigma[0] * sigma[1] * wp.dot(sq0, prod1) + volume_stiffness * cof[0] * cof[1] + pressure * sigma[2]
  a02 = 2.0 * sigma[0] * sigma[2] * wp.dot(sq0, prod2) + volume_stiffness * cof[0] * cof[2] + pressure * sigma[1]
  a12 = 2.0 * sigma[1] * sigma[2] * wp.dot(sq1, prod2) + volume_stiffness * cof[1] * cof[2] + pressure * sigma[0]
  stretch = wp.mat33(a00, a01, a02, a01, a11, a12, a02, a12, a22)

  dir01 = wp.cw_mul(r[:, 0], r[:, 1])
  dir02 = wp.cw_mul(r[:, 0], r[:, 2])
  dir12 = wp.cw_mul(r[:, 1], r[:, 2])
  mat01 = wp.dot(dir01, _snh_metric_mul(metric, s, gamma, dir01))
  mat02 = wp.dot(dir02, _snh_metric_mul(metric, s, gamma, dir02))
  mat12 = wp.dot(dir12, _snh_metric_mul(metric, s, gamma, dir12))
  geo01 = 0.5 * (geo[0] + geo[1])
  geo02 = 0.5 * (geo[0] + geo[2])
  geo12 = 0.5 * (geo[1] + geo[2])
  sum01 = sigma[0] + sigma[1]
  sum02 = sigma[0] + sigma[2]
  sum12 = sigma[1] + sigma[2]
  dif01 = sigma[0] - sigma[1]
  dif02 = sigma[0] - sigma[2]
  dif12 = sigma[1] - sigma[2]
  symmetric = wp.vec3(
    sum01 * sum01 * mat01 + geo01 - pressure * sigma[2],
    sum02 * sum02 * mat02 + geo02 - pressure * sigma[1],
    sum12 * sum12 * mat12 + geo12 - pressure * sigma[0],
  )
  skew = wp.vec3(
    dif01 * dif01 * mat01 + geo01 + pressure * sigma[2],
    dif02 * dif02 * mat02 + geo02 + pressure * sigma[1],
    dif12 * dif12 * mat12 + geo12 + pressure * sigma[0],
  )
  return stretch, symmetric, skew


@wp.func
def _snh_projected_form(stretch: wp.mat33, symmetric: wp.vec3, skew: wp.vec3, a: wp.mat33, b: wp.mat33) -> float:
  """Bilinear form of passive.snh_projected_block summed over an element.

  a and b are the two vertex fields mapped to deformation gradient increments and rotated to the
  singular frame, U' * (sum_i a_i * grad_i') * V.
  """
  val = wp.dot(wp.vec3(a[0, 0], a[1, 1], a[2, 2]), stretch * wp.vec3(b[0, 0], b[1, 1], b[2, 2]))
  val += 0.5 * symmetric[0] * (a[0, 1] + a[1, 0]) * (b[0, 1] + b[1, 0])
  val += 0.5 * symmetric[1] * (a[0, 2] + a[2, 0]) * (b[0, 2] + b[2, 0])
  val += 0.5 * symmetric[2] * (a[1, 2] + a[2, 1]) * (b[1, 2] + b[2, 1])
  val += 0.5 * skew[0] * (a[0, 1] - a[1, 0]) * (b[0, 1] - b[1, 0])
  val += 0.5 * skew[1] * (a[0, 2] - a[2, 0]) * (b[0, 2] - b[2, 0])
  val += 0.5 * skew[2] * (a[1, 2] - a[2, 1]) * (b[1, 2] - b[2, 1])
  return val


@wp.func
def _grad_increment(e: mat63, grad0: wp.vec3, grad1: wp.vec3, grad2: wp.vec3) -> wp.mat33:
  """Deformation gradient increment of a vertex field given its edge differences."""
  return -wp.outer(e[0], grad0) + wp.outer(e[2], grad1) - wp.outer(e[4], grad2)


@wp.func
def _clamp_gap(a: float, b: float) -> float:
  """One minus the divided difference of max(0, x) between eigenvalues a and b."""
  if a >= 0.0 and b >= 0.0:
    return 0.0
  if a < 0.0 and b < 0.0:
    return 1.0
  hi = wp.max(a, b)
  lo = wp.min(a, b)
  return -lo / (hi - lo)


@wp.func
def _psd_clamp(A: wp.mat33) -> wp.mat33:
  """PSD projection of the stretch block, as in passive.snh_project."""
  if passive._snh_positive3(A):
    return A
  eig, Q = passive._snh_eigen3(A)
  D = wp.mat33(wp.max(eig[0], 0.0), 0.0, 0.0, 0.0, wp.max(eig[1], 0.0), 0.0, 0.0, 0.0, wp.max(eig[2], 0.0))
  return Q * D * wp.transpose(Q)


@wp.func_grad(_psd_clamp)
def _adj_psd_clamp(A: wp.mat33, ret_bar: wp.mat33):
  # Daleckii-Krein: the reverse of a spectral function scales the eigenbasis cotangent by divided
  # differences, which stay bounded at repeated eigenvalues.
  if passive._snh_positive3(A):
    wp.adjoint[A] += ret_bar
    return
  eig, Q = passive._snh_eigen3(A)
  M = wp.transpose(Q) * ret_bar * Q
  for i in range(3):
    for j in range(3):
      M[i, j] = M[i, j] * (1.0 - _clamp_gap(eig[i], eig[j]))
  wp.adjoint[A] += Q * M * wp.transpose(Q)


@wp.func
def _svd_frozen(F: wp.mat33) -> tuple[wp.mat33, wp.vec3, wp.mat33]:
  U, sigma, V = passive._snh_svd(F)
  return U, sigma, V


@wp.func_grad(_svd_frozen)
def _adj_svd_frozen(F: wp.mat33, u_bar: wp.mat33, sigma_bar: wp.vec3, v_bar: wp.mat33):
  # Held fixed: the element kernel treats the singular frame as data.
  wp.adjoint[F] += wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.func
def _eigen_frozen(A: wp.mat33) -> tuple[wp.vec3, wp.mat33]:
  eig, Q = passive._snh_eigen3(A)
  return eig, Q


@wp.func_grad(_eigen_frozen)
def _adj_eigen_frozen(A: wp.mat33, eig_bar: wp.vec3, q_bar: wp.mat33):
  # Held fixed: only used to weight frozen directions.
  wp.adjoint[A] += wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.func
def _mode(Q: wp.mat33, m: int) -> wp.mat33:
  """Unit eigen-direction m of the element Hessian in the singular frame.

  Modes 0-2 are the stretch block eigenvectors, 3-5 the symmetric and 6-8 the skew pair modes.
  """
  h = 0.7071067811865476
  if m < 3:
    return wp.mat33(Q[0, m], 0.0, 0.0, 0.0, Q[1, m], 0.0, 0.0, 0.0, Q[2, m])
  if m == 3:
    return wp.mat33(0.0, h, 0.0, h, 0.0, 0.0, 0.0, 0.0, 0.0)
  if m == 4:
    return wp.mat33(0.0, 0.0, h, 0.0, 0.0, 0.0, h, 0.0, 0.0)
  if m == 5:
    return wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, h, 0.0, h, 0.0)
  if m == 6:
    return wp.mat33(0.0, h, 0.0, -h, 0.0, 0.0, 0.0, 0.0, 0.0)
  if m == 7:
    return wp.mat33(0.0, 0.0, h, 0.0, 0.0, 0.0, -h, 0.0, 0.0)
  return wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, h, 0.0, -h, 0.0)


@wp.func
def _mode_coefficients(Q: wp.mat33, a: wp.mat33) -> vec9:
  return vec9(
    wp.ddot(_mode(Q, 0), a),
    wp.ddot(_mode(Q, 1), a),
    wp.ddot(_mode(Q, 2), a),
    wp.ddot(_mode(Q, 3), a),
    wp.ddot(_mode(Q, 4), a),
    wp.ddot(_mode(Q, 5), a),
    wp.ddot(_mode(Q, 6), a),
    wp.ddot(_mode(Q, 7), a),
    wp.ddot(_mode(Q, 8), a),
  )


@wp.func
def _spectrum_frozen(
  metric: mat66, gamma: float, k22: float, s: vec6, sigma: wp.vec3, r: mat63
) -> tuple[wp.mat33, wp.vec3, wp.vec3]:
  stretch, symmetric, skew = _snh_spectrum(metric, gamma, k22, s, sigma, r)
  return stretch, symmetric, skew


@wp.func_grad(_spectrum_frozen)
def _adj_spectrum_frozen(
  metric: mat66,
  gamma: float,
  k22: float,
  s: vec6,
  sigma: wp.vec3,
  r: mat63,
  stretch_bar: wp.mat33,
  symmetric_bar: wp.vec3,
  skew_bar: wp.vec3,
):
  # Held fixed: only used to weight frozen directions.
  wp.adjoint[sigma] += wp.vec3(0.0, 0.0, 0.0)


@wp.func
def _clamp_directions(Q: wp.mat33, eig: vec9, alpha: vec9, beta: vec9, m: int, nmode: int) -> tuple[wp.mat33, wp.mat33]:
  """Frozen directions paired with clamped mode m in the Daleckii-Krein sum."""
  left = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  right = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  for n in range(nmode):
    gap = _clamp_gap(eig[m], eig[n])
    direction = _mode(Q, n)
    left += (gap * alpha[n]) * direction
    if eig[n] >= 0.0:
      right += (gap * beta[n]) * direction
  return left, right


@wp.func_grad(_clamp_directions)
def _adj_clamp_directions(
  Q: wp.mat33, eig: vec9, alpha: vec9, beta: vec9, m: int, nmode: int, left_bar: wp.mat33, right_bar: wp.mat33
):
  # Held fixed.
  wp.adjoint[Q] += wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.func
def _mode_edges(U: wp.mat33, direction: wp.mat33, r: mat63) -> mat63:
  """Edge differences of the vertex displacement that realises a singular-frame direction."""
  P = U * direction
  return wp.matrix_from_rows(P * r[0], P * r[1], P * r[2], P * r[3], P * r[4], P * r[5])


@wp.func
def _snh_clamp_correction(
  # In:
  metric: mat66,
  gamma: float,
  k22: float,
  k23: float,
  g: mat63,
  s: vec6,
  U: wp.mat33,
  r: mat63,
  Q: wp.mat33,
  eig: vec9,
  alpha: vec9,
  beta: vec9,
  nmode: int,
) -> float:
  """Part of the energy Hessian removed by the PSD projection, with frozen eigen-directions.

  Its derivative in the live edge vectors g is the Daleckii-Krein derivative of the negative part
  of the Hessian contracted with the frozen coefficients alpha and beta.
  """
  # nmode is a runtime value so the loop is not unrolled; each pass only accumulates.
  val = float(0.0)
  for m in range(nmode):
    if eig[m] < 0.0:
      left, right = _clamp_directions(Q, eig, alpha, beta, m, nmode)
      own = _mode(Q, m)
      val += _snh_energy_d2(metric, gamma, k22, k23, g, s, _mode_edges(U, left, r), _mode_edges(U, beta[m] * own, r))
      val += _snh_energy_d2(metric, gamma, k22, k23, g, s, _mode_edges(U, alpha[m] * own, r), _mode_edges(U, right, r))
  return val


@wp.func
def _phi_default(
  # In:
  metric: mat66,
  g: mat63,
  s: vec6,
  rate_mask: vec6,
  dv: mat63,
  dlam: mat63,
  dacc: mat63,
  damping: float,
  timestep: float,
) -> float:
  """Contraction lam' * (b - A * a) of one element for the default (metric) law.

  g, dv, dlam and dacc are the edge differences of vertex positions, velocities, the adjoint
  solution and the acceleration; s is the squared-length elongation.
  """
  tension = metric * s
  glam = _edge_dot(g, dlam)

  # damper of passive._flex_elasticity: elongation rate d * ldot * (2 l - h * ldot) per edge.
  # Using damping >= 0 gives the inward right-hand derivative D_+ at flex_damping == 0 while
  # keeping stretch_rate == 0 (leaving state and non-damping gradients at 0 unaffected).
  stretch_rate = vec6(0.0)
  if damping >= 0.0 and timestep > 0.0:
    rate = wp.cw_mul(_edge_dot(g, dv), rate_mask)
    lsq = _edge_dot(g, g)
    stretch_rate = damping * (2.0 * rate - timestep * wp.cw_div(wp.cw_mul(rate, rate), wp.max(lsq, vec6(MJ_MINVAL))))
  phi = -wp.dot(tension + metric * stretch_rate, glam)

  # effective metric and velocity shift share the Hessian of passive.stretch_stiffness_block
  du = (timestep * timestep + timestep * damping) * dacc + timestep * dv
  phi -= 2.0 * wp.dot(glam, metric * _edge_dot(g, du)) + wp.dot(wp.max(tension, vec6(0.0)), _edge_dot(dlam, du))
  return phi


@wp.func
def _phi_snh(
  # In:
  metric: mat66,
  gamma: float,
  k22: float,
  k23: float,
  x: mat43,
  xdot: mat43,
  damping: float,
  metric_c: mat66,
  gamma_c: float,
  k22_c: float,
  k23_c: float,
  x_c: mat43,
  xdot_c: mat43,
  damping_c: float,
  lam: mat43,
  acc: mat43,
  len0sq: vec6,
  len0sq_c: vec6,
  rest0: wp.vec3,
  rest1: wp.vec3,
  rest2: wp.vec3,
  timestep: float,
  nmode: int,
) -> float:
  """Contraction lam' * (b - A * a) of one stable Neo-Hookean element.

  Arguments suffixed _c are copies held fixed by the reverse.

  The projected Hessian is differentiated in two parts that sum to its total derivative: stiffness,
  rest length, velocity and damping through the forward's projection formula at a frozen position,
  and position through the energy's third derivative weighted by the frozen projection.
  """
  dlam = _edges(lam)

  # spring force, live in position, rest length and stiffness
  g = _edges(x)
  s = _edge_dot(g, g) - len0sq
  tension = _snh_tension(metric, s, gamma)
  volume = k23 * _det3(-g[0], g[2], -g[4])
  phi = -wp.dot(tension, _edge_dot(g, dlam)) - 2.0 * k22 * (volume - 1.0) * k23 * _vol_d1(g, dlam)

  # frozen singular frame of the deformation gradient
  g_c = _edges(x_c)
  s_c = _edge_dot(g_c, g_c) - len0sq
  grad0_c = wp.cross(rest1, rest2) * k23_c
  grad1_c = wp.cross(rest2, rest0) * k23_c
  grad2_c = wp.cross(rest0, rest1) * k23_c
  U, sigma_c, V = _svd_frozen(_grad_increment(g_c, grad0_c, grad1_c, grad2_c))
  UT = wp.transpose(U)
  VT = wp.transpose(V)
  r = _edges(wp.matrix_from_rows(wp.vec3(0.0, 0.0, 0.0), VT * rest0, VT * rest1, VT * rest2))

  # projected Hessian form at the frozen position: effective metric, shift, and Rayleigh damper.
  # The deformation gradient is linear in k23, so the singular values scale and the frame is fixed.
  # passive._flex_stretch_mul_scale drops the Rayleigh damper (s1_in == 0) when timestep <= 0.
  damping_rayleigh = damping if timestep > 0.0 else 0.0
  du = _edges((timestep * timestep + timestep * damping) * acc + (timestep + damping_rayleigh) * xdot)
  grad0 = wp.cross(rest1, rest2) * k23
  grad1 = wp.cross(rest2, rest0) * k23
  grad2 = wp.cross(rest0, rest1) * k23
  sigma_scale = k23 / k23_c if k23_c != 0.0 else 0.0
  stretch, symmetric, skew = _snh_spectrum(metric, gamma, k22, s_c, sigma_c * sigma_scale, r)
  lam_hat = UT * _grad_increment(dlam, grad0, grad1, grad2) * V
  u_hat = UT * _grad_increment(du, grad0, grad1, grad2) * V
  phi -= _snh_projected_form(_psd_clamp(stretch), wp.max(symmetric, wp.vec3(0.0)), wp.max(skew, wp.vec3(0.0)), lam_hat, u_hat)

  # position derivative of the same form: unprojected energy Hessian minus the clamped part
  damping_rayleigh_c = damping_c if timestep > 0.0 else 0.0
  du_c = _edges((timestep * timestep + timestep * damping_c) * acc + (timestep + damping_rayleigh_c) * xdot_c)
  s_pos = _edge_dot(g, g) - len0sq_c
  s_c_frozen = _edge_dot(g_c, g_c) - len0sq_c
  phi -= _snh_energy_d2(metric_c, gamma_c, k22_c, k23_c, g, s_pos, dlam, du_c)
  stretch_c, symmetric_c, skew_c = _spectrum_frozen(metric_c, gamma_c, k22_c, s_c_frozen, sigma_c, r)
  clamped = (
    not passive._snh_positive3(stretch_c)
    or symmetric_c[0] < 0.0
    or symmetric_c[1] < 0.0
    or symmetric_c[2] < 0.0
    or skew_c[0] < 0.0
    or skew_c[1] < 0.0
    or skew_c[2] < 0.0
  )
  if clamped:
    eig3, Q = _eigen_frozen(stretch_c)
    eig = vec9(eig3[0], eig3[1], eig3[2], symmetric_c[0], symmetric_c[1], symmetric_c[2], skew_c[0], skew_c[1], skew_c[2])
    alpha = _mode_coefficients(Q, UT * _grad_increment(dlam, grad0_c, grad1_c, grad2_c) * V)
    beta = _mode_coefficients(Q, UT * _grad_increment(du_c, grad0_c, grad1_c, grad2_c) * V)
    phi += _snh_clamp_correction(metric_c, gamma_c, k22_c, k23_c, g, s_pos, U, r, Q, eig, alpha, beta, nmode)
  return phi


@wp.func
def _elem_len0sq(
  # Model:
  flex_elemedge: wp.array[int],
  flexedge_length0: wp.array[float],
  # In:
  edge_adr: int,
  elemedge_adr: int,
) -> vec6:
  l0 = flexedge_length0[edge_adr + flex_elemedge[elemedge_adr]]
  l1 = flexedge_length0[edge_adr + flex_elemedge[elemedge_adr + 1]]
  l2 = flexedge_length0[edge_adr + flex_elemedge[elemedge_adr + 2]]
  l3 = flexedge_length0[edge_adr + flex_elemedge[elemedge_adr + 3]]
  l4 = flexedge_length0[edge_adr + flex_elemedge[elemedge_adr + 4]]
  l5 = flexedge_length0[edge_adr + flex_elemedge[elemedge_adr + 5]]
  return vec6(l0 * l0, l1 * l1, l2 * l2, l3 * l3, l4 * l4, l5 * l5)


@wp.func
def _elem_rows(
  # In:
  vec: wp.array2d[wp.vec3],
  worldid: int,
  verts: wp.vec4i,
) -> mat43:
  return wp.matrix_from_rows(vec[worldid, verts[0]], vec[worldid, verts[1]], vec[worldid, verts[2]], vec[worldid, verts[3]])


# The element kernels are separate modules: a model compiles only the law it uses.
@cache_kernel
def _flex3d_phi_default(deterministic: bool = False):
  module_options = {"enable_backward": True}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    opt_timestep: wp.array[float],
    flex_dim: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_edgeadr: wp.array[int],
    flex_elemadr: wp.array[int],
    flex_elemdataadr: wp.array[int],
    flex_stiffnessadr: wp.array[int],
    flex_elemedgeadr: wp.array[int],
    flex_elem: wp.array[int],
    flex_elemedge: wp.array[int],
    flexedge_length0: wp.array[float],
    flex_stiffness: wp.array[float],
    flex_damping: wp.array[float],
    flex_rigid: wp.array[bool],
    flexedge_J_rownnz: wp.array[int],
    flex_elemflexid: wp.array[int],
    # In:
    vert_pos: wp.array2d[wp.vec3],
    vert_vel: wp.array2d[wp.vec3],
    vert_lam: wp.array2d[wp.vec3],
    vert_acc: wp.array2d[wp.vec3],
    # Out:
    phi_out: wp.array2d[float],
  ):
    worldid, elemid = wp.tid()
    f = flex_elemflexid[elemid]
    if flex_dim[f] != 3 or flex_rigid[f]:
      return
    stiffness_adr_base = flex_stiffnessadr[f]
    if stiffness_adr_base < 0:
      return
    # MuJoCo convention: a zero first entry disables stretch stiffness for the whole flex
    if flex_stiffness[stiffness_adr_base] == 0.0:
      return
    local_elemid = elemid - flex_elemadr[f]
    stiffness_adr = stiffness_adr_base + local_elemid * wp.static(FLEX_STIFFNESS_3D)
    if flex_stiffness[stiffness_adr + 21] != 0.0:
      return

    timestep = opt_timestep[worldid % opt_timestep.shape[0]]
    vbase = flex_vertadr[f]
    elem_adr = flex_elemdataadr[f] + local_elemid * 4
    verts = wp.vec4i(
      vbase + flex_elem[elem_adr],
      vbase + flex_elem[elem_adr + 1],
      vbase + flex_elem[elem_adr + 2],
      vbase + flex_elem[elem_adr + 3],
    )
    edge_adr = flex_edgeadr[f]
    elemedge_adr = flex_elemedgeadr[f] + local_elemid * 6

    # smooth._flex_edges computes a velocity only for edges with an edge Jacobian.
    rate_mask = vec6(0.0)
    for i in range(6):
      if flexedge_J_rownnz[edge_adr + flex_elemedge[elemedge_adr + i]] > 0:
        rate_mask[i] = 1.0

    g = _edges(_elem_rows(vert_pos, worldid, verts))
    phi_out[worldid, elemid] = _phi_default(
      _metric6(flex_stiffness, stiffness_adr),
      g,
      _edge_dot(g, g) - _elem_len0sq(flex_elemedge, flexedge_length0, edge_adr, elemedge_adr),
      rate_mask,
      _edges(_elem_rows(vert_vel, worldid, verts)),
      _edges(_elem_rows(vert_lam, worldid, verts)),
      _edges(_elem_rows(vert_acc, worldid, verts)),
      flex_damping[f],
      timestep,
    )

  return kernel


@cache_kernel
def _flex3d_phi_snh(deterministic: bool = False):
  module_options = {"enable_backward": True}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    opt_timestep: wp.array[float],
    flex_dim: wp.array[int],
    flex_vertadr: wp.array[int],
    flex_edgeadr: wp.array[int],
    flex_elemadr: wp.array[int],
    flex_elemdataadr: wp.array[int],
    flex_stiffnessadr: wp.array[int],
    flex_elemedgeadr: wp.array[int],
    flex_elem: wp.array[int],
    flex_elemedge: wp.array[int],
    flex_vert0: wp.array[wp.vec3],
    flexedge_length0: wp.array[float],
    flex_size: wp.array[wp.vec3],
    flex_stiffness: wp.array[float],
    flex_damping: wp.array[float],
    flex_rigid: wp.array[bool],
    flex_elemflexid: wp.array[int],
    # In:
    vert_pos: wp.array2d[wp.vec3],
    vert_vel: wp.array2d[wp.vec3],
    vert_pos_frozen: wp.array2d[wp.vec3],
    vert_vel_frozen: wp.array2d[wp.vec3],
    stiffness_frozen: wp.array[float],
    damping_frozen: wp.array[float],
    length0_frozen: wp.array[float],
    vert_lam: wp.array2d[wp.vec3],
    vert_acc: wp.array2d[wp.vec3],
    nmode: int,
    # Out:
    phi_out: wp.array2d[float],
  ):
    worldid, elemid = wp.tid()
    f = flex_elemflexid[elemid]
    if flex_dim[f] != 3 or flex_rigid[f]:
      return
    stiffness_adr_base = flex_stiffnessadr[f]
    if stiffness_adr_base < 0:
      return
    # MuJoCo convention: a zero first entry disables stretch stiffness for the whole flex
    if stiffness_frozen[stiffness_adr_base] == 0.0:
      return
    local_elemid = elemid - flex_elemadr[f]
    stiffness_adr = stiffness_adr_base + local_elemid * wp.static(FLEX_STIFFNESS_3D)
    if stiffness_frozen[stiffness_adr + 21] == 0.0:
      return

    timestep = opt_timestep[worldid % opt_timestep.shape[0]]
    vbase = flex_vertadr[f]
    elem_adr = flex_elemdataadr[f] + local_elemid * 4
    verts = wp.vec4i(
      vbase + flex_elem[elem_adr],
      vbase + flex_elem[elem_adr + 1],
      vbase + flex_elem[elem_adr + 2],
      vbase + flex_elem[elem_adr + 3],
    )
    edge_adr = flex_edgeadr[f]
    elemedge_adr = flex_elemedgeadr[f] + local_elemid * 6

    # rest edges from vertex 0, as in passive.snh_project
    vert0 = flex_vert0[verts[0]]
    scale = 2.0 * flex_size[f]
    phi_out[worldid, elemid] = _phi_snh(
      _metric6(flex_stiffness, stiffness_adr),
      flex_stiffness[stiffness_adr + 21],
      flex_stiffness[stiffness_adr + 22],
      flex_stiffness[stiffness_adr + 23],
      _elem_rows(vert_pos, worldid, verts),
      _elem_rows(vert_vel, worldid, verts),
      flex_damping[f],
      _metric6(stiffness_frozen, stiffness_adr),
      stiffness_frozen[stiffness_adr + 21],
      stiffness_frozen[stiffness_adr + 22],
      stiffness_frozen[stiffness_adr + 23],
      _elem_rows(vert_pos_frozen, worldid, verts),
      _elem_rows(vert_vel_frozen, worldid, verts),
      damping_frozen[f],
      _elem_rows(vert_lam, worldid, verts),
      _elem_rows(vert_acc, worldid, verts),
      _elem_len0sq(flex_elemedge, flexedge_length0, edge_adr, elemedge_adr),
      _elem_len0sq(flex_elemedge, length0_frozen, edge_adr, elemedge_adr),
      wp.cw_mul(scale, flex_vert0[verts[1]] - vert0),
      wp.cw_mul(scale, flex_vert0[verts[2]] - vert0),
      wp.cw_mul(scale, flex_vert0[verts[3]] - vert0),
      timestep,
      nmode,
    )

  return kernel


@cache_kernel
def _flex_eq_phi(deterministic: bool = False):
  module_options = {"enable_backward": True}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    opt_timestep: wp.array[float],
    flex_vertadr: wp.array[int],
    flex_edgeadr: wp.array[int],
    flex_edgenum: wp.array[int],
    flex_edge: wp.array[wp.vec2i],
    flexedge_length0: wp.array[float],
    flexedge_invweight0: wp.array[float],
    eq_obj1id: wp.array[int],
    eq_solref: wp.array2d[wp.vec2],
    eq_solimp: wp.array2d[vec5],
    eq_flex_adr: wp.array[int],
    flexedge_efcadr: wp.array[int],
    # Data in:
    eq_active_in: wp.array2d[bool],
    # In:
    vert_pos: wp.array2d[wp.vec3],
    vert_vel: wp.array2d[wp.vec3],
    vert_lam: wp.array2d[wp.vec3],
    vert_acc: wp.array2d[wp.vec3],
    # Out:
    phi_out: wp.array3d[float],
  ):
    worldid, eqflexid, edgeid = wp.tid()
    eqid = eq_flex_adr[eqflexid]
    if not eq_active_in[worldid, eqid]:
      return
    f = eq_obj1id[eqid]
    edgeadr = flex_edgeadr[f]
    if edgeid < edgeadr or edgeid >= edgeadr + flex_edgenum[f]:
      return
    if flexedge_efcadr[edgeid] < 0:
      return

    vbase = flex_vertadr[f]
    v = flex_edge[edgeid]
    v0 = vbase + v[0]
    v1 = vbase + v[1]

    vec = vert_pos[worldid, v1] - vert_pos[worldid, v0]
    len_sq = wp.dot(vec, vec)
    # Zero-length edges have J = 0 in smooth._flex_edges; skip before sqrt to avoid Inf gradients.
    if len_sq <= MJ_MINVAL * MJ_MINVAL:
      return
    length = wp.sqrt(len_sq)
    axis = vec / length

    pos = length - flexedge_length0[edgeid]
    vel = wp.dot(axis, vert_vel[worldid, v1] - vert_vel[worldid, v0])
    j_acc = wp.dot(axis, vert_acc[worldid, v1] - vert_acc[worldid, v0])
    j_lam = wp.dot(axis, vert_lam[worldid, v1] - vert_lam[worldid, v0])

    timestep = opt_timestep[worldid % opt_timestep.shape[0]]
    solref = eq_solref[worldid % eq_solref.shape[0], eqid]
    solimp = eq_solimp[worldid % eq_solimp.shape[0], eqid]
    kbimp = constraint._contact_kbimp(0, timestep, solref, solimp, pos, True)
    k = kbimp[0]
    b = kbimp[1]
    imp = kbimp[2]

    invweight = flexedge_invweight0[edgeid]
    f_denom = 1.0 + timestep * b + timestep * timestep * k * imp
    R0 = wp.max(MJ_MINVAL, (1.0 - imp) * invweight / imp)
    Rmin = wp.max(MJ_MINVAL, (1.0 - MJ_MAXIMP) * invweight / MJ_MAXIMP)
    R = wp.max(R0 / f_denom, Rmin)
    D = 1.0 / R

    aref = (-k * imp * pos - (b + timestep * k * imp) * vel) / f_denom
    phi_out[worldid, eqflexid, edgeid] = -j_lam * D * (j_acc - aref)

  return kernel


@wp.kernel(enable_backward=False)
def _or_overflow(
  # In:
  src: wp.array[int],
  # Out:
  dst_out: wp.array[int],
):
  worldid = wp.tid()
  dst_out[worldid] = dst_out[worldid] | src[worldid]


@wp.kernel(enable_backward=False)
def _mask_empty_efc(
  # Data in:
  nefc_in: wp.array[int],
  # In:
  vec: wp.array2d[float],
  # Out:
  masked_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  masked_out[worldid, dofid] = vec[worldid, dofid] if nefc_in[worldid] == 0 else 0.0


@cache_kernel
def _pcg_residual_and_scale_squares(deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Data in:
    qHDiagInv_in: wp.array2d[float],
    # In:
    rhs: wp.array2d[float],
    ax: wp.array2d[float],
    x: wp.array2d[float],
    # Out:
    res_squares_out: wp.array[float],
    scale_squares_out: wp.array[float],
  ):
    worldid, dofid = wp.tid()
    r = rhs[worldid, dofid] - ax[worldid, dofid]
    wp.atomic_add(res_squares_out, worldid, r * r)
    qh_inv = qHDiagInv_in[worldid, dofid]
    if qh_inv > MJ_MINVAL:
      sx = x[worldid, dofid] / qh_inv
      wp.atomic_add(scale_squares_out, worldid, sx * sx)

  return kernel


@cache_kernel
def _check_pcg_convergence(warn_overflow: int):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    opt_tolerance: wp.array[float],
    # In:
    rhs_norms: wp.array[float],
    res_squares: wp.array[float],
    scale_squares: wp.array[float],
    # Data out:
    overflow_out: wp.array[int],
  ):
    worldid = wp.tid()
    rhs_norm = rhs_norms[worldid]
    if not wp.isfinite(rhs_norm) or rhs_norm <= 0.0:
      return
    tol = wp.max(opt_tolerance[worldid % opt_tolerance.shape[0]], _PCG_CONV_TOL_FLOOR)
    res_sq = res_squares[worldid]
    scale_sq = scale_squares[worldid]
    if not wp.isfinite(res_sq) or not wp.isfinite(scale_sq) or wp.sqrt(res_sq) > tol * wp.sqrt(wp.max(1.0, scale_sq)):
      if wp.static(bool(warn_overflow & OverflowType.ITERATIONS)):
        wp.printf(
          "adjoint PCG did not converge (rel residual > %g) - consider increasing opt.iterations\n"
          "To disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS (or = 0 for all)\n",
          tol,
        )
      overflow_out[worldid] = overflow_out[worldid] | OverflowType.ITERATIONS

  return kernel


@wp.kernel(enable_backward=False)
def _max_abs_world(
  # In:
  vec: wp.array2d[float],
  # Out:
  max_abs_out: wp.array[float],
):
  worldid, dofid = wp.tid()
  v = vec[worldid, dofid]
  val = wp.abs(v) if wp.isfinite(v) else wp.inf
  wp.atomic_max(max_abs_out, worldid, val)  # kernel_analyzer: ignore[atomic]


@cache_kernel
def _sum_scaled_squares(deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # In:
    vec: wp.array2d[float],
    max_abs: wp.array[float],
    # Out:
    sum_out: wp.array[float],
  ):
    worldid, dofid = wp.tid()
    m = max_abs[worldid]
    if wp.isfinite(m) and m > 0.0:
      scaled = vec[worldid, dofid] / m
      wp.atomic_add(sum_out, worldid, scaled * scaled)

  return kernel


@wp.kernel(enable_backward=False)
def _normalize(
  # In:
  vec: wp.array2d[float],
  max_abs: wp.array[float],
  sum_scaled: wp.array[float],
  # Out:
  vec_out: wp.array2d[float],
  norms_out: wp.array[float],
):
  worldid, dofid = wp.tid()
  m = max_abs[worldid]
  if not wp.isfinite(m):
    vec_out[worldid, dofid] = 0.0
    if dofid == 0:
      norms_out[worldid] = wp.nan
    return
  if m <= 0.0:
    vec_out[worldid, dofid] = 0.0
    if dofid == 0:
      norms_out[worldid] = 0.0
    return
  s = wp.sqrt(sum_scaled[worldid])
  norm = m * s
  if dofid == 0:
    norms_out[worldid] = norm
  if wp.isfinite(norm) and norm > 0.0:
    vec_out[worldid, dofid] = (vec[worldid, dofid] / m) / s
  else:
    vec_out[worldid, dofid] = 0.0


@wp.kernel(enable_backward=False)
def _residual(
  # In:
  rhs: wp.array2d[float],
  # Out:
  res_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  res_out[worldid, dofid] = rhs[worldid, dofid] - res_out[worldid, dofid]


@wp.kernel(enable_backward=False)
def _add_scaled(
  # In:
  vec: wp.array2d[float],
  norms: wp.array[float],
  # Out:
  vec_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  vec_out[worldid, dofid] += norms[worldid] * vec[worldid, dofid]


@wp.kernel(enable_backward=False)
def _scale(
  # In:
  norms: wp.array[float],
  # Out:
  vec_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  norm = norms[worldid]
  if not wp.isfinite(norm):
    vec_out[worldid, dofid] = wp.nan
  else:
    vec_out[worldid, dofid] *= norm


def _normalized(vec: wp.array, vec_out: wp.array, deterministic: bool = False) -> wp.array:
  """Writes vec scaled to unit norm per world and returns the L2 norms."""
  device = vec.device
  nworld = vec.shape[0]
  max_abs = wp.zeros(nworld, dtype=float, device=device)
  sum_scaled = wp.zeros(nworld, dtype=float, device=device)
  norms = wp.zeros(nworld, dtype=float, device=device)
  wp.launch(_max_abs_world, dim=vec.shape, inputs=[vec], outputs=[max_abs], device=device)
  wp.launch(_sum_scaled_squares(deterministic), dim=vec.shape, inputs=[vec, max_abs], outputs=[sum_scaled], device=device)
  wp.launch(_normalize, dim=vec.shape, inputs=[vec, max_abs, sum_scaled], outputs=[vec_out, norms], device=device)
  return norms


@event_scope
def _metric_solve(m: Model, d: Data, x: wp.array, rhs: wp.array, overflow_out: wp.array | None = None):
  """Solves the effective-metric system A x = rhs with the forward's matrix-free PCG.

  derivative.eff_solve returns zero for a right-hand side below MJ_MINVAL and stops at a relative
  residual of 1e-5. Cotangents can span most of the finite float32 range and need more digits, so
  the right-hand side is normalised per world with max-abs prescaling to avoid squaring underflow
  or overflow, and the solution is refined on the true residual.
  """
  det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  unit = wp.empty_like(rhs)
  work = wp.empty_like(rhs)
  delta = wp.empty_like(rhs)
  flex_scratch = derivative.eff_mul_m_scratch(m, d)
  m_inner = dataclasses.replace(
    m,
    opt=dataclasses.replace(m.opt, warn_overflow=m.opt.warn_overflow & ~int(OverflowType.ITERATIONS)),
  )
  rhs_norms = _normalized(rhs, unit, det_atomics)
  derivative.eff_solve(m_inner, d, x, unit)
  for _ in range(_SOLVE_REFINEMENTS):
    derivative.eff_mul_m(m, d, work, x, flex_scratch=flex_scratch)
    wp.launch(_residual, dim=rhs.shape, inputs=[unit], outputs=[work])
    res_norms = _normalized(work, work, det_atomics)
    derivative.eff_solve(m_inner, d, delta, work)
    wp.launch(_add_scaled, dim=rhs.shape, inputs=[delta, res_norms], outputs=[x])
  if overflow_out is not None:
    derivative.eff_mul_m(m, d, work, x, flex_scratch=flex_scratch)
    res_squares = wp.zeros(rhs.shape[0], dtype=float, device=rhs.device)
    scale_squares = wp.zeros(rhs.shape[0], dtype=float, device=rhs.device)
    wp.launch(
      _pcg_residual_and_scale_squares(det_atomics),
      dim=rhs.shape,
      inputs=[d.qHDiagInv, unit, work, x],
      outputs=[res_squares, scale_squares],
      device=rhs.device,
    )
    wp.launch(
      _check_pcg_convergence(int(m.opt.warn_overflow)),
      dim=rhs.shape[0],
      inputs=[m.opt.tolerance, rhs_norms, res_squares, scale_squares],
      outputs=[overflow_out],
      device=rhs.device,
    )
  wp.launch(_scale, dim=rhs.shape, inputs=[rhs_norms], outputs=[x])


@cache_kernel
def _add_jtdj_mul(is_sparse: bool, max_records: int = 0, deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    module_options["deterministic_max_records"] = max_records

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    nv: int,
    # Data in:
    nefc_in: wp.array[int],
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    efc_J_colind_in: wp.array3d[int],
    efc_J_in: wp.array3d[float],
    efc_D_in: wp.array2d[float],
    # In:
    vec_in: wp.array2d[float],
    # Out:
    res_out: wp.array2d[float],
  ):
    worldid, efcid = wp.tid()
    if efcid >= nefc_in[worldid]:
      return
    d_val = efc_D_in[worldid, efcid]
    if d_val == 0.0:
      return
    if wp.static(is_sparse):
      rownnz = efc_J_rownnz_in[worldid, efcid]
      rowadr = efc_J_rowadr_in[worldid, efcid]
      jx = float(0.0)
      for i in range(rownnz):
        sid = rowadr + i
        jx += efc_J_in[worldid, 0, sid] * vec_in[worldid, efc_J_colind_in[worldid, 0, sid]]
      djx = d_val * jx
      for i in range(rownnz):
        sid = rowadr + i
        col = efc_J_colind_in[worldid, 0, sid]
        wp.atomic_add(res_out, worldid, col, efc_J_in[worldid, 0, sid] * djx)
    else:
      jx = float(0.0)
      for i in range(nv):
        jx += efc_J_in[worldid, efcid, i] * vec_in[worldid, i]
      djx = d_val * jx
      for i in range(nv):
        jval = efc_J_in[worldid, efcid, i]
        if jval != 0.0:
          wp.atomic_add(res_out, worldid, i, jval * djx)

  return kernel


@cache_kernel
def _dot_worlds(deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # In:
    a: wp.array2d[float],
    b: wp.array2d[float],
    # Out:
    dot_out: wp.array[float],
  ):
    worldid, dofid = wp.tid()
    wp.atomic_add(dot_out, worldid, a[worldid, dofid] * b[worldid, dofid])

  return kernel


@wp.kernel(enable_backward=False)
def _cg_scale_factors(
  # In:
  norms: wp.array[float],
  unit_dot_z: wp.array[float],
  inertia_scale: wp.array[float],
  # Out:
  scale_out: wp.array[float],
):
  worldid = wp.tid()
  norm = norms[worldid]
  udz = unit_dot_z[worldid]
  if not wp.isfinite(norm) or norm <= 0.0 or not wp.isfinite(udz):
    scale_out[worldid] = 0.0
    return
  isc = inertia_scale[worldid]
  s_p = wp.sqrt(2.0 / wp.max(MJ_MINVAL, isc * udz))
  s_g = 1.0 / wp.max(MJ_MINVAL, isc)
  scale_out[worldid] = wp.max(s_p, s_g)


@wp.kernel(enable_backward=False)
def _mul_scale(
  # In:
  vec: wp.array2d[float],
  scale: wp.array[float],
  # Out:
  vec_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  vec_out[worldid, dofid] = scale[worldid] * vec[worldid, dofid]


@wp.kernel(enable_backward=False)
def _div_scale(
  # In:
  scale: wp.array[float],
  # Out:
  vec_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  s = scale[worldid]
  vec_out[worldid, dofid] = vec_out[worldid, dofid] / s if s > 0.0 else 0.0


@event_scope
def _cg_constrained_solve(
  m: Model,
  d_bwd: Data,
  x: wp.array,
  rhs: wp.array,
  overflow_out: wp.array | None = None,
):
  """Solves (A + J' * D * J) * x = rhs matrix-free via the forward's CG solver.

  The right-hand side is normalised per world and scaled so both the initial preconditioned energy
  0.5 * isc * b' * inv(P) * b and gradient norm isc * |b| are at least 1, preventing early
  termination on stiff constraints or small cotangents without modifying solver tolerances or
  iterations. One iterative refinement pass on the true residual recovers full float32 accuracy.
  """
  nworld, nv = rhs.shape
  det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  unit = wp.empty_like(rhs)
  work = wp.empty_like(rhs)
  delta = wp.empty_like(rhs)
  z = wp.empty_like(rhs)
  scaled_rhs = wp.empty_like(rhs)
  uncon_rhs = wp.empty_like(rhs)
  uncon_sol = wp.empty_like(rhs)
  unit_dot_z = wp.empty(nworld, dtype=float)
  scale = wp.empty(nworld, dtype=float)
  inertia_scale = wp.empty(nworld, dtype=float)
  zero_nv = wp.zeros((nworld, nv), dtype=float)
  zero_efc = wp.zeros((nworld, d_bwd.njmax), dtype=float)
  flex_scratch = derivative.eff_mul_m_scratch(m, d_bwd)

  solver.launch_inertia_scale(m, d_bwd.M, inertia_scale)
  tw_diag = wp.empty((nworld, nv), dtype=float) if m.nefmdof > 0 or m.nflexrodedge > 0 else None
  if tw_diag is not None:
    derivative.eff_prec_fold(m, d_bwd, tw_diag=tw_diag)
  solve_ld_scratch = (
    wp.empty((nworld, m.nv_pad), dtype=float) if d_bwd.qLD.shape[1] > m.qLD_block_total and det_atomics else None
  )

  opt_lin = dataclasses.replace(
    m.opt,
    disableflags=m.opt.disableflags & ~int(DisableBit.WARMSTART),
    run_qacc_smooth=True,
  )
  m_lin = dataclasses.replace(m, opt=opt_lin)
  d_bwd.overflow.zero_()

  def _cg_pass(b_unit: wp.array, b_norms: wp.array, x_out: wp.array):
    if m.nefmK > 0:
      derivative.eff_prec(m, d_bwd, z, b_unit, x_scratch=solve_ld_scratch, tw_diag=tw_diag)
    else:
      smooth.solve_LD(m, d_bwd, d_bwd.qHLD, d_bwd.qHDiagInv, z, b_unit, x_scratch=solve_ld_scratch)
    unit_dot_z.zero_()
    wp.launch(_dot_worlds(det_atomics), dim=rhs.shape, inputs=[b_unit, z], outputs=[unit_dot_z])
    wp.launch(_cg_scale_factors, dim=nworld, inputs=[b_norms, unit_dot_z, inertia_scale], outputs=[scale])
    wp.launch(_mul_scale, dim=rhs.shape, inputs=[b_unit, scale], outputs=[scaled_rhs])
    # solver.solve skips CG on worlds with nefc == 0 and returns qacc_smooth; solve those worlds
    # with eff_solve (0 PCG iterations when every world has nefc > 0).
    wp.launch(_mask_empty_efc, dim=rhs.shape, inputs=[d_bwd.nefc, b_unit], outputs=[uncon_rhs])
    derivative.eff_solve(m_lin, d_bwd, uncon_sol, uncon_rhs)
    wp.launch(_mul_scale, dim=rhs.shape, inputs=[uncon_sol, scale], outputs=[uncon_sol])
    d_lin = dataclasses.replace(
      d_bwd,
      qfrc_smooth=scaled_rhs,
      efm_c=zero_nv,
      efm_ca=zero_nv,
      qacc_warmstart=zero_nv,
      qacc_smooth=uncon_sol,
      qacc=x_out,
      efc=dataclasses.replace(d_bwd.efc, aref=zero_efc),
    )
    solver.solve(m_lin, d_lin)
    wp.launch(_div_scale, dim=rhs.shape, inputs=[scale], outputs=[x_out])

  max_records = (min(nv, m.max_efc_J_rownnz) if m.is_sparse else nv) if det_atomics else 0
  rhs_norms = _normalized(rhs, unit, det_atomics)
  _cg_pass(unit, rhs_norms, x)
  for _ in range(_SOLVE_REFINEMENTS):
    derivative.eff_mul_m(m, d_bwd, work, x, flex_scratch=flex_scratch)
    wp.launch(
      _add_jtdj_mul(m.is_sparse, max_records, det_atomics),
      dim=(nworld, d_bwd.njmax),
      inputs=[
        nv,
        d_bwd.nefc,
        d_bwd.efc.J_rownnz,
        d_bwd.efc.J_rowadr,
        d_bwd.efc.J_colind,
        d_bwd.efc.J,
        d_bwd.efc.D,
        x,
      ],
      outputs=[work],
    )
    wp.launch(_residual, dim=rhs.shape, inputs=[unit], outputs=[work])
    res_norms = _normalized(work, work, det_atomics)
    _cg_pass(work, res_norms, delta)
    wp.launch(_add_scaled, dim=rhs.shape, inputs=[delta, res_norms], outputs=[x])
  if overflow_out is not None:
    wp.launch(_or_overflow, dim=nworld, inputs=[d_bwd.overflow], outputs=[overflow_out])
  wp.launch(_scale, dim=rhs.shape, inputs=[rhs_norms], outputs=[x])


def _snh_reason(m: Model) -> str | None:
  """Check in float64 that stable Neo-Hookean elements keep the form the backward assumes."""
  if m.nflexelem == 0 or m.nflexstiffness == 0:
    return None
  flexid = m.flex_elemflexid.numpy()
  local = np.arange(m.nflexelem) - m.flex_elemadr.numpy()[flexid]
  adr = m.flex_stiffnessadr.numpy()[flexid]
  stiffness = m.flex_stiffness.numpy().astype(np.float64)
  # A zero first entry disables stretch stiffness for the whole flex.
  enabled = (m.flex_dim.numpy()[flexid] == 3) & ~m.flex_rigid.numpy()[flexid] & (adr >= 0)
  enabled &= stiffness[np.maximum(adr, 0)] != 0.0
  k = stiffness[(adr + local * FLEX_STIFFNESS_3D)[enabled, None] + np.arange(FLEX_STIFFNESS_3D)]
  snh = k[:, 21] != 0.0
  has_snh = np.bincount(flexid[enabled][snh], minlength=m.nflex) > 0
  has_default = np.bincount(flexid[enabled][~snh], minlength=m.nflex) > 0
  # The forward keys the Rayleigh damper on the first element but the forces on each element.
  if np.any(has_snh & has_default):
    return "flexes mixing default and stable Neo-Hookean elements"
  if not np.any(snh):
    return None
  if not m.has_flex_snh:
    return "stable Neo-Hookean elements enabled after put_model (m.has_flex_snh is False)"

  k = k[snh]
  flexid, local = flexid[enabled][snh], local[enabled][snh]
  elem = m.flex_elem.numpy()[(m.flex_elemdataadr.numpy()[flexid] + 4 * local)[:, None] + np.arange(4)]
  rest = m.flex_vert0.numpy()[m.flex_vertadr.numpy()[flexid, None] + elem].astype(np.float64)
  rest *= 2.0 * m.flex_size.numpy()[flexid, None].astype(np.float64)
  elemedge = m.flex_elemedge.numpy()[(m.flex_elemedgeadr.numpy()[flexid] + 6 * local)[:, None] + np.arange(6)]
  len0sq = m.flexedge_length0.numpy()[m.flex_edgeadr.numpy()[flexid, None] + elemedge].astype(np.float64) ** 2
  # Rest edges in passive.stretch_edge_endpoints(3) order.
  r = rest[:, [0, 1, 2, 2, 0, 1]] - rest[:, [1, 2, 0, 3, 3, 3]]
  rsq = np.sum(r * r, axis=-1)
  with np.errstate(all="ignore"):
    # Rest lengths must be a uniform scale of the rest edges: l0_e^2 = c^2 * |r_e|^2.
    den = np.sum(rsq * rsq, axis=-1)
    scale = np.sum(len0sq * rsq, axis=-1) / den
    norm = np.linalg.norm(len0sq, axis=-1)
    len0_dev = np.linalg.norm(len0sq - scale[:, None] * rsq, axis=-1) / np.maximum(norm, MJ_MINVAL)
    len0_dev = np.where(norm == 0.0, 0.0, np.where(den <= MJ_MINVAL * MJ_MINVAL, 1.0, len0_dev))
    # passive.snh_project requires k23 == 1 / det(rest0, rest1, rest2).
    det = np.einsum("ni,ni->n", rest[:, 1] - rest[:, 0], np.cross(rest[:, 2] - rest[:, 0], rest[:, 3] - rest[:, 0]))
    k23_dev = np.abs(k[:, 23] * det - 1.0)
    # Elongation of edge e is 2 * r_e' * E * r_e in Green strain E = (E00, E11, E22, E01, E02, E12).
    # Project T = S' * K * S onto span(B0, B1) with B0 = diag(1, 1, 1, 2, 2, 2) and B1 the
    # all-ones 3x3 block; the Gram inverse is [[3, -1], [-1, 5]] / 42.
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    strain = np.stack([2.0 * x * x, 2.0 * y * y, 2.0 * z * z, 4.0 * x * y, 4.0 * x * z, 4.0 * y * z], axis=-1)
    metric = np.zeros((k.shape[0], 6, 6))
    rows, cols = np.triu_indices(6)
    metric[:, rows, cols] = k[:, :21]
    metric[:, cols, rows] = k[:, :21]
    tensor = np.swapaxes(strain, 1, 2) @ metric @ strain
    b0 = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    b1 = np.zeros((6, 6))
    b1[:3, :3] = 1.0
    c0 = np.einsum("nij,ij->n", tensor, b0)
    c1 = np.einsum("nij,ij->n", tensor, b1)
    fit = ((3.0 * c0 - c1) / 42.0)[:, None, None] * b0 + ((5.0 * c1 - c0) / 42.0)[:, None, None] * b1
    anisotropy = np.linalg.norm(tensor - fit, axis=(1, 2)) / np.maximum(np.linalg.norm(tensor, axis=(1, 2)), MJ_MINVAL)

  if not (np.all(np.isfinite(k)) and np.all(np.isfinite(anisotropy + len0_dev + k23_dev))):
    return "stable Neo-Hookean elements with a non-finite stiffness metric, rest lengths, or rest geometry"
  if anisotropy.max() > _SNH_ISOTROPY_TOL:
    return (
      f"stable Neo-Hookean elements with an anisotropic stiffness metric (relative deviation {anisotropy.max():.1e}); "
      "the analytic eigensystem of the projected Hessian is only differentiable for isotropic materials"
    )
  if len0_dev.max() > _SNH_LENGTH0_TOL:
    return (
      "stable Neo-Hookean elements whose flexedge_length0 is not a uniform scale of the flex_vert0 rest edge "
      f"lengths (relative deviation {len0_dev.max():.1e}); per-edge rest-length edits make the projected Hessian "
      "anisotropic and discontinuous at repeated singular values"
    )
  if k23_dev.max() > _SNH_VOLUME_TOL:
    return (
      "stable Neo-Hookean elements whose flex_stiffness[..., 23] volume factor differs from 1 / det(rest0, "
      f"rest1, rest2) (relative deviation {k23_dev.max():.1e}); k23 is tied to the rest shape in passive.snh_project"
    )
  return None


def step_supported(m: Model, d: Data) -> tuple[str, ...]:
  """Reject discrete steps outside stock 1D and 3D flexes on rooted 3-slider bodies.

  flexedge_length0 is freely differentiable per edge on default-law flexes and EqType.FLEX
  equalities. On stable Neo-Hookean flexes, flexedge_length0 (up to a uniform scale) and
  flex_stiffness[..., 23] are tied to the flex_vert0 / flex_size rest shape. The index and switch
  slots of flex_bending are tied to the rod topology.
  """
  spring_damper = DisableBit.SPRING | DisableBit.DAMPER
  checks = (
    (m.nflex == 0, "the discrete integrator without a flex"),
    (m.nv == 0, "models with zero degrees of freedom (nv == 0)"),
    (m.opt.solver not in (SolverType.CG, SolverType.NEWTON), "solvers other than CG and NEWTON"),
    (m.opt.iterations <= 0, "opt.iterations <= 0"),
    (m.opt.noslip_iterations > 0, "noslip solver iterations"),
    (m.opt.enableflags & EnableBit.SLEEP, "sleep"),
    (m.opt.enableflags & EnableBit.IPC, "IPC"),
    (m.opt.disableflags & spring_damper, "disabled springs or dampers"),
    (not m.opt.run_collision_detection, "run_collision_detection=False"),
    (m.nu or m.na, "actuators"),
    (m.ntendon, "tendons"),
    (m.nmocap, "mocap bodies"),
    (m.has_fluid, "fluid forces"),
    (m.flg_adhesion, "adhesion"),
    (m.flg_surfacevel, "surface velocity"),
    (m.callback.passive, "the passive callback"),
    (m.callback.control and not (m.opt.disableflags & DisableBit.ACTUATION), "the control callback"),
  )
  for unsupported_flag, reason in checks:
    if unsupported_flag:
      return (reason,)

  flex_dim = m.flex_dim.numpy()
  flex_eq = m.flex_edgeequality.numpy()
  # The twist hinge of a 1D rod edge is the one joint allowed besides vertex slide joints.
  twist = np.zeros(m.njnt, dtype=bool)
  twist[flex_rod.twist_joints(m)] = True
  twist_body = np.zeros(m.nbody, dtype=bool)
  twist_body[m.jnt_bodyid.numpy()[twist]] = True
  dofnum = m.body_dofnum.numpy()
  moving = (dofnum > 0) & ~twist_body
  rooted = m.dof_parentid.numpy()[m.body_dofadr.numpy()[moving]] == -1
  checks = (
    (np.any((flex_dim != 1) & (flex_dim != 3)), "flexes with dimension other than 1 or 3 (2D shells)"),
    (np.any(m.flex_interp.numpy() != 0), "interpolated flexes"),
    (m.has_non_simple_flex or not np.all(m.flex_simple.numpy()), "flex vertices on bodies that are not 3-slider bodies"),
    (
      m.has_flex_edge_stiff_damp or np.any(m.flex_edgestiffness.numpy() != 0.0) or np.any(m.flex_edgedamping.numpy() != 0.0),
      "flex edge stiffness or damping",
    ),
    (np.any((flex_eq != 0) & (flex_eq != 1)), "flex strain equality constraints"),
    (np.any(m.flex_plasticmode.numpy() != 0), "flex plasticity"),
    (
      np.any(m.jnt_type.numpy()[~twist] != JointType.SLIDE),
      "joints other than the slide joints of flex vertex bodies and the twist hinges of 1D rods (rigid bodies)",
    ),
    (
      not (np.all(dofnum[moving] == 3) and np.all(m.body_simple.numpy()[moving] == 2) and np.all(rooted)),
      "moving bodies that are not free-standing 3-slider bodies",
    ),
    (np.any(m.eq_type.numpy() != EqType.FLEX), "equality constraints other than flex edge equality"),
    (np.any(m.body_gravcomp.numpy() != 0.0), "gravity compensation"),
    (np.any(m.jnt_limited.numpy() != 0), "joint limits"),
    (np.any(m.jnt_stiffness.numpy() != 0.0) or np.any(m.jnt_stiffnesspoly.numpy() != 0.0), "joint stiffness"),
    (np.any(m.dof_damping.numpy() != 0.0) or np.any(m.dof_dampingpoly.numpy() != 0.0), "joint damping"),
    (np.any(m.dof_frictionloss.numpy() != 0.0), "joint friction loss"),
    (
      d.njmax and d.naconmax and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT)),
      "contacts (disable contacts or constraints; contact rows are not differentiated)",
    ),
  )
  for unsupported_flag, reason in checks:
    if unsupported_flag:
      return (reason,)

  if m.eq_flex_adr.size and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.EQUALITY)):
    # copy_state_step requires d_out to match d, so the row capacity is checked on d alone.
    flexid = m.eq_obj1id.numpy()[m.eq_flex_adr.numpy()]
    rows = int(np.sum(m.flex_efcnum.numpy()[flexid]))
    nnz = int(np.sum(m.flex_efcnnz.numpy()[flexid]))
    if d.njmax < rows:
      return (f"d.njmax ({d.njmax}) smaller than flex equality rows ({rows})",)
    if m.is_sparse and d.njmax_nnz < nnz:
      return (f"d.njmax_nnz ({d.njmax_nnz}) smaller than flex equality Jacobian nonzeros ({nnz})",)

  reason = flex_rod.rod_reason(m) or _snh_reason(m)
  if reason:
    return (reason,)
  for name, values in (("flex_damping", m.flex_damping.numpy()), ("opt.timestep", m.opt.timestep.numpy())):
    if not np.all(np.isfinite(values)):
      return (f"non-finite {name}",)
    if np.any(values < 0.0):
      return (f"negative {name}",)
  return ()


@event_scope
def solve_backward(m: Model, d_bwd: Data, hessian_rhs: wp.array, lam: wp.array, overflow_out: wp.array):
  """Solve H * lam = hessian_rhs with the forward's CG solver or matrix-free PCG.

  H is the effective metric plus J' * D * J over the flex edge equality rows. An adjoint solve
  that does not converge within opt.iterations sets OverflowType.ITERATIONS on overflow_out.
  """
  if smooth.skip_qacc_smooth(m, d_bwd):
    # The forward skipped the metric factorization: rebuild it in scratch.
    names = ("efm_ca", "efm_as", "qH", "qHLD", "qHDiagInv", "efm_L_val")
    d_bwd = dataclasses.replace(d_bwd, **{name: wp.empty_like(vars(d_bwd)[name], requires_grad=False) for name in names})
    derivative.eff_actuation(dataclasses.replace(m, opt=dataclasses.replace(m.opt, run_qacc_smooth=True)), d_bwd)

  # Solver outputs go to scratch so a repeated backward pass leaves d_out unchanged.
  names = ("qfrc_constraint", "solver_niter", "overflow")
  efc = dataclasses.replace(
    d_bwd.efc, **{name: wp.empty_like(vars(d_bwd.efc)[name], requires_grad=False) for name in ("Ma", "force", "state")}
  )
  d_bwd = dataclasses.replace(d_bwd, efc=efc, **{name: wp.zeros_like(vars(d_bwd)[name], requires_grad=False) for name in names})
  if _has_edge_equality(m, d_bwd):
    _cg_constrained_solve(m, d_bwd, lam, hessian_rhs, overflow_out)
  else:
    _metric_solve(m, d_bwd, lam, hessian_rhs, overflow_out)


def _has_edge_equality(m: Model, d: Data) -> bool:
  return bool(m.eq_flex_adr.size and d.njmax and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.EQUALITY)))


@event_scope
def flex_backward(m: Model, d_out: Data, d_bwd: Data, bc: BackwardContext):
  """Contract flex elasticity and edge equality forces with the implicit multiplier.

  Accumulates the state derivative of lam' * g into bc.res_qpos and bc.res_qvel (its negative
  into bc.adj_qpos and bc.adj_qvel for rod twist joints) and the gradients of flex_stiffness,
  flex_bending, flex_damping, flexedge_length0, eq_solref and eq_solimp. On 1D rod chains it also
  maps the d_out.plastic gradient to the input state.
  """
  shape = (d_bwd.nworld, m.nflexvert)
  det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  # The stretch forces, Hessians, dampers and edge equalities act on world-frame vertices.
  xlam = wp.empty(shape, dtype=wp.vec3, requires_grad=False)
  xacc = wp.empty(shape, dtype=wp.vec3, requires_grad=False)
  xvel = wp.empty(shape, dtype=wp.vec3, requires_grad=False)
  passive.flex_gather(m, d_bwd, xlam, bc.lam)
  passive.flex_gather(m, d_bwd, xacc, d_bwd.qacc)
  passive.flex_gather(m, d_bwd, xvel, d_bwd.qvel)
  adj_xpos = wp.zeros(shape, dtype=wp.vec3, requires_grad=False)
  adj_xvel = wp.zeros(shape, dtype=wp.vec3, requires_grad=False)

  # Per-law guards avoid compiling unused module="unique" kernels.
  if m.nflexelem and m.nflexstiffness:
    phi = wp.empty((d_bwd.nworld, m.nflexelem), dtype=float, requires_grad=False)
    adj_phi = wp.ones_like(phi, requires_grad=False)
    wp.launch(
      _flex3d_phi_default(det_atomics),
      dim=phi.shape,
      inputs=[
        m.opt.timestep,
        m.flex_dim,
        m.flex_vertadr,
        m.flex_edgeadr,
        m.flex_elemadr,
        m.flex_elemdataadr,
        m.flex_stiffnessadr,
        m.flex_elemedgeadr,
        m.flex_elem,
        m.flex_elemedge,
        m.flexedge_length0,
        m.flex_stiffness,
        m.flex_damping,
        m.flex_rigid,
        m.flexedge_J_rownnz,
        m.flex_elemflexid,
        d_bwd.flexvert_xpos,
        xvel,
        xlam,
        xacc,
      ],
      outputs=[phi],
      adj_inputs=[
        *[None] * 10,
        m.flexedge_length0.grad,
        m.flex_stiffness.grad,
        m.flex_damping.grad,
        None,
        None,
        None,
        adj_xpos,
        adj_xvel,
        None,
        None,
      ],
      adj_outputs=[adj_phi],
      adjoint=True,
    )
    if m.has_flex_snh:
      # The projection is differentiated at a frozen eigensystem; frozen inputs must not alias
      # an array whose gradient Warp would pick up implicitly.
      stiffness = wp.clone(m.flex_stiffness, requires_grad=False) if m.flex_stiffness.requires_grad else m.flex_stiffness
      damping = wp.clone(m.flex_damping, requires_grad=False) if m.flex_damping.requires_grad else m.flex_damping
      length0 = wp.clone(m.flexedge_length0, requires_grad=False) if m.flexedge_length0.requires_grad else m.flexedge_length0
      wp.launch(
        _flex3d_phi_snh(det_atomics),
        dim=phi.shape,
        inputs=[
          m.opt.timestep,
          m.flex_dim,
          m.flex_vertadr,
          m.flex_edgeadr,
          m.flex_elemadr,
          m.flex_elemdataadr,
          m.flex_stiffnessadr,
          m.flex_elemedgeadr,
          m.flex_elem,
          m.flex_elemedge,
          m.flex_vert0,
          m.flexedge_length0,
          m.flex_size,
          m.flex_stiffness,
          m.flex_damping,
          m.flex_rigid,
          m.flex_elemflexid,
          d_bwd.flexvert_xpos,
          xvel,
          d_bwd.flexvert_xpos,
          xvel,
          stiffness,
          damping,
          length0,
          xlam,
          xacc,
          _SNH_MODES,
        ],
        outputs=[phi],
        adj_inputs=[
          *[None] * 10,
          None,
          m.flexedge_length0.grad,
          None,
          m.flex_stiffness.grad,
          m.flex_damping.grad,
          None,
          None,
          adj_xpos,
          adj_xvel,
          *[None] * 7,
          _SNH_MODES,
        ],
        adj_outputs=[adj_phi],
        adjoint=True,
      )

  if m.nflexrodhinge:
    flex_rod.rod_backward(m, d_out, d_bwd, bc, xvel, xlam, xacc, adj_xpos, adj_xvel)

  if _has_edge_equality(m, d_bwd):
    phi = wp.empty((d_bwd.nworld, m.eq_flex_adr.size, m.nflexedge), dtype=float, requires_grad=False)
    wp.launch(
      _flex_eq_phi(det_atomics),
      dim=phi.shape,
      inputs=[
        m.opt.timestep,
        m.flex_vertadr,
        m.flex_edgeadr,
        m.flex_edgenum,
        m.flex_edge,
        m.flexedge_length0,
        m.flexedge_invweight0,
        m.eq_obj1id,
        m.eq_solref,
        m.eq_solimp,
        m.eq_flex_adr,
        m.flexedge_efcadr,
        d_bwd.eq_active,
        d_bwd.flexvert_xpos,
        xvel,
        xlam,
        xacc,
      ],
      outputs=[phi],
      adj_inputs=[
        *[None] * 5,
        m.flexedge_length0.grad,
        None,
        None,
        m.eq_solref.grad,
        m.eq_solimp.grad,
        None,
        None,
        None,
        adj_xpos,
        adj_xvel,
        None,
        None,
      ],
      adj_outputs=[wp.ones_like(phi, requires_grad=False)],
      adjoint=True,
    )

  # phi is -lam' * g, and _write_state subtracts the residual derivative.
  passive.flex_scatter(m, d_bwd, bc.res_qpos, adj_xpos, scale=-1.0)
  passive.flex_scatter(m, d_bwd, bc.res_qvel, adj_xvel, scale=-1.0)
