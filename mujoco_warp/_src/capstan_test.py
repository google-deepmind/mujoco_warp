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

import numpy as np
import warp as wp
from absl.testing import absltest

from mujoco_warp._src import capstan
from mujoco_warp._src import types


def _dense_kkt_active_set_f64(
  beta: np.ndarray,
  w_grp: np.ndarray,
  Tref: float,
  R_vec: np.ndarray,
  x_vec: np.ndarray,
) -> tuple[np.ndarray, float, int]:
  """Independent float64 dense KKT active-set reference."""
  M = len(beta)
  if M <= 0 or Tref <= 1e-15:
    return np.zeros(M, dtype=np.float64), 0.0, 0

  em = np.exp(-beta)
  ep = np.exp(beta)
  sigma = [2 if beta[m] <= 0.0 else 0 for m in range(M)]
  T_curr = np.full(M + 1, float(Tref), dtype=np.float64)

  clus_of = np.zeros(M + 1, dtype=int)
  mult_in = np.ones(M + 1, dtype=np.float64)
  G = 1
  for _ in range(10 * M + 20):
    clus_of[0] = 0
    mult_in[0] = 1.0
    G = 1
    for m in range(M):
      sm = sigma[m]
      if sm != 0:
        r = ep[m] if sm == 1 else (em[m] if sm == -1 else 1.0)
        clus_of[m + 1] = clus_of[m]
        mult_in[m + 1] = mult_in[m] * r
      else:
        clus_of[m + 1] = G
        mult_in[m + 1] = 1.0
        G += 1

    cmax = np.zeros(G, dtype=np.float64)
    for g in range(M + 1):
      cg = clus_of[g]
      if mult_in[g] > cmax[cg]:
        cmax[cg] = mult_in[g]
    for g in range(M + 1):
      mult_in[g] /= cmax[clus_of[g]]

    wc = np.zeros(G, dtype=np.float64)
    for g in range(M + 1):
      wc[clus_of[g]] += w_grp[g] * mult_in[g]

    if G == 1:
      tau = np.array([Tref / max(1e-30, wc[0])], dtype=np.float64)
    else:
      B = np.zeros((M, G), dtype=np.float64)
      for m in range(M):
        B[m, clus_of[m + 1]] += mult_in[m + 1]
        B[m, clus_of[m]] -= mult_in[m]
      Q = (B.T * R_vec[None, :]) @ B
      rhs_b = B.T @ x_vec
      s_w = max(float(np.max(np.abs(Q))), 1e-30) / max(float(np.max(np.abs(wc))), 1e-30)
      K = np.zeros((G + 1, G + 1), dtype=np.float64)
      K[:G, :G] = Q
      K[:G, G] = wc * s_w
      K[G, :G] = wc * s_w
      rhs = np.zeros(G + 1, dtype=np.float64)
      rhs[:G] = -rhs_b
      rhs[G] = Tref * s_w
      tau = np.linalg.solve(K, rhs)[:G]

    T_trial = mult_in * tau[clus_of]

    alpha_min = 1.0
    blk = None
    for m in range(M):
      if sigma[m] == 0:
        loc_T = max(abs(T_trial[m]), abs(T_trial[m + 1]), 1e-300)
        hp_t = (1.0 - em[m]) * T_trial[m] - em[m] * (T_trial[m + 1] - T_trial[m])
        if hp_t < -1e-12 * loc_T:
          hp_c = max(0.0, (1.0 - em[m]) * T_curr[m] - em[m] * (T_curr[m + 1] - T_curr[m]))
          a = hp_c / max(1e-30, hp_c - hp_t)
          if a < alpha_min:
            alpha_min = a
            blk = (m, 1)
        hm_t = (T_trial[m + 1] - T_trial[m]) - (em[m] - 1.0) * T_trial[m]
        if hm_t < -1e-12 * loc_T:
          hm_c = max(0.0, (T_curr[m + 1] - T_curr[m]) - (em[m] - 1.0) * T_curr[m])
          a = hm_c / max(1e-30, hm_c - hm_t)
          if a < alpha_min:
            alpha_min = a
            blk = (m, -1)
    if blk is not None:
      T_curr = (1.0 - alpha_min) * T_curr + alpha_min * T_trial
      sigma[blk[0]] = blk[1]
      continue

    T_curr = T_trial
    f_c = np.zeros(M, dtype=np.float64)
    for m in range(M):
      if sigma[m] == 0:
        f_c[m] = T_curr[m + 1] - T_curr[m]
      elif sigma[m] == 1:
        f_c[m] = (ep[m] - 1.0) * T_curr[m]
      elif sigma[m] == -1:
        f_c[m] = (em[m] - 1.0) * T_curr[m]
    gf = R_vec * f_c + x_vec
    gfa = np.abs(R_vec * f_c)
    for m in range(M):
      if sigma[m] == 0:
        gfa[m] = max(gfa[m], R_vec[m] * max(abs(T_curr[m]), abs(T_curr[m + 1])))
    gfa += np.abs(x_vec)
    gradT = np.zeros(M + 1, dtype=np.float64)
    gradT[:-1] -= gf
    gradT[1:] += gf
    gradTa = np.zeros(M + 1, dtype=np.float64)
    gradTa[:-1] += gfa
    gradTa[1:] += gfa
    p = int(np.argmax(wc))
    nu = -sum(mult_in[g] * gradT[g] for g in range(M + 1) if clus_of[g] == p) / max(1e-30, wc[p])
    rhs_kkt = gradT + nu * w_grp
    rhs_abs = gradTa + abs(nu) * w_grp
    min_lam = 0.0
    drop_m = -1
    g = M
    while g >= 0:
      c = clus_of[g]
      gs = g
      while gs > 0 and clus_of[gs - 1] == c:
        gs -= 1
      b_lam, b_mag, b_s = {}, {}, {}
      rem, rema, qbs = rhs_kkt[g] * mult_in[g], rhs_abs[g] * mult_in[g], mult_in[g]
      for m in range(g - 1, gs - 1, -1):
        if sigma[m] in (1, -1):
          b_lam[m] = -rem if sigma[m] == 1 else rem
          b_mag[m] = rema
          b_s[m] = qbs
        rem += rhs_kkt[m] * mult_in[m]
        rema += rhs_abs[m] * mult_in[m]
        qbs = max(qbs, mult_in[m])
      frem, frema, pfs = 0.0, 0.0, 0.0
      for m in range(gs, g):
        frem += rhs_kkt[m] * mult_in[m]
        frema += rhs_abs[m] * mult_in[m]
        pfs = max(pfs, mult_in[m])
        if m in b_lam and frema < b_mag[m]:
          b_lam[m] = frem if sigma[m] == 1 else -frem
          b_mag[m] = frema
          b_s[m] = pfs
      base_d = float(np.max(np.abs(x_vec))) + float(np.max(np.abs(R_vec * f_c))) + 1e-30
      for m, lv in b_lam.items():
        val = lv + 1e-11 * (b_mag[m] + base_d * b_s[m])
        if val < min_lam:
          min_lam = val
          drop_m = m
      g = gs - 1
    if drop_m < 0:
      break
    sigma[drop_m] = 0

  f = np.zeros(M, dtype=np.float64)
  for m in range(M):
    if sigma[m] == 0:
      f[m] = T_curr[m + 1] - T_curr[m]
    elif sigma[m] == 1:
      f[m] = (ep[m] - 1.0) * T_curr[m]
    elif sigma[m] == -1:
      f[m] = (em[m] - 1.0) * T_curr[m]
  cost = float(-np.dot(x_vec, f) - 0.5 * np.dot(R_vec, f * f))
  return f, cost, G - 1


@wp.kernel(enable_backward=False)
def _project_kernel(
  # In:
  nbend_in: wp.array[int],
  beta_in: wp.array[types.vec8],
  w_in: wp.array[types.vec9],
  Tref_in: wp.array[float],
  R_in: wp.array[types.vec8],
  x_in: wp.array[types.vec8],
  dir_in: wp.array[types.vec8],
  # Out:
  f_out: wp.array[types.vec8],
  cost_out: wp.array[float],
  curv_out: wp.array[float],
  H_out: wp.array3d[float],
  sig_out: wp.array[int],
  rank_out: wp.array[int],
):
  bid = wp.tid()
  nbend = nbend_in[bid]
  up, dn, em, eq, w, R, x = capstan.capstan_pad(nbend, beta_in[bid], w_in[bid], R_in[bid], x_in[bid])
  c = wp.max(0.0, Tref_in[bid])
  f, cost, sig, rank = capstan.capstan_project_padded(up, dn, em, eq, w, c, R, x, 0, False)
  f_out[bid] = f
  cost_out[bid] = cost
  sig_out[bid] = sig
  rank_out[bid] = rank
  d = dir_in[bid]
  for k in range(capstan.MAX_CAP_BENDS):
    d[k] = wp.where(k < nbend, d[k], 0.0)
  curv = float(0.0)
  if rank > 0:
    _t, df, _n, _du, _ok = capstan.capstan_face(sig, up, dn, em, w, 0.0, R, d)
    curv = wp.max(0.0, -wp.dot(d, df))
    for j in range(nbend):
      e = types.vec8(0.0)
      e[j] = 1.0
      _t, df, _n, _du, _ok = capstan.capstan_face(sig, up, dn, em, w, 0.0, R, e)
      for k in range(nbend):
        H_out[bid, k, j] = -df[k]
  curv_out[bid] = curv


@wp.kernel(enable_backward=False)
def _line_walk_kernel(
  # In:
  nbend_in: wp.array[int],
  beta_in: wp.array[types.vec8],
  w_in: wp.array[types.vec9],
  Tref_in: wp.array[float],
  R_in: wp.array[types.vec8],
  x0_in: wp.array[types.vec8],
  dx_in: wp.array[types.vec8],
  a_s_in: wp.array[float],
  ds_s_in: wp.array[float],
  alpha_in: wp.array[float],
  # Out:
  res_out: wp.array[wp.vec3],
):
  bid = wp.tid()
  nbend = nbend_in[bid]
  up, dn, em, eq, w, R, x0 = capstan.capstan_pad(nbend, beta_in[bid], w_in[bid], R_in[bid], x0_in[bid])
  dx = dx_in[bid]
  for k in range(capstan.MAX_CAP_BENDS):
    dx[k] = wp.where(k < nbend, dx[k], 0.0)
  c = wp.max(0.0, Tref_in[bid])
  a_s = a_s_in[bid]
  _f, _cost, sig, _rank = capstan.capstan_project_padded(up, dn, em, eq, w, c, R, x0 + a_s * dx, 0, False)
  res_out[bid] = capstan.capstan_line_walk(up, dn, em, eq, w, c, R, x0, dx, a_s, ds_s_in[bid], sig, alpha_in[bid])


def _pack_blocks(rows):
  n = len(rows)
  M = np.zeros(n, np.int32)
  beta = np.zeros((n, 8), np.float32)
  w = np.zeros((n, 9), np.float32)
  Tref = np.zeros(n, np.float32)
  R = np.ones((n, 8), np.float32)
  x = np.zeros((n, 8), np.float32)
  for i, (b, wi, tr, ri, xi) in enumerate(rows):
    m = len(b)
    M[i] = m
    beta[i, :m] = b
    w[i, : m + 1] = wi
    Tref[i] = tr
    R[i, :m] = ri
    x[i, :m] = xi
  return M, beta, w, Tref, R, x


def _random_blocks(rng, n):
  """Random blocks in six regimes.

  Standard, R spread 1e8, tiny Tref, zero angles, moderate/large beta.
  """
  M = rng.integers(1, capstan.MAX_CAP_BENDS + 1, size=n).astype(np.int32)
  beta = np.zeros((n, 8), dtype=np.float32)
  w = np.zeros((n, 9), dtype=np.float32)
  Tref = np.zeros(n, dtype=np.float32)
  R = np.ones((n, 8), dtype=np.float32)
  x = np.zeros((n, 8), dtype=np.float32)
  regime = np.arange(n) % 6
  for i in range(n):
    m = int(M[i])
    rule = i % 4
    if rule == 0:
      w[i, 0] = 1.0
    elif rule == 1:
      w[i, m] = 1.0
    elif rule == 2:
      w[i, : m + 1] = 1.0 / (m + 1)
    else:
      wt = rng.uniform(0.05, 1.0, size=m + 1)
      w[i, : m + 1] = wt / wt.sum()
    b = rng.uniform(0.05, 1.2, size=m)
    Tref[i] = 10.0 ** rng.uniform(0.0, 2.0)
    R[i, :m] = 10.0 ** rng.uniform(-3.0, 1.0, size=m)
    x[i, :m] = rng.normal(0.0, 20.0, size=m)
    if regime[i] == 1:
      R[i, :m] = 10.0 ** rng.uniform(-6.0, 2.0, size=m)
    elif regime[i] == 2:
      Tref[i] = 0.0 if i % 24 == 2 else 10.0 ** rng.uniform(-12.0, -4.0)
    elif regime[i] == 3:
      mask = rng.random(m) < 0.5
      if i % 30 == 3:
        mask[:] = True
      b[mask] = 0.0
    elif regime[i] == 4:
      b = rng.uniform(0.4, 1.8, size=m)
    elif regime[i] == 5:
      m = 4 + (i // 6) % 5
      M[i] = m
      w[i, :] = 0.0
      if rule == 0:
        w[i, 0] = 1.0
      elif rule == 1:
        w[i, m] = 1.0
      else:
        wt = rng.uniform(0.05, 1.0, size=m + 1)
        w[i, : m + 1] = wt / wt.sum()
      b = rng.uniform(0.5 * capstan.BETA_MAX, capstan.BETA_MAX, size=m)
      Tref[i] = rng.uniform(0.5, 5.0)
      R[i, :m] = rng.uniform(0.1, 10.0, size=m)
      x[i, :m] = rng.uniform(-200.0, 200.0, size=m)
    beta[i, :m] = b
  return M, beta, w, Tref, R, x, regime


def _launch_project(M, beta, w, Tref, R, x, d=None, return_meta=False):
  n = M.shape[0]
  if d is None:
    d = np.zeros((n, 8), dtype=np.float32)
  f, cost, curv = wp.full(n, wp.inf, dtype=types.vec8), wp.full(n, wp.inf, dtype=float), wp.full(n, wp.inf, dtype=float)
  H, sig, rank = wp.zeros((n, 8, 8), dtype=float), wp.full(n, -1, dtype=int), wp.full(n, -1, dtype=int)
  wp.launch(
    _project_kernel,
    dim=n,
    inputs=[
      wp.array(M, dtype=int),
      wp.array(beta, dtype=types.vec8),
      wp.array(w, dtype=types.vec9),
      wp.array(Tref, dtype=float),
      wp.array(R, dtype=types.vec8),
      wp.array(x, dtype=types.vec8),
      wp.array(d, dtype=types.vec8),
    ],
    outputs=[f, cost, curv, H, sig, rank],
  )
  out = (f.numpy(), cost.numpy(), curv.numpy(), H.numpy())
  return (*out, sig.numpy(), rank.numpy()) if return_meta else out


def _launch_line_walk(M, beta, w, Tref, R, x0, dx, a_s, ds_s, alpha):
  res = wp.full(M.shape[0], wp.inf, dtype=wp.vec3)
  wp.launch(
    _line_walk_kernel,
    dim=M.shape[0],
    inputs=[
      wp.array(M, dtype=int),
      wp.array(beta, dtype=types.vec8),
      wp.array(w, dtype=types.vec9),
      wp.array(Tref, dtype=float),
      wp.array(R, dtype=types.vec8),
      wp.array(x0, dtype=types.vec8),
      wp.array(dx, dtype=types.vec8),
      wp.array(a_s, dtype=float),
      wp.array(ds_s, dtype=float),
      wp.array(alpha, dtype=float),
    ],
    outputs=[res],
  )
  return res.numpy()


class CapstanTest(absltest.TestCase):
  """Tests of the capstan block projection, line search and Hessian."""

  def test_random_blocks(self):
    """Force and cost match a float64 dense active-set reference."""
    n = 1_200
    rng = np.random.default_rng(2026)
    M, beta, w, Tref, R, x, regime = _random_blocks(rng, n)
    f, cost, _, _ = _launch_project(M, beta, w, Tref, R, x)
    self.assertTrue(np.all(np.isfinite(f)) and np.all(np.isfinite(cost)))

    ferr = np.zeros(n)
    cerr = np.zeros(n)
    for i in range(n):
      m = int(M[i])
      f_ref, c_ref, _ = _dense_kkt_active_set_f64(
        beta[i, :m].astype(np.float64),
        w[i, : m + 1].astype(np.float64),
        float(Tref[i]),
        R[i, :m].astype(np.float64),
        x[i, :m].astype(np.float64),
      )
      ferr[i] = np.linalg.norm(f[i, :m] - f_ref) / max(1e-9, np.linalg.norm(f_ref) + float(Tref[i]))
      cerr[i] = abs(float(cost[i]) - c_ref) / max(1e-9, abs(c_ref))
    for r, tol in ((0, 1e-5), (1, 1e-4), (2, 1e-5), (3, 1e-5), (4, 1e-4), (5, 1e-4)):
      self.assertLess(np.percentile(ferr[regime == r], 99), tol, f"regime {r}")
      self.assertLess(np.percentile(cerr[regime == r], 99), 1e-4, f"regime {r}")
    # at R spread 1e8 (regime 1), one ULP of |x/R| moves f by a few 1e-3 without FMA (CPU -O0)
    self.assertLess(ferr[regime != 1].max(), 2e-3, f"block {np.argmax(np.where(regime != 1, ferr, 0.0))}")
    self.assertLess(ferr.max(), 5e-3, f"block {np.argmax(ferr)}")
    self.assertLess(cerr[regime != 1].max(), 5e-3, f"block {np.argmax(np.where(regime != 1, cerr, 0.0))}")
    self.assertLess(cerr.max(), 1e-2, f"block {np.argmax(cerr)}")

  def test_curvature_and_hessian(self):
    """The face Hessian is symmetric, matches s'' along a direction and differences of -f."""
    n = 256
    rng = np.random.default_rng(99)
    M, beta, w, Tref, R, x, _ = _random_blocks(rng, n)
    d = rng.normal(0.0, 1.0, size=(n, 8)).astype(np.float32)
    f, _, curv, H = _launch_project(M, beta, w, Tref, R, x, d)
    h = 1.0e-2
    fp = _launch_project(M, beta, w, Tref, R, (x + h * d).astype(np.float32), d)[0]
    fm = _launch_project(M, beta, w, Tref, R, (x - h * d).astype(np.float32), d)[0]
    nfd = 0
    for i in range(n):
      m = int(M[i])
      Hi = H[i, :m, :m].astype(np.float64)
      di = d[i, :m].astype(np.float64)
      np.testing.assert_allclose(Hi, Hi.T, atol=1e-5 * max(1.0, np.max(np.abs(Hi))))
      self.assertAlmostEqual(float(curv[i]), float(di @ Hi @ di), delta=1e-4 * max(1.0, abs(float(di @ Hi @ di))))
      fd = -(fp[i, :m] - fm[i, :m]).astype(np.float64) / (2.0 * h)
      if np.allclose(fp[i, :m] - f[i, :m], f[i, :m] - fm[i, :m], atol=1e-4 * max(1.0, np.max(np.abs(f[i, :m])))):
        np.testing.assert_allclose(Hi @ di, fd, atol=2e-2 * max(1.0, np.max(np.abs(fd))))
        nfd += 1
    self.assertGreater(nfd, n // 2)

  def test_large_beta(self):
    """Bend exponents up to 100 (beyond float32's exp range) keep finite forces and their bounds."""
    for b in (6.0, 20.0, 100.0):
      xs = np.array([-1000.0, -0.1, 0.1, 1000.0], np.float32)
      rows = [([b], [1.0, 0.0], 2.0, [0.5], [xv]) for xv in xs]
      f, cost, _, _ = _launch_project(*_pack_blocks(rows))
      expect = np.clip(-xs.astype(np.float64) / 0.5, 2.0 * np.expm1(-b), 2.0 * np.expm1(b))
      np.testing.assert_allclose(f[:, 0], expect, rtol=1e-5, atol=1e-5, err_msg=f"beta {b}")
      self.assertTrue(np.all(np.isfinite(cost)))

      rows3 = [
        (
          [b, 0.5, b],
          [0.2, 0.3, 0.4, 0.1],
          2.0,
          [0.5, 2.0, 1.0],
          [1e3 if i & 1 else -1e3, 30.0 if i & 2 else -30.0, 1e3 if i & 4 else -1e3],
        )
        for i in range(8)
      ]
      M, beta, w, Tref, R, x = _pack_blocks(rows3)
      f, cost, _, _ = _launch_project(M, beta, w, Tref, R, x)
      for i in range(8):
        f_ref, c_ref, _ = _dense_kkt_active_set_f64(
          np.minimum(beta[i, :3], capstan.BETA_MAX).astype(np.float64),
          w[i, :4].astype(np.float64),
          2.0,
          R[i, :3].astype(np.float64),
          x[i, :3].astype(np.float64),
        )
        np.testing.assert_allclose(f[i, :3], f_ref, atol=1e-5 * max(1.0, np.max(np.abs(f_ref))), err_msg=f"b={b} i={i}")
        self.assertAlmostEqual(float(cost[i]), c_ref, delta=1e-5 * max(1.0, abs(c_ref)))

  def test_line_walk_increment(self):
    """capstan_line_walk returns accurate increments s(a) - s(0) even when s(0) is large."""
    c1 = float(np.float32(10.0) * np.expm1(1.0))
    xa = [8.6, -8.6, 8.6, -8.6]
    da = [1e-6, 2e-6, -1e-6, 0.5e-6]
    specs = [
      ([1.0] * 4, [1.0, 0, 0, 0, 0], 100.0, [1.0] * 4, xa, da, 0.0, 0.0, -0.1),
      ([1.0], [1.0, 0.0], 10.0, [1.0], [-1000.0], [1e-4], 0.0, 0.0, -0.05),
      ([1.0], [1.0, 0.0], 10.0, [1.0], [0.0], [-1.0], 0.0, 0.0, 20.0),
      ([1.0], [1.0, 0.0], 10.0, [1.0], [0.0], [-1.0], c1, 0.5 * c1 * c1, 20.0),
    ]
    M, beta, w, Tref, R, x0 = _pack_blocks([s[:5] for s in specs])
    dx = np.zeros((len(specs), 8), np.float32)
    for i, s in enumerate(specs):
      dx[i, : len(s[5])] = s[5]
    a_s = np.array([s[6] for s in specs], np.float32)
    ds_s = np.array([s[7] for s in specs], np.float32)
    alpha = np.array([s[8] for s in specs], np.float32)
    got = _launch_line_walk(M, beta, w, Tref, R, x0, dx, a_s, ds_s, alpha).astype(np.float64)
    xa64, da64 = np.array(xa), np.array(da)
    expected = [
      (-0.1 * xa64 @ da64 + 0.005 * da64 @ da64, (xa64 - 0.1 * da64) @ da64, da64 @ da64),
      (0.05 * 1e-4 * c1, -1e-4 * c1, 0.0),
      (c1 * 20.0 - 0.5 * c1 * c1, c1, 0.0),
      (c1 * 20.0 - 0.5 * c1 * c1, c1, 0.0),
    ]
    for i, e in enumerate(expected):
      e_arr = np.array(e)
      np.testing.assert_array_less(np.abs(got[i] - e_arr), 1e-4 * np.abs(e_arr) + 1e-12, err_msg=f"case {i}")

  def test_line_walk(self):
    """capstan_line_walk matches float64 reference.

    Checks standard/large-beta blocks, c=0, and rescaled faces.
    """
    rng = np.random.default_rng(1337)
    rows, dxs, a_ss, ds_ss, alphas = [], [], [], [], []
    for k in range(12):
      m = 4 + k % 5
      b = rng.uniform(8.0, capstan.BETA_MAX, m) if k >= 6 else rng.uniform(0.1, 1.8, m)
      wt = rng.uniform(0.05, 1.0, m + 1)
      wt /= wt.sum()
      tr = float(rng.uniform(0.5, 4.0))
      ri = rng.uniform(0.2, 9.0, m)
      xi = rng.uniform(-150.0, 150.0, m)
      di = rng.uniform(-80.0, 80.0, m)
      for a in (0.1, 1.0, 3.5):
        rows.append((b, wt, tr, ri, xi))
        dxs.append(di)
        a_ss.append(0.0)
        ds_ss.append(0.0)
        alphas.append(a)
    # c = 0 guard and rescaled chained face (wumax < _WMIN).
    rows.append(([1.0, 1.0], [1.0, 0.0, 0.0], 0.0, [1.0, 1.0], [1.0, -1.0]))
    dxs.append([2.0, -2.0])
    a_ss.append(0.0)
    ds_ss.append(1.25)
    alphas.append(1.0)
    rows.append(([capstan.BETA_MAX] * 4, [0, 0, 0, 0, 1.0], 1e-12, [1.0] * 4, [1e4, 1e10, 1e10, 1e10]))
    dxs.append([-2e3, 0.0, 0.0, 0.0])
    a_ss.append(0.0)
    ds_ss.append(0.0)
    alphas.append(1.0)

    M, beta, w, Tref, R, x0 = _pack_blocks(rows)
    dx = np.zeros((len(rows), 8), np.float32)
    for i, di in enumerate(dxs):
      dx[i, : len(di)] = di
    got = _launch_line_walk(
      M, beta, w, Tref, R, x0, dx, np.array(a_ss, np.float32), np.array(ds_ss, np.float32), np.array(alphas, np.float32)
    )
    self.assertTrue(np.all(np.isfinite(got)))
    for i in range(len(rows) - 2):
      m = int(M[i])
      b64, w64, r64 = beta[i, :m].astype(np.float64), w[i, : m + 1].astype(np.float64), R[i, :m].astype(np.float64)
      x64, d64 = x0[i, :m].astype(np.float64), dx[i, :m].astype(np.float64)
      _, c0, _ = _dense_kkt_active_set_f64(b64, w64, float(Tref[i]), r64, x64)
      xa = (x64 + float(alphas[i]) * d64).astype(np.float32).astype(np.float64)
      fa, ca, _ = _dense_kkt_active_set_f64(b64, w64, float(Tref[i]), r64, xa)
      self.assertLess(abs(float(got[i, 0]) - (ca - c0)) / max(1.0, abs(ca - c0), abs(c0), abs(ca)), 5e-4, f"case {i} ds")
      sp_ref = float(-np.dot(d64, fa))
      self.assertLess(
        abs(float(got[i, 1]) - sp_ref) / max(1.0, abs(sp_ref), float(np.linalg.norm(d64)) * max(float(Tref[i]), 1.0)),
        5e-4,
        f"case {i} sp",
      )
      self.assertGreaterEqual(float(got[i, 2]), -1e-6, f"case {i} spp")
    np.testing.assert_allclose(got[-2], [1.25, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(got[-1, 1:], [-1.6e7, 4.0e6], rtol=1e-4)

  def test_face_tiny_weight_underflow(self):
    """Chained BETA_MAX bends anchored at the low-tension end stay finite and feasible."""
    clamp = float(capstan.BETA_MAX)
    em = np.exp(-clamp)
    rows, meta = [], []
    for rev in (0, 1):
      for m_b in (4, 5, 6, 7, 8):
        tr = 1e-12 if m_b == 4 else (1e-20 if m_b == 5 else 1e-28)
        wi = np.zeros(m_b + 1, np.float32)
        wi[0 if rev else m_b] = 1.0
        xi = np.full(m_b, (-1e12 if m_b > 6 else -1e4) if rev else (1e12 if m_b > 6 else 1e4), np.float32)
        if m_b <= 6:
          lo = 0 if rev else 1
          xi[lo : lo + m_b - 1] = -1e10 if rev else 1e10
        rows.append(([clamp] * m_b, wi, tr, [1.0] * m_b, xi))
        meta.append((rev, m_b, tr))
    f, cost, _, H = _launch_project(*_pack_blocks(rows))
    self.assertTrue(np.all(np.isfinite(f)) and np.all(np.isfinite(cost)) and np.all(np.isfinite(H)))
    for i, (rev, m_b, tr) in enumerate(meta):
      fg = f[i, :m_b].astype(np.float64)
      T = np.zeros(m_b + 1, np.float64)
      if rev:
        T[0] = float(np.float32(tr))
        T[1:] = T[0] + np.cumsum(fg)
      else:
        T[m_b] = float(np.float32(tr))
        T[:-1] = T[m_b] - np.cumsum(fg[::-1])[::-1]
      if m_b <= 6:
        exp_hi = tr * np.exp((m_b - 1) * clamp)
        self.assertAlmostEqual(abs(fg[m_b - 2 if rev else 1]), exp_hi, delta=1e-2 * exp_hi)
      sc = max(tr, float(np.max(np.abs(T))))
      self.assertTrue(np.all(T >= -1e-3 * sc))
      self.assertTrue(np.all(em * T[1:] - T[:-1] <= 1e-3 * sc) and np.all(em * T[:-1] - T[1:] <= 1e-3 * sc))

  def test_project_regressions(self):
    """Focused float32 projection regressions.

    Covers ratio rounding, large-beta slacks, last-anchor, valley drop, and local tol.
    """
    e12 = float(np.exp(12.0))
    up14 = float(np.exp(14.5)) - 1.0
    cases = [
      # ratio-test rounding (M=8)
      (
        [15.930834, 13.496862, 13.216522, 14.130097, 13.061803, 15.640358, 11.252941, 10.954211],
        [0.01892526, 0.20811798, 0.0180799, 0.20090514, 0.078273, 0.21882634, 0.02899292, 0.05338285, 0.17449664],
        2.251268,
        [0.06663518, 0.0037425, 0.00218844, 10.012863, 0.407203, 4.1980844, 0.02729637, 0.1153545],
        [8196.0244, 8231.634, 1746.3479, 3884.5947, -8686.679, -2982.9739, 1342.6908, -1015.0699],
        974491.2637345595,
      ),
      (
        [14.6256695, 11.641297, 10.640472, 13.954633, 14.809118, 12.771094, 15.424884, 9.989852],
        [0.0174221, 0.15410832, 0.12167826, 0.01874809, 0.22262965, 0.2321929, 0.12988229, 0.08474797, 0.01859043],
        4.389136,
        [36.300816, 4.2684183, 0.44786584, 0.08052441, 0.4408308, 0.05948388, 32.315838, 0.03154489],
        [-617.77625, 33.258423, 332.8941, -111.93866, 102.22764, -256.8423, -415.43475, -306.35333],
        71436.28516746113,
      ),
      # large-beta UP/LO slacks (beta=14.5), 6-bend cycling guard, and sum(beta)=36 det scaling
      ([14.5], [1.0, 0.0], 1.0, [1.0], [-10.0 * np.exp(14.5)], None),
      ([14.5], [0.0, 1.0], 1.0, [1.0], [10.0 * np.exp(14.5)], None),
      (
        [6.2831855, 12.566371, 18.849556, 25.132742, 34.557518, 40.840706],
        [1.0 / 7.0] * 7,
        45.20667,
        [1.0] * 6,
        [21.216705, -132.52156, 202.55026, -74.50208, 83.89896, -125.04486],
        41391.703,
      ),
      ([12.0] * 3, [1.0, 0, 0, 0], 1.0, [1.0] * 3, [-1e17] * 3, None),
      # FREE+LO last-anchor without float32 cancellation
      ([0.96, 0.96], [0.0, 0.0, 1.0], 100.0, [1.03e-3, 1.03e-3], [-2e-3, 1e5], None),
      # LO-EQ*-UP valley double-drop escapes cycling
      (
        [8.86043549, 6.29434061, 13.8766928, 12.516964],
        [0, 0, 0, 0, 1.0],
        0.034544386,
        [0.161616251, 1553611.75, 0.876985073, 4.27424212e-8],
        [0.000315436628, 5.41725731, -12.0617886, -2.58362675],
        51.307635,
      ),
      (
        [16.0] * 5,
        [0, 0, 0, 0, 0, 1.0],
        1.0,
        [44.83, 1.53e-4, 5.79e-3, 1.63e-1, 6.10e-4],
        [-222.18, 0.047, -1.23, 196.75, -6.0],
        119438.49,
      ),
      # bend-local dual tolerance & two-sided sweep selection
      (
        [12.8026495, 7.86144829, 9.21921253, 12.4077787, 8.18712902, 4.56363964],
        [1.0, 0, 0, 0, 0, 0, 0],
        57.3443718,
        [0.644959629, 0.00287024584, 0.00266164448, 0.0266697463, 0.051733207, 0.000633406162],
        [124.783272, 6.70722818, -2.03245163, 9.52154064, 4.63516378, -1.28202987],
        10075.414,
      ),
      (
        [10.8548355, 5.18049908, 4.75617313, 14.3358955],
        [0.2] * 5,
        1793.36145,
        [727.549683, 2.04163575e-6, 0.000708623731, 1237.05054],
        [-90.5279312, 10.9517889, -40.276741, -4.41051292],
        170899.92,
      ),
      (
        [10.8279572, 0.198003054],
        [1.0 - 0.921311021, 0.0, 0.921311021],
        0.001796155,
        [2.06245795e-6, 760287.312],
        [0.173472241, 166783.734],
        71.1282255,
      ),
      # large R[3] free bend (no 2-cycle, rank 5); 1e26-cancellation omitted
      # (unreachable via compiler)
      (
        [13.309329, 10.4515753, 12.9532633, 10.2770081, 14.4186029, 7.25123119],
        [0.0] * 6 + [1.0],
        341.737305,
        [0.9501279, 9.57865996e-6, 9.4849147e-6, 1403495.88, 0.0398833789, 7.89335047e-7],
        [-124.146492, -0.308917016, 877.688049, -4060.27222, -7860.64648, 0.00105513236],
        4.13831e10,
      ),
    ]
    rtols = {0: 1e-5, 1: 1e-5, 4: 1e-4, 7: 1e-3, 8: 1e-4, 9: 1e-3, 10: 1e-4, 11: 1e-4, 12: 1e-4}
    ranks = {7: 3, 8: 4, 9: 4, 10: 2, 11: 0, 12: 5}
    f, cost, curv, _, sig, rank = _launch_project(
      *_pack_blocks([c[:5] for c in cases]), d=np.ones((len(cases), 8), np.float32), return_meta=True
    )
    self.assertTrue(np.all(np.isfinite(f)) and np.all(np.isfinite(cost)))
    for i, rt in rtols.items():
      np.testing.assert_allclose(cost[i], cases[i][5], rtol=rt, atol=1e-2 if i == 11 else 0.0, err_msg=f"case {i}")
    for i, rk in ranks.items():
      self.assertTrue(int(sig[i]) >= 0 and int(rank[i]) == rk, (i, sig[i], rank[i]))
    self.assertEqual(int(sig[10]), (capstan._UP << 2) | (capstan._UP << 4) | sum(capstan._EQ << (2 * k) for k in range(4, 8)))
    np.testing.assert_allclose(f[10, :4], [0.1496, 38.17, 4425.69, -0.0112], rtol=1e-2, atol=1e-3)
    np.testing.assert_allclose(f[11, :2], [0.0023764007, -0.0004268876], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(f[2, 0], up14, rtol=1e-4)
    np.testing.assert_allclose(f[3, 0], -up14, rtol=1e-4)
    np.testing.assert_allclose(f[5, :3], [e12 - 1.0, e12**2 - e12, e12**3 - e12**2], rtol=1e-4)
    np.testing.assert_array_equal(curv[[2, 3, 5]], 0.0)
    np.testing.assert_allclose(f[6, 0], 2e-3 / 1.03e-3, rtol=1e-4)

  def test_line_piece_multiplier_noise(self):
    """Tiny negative dlam above -_DTOL_L * dmag does not drop bend 0 on a reachable c=1 state."""
    e = np.exp(1.0)
    d0, d1, wsum = e - 1.0, e * (e - 1.0), 0.5 * (1.0 + e * e)
    b2, w2 = types.vec8(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), types.vec9(0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    x_edge = types.vec8(1.0 - d0 / wsum, float(((-2.0 - 3e-5) * wsum - d0) / d1 - d1 / wsum), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dx_noise = types.vec8(1.0, float(((-2.0 + 1e-6) * wsum - d0) / d1), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dx_drop = types.vec8(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sig_2up = capstan._UP | (capstan._UP << 2) | sum(capstan._EQ << (2 * k) for k in range(2, 8))
    out_f, out_s = wp.full(3, -1.0, dtype=float), wp.full(2, -1, dtype=int)
    for dx, keep in ((dx_noise, True), (dx_drop, False)):
      wp.launch(_line_piece_noise_kernel, dim=1, inputs=[b2, w2, x_edge, dx], outputs=[out_f, out_s])
      tstep, dlam0, dmag0 = [float(v) for v in out_f.numpy()]
      self.assertEqual(int(out_s.numpy()[0]), sig_2up)
      self.assertTrue((-capstan._DTOL_L * dmag0 < dlam0 < 0.0 and tstep >= 1.0e29) if keep else tstep < 1.0)
      self.assertEqual(int(out_s.numpy()[1]), sig_2up if keep else (sig_2up & ~capstan._UP))

  def test_small_beta_slack_scale(self):
    """Term-matched em > 0.5 slack scales catch small-beta violations at all three sites."""
    b, c = 1.0e-6, 100.0
    f_bound = c * np.expm1(b) / (0.5 * (1.0 + np.exp(b)))
    f, _, _, _, _, rank = _launch_project(
      *_pack_blocks([([b], [0.5, 0.5], c, [1.0], [-2.1e-3]), ([b], [0.5, 0.5], c, [1.0], [2.1e-3])]),
      return_meta=True,
    )
    np.testing.assert_array_equal(rank, [0, 0])
    np.testing.assert_allclose(f[:, 0], [f_bound, -f_bound], rtol=1e-4)
    ok_out = wp.full(2, -1, dtype=int)
    wp.launch(_primal_ok_small_beta_kernel, dim=2, inputs=[wp.array([-2.1e-3, 2.1e-3], dtype=float)], outputs=[ok_out])
    np.testing.assert_array_equal(ok_out.numpy(), [0, 0])
    b2 = types.vec8(b, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    w2 = types.vec9(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    out_f, out_s = wp.full(3, -1.0, dtype=float), wp.full(2, -1, dtype=int)
    for dx0, code in ((-1.5e-3, capstan._UP), (1.5e-3, capstan._LO)):
      dx = types.vec8(dx0, 1.0e3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
      wp.launch(_line_piece_noise_kernel, dim=1, inputs=[b2, w2, types.vec8(0.0), dx], outputs=[out_f, out_s])
      self.assertAlmostEqual(float(out_f.numpy()[0]), 2.0e-3, delta=1e-4)
      self.assertEqual(int(out_s.numpy()[1]) & 3, code)

  def test_line_piece_wscale_resolve(self):
    """capstan_line_piece re-solves across wscale jumps and sets sig=-1 on solve failure."""
    f_out, i_out = wp.full(1, wp.inf, dtype=wp.vec4), wp.full(1, -2, dtype=int)
    f2, f7 = 0.1 * np.diff(np.exp(np.arange(3) * 8.0)), 1e-35 * np.diff(np.exp(np.arange(8) * 16.0))
    x2 = [[-10 * f2[0], -10 * f2[1]] + [0.0] * 6, [2 * f2[0], 20 * f2[1]] + [0.0] * 6]
    wp.launch(_line_piece_wscale_kernel, 1, [wp.vec4(2, 8, 0.1, 0.55), wp.array(x2, types.vec8)], [f_out, i_out])
    self.assertEqual(int(i_out.numpy()[0]), capstan._UP | sum(capstan._EQ << (2 * k) for k in range(2, 8)))
    np.testing.assert_allclose(*f_out.numpy()[0, :2], rtol=1e-6)
    f_out.fill_(wp.inf)
    i_out.fill_(-2)
    x7 = [[-10 * u for u in f7[:6]] + [0.0, 0.0], [0.0] * 6 + [-10 * f7[6], 0.0]]
    wp.launch(_line_piece_wscale_kernel, 1, [wp.vec4(7, 16, 1e-35, 0.2), wp.array(x7, types.vec8)], [f_out, i_out])
    self.assertTrue(int(i_out.numpy()[0]) == -1 and np.all(np.isfinite(f_out.numpy()[0, 2:])))


@wp.kernel(enable_backward=False)
def _primal_ok_small_beta_kernel(
  # In:
  x_in: wp.array[float],
  # Out:
  ok_out: wp.array[int],
):
  i = wp.tid()
  b = types.vec8(1.0e-6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  w = types.vec9(0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  x = types.vec8(x_in[i], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  up, dn, em, eq, wp_, rp, xp = capstan.capstan_pad(1, b, w, types.vec8(1.0), x)
  T, f, _lam, _u, _ok = capstan.capstan_face(eq, up, dn, em, wp_, 100.0, rp, xp)
  ok_out[i] = wp.where(capstan._primal_ok(eq, dn, em, T, f, capstan._TOL_P), 1, 0)


@wp.kernel(enable_backward=False)
def _line_piece_wscale_kernel(
  # In:
  cfg: wp.vec4,
  x_in: wp.array[types.vec8],
  # Out:
  f_out: wp.array[wp.vec4],
  i_out: wp.array[int],
):
  w = types.vec9(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  up, dn, em, eq, wp_, rp, xp = capstan.capstan_pad(int(cfg[0]), types.vec8(cfg[1]), w, types.vec8(1.0), x_in[0])
  _fp, _cp, s, _rk = capstan.capstan_project_padded(up, dn, em, eq, wp_, cfg[2], rp, xp, 0, False)
  T, f, lam, u, _ok = capstan.capstan_face(s, up, dn, em, wp_, cfg[2], rp, xp)
  mu = capstan.capstan_multipliers(s, up, dn, wp_, rp, xp, T, f, lam, u)
  t1, s1, _a, _b, l1, _c, _d, _e = capstan.capstan_line_piece(up, dn, em, wp_, cfg[2], rp, xp, x_in[1], s, T, f, lam, mu, u)
  _Tr, _fr, lr, _ur, _okr = capstan.capstan_face(s1, up, dn, em, wp_, cfg[2], rp, xp + t1 * x_in[1])
  lw = capstan.capstan_line_walk(up, dn, em, eq, wp_, cfg[2], rp, xp, x_in[1], 0.0, 0.0, s, cfg[3])
  f_out[0] = wp.vec4(l1, lr, lw[0], lw[1])
  i_out[0] = s1


@wp.kernel(enable_backward=False)
def _line_piece_noise_kernel(
  # In:
  b: types.vec8,
  w: types.vec9,
  x: types.vec8,
  dx: types.vec8,
  # Out:
  f_out: wp.array[float],
  sig_out: wp.array[int],
):
  up, dn, em, eq, wp_, rp, xp = capstan.capstan_pad(2, b, w, types.vec8(1.0), x)
  _f, _c, s, _rk = capstan.capstan_project_padded(up, dn, em, eq, wp_, 1.0, rp, xp, 0, False)
  T, f, lam, u, _ok = capstan.capstan_face(s, up, dn, em, wp_, 1.0, rp, xp)
  mu = capstan.capstan_multipliers(s, up, dn, wp_, rp, xp, T, f, lam, u)
  dT, df, dlam, _du, wu, wscale, _dok = capstan._face_solve(s, up, dn, em, wp_, 0.0, rp, dx)
  dmu, dmag, _dms = capstan._multipliers_wu(s, up, dn, wp_, wu, wscale, rp, dx, dT, df, dlam, u, 0.0, capstan._DTOL_L)
  tstep, sn, _Tn, _fn, _ln, _mn, _un, _df = capstan.capstan_line_piece(up, dn, em, wp_, 1.0, rp, xp, dx, s, T, f, lam, mu, u)
  f_out[0] = tstep
  f_out[1] = dmu[0]
  f_out[2] = dmag[0]
  sig_out[0] = s
  sig_out[1] = sn


if __name__ == "__main__":
  wp.init()
  absltest.main()
