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

"""Tests for solver functions."""

import contextlib
import copy
import dataclasses
from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import ConeType
from mujoco_warp import SolverType
from mujoco_warp import test_data
from mujoco_warp._src import island
from mujoco_warp._src import island_solver
from mujoco_warp._src import solver
from mujoco_warp._src import types
from mujoco_warp._src import util_pkg
from mujoco_warp._src import warp_util

# tolerance for difference between MuJoCo and MJWarp solver calculations - mostly
# due to float precision
_TOLERANCE = 5e-3

# tolerance for noslip comparisons against MuJoCo
_NOSLIP_TOLERANCE = 1e-4


def _assert_eq(a, b, name, tol=_TOLERANCE * 20):
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


def _mj_constraint_update(m, d, jar, cost):
  # TODO(team): call mj_constraintUpdate directly once minimum supported mujoco drops
  # flg_coneHessian.
  try:
    mujoco.mj_constraintUpdate(m, d, jar, cost)
  except TypeError:
    mujoco.mj_constraintUpdate(m, d, jar, cost, 0)


def _set_inertia_scale(m, d, ctx):
  """Set the inverse trace of M, as init_context does, for tests which skip it."""
  solver.launch_inertia_scale(m, d.M, ctx.inertia_scale)


def _set_newton_ray(m, d, ctx, grad_scale=1.0):
  """Set grad_scale and the decrement, -grad_scale * slope at alpha = 0, of a hand-built ray."""
  ctx.grad_scale.assign(np.broadcast_to(np.float32(grad_scale), ctx.grad_scale.shape))
  search = ctx.search.numpy().astype(np.float64)
  slope = np.sum(search * (d.efc.Ma.numpy() - d.qfrc_smooth.numpy()), axis=1)
  efc_J, efc_D, frictionloss = d.efc.J.numpy(), d.efc.D.numpy(), d.efc.frictionloss.numpy()
  jaref, ne, nf, nefc = ctx.Jaref.numpy(), d.ne.numpy(), d.nf.numpy(), d.nefc.numpy()
  for worldid in range(d.nworld):
    for efcid in range(nefc[worldid]):
      jv = efc_J[worldid, efcid, : m.nv] @ search[worldid]
      x, D, f = jaref[worldid, efcid], efc_D[worldid, efcid], frictionloss[worldid, efcid]
      if ne[worldid] <= efcid < ne[worldid] + nf[worldid] and abs(x) >= f / D:
        slope[worldid] += np.sign(x) * f * jv
      elif efcid < ne[worldid] + nf[worldid] or x < 0:
        slope[worldid] += D * x * jv
  ctx.newton_decrement.assign((-slope * ctx.grad_scale.numpy()).astype(np.float32))


def _noslip_model(mjm, noslip_iterations):
  mjm = copy.deepcopy(mjm)
  mjm.opt.noslip_iterations = noslip_iterations
  return mjm


def _perturb_worlds(mjm, mjd, d, nworld, dqvel):
  """Returns MuJoCo data for each world, world 1 has perturbed velocities."""
  mjds = [mjd]
  if nworld == 2:
    mjd1 = copy.copy(mjd)
    mjd1.qvel[:] += dqvel
    mujoco.mj_forward(mjm, mjd1)
    qvel = d.qvel.numpy()
    qvel[1] = mjd1.qvel
    d.qvel.assign(qvel)
    mjds.append(mjd1)
  return mjds


def _noslip_states(efc_type, efc_id, efc_force, efc_state, contact_friction):
  """Returns sorted constraint states, excluding elliptic contacts on the cone boundary.

  The noslip solver projects elliptic contact forces onto the cone, so the state of these
  contacts (SATISFIED or CONE) depends on rounding.
  """
  states = []
  rowid = 0
  while rowid < efc_type.size:
    if efc_type[rowid] != mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC:
      states.append(efc_state[rowid])
      rowid += 1
      continue
    friction = contact_friction[efc_id[rowid]]
    dim = 1
    while rowid + dim < efc_type.size and efc_id[rowid + dim] == efc_id[rowid] and efc_type[rowid + dim] == efc_type[rowid]:
      dim += 1
    force = efc_force[rowid : rowid + dim]
    T = np.linalg.norm(force[1:] / friction[: dim - 1])
    if abs(force[0] - T) > 1e-4 * max(1.0, abs(force[0])):
      states.extend(efc_state[rowid : rowid + dim])
    rowid += dim
  return np.sort(states)


def _mul_m(mjm, mjd, vec):
  res = np.zeros(mjm.nv)
  mujoco.mj_mulM(mjm, mjd, res, vec)
  return res


def _qcqp_reference(A, b, d, r):
  """Port of mju_QCQP: min 0.5 x' A x + x' b s.t. sum (x_i / d_i)^2 <= r^2."""
  n = b.size
  if not (r > 0.0):
    return np.zeros(n), False
  A = A * np.outer(d, d)
  b = b * d
  r2 = r * r
  res = np.zeros(n)
  la = 0.0
  active = False
  for _ in range(20):
    Ala = A + la * np.eye(n)

    # Cholesky with 1e-10 rank threshold
    L = np.zeros((n, n))
    for j in range(n):
      diag = Ala[j, j] - L[j, :j] @ L[j, :j]
      if diag < 1e-10:
        return np.zeros(n), False
      L[j, j] = np.sqrt(diag)
      for i in range(j + 1, n):
        L[i, j] = (Ala[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]

    res = -np.linalg.solve(Ala, b)
    nrm2 = res @ res
    if nrm2 <= r2:
      break
    active = True
    if nrm2 <= r2 * (1 + 1e-10):
      break
    vPv = res @ np.linalg.solve(Ala, res)
    if not (vPv > 0.0):
      break
    la_new = la + (nrm2 / vPv) * ((np.sqrt(nrm2) - r) / r)
    if not (la_new > la) or not np.isfinite(la_new):
      break
    la = la_new

  return res * d, active


@wp.kernel(enable_backward=False)
def _qcqp_kernel(
  # In:
  n: int,
  A_in: wp.array[types.mat55],
  b_in: wp.array[types.vec5],
  d_in: wp.array[types.vec5],
  r_in: wp.array[float],
  # Out:
  res_out: wp.array[types.vec5],
  active_out: wp.array[int],
):
  tid = wp.tid()
  A = A_in[tid]
  b = b_in[tid]
  d = d_in[tid]
  r = r_in[tid]
  res = types.vec5(0.0)
  active = bool(False)
  if n == 2:
    res, active = solver._qcqp2(A, b, d, r)
  elif n == 3:
    res, active = solver._qcqp3(A, b, d, r)
  else:
    res, active = solver._qcqp5(A, b, d, r)
  res_out[tid] = res
  active_out[tid] = int(active)


def _elliptic_dense_hessian_reference(m, d, ctx):
  contact_dim = d.contact.dim.numpy()
  contact_efc_address = d.contact.efc_address.numpy()
  contact_friction = d.contact.friction.numpy()
  contact_worldid = d.contact.worldid.numpy()
  efc_D = d.efc.D.numpy()
  efc_J = d.efc.J.numpy()
  efc_state = d.efc.state.numpy()
  impratio_invsqrt = m.opt.impratio_invsqrt.numpy()
  jaref = ctx.Jaref.numpy()
  h = np.zeros((d.nworld, m.nv, m.nv), dtype=np.float64)

  for conid in range(d.nacon.numpy()[0]):
    worldid = contact_worldid[conid]
    efcid0 = contact_efc_address[conid, 0]
    if efcid0 < 0 or efc_state[worldid, efcid0] != types.ConstraintState.CONE.value:
      continue

    condim = contact_dim[conid]
    friction = contact_friction[conid]
    mu = friction[0] * impratio_invsqrt[worldid % impratio_invsqrt.shape[0]]
    mu2 = mu * mu
    dm = efc_D[worldid, efcid0] / (mu2 * (1.0 + mu2))
    if dm == 0.0:
      continue

    u = np.zeros(condim)
    scale = np.zeros(condim)
    u[0] = jaref[worldid, efcid0] * mu
    scale[0] = mu
    jac = np.zeros((condim, m.nv))
    for dim in range(condim):
      efcid = contact_efc_address[conid, dim]
      if efcid < 0:
        continue
      if dim > 0:
        scale[dim] = friction[dim - 1]
        u[dim] = jaref[worldid, efcid] * scale[dim]
      jac[dim] = efc_J[worldid, efcid, : m.nv]

    t = max(np.linalg.norm(u[1:]), types.MJ_MINVAL)
    inv_t = 1.0 / t
    mu_n_over_t = mu * u[0] * inv_t
    cone = np.zeros((condim, condim))
    for dim1 in range(condim):
      for dim2 in range(dim1 + 1):
        if dim1 == 0 and dim2 == 0:
          value = 1.0
        elif dim2 == 0:
          value = -mu * (u[dim1] * inv_t)
        else:
          value = mu_n_over_t * (u[dim1] * inv_t) * (u[dim2] * inv_t)
          if dim1 == dim2:
            value += mu2 - mu_n_over_t
        value *= dm * scale[dim1] * scale[dim2]
        cone[dim1, dim2] = value
        cone[dim2, dim1] = value

    h[worldid] += np.triu(jac.T @ cone @ jac)

  return h


def _elliptic_sparse_hessian_reference(m, d, ctx):
  contact_dim = d.contact.dim.numpy()
  contact_efc_address = d.contact.efc_address.numpy()
  contact_friction = d.contact.friction.numpy()
  contact_worldid = d.contact.worldid.numpy()
  efc_D = d.efc.D.numpy()
  efc_J = d.efc.J.numpy()
  efc_J_colind = d.efc.J_colind.numpy()
  efc_J_rowadr = d.efc.J_rowadr.numpy()
  efc_J_rownnz = d.efc.J_rownnz.numpy()
  efc_state = d.efc.state.numpy()
  impratio_invsqrt = m.opt.impratio_invsqrt.numpy()
  jaref = ctx.Jaref.numpy()
  h = np.zeros((d.nworld, m.nv, m.nv), dtype=np.float64)

  for conid in range(d.nacon.numpy()[0]):
    worldid = contact_worldid[conid]
    efcid0 = contact_efc_address[conid, 0]
    if efcid0 < 0 or efc_state[worldid, efcid0] != types.ConstraintState.CONE.value:
      continue

    condim = contact_dim[conid]
    friction = contact_friction[conid]
    mu = friction[0] * impratio_invsqrt[worldid % impratio_invsqrt.shape[0]]
    mu2 = mu * mu
    dm = efc_D[worldid, efcid0] / (mu2 * (1.0 + mu2))
    if dm == 0.0:
      continue

    u = np.zeros(condim)
    scale = np.zeros(condim)
    u[0] = jaref[worldid, efcid0] * mu
    scale[0] = mu
    jac = np.zeros((condim, m.nv))
    for dim in range(condim):
      efcid = contact_efc_address[conid, dim]
      if efcid < 0:
        continue
      if dim > 0:
        scale[dim] = friction[dim - 1]
        u[dim] = jaref[worldid, efcid] * scale[dim]
      rowadr = efc_J_rowadr[worldid, efcid]
      rownnz = efc_J_rownnz[worldid, efcid]
      cols = efc_J_colind[worldid, 0, rowadr : rowadr + rownnz]
      jac[dim, cols] = efc_J[worldid, 0, rowadr : rowadr + rownnz]

    t = max(np.linalg.norm(u[1:]), types.MJ_MINVAL)
    inv_t = 1.0 / t
    mu_n_over_t = mu * u[0] * inv_t
    cone = np.zeros((condim, condim))
    for dim1 in range(condim):
      for dim2 in range(dim1 + 1):
        if dim1 == 0 and dim2 == 0:
          value = 1.0
        elif dim2 == 0:
          value = -mu * (u[dim1] * inv_t)
        else:
          value = mu_n_over_t * (u[dim1] * inv_t) * (u[dim2] * inv_t)
          if dim1 == dim2:
            value += mu2 - mu_n_over_t
        value *= dm * scale[dim1] * scale[dim2]
        cone[dim1, dim2] = value
        cone[dim2, dim1] = value

    h[worldid] += np.triu(jac.T @ cone @ jac)

  return h


@wp.kernel(enable_backward=False)
def _eval_elliptic_delta(
  # In:
  alpha: float,
  d_values: wp.array[float],
  frictionloss_values: wp.array[float],
  quad: wp.vec3,
  quad1: wp.vec3,
  quad2: wp.vec3,
  friction: types.vec5,
  # Out:
  result_out: wp.array[wp.vec3],
):
  pt = solver._compute_efc_eval_pt_elliptic(
    0,
    alpha,
    0,
    0,
    1.0,
    int(types.ConstraintType.CONTACT_ELLIPTIC),
    d_values,
    frictionloss_values,
    0.0,
    0.0,
    quad,
    friction,
    0,
    quad1,
    quad2,
  )
  result_out[0] = wp.vec3(pt[0], pt[1], pt[2])


def _rows_by_constraint(d):
  """Row order by (type, id), stable: comparable across world and island row orders."""
  nefc = d.nefc.numpy()[0]
  return np.lexsort((np.arange(nefc), d.efc.id.numpy()[0, :nefc], d.efc.type.numpy()[0, :nefc]))


def _world_solver(m):
  """Keeps a model of several trees on the world solver, which the test is about."""
  m.opt.disableflags |= int(types.DisableBit.ISLAND)


def _megakernel_fixture(cone, jacobian, nbox, condim=3):
  """Boxes on a plane, in four worlds that need different numbers of iterations."""
  nworld = 4
  # (torsional and rolling friction large enough for their rows to matter)
  default = ""
  if condim != 3:
    default = f"""
      <default>
        <geom condim="{condim}" friction="1 .3 .3"/>
      </default>"""
  _, _, m, d = test_data.fixture(
    xml=f"""
    <mujoco>
      {default}
      <worldbody>
        <geom type="plane" size="10 5 .1"/>
        <replicate count="{nbox}" offset=".5 0 0">
          <body pos="0 0 .095">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
        </replicate>
      </worldbody>
    </mujoco>
    """,
    qvel_noise=0.5,
    nworld=nworld,
    njmax=40 * nbox,
    overrides={"opt.cone": cone, "opt.jacobian": jacobian},
  )
  qvel = d.qvel.numpy()
  qvel *= np.array([1.0, 0.5, 2.0, -1.0])[:, None]
  d.qvel.assign(qvel)
  d.qacc_warmstart.zero_()
  _world_solver(m)
  mjw.forward(m, d)
  return m, d


class SolverTest(parameterized.TestCase):
  @absltest.skipIf(not wp.get_device().is_cuda, "Deterministic scatter buffers require CUDA.")
  def test_deterministic_sparse_row_stride(self):
    """Narrow row launches keep deterministic sparse scatters within their record buffer."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <replicate count="2" offset=".5 0 0">
            <body pos="0 0 .095">
              <freejoint/>
              <geom type="box" size=".1 .1 .1" condim="6"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
      nworld=256,
      njmax=256,
      qvel_noise=0.1,
      overrides={"opt.deterministic": types.DeterminismType.ALL},
    )
    mjw.forward(m, d)
    expected = d.qacc.numpy().copy()

    d.qacc.fill_(wp.inf)
    with mock.patch.object(solver, "efc_threads_per_world", return_value=32):
      mjw.forward(m, d)
    np.testing.assert_array_equal(d.qacc.numpy(), expected)

  def test_newton_decrement_termination(self):
    """Newton stops when only its local model predicts convergence."""
    solver_niter = wp.zeros(1, dtype=int)
    nsolving = wp.ones(1, dtype=int)
    done = wp.zeros(1, dtype=bool)
    overflow = wp.zeros(1, dtype=int)

    wp.launch(
      solver._solve_done(types.OverflowType.NONE),
      dim=1,
      inputs=[
        wp.array([1.0e-6], dtype=float),
        2,
        wp.array([1.0], dtype=float),
        wp.array([4.0e-12], dtype=float),
        wp.array([1.0e-6], dtype=float),
        wp.array([2.0e-6], dtype=float),
        wp.array([1.0], dtype=float),
        done,
      ],
      outputs=[solver_niter, overflow, nsolving, done],
    )

    self.assertTrue(done.numpy()[0])
    self.assertEqual(solver_niter.numpy()[0], 1)
    self.assertEqual(nsolving.numpy()[0], 0)
    self.assertEqual(overflow.numpy()[0], 0)

  @parameterized.parameters("onchip", "megakernel", "per_phase", "island_onchip", "island_megakernel")
  def test_unchanged_search_stops_at_line_minimum(self, path):
    """A step that keeps every constraint state ends the solve at the line minimum.

    The first linesearch of these stiff loop closures ends a few ulps short of the Newton step. The
    remaining step along the unchanged search is rounding noise, not another iteration.
    """
    if path in ("onchip", "megakernel", "island_onchip") and not wp.get_device().is_cuda:
      self.skipTest("The megakernels need CUDA")
    is_island = path.startswith("island")
    if is_island:
      self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    if path == "island_megakernel":
      self.enterContext(mock.patch.object(island_solver, "_onchip_groups", return_value=0))
    elif path == "megakernel":
      self.enterContext(mock.patch.object(solver, "_megakernel_onchip", return_value=False))
    elif path == "per_phase":
      self.enterContext(mock.patch.object(solver, "_megakernel_supported", return_value=False))
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" timestep="2e-4" integrator="implicitfast"/>
        <worldbody>
          <replicate count="2" offset="0 0 1">
            <body pos="0.1 0 0">
              <inertial pos="0 0 0" mass="0.32" diaginertia="8.53333e-05 0.00110933 0.00110933"/>
              <joint pos="-0.1 0 0"/>
              <body pos="0.25 0.2 0" quat="0.894427 0 0 0.447214">
                <inertial pos="0 0 0" mass="0.8" diaginertia="0.000213333 0.0167733 0.0167733"/>
                <joint pos="-0.25 0 0"/>
                <body name="rocker" pos="0.09 -0.12 0" quat="0.316228 0 0 -0.948683">
                  <inertial pos="0 0 0" mass="0.64" diaginertia="0.000170667 0.00861867 0.00861867"/>
                  <joint pos="-0.2 0 0"/>
                </body>
              </body>
            </body>
          </replicate>
        </worldbody>
        <equality>
          <connect body1="world" body2="rocker0" anchor="0.5 0 0" solref="0.001"/>
          <connect body1="world" body2="rocker1" anchor="0.5 0 1" solref="0.001"/>
        </equality>
      </mujoco>
      """,
      overrides={
        "opt.run_qacc_smooth": False,
        # (the island solver takes sparse Jacobians only)
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE if is_island else mujoco.mjtJacobian.mjJAC_DENSE,
      },
      nworld=2,
    )
    if path in ("onchip", "megakernel"):
      self.assertTrue(solver._megakernel_supported(m))
      self.assertEqual(solver._megakernel_onchip(m, d), path == "onchip")
    self.assertEqual(island.island_rows(m), is_island)
    if is_island:
      self.assertEqual(bool(island_solver._onchip_groups(m, d)), path == "island_onchip")
    # world 0 at a step of a four-bar linkage, world 1 at the same point without a warmstart
    qacc_warmstart = np.tile([13158.857, -21509.562, -66.121124], 2)
    d.qpos.assign(np.tile([5.2635360e-04, -8.6038146e-04, -2.6446942e-06], (2, 2)))
    d.qvel.assign(np.tile([2.631768, -4.3019075, -0.013223471], (2, 2)))
    d.qacc_warmstart.assign([qacc_warmstart, np.zeros(6)])
    d.qfrc_applied.assign(np.tile([365.14175, 0.0, 0.0], (2, 2)))
    mjw.forward(m, d)

    np.testing.assert_array_equal(d.overflow.numpy() & types.OverflowType.LS_ITERATIONS, 0)
    self.assertEqual(d.solver_niter.numpy()[0], 1)
    mjd.qpos[:] = d.qpos.numpy()[0]
    mjd.qvel[:] = d.qvel.numpy()[0]
    mjd.qacc_warmstart[:] = qacc_warmstart
    mjd.qfrc_applied[:] = d.qfrc_applied.numpy()[0]
    mujoco.mj_forward(mjm, mjd)
    np.testing.assert_allclose(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, atol=3e-3)

  def test_solve_done_iterations_overflow(self):
    """Newton records overflow when iteration limit reached without convergence."""
    solver_niter = wp.zeros(1, dtype=int)
    nsolving = wp.ones(1, dtype=int)
    done = wp.zeros(1, dtype=bool)
    overflow = wp.zeros(1, dtype=int)

    wp.launch(
      solver._solve_done(types.OverflowType.NONE),
      dim=1,
      inputs=[
        wp.array([1.0e-6], dtype=float),
        1,
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        done,
      ],
      outputs=[solver_niter, overflow, nsolving, done],
    )

    self.assertTrue(done.numpy()[0])
    self.assertEqual(solver_niter.numpy()[0], 1)
    self.assertEqual(nsolving.numpy()[0], 0)
    self.assertTrue(overflow.numpy()[0] & types.OverflowType.ITERATIONS)

  def test_solve_done_zero_alpha_early_out(self):
    """Newton terminates immediately without overflow when linesearch alpha == 0."""
    solver_niter = wp.zeros(1, dtype=int)
    nsolving = wp.ones(1, dtype=int)
    done = wp.zeros(1, dtype=bool)
    overflow = wp.zeros(1, dtype=int)

    wp.launch(
      solver._solve_done(types.OverflowType.NONE),
      dim=1,
      inputs=[
        wp.array([1.0e-6], dtype=float),
        100,
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([0.0], dtype=float),
        wp.array([0.0], dtype=float),
        done,
      ],
      outputs=[solver_niter, overflow, nsolving, done],
    )

    self.assertTrue(done.numpy()[0])
    self.assertEqual(solver_niter.numpy()[0], 1)
    self.assertEqual(nsolving.numpy()[0], 0)
    self.assertEqual(overflow.numpy()[0], 0)

  def test_solve_cg_finalize_iterations_overflow(self):
    """CG records overflow when iteration limit reached without convergence."""
    solver_niter = wp.zeros(1, dtype=int)
    nsolving = wp.ones(1, dtype=int)
    done = wp.zeros(1, dtype=bool)
    overflow = wp.zeros(1, dtype=int)

    wp.launch(
      solver._solve_search_update_cg_tiled(types.OverflowType.NONE),
      dim=(1, 32),
      inputs=[
        1,
        wp.array([1.0e-6], dtype=float),
        1,
        None,
        None,
        None,
        wp.array([1.0], dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        done,
        None,
      ],
      outputs=[
        solver_niter,
        overflow,
        wp.ones((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros(1, dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        nsolving,
        done,
      ],
    )

    self.assertTrue(done.numpy()[0])
    self.assertEqual(solver_niter.numpy()[0], 1)
    self.assertEqual(nsolving.numpy()[0], 0)
    self.assertTrue(overflow.numpy()[0] & types.OverflowType.ITERATIONS)

  def test_solve_cg_finalize_zero_alpha_early_out(self):
    """CG terminates immediately without overflow when linesearch alpha == 0."""
    solver_niter = wp.zeros(1, dtype=int)
    nsolving = wp.ones(1, dtype=int)
    done = wp.zeros(1, dtype=bool)
    overflow = wp.zeros(1, dtype=int)

    wp.launch(
      solver._solve_search_update_cg_tiled(types.OverflowType.NONE),
      dim=(1, 32),
      inputs=[
        1,
        wp.array([1.0e-6], dtype=float),
        100,
        None,
        None,
        None,
        wp.array([1.0], dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([0.0], dtype=float),
        done,
        None,
      ],
      outputs=[
        solver_niter,
        overflow,
        wp.ones((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros(1, dtype=float),
        wp.zeros((1, 1), dtype=float),
        wp.zeros((1, 1), dtype=float),
        nsolving,
        done,
      ],
    )

    self.assertTrue(done.numpy()[0])
    self.assertEqual(solver_niter.numpy()[0], 1)
    self.assertEqual(nsolving.numpy()[0], 0)
    self.assertEqual(overflow.numpy()[0], 0)

  def test_solve_cg_finalize_hager_zhang_beta(self):
    """CG search update uses Hager-Zhang beta with HZ+ truncation and conjugacy restart."""
    solver_niter = wp.zeros(3, dtype=int)
    nsolving = wp.array([3], dtype=int)
    done = wp.zeros(3, dtype=bool)
    overflow = wp.zeros(3, dtype=int)
    search_dot = wp.full(3, wp.inf, dtype=float)

    grad = wp.array([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]], dtype=float)
    prev_grad = wp.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]], dtype=float)
    Mgrad = wp.array([[4.0, 4.0], [4.0, 4.0], [4.0, 4.0]], dtype=float)
    prev_Mgrad = wp.array([[2.0, 4.0], [2.0, 4.0], [2.0, 4.0]], dtype=float)
    search = wp.array([[2.0, -1.5], [2.0, 1.0], [-1.0, -3.0]], dtype=float)

    wp.launch_tiled(
      solver._solve_search_update_cg_tiled(types.OverflowType.NONE),
      dim=3,
      inputs=[
        2,
        wp.array([1.0e-6], dtype=float),
        100,
        None,
        None,
        None,
        wp.ones(3, dtype=float),
        prev_grad,
        prev_Mgrad,
        search,
        wp.ones(3, dtype=float),
        wp.ones(3, dtype=float),
        done,
        None,
      ],
      outputs=[solver_niter, overflow, grad, Mgrad, search, search_dot, prev_grad, prev_Mgrad, nsolving, done],
      block_dim=32,
    )

    # search = -Mgrad + beta * search
    # World 0: exact Hager-Zhang beta = (4 - 2 * (2 / 2) * 1) / 2 = 1.0 (distinct from PRP = 0.4)
    # World 1: negative beta_hz = (4 - 2 * (2 / 2) * 6) / 2 = -4.0 clamped to 0 in float32 (HZ+)
    # World 2: d' * y = -1 < MJ_MINVAL restarts to steepest descent (raw beta_hz = 28 > 0)
    np.testing.assert_allclose(search.numpy(), [[-2.0, -5.5], [-4.0, -4.0], [-4.0, -4.0]], rtol=1e-6)
    np.testing.assert_allclose(search_dot.numpy(), [34.25, 32.0, 32.0], rtol=1e-6)
    np.testing.assert_array_equal(prev_grad.numpy(), grad.numpy())
    np.testing.assert_array_equal(prev_Mgrad.numpy(), Mgrad.numpy())
    self.assertFalse(done.numpy().any())

  # Transition cases use powers of two so the exact delta is below the absolute-cost ulp.
  @parameterized.named_parameters(
    ("middle_zone", 1.0e-4, (0.0, 0.0, 0.0), (0.5, 1.0e-4, 1.0), (0.0, 0.0, 1.0e8), (-0.5, -5000.0, 1.0)),
    (
      "quadratic_zone",
      1.0e-4,
      (1.25e7, -5000.0, 0.5),
      (-2.0, 0.0, 1.0),
      (0.0, 0.0, 1.0),
      (-0.5, -5000.0, 1.0),
    ),
    (
      "cone_to_quadratic",
      2.44140625e-4,
      (33546241.0, -8192.0, 33554432.0),
      (-0.999755859375, -1.0, 0.0),
      (-1.0, 1.0, 16777216.0),
      (0.5, 8192.0, 67108864.0),
    ),
    (
      "quadratic_to_cone",
      2.44140625e-4,
      (33546241.0, -8192.0, 33554432.0),
      (-1.0, 1.0, 0.0),
      (0.999755859375, 1.0, 16777216.0),
      (-0.5, 0.0, 0.0),
    ),
    (
      "satisfied_to_quadratic",
      2.44140625e-4,
      (1.0, -16384.0, 67108864.0),
      (2.44140625e-4, -2.0, 0.0),
      (0.0, 0.0, 16777216.0),
      (1.0, 16384.0, 134217728.0),
    ),
    (
      "tangential_cancellation",
      1.0,
      (0.0, 0.0, 0.0),
      (0.0, 0.0, 2.0**-26),
      (-1.0, 1.0, 1.0),
      (-0.5, 0.0, 1.0),
    ),
  )
  def test_elliptic_shifted_cost_preserves_small_delta(self, alpha, quad, quad1, quad2, expected):
    """Elliptic cost deltas remain visible below the absolute-cost ulp."""
    result = wp.empty(1, dtype=wp.vec3)
    wp.launch(
      _eval_elliptic_delta,
      dim=1,
      inputs=[
        alpha,
        wp.zeros(1, dtype=float),
        wp.zeros(1, dtype=float),
        wp.vec3(*quad),
        wp.vec3(*quad1),
        wp.vec3(*quad2),
        types.vec5(1.0, 0.0, 0.0, 0.0, 0.0),
      ],
      outputs=[result],
    )

    np.testing.assert_allclose(result.numpy()[0], expected, rtol=1.0e-6, atol=1.0e-6)

  @parameterized.product(
    cone=tuple(ConeType),
    solver_=tuple(SolverType),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_constraint_update(self, cone, solver_, jacobian):
    """Tests _update_constraint function is correct."""
    for keyframe in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "constraints.xml",
        keyframe=keyframe,
        overrides={"opt.solver": solver_, "opt.cone": cone, "opt.jacobian": jacobian, "opt.iterations": 0},
      )

      def update_constraints(qacc):
        jaref = np.zeros(mjd.nefc, dtype=float)
        cost = np.zeros(1)
        mujoco.mj_mulJacVec(mjm, mjd, jaref, qacc)
        _mj_constraint_update(mjm, mjd, jaref - mjd.efc_aref, cost)

      update_constraints(mjd.qacc)

      # solve with 0 iterations just initializes constraints and then exits
      d.efc.force.fill_(wp.inf)
      d.qfrc_constraint.fill_(wp.inf)
      ctx = solver.create_solver_context(m, d)
      solver._solve(m, d, ctx)

      # Get the ordering indices based on efc_force, efc_state for MJWarp
      nefc = d.nefc.numpy()[0]
      efc_force = d.efc.force.numpy()[0, :nefc]
      efc_state = d.efc.state.numpy()[0, :nefc]
      # Get the ordering indices based on efc_force, efc_state for MuJoCo
      mjd_efc_force = mjd.efc_force[:nefc]
      mjd_efc_state = mjd.efc_state[:nefc]

      # Create sorting keys using lexsort (more efficient for multiple keys)
      d_sort_indices = np.lexsort((efc_force, efc_state))
      mjd_sort_indices = np.lexsort((mjd_efc_force, mjd_efc_state))

      solver.init_context(m, d, ctx, grad=False)
      qfrc_constraint = d.qfrc_constraint.numpy()[0]

      efc_sorted_force = efc_force[d_sort_indices]
      efc_sorted_state = efc_state[d_sort_indices]
      mjd_sorted_force = mjd_efc_force[mjd_sort_indices]
      mjd_sorted_state = mjd_efc_state[mjd_sort_indices]

      _assert_eq(efc_sorted_state, mjd_sorted_state, "efc_state")
      _assert_eq(efc_sorted_force, mjd_sorted_force, "efc_force")
      _assert_eq(qfrc_constraint, mjd.qfrc_constraint, "qfrc_constraint")

  @parameterized.parameters(
    (ConeType.PYRAMIDAL, mujoco.mjtJacobian.mjJAC_DENSE, 3),
    (ConeType.PYRAMIDAL, mujoco.mjtJacobian.mjJAC_SPARSE, 3),
    (ConeType.ELLIPTIC, mujoco.mjtJacobian.mjJAC_DENSE, 3),
    # a Hessian above one tile, in the wider blocks of few and of many worlds
    (ConeType.PYRAMIDAL, mujoco.mjtJacobian.mjJAC_DENSE, 10),
    (ConeType.PYRAMIDAL, mujoco.mjtJacobian.mjJAC_SPARSE, 10, None, 0),
    # where the loop does not start: rounds per phase until at most one world is left
    (ConeType.ELLIPTIC, mujoco.mjtJacobian.mjJAC_DENSE, 3, 1),
    (ConeType.PYRAMIDAL, mujoco.mjtJacobian.mjJAC_DENSE, 2, 1),
  )
  def test_megakernel(self, cone, jacobian, nbox, capacity=None, sm_count=None):
    """The loop per world gives the same solve as the launch per phase."""
    m, d = _megakernel_fixture(cone, jacobian, nbox)
    if sm_count is not None and d.qacc.device.is_cuda:
      self.enter_context(mock.patch.object(d.qacc.device, "sm_count", sm_count))
      # more worlds than fit the device with the widest block
      self.assertEqual(solver._megakernel_block_dim(m, d), 2 * m.block_dim.solve_megakernel)

    self.assertTrue(solver._megakernel_supported(m))
    self.assertEqual(solver._megakernel_from_start(m), cone == ConeType.PYRAMIDAL and nbox > 2)
    results = []
    for megakernel in (False, True):
      for arr in (d.qacc, d.qfrc_constraint, d.efc.force):
        arr.fill_(wp.inf)
      d.solver_niter.fill_(-1)
      with contextlib.ExitStack() as stack:
        if not megakernel:
          stack.enter_context(mock.patch.object(solver, "_megakernel_supported", return_value=False))
        else:
          # the on-chip tier, which would take the small cases, has its own test
          stack.enter_context(mock.patch.object(solver, "_megakernel_onchip", return_value=False))
          if capacity is not None:
            stack.enter_context(mock.patch.object(solver, "_megakernel_capacity", return_value=capacity))
        solver.solve(m, d)
      results.append((d.qacc.numpy(), d.qfrc_constraint.numpy(), d.efc.force.numpy(), d.solver_niter.numpy()))
    self._assert_same_solve(d, *results)

  def _assert_same_solve(self, d, result0, result1, tol=1e-5):
    niter0, niter1 = result0[3], result1[3]
    self.assertGreater(niter0.max(), 1)
    # the loop sums the Hessian updates in another order and has no fast math in the line search
    np.testing.assert_array_less(np.abs(niter1 - niter0), 2)
    active = np.arange(d.njmax) < d.nefc.numpy()[:, None]
    for name, x0, x1 in zip(("qacc", "qfrc_constraint", "efc_force"), result0, result1):
      if name == "efc_force":
        x0, x1 = x0[active], x1[active]
      self.assertLess(np.abs(x1 - x0).max(), tol * np.abs(x0).max(), name)

  @absltest.skipIf(not wp.get_device().is_cuda, "The on-chip tier needs CUDA")
  @parameterized.parameters(
    (ConeType.PYRAMIDAL, mujoco.mjtJacobian.mjJAC_DENSE, 3),
    (ConeType.ELLIPTIC, mujoco.mjtJacobian.mjJAC_DENSE, 3),
    # more dofs than a warp has threads
    (ConeType.PYRAMIDAL, mujoco.mjtJacobian.mjJAC_SPARSE, 6),
    # more rows than the block holds in shared memory, and values of more rows than Jacobian rows
    (ConeType.PYRAMIDAL, mujoco.mjtJacobian.mjJAC_DENSE, 3, 2560),
    (ConeType.PYRAMIDAL, mujoco.mjtJacobian.mjJAC_SPARSE, 6, 4096),
    # contacts with six rows, whose cone rows fill a second group
    (ConeType.ELLIPTIC, mujoco.mjtJacobian.mjJAC_DENSE, 3, None, 6),
    (ConeType.ELLIPTIC, mujoco.mjtJacobian.mjJAC_DENSE, 3, 2560, 6),
  )
  def test_megakernel_onchip(self, cone, jacobian, nbox, shared_bytes=None, condim=3):
    """The solve of a world in one block gives the same solve as the launch per phase."""
    m, d = _megakernel_fixture(cone, jacobian, nbox, condim)
    if shared_bytes is not None:
      self.enter_context(mock.patch.object(solver, "_ONCHIP_SHARED_BYTES", shared_bytes))
      # (so few rows held would leave the model to the megakernel)
      self.enter_context(mock.patch.object(solver, "_ONCHIP_ROW_FACTOR", d.njmax))
      nr, nrv = solver._onchip_rows(m, d)
      self.assertLess(nr, nrv)
      self.assertLess(nrv, d.nefc.numpy().max())
    self.assertTrue(solver._megakernel_onchip(m, d))
    self.assertEqual(solver.onchip_block_dim(m.nv), 32 if nbox == 3 else 64)
    self._assert_same_solve(d, *self._solve_per_phase_and_onchip(m, d))
    if cone == ConeType.ELLIPTIC:
      # contacts in the middle zone of their cone, which add rows to the Hessian: with the small
      # budget also among the rows whose Jacobian row is not on-chip
      first = solver._onchip_rows(m, d)[0] if shared_bytes is not None else 0
      self.assertIn(types.ConstraintState.CONE, d.efc.state.numpy()[:, first : d.njmax])

  def _solve_per_phase_and_onchip(self, m, d, tol=1e-5):
    results, ma, state = [], [], []
    for onchip in (False, True):
      for arr in (d.qacc, d.qfrc_constraint, d.efc.force, d.efc.Ma):
        arr.fill_(wp.inf)
      d.efc.state.fill_(-1)
      d.solver_niter.fill_(-1)
      with contextlib.ExitStack() as stack:
        if not onchip:
          stack.enter_context(mock.patch.object(solver, "_megakernel_supported", return_value=False))
        solver.solve(m, d)
      results.append((d.qacc.numpy(), d.qfrc_constraint.numpy(), d.efc.force.numpy(), d.solver_niter.numpy()))
      ma.append(d.efc.Ma.numpy())
      state.append(d.efc.state.numpy())
    self.assertLess(np.abs(ma[1] - ma[0]).max(), tol * np.abs(ma[0]).max())
    # the states agree away from rows whose force is at a boundary, near zero
    force = results[0][2][:, : d.njmax]
    s0, s1 = state[0][:, : d.njmax], state[1][:, : d.njmax]
    active = np.arange(d.njmax) < d.nefc.numpy()[:, None]
    self.assertTrue((s1[active] >= 0).all())
    clear = active & (np.abs(force) > 1e-3 * np.abs(force[active]).max())
    np.testing.assert_array_equal(s1[clear], s0[clear])
    return results

  @absltest.skipIf(not wp.get_device().is_cuda, "The on-chip tier needs CUDA")
  @parameterized.parameters(ConeType.PYRAMIDAL, ConeType.ELLIPTIC)
  def test_megakernel_onchip_equality_frictionloss(self, cone):
    """The on-chip solve of equality rows and of rows of joints with frictionloss."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="10 5 .1"/>
          <body pos="0 0 .6">
            <joint axis="0 1 0" range="-40 40" frictionloss="0.2"/>
            <geom type="capsule" size=".04" fromto="0 0 0 .3 0 0"/>
            <body pos=".3 0 0">
              <joint frictionloss="0.1"/>
              <geom type="capsule" size=".04" fromto="0 0 0 .3 0 0"/>
              <body name="tip" pos=".3 0 0">
                <joint axis="0 1 0"/>
                <geom size=".06"/>
              </body>
            </body>
          </body>
          <body name="ball" pos=".6 .1 .5">
            <freejoint/>
            <geom size=".08"/>
          </body>
          <body pos=".4 0 .08">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
        </worldbody>
        <equality>
          <connect body1="tip" body2="ball" anchor="0 0 -.1"/>
        </equality>
      </mujoco>
      """,
      qvel_noise=0.3,
      nworld=2,
      overrides={"opt.cone": cone},
    )
    qvel = d.qvel.numpy()
    qvel[1] *= -2.0
    d.qvel.assign(qvel)
    d.qacc_warmstart.zero_()
    mjw.forward(m, d)
    self.assertTrue(solver._megakernel_onchip(m, d))
    self.assertGreater(d.ne.numpy().min(), 0)
    self.assertGreater(d.nf.numpy().min(), 0)
    self.assertGreater((d.nefc.numpy() - d.ne.numpy() - d.nf.numpy()).min(), 0)
    # (the largest contact force here is D times a Jaref that is 1/70 of the terms it is the
    # difference of, so it carries their rounding)
    self._assert_same_solve(d, *self._solve_per_phase_and_onchip(m, d, tol=1e-4), tol=1e-4)

  @absltest.skipIf(not wp.get_device().is_cuda, "The on-chip tier needs CUDA")
  def test_megakernel_onchip_unaligned_jacobian(self):
    """A dense Jacobian off a 16-byte boundary is left to the megakernel."""
    m, d = _megakernel_fixture(ConeType.PYRAMIDAL, mujoco.mjtJacobian.mjJAC_DENSE, 3)
    self.assertTrue(solver._megakernel_onchip(m, d))
    d.qacc.fill_(wp.inf)
    solver.solve(m, d)
    expected = d.qacc.numpy()
    J = d.efc.J
    buffer = wp.zeros(J.size + 1, dtype=float)
    d.efc.J = wp.array(ptr=buffer.ptr + 4, shape=J.shape, dtype=float, device=J.device)
    wp.copy(d.efc.J, J)
    self.assertFalse(solver._megakernel_onchip(m, d))
    d.qacc.fill_(wp.inf)
    solver.solve(m, d)
    np.testing.assert_allclose(d.qacc.numpy(), expected, rtol=1e-4, atol=1e-4)

  @absltest.skipIf(not wp.get_device().is_cuda, "The on-chip tier needs CUDA")
  def test_megakernel_onchip_no_rows(self):
    """A world without rows is solved without qacc_smooth, and gets no constraint force."""
    m, d = _megakernel_fixture(ConeType.PYRAMIDAL, mujoco.mjtJacobian.mjJAC_DENSE, 3)
    m.opt.run_qacc_smooth = False
    nefc = d.nefc.numpy()
    nefc[0] = 0
    d.nefc.assign(nefc)
    for arr in (d.qacc, d.qfrc_constraint, d.efc.Ma):
      arr.fill_(wp.inf)
    self.assertTrue(solver._megakernel_onchip(m, d))
    solver.solve(m, d)
    qacc, qacc_smooth, qfrc_constraint = d.qacc.numpy(), d.qacc_smooth.numpy(), d.qfrc_constraint.numpy()
    np.testing.assert_allclose(qacc[0], qacc_smooth[0], rtol=1e-4, atol=1e-4)
    # M qacc_smooth = qfrc_smooth
    np.testing.assert_allclose(d.efc.Ma.numpy()[0], d.qfrc_smooth.numpy()[0], rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(qfrc_constraint[0], 0.0)
    self.assertGreater(np.abs(qfrc_constraint[1]).max(), 0.0)

  @absltest.skipIf(not wp.get_device().is_cuda, "The hand-over is a graph conditional on CUDA")
  def test_megakernel_graph_capture(self):
    """A captured hand-over by capacity replays to the eager solve."""
    m, d = _megakernel_fixture(ConeType.ELLIPTIC, mujoco.mjtJacobian.mjJAC_DENSE, 3)
    self.enter_context(mock.patch.object(solver, "_megakernel_onchip", return_value=False))
    with mock.patch.object(solver, "_megakernel_capacity", return_value=1):
      solver.solve(m, d)
      qacc, niter = d.qacc.numpy(), d.solver_niter.numpy()
      # started at the solution, the first round finishes every world and leaves the loop none
      d.qacc_warmstart.assign(qacc)
      solver.solve(m, d)
      qacc_warm = d.qacc.numpy()
      self.assertEqual(d.solver_niter.numpy().max(), 1)
      with wp.ScopedCapture() as capture:
        solver.solve(m, d)
    self.assertGreater(niter.max(), 1)

    def replay():
      d.qacc.fill_(wp.inf)
      d.solver_niter.fill_(-1)
      wp.capture_launch(capture.graph)
      return d.qacc.numpy(), d.solver_niter.numpy()

    # twice: a replay starts its list of solving worlds anew
    d.qacc_warmstart.zero_()
    for _ in range(2):
      qacc_replay, niter_replay = replay()
      np.testing.assert_array_less(np.abs(niter_replay - niter), 2)
      np.testing.assert_allclose(qacc_replay, qacc, rtol=1e-5, atol=1e-5 * np.abs(qacc).max())
    d.qacc_warmstart.assign(qacc)
    qacc_replay, niter_replay = replay()
    self.assertEqual(niter_replay.max(), 1)
    np.testing.assert_allclose(qacc_replay, qacc_warm, rtol=1e-5, atol=1e-5 * np.abs(qacc).max())

  @parameterized.product(nworld=(1, 2), sleep=(False, True))
  def test_sparse_efc_threads(self, nworld, sleep):
    """Strided sparse rows preserve full solves and those holding sleeping trees, per world."""
    if sleep:
      # the world solver of a sleeping model (the island solver takes island rows)
      self.enterContext(mock.patch.object(island, "island_rows", lambda m: False))
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse" iterations="10"/>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body pos="0 0 .095">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
          <body pos=".5 0 .095">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
          <body pos="1 0 .095">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=0.1,
      nworld=nworld,
      njmax=128,
      overrides={"opt.enableflags": types.EnableBit.SLEEP if sleep else 0},
    )
    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    if nworld == 2:
      qpos[1, 2] += 0.5
      qvel[1] *= -0.5
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    mjw.forward(m, d)
    self.assertGreater(d.nefc.numpy()[0], 32)
    if nworld == 2:
      self.assertNotEqual(*d.nefc.numpy())
    if sleep:
      awake = np.ones((nworld, m.ntree), dtype=int)
      awake[:, 0] = 0
      d.tree_awake.assign(awake)
    results = []
    for width in (d.njmax, 32):
      for arr in (d.qacc, d.qfrc_constraint, d.efc.force):
        arr.fill_(wp.inf)
      for arr in (d.efc.state, d.solver_niter):
        arr.fill_(-1)
      # Cross the CUDA fusion threshold with a small fixture; solves holding trees stay unfused.
      with (
        # the launch per phase, whose strided launches this compares
        mock.patch.object(solver, "_megakernel_supported", return_value=False),
        mock.patch.object(solver, "efc_threads_per_world", return_value=width),
        mock.patch.object(d.qacc.device, "sm_count", 0 if width == 32 else 1),
        mock.patch.object(
          solver, "_update_constraint_qfrc_gradient_sparse_tiled", wraps=solver._update_constraint_qfrc_gradient_sparse_tiled
        ) as fused,
      ):
        solver.solve(m, d)
      self.assertEqual(fused.called, d.qacc.device.is_cuda and width == 32 and not sleep)
      if sleep:
        np.testing.assert_array_equal(d.qacc.numpy()[:, :6], 0.0)
      results.append(
        (d.qacc.numpy(), d.qfrc_constraint.numpy(), d.efc.force.numpy(), d.efc.state.numpy(), d.solver_niter.numpy())
      )
    reference_qacc, reference_qfrc, reference_force, reference_state, reference_niter = results[0]
    qacc, qfrc_constraint, force, state, niter = results[1]
    np.testing.assert_array_equal(niter, reference_niter)
    self.assertTrue((niter >= 0).all())
    if nworld == 2:
      self.assertFalse(np.allclose(*qacc))
    for value, reference in ((qacc, reference_qacc), (qfrc_constraint, reference_qfrc)):
      np.testing.assert_allclose(value, reference, atol=_TOLERANCE, rtol=_TOLERANCE)
    for worldid, nefc in enumerate(d.nefc.numpy()):
      np.testing.assert_allclose(force[worldid, :nefc], reference_force[worldid, :nefc], atol=_TOLERANCE, rtol=_TOLERANCE)
      np.testing.assert_array_equal(state[worldid, :nefc], reference_state[worldid, :nefc])
      self.assertTrue((state[worldid, :nefc] >= 0).all())

  @parameterized.product(jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE), njmax=(0, 32))
  def test_constraint_fusion_cpu(self, jacobian, njmax):
    """Zero and one-warp row capacities do not enable sparse fusion on CPU."""
    with wp.ScopedDevice("cpu"):
      _, _, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <worldbody>
            <body>
              <freejoint/>
              <geom size=".1"/>
            </body>
          </worldbody>
        </mujoco>
        """,
        njmax=njmax,
        overrides={"opt.jacobian": jacobian},
      )
      ctx = solver.create_solver_context(m, d)
      nsolving = wp.ones(1, dtype=int)
      if m.is_sparse and njmax == 0:
        ctx.done.zero_()
        ctx.ls_exhausted.fill_(True)
        ctx.quad_changed_count.zero_()
        ctx.state_changed_count.zero_()
        solver._update_constraint(m, d, ctx, track_changes=True, stable_fast=True)
        np.testing.assert_array_equal(ctx.state_changed_count.numpy(), 0)
        np.testing.assert_array_equal(ctx.quad_changed_count.numpy(), 0)
      with (
        mock.patch.object(solver, "_mul_m"),
        mock.patch.object(solver, "_linesearch_iterative") as linesearch,
        mock.patch.object(wp, "launch"),
      ):
        solver._linesearch(m, d, ctx)
      linesearch.assert_called_once_with(m, d, ctx, jacobian == mujoco.mjtJacobian.mjJAC_DENSE)
      with (
        mock.patch.object(solver, "_linesearch"),
        mock.patch.object(solver, "_update_efc_force") as update_force,
        mock.patch.object(solver, "_update_qfrc_constraint") as update_qfrc,
        mock.patch.object(solver, "_update_gradient_incremental"),
        mock.patch.object(wp, "launch"),
        mock.patch.object(wp, "launch_tiled") as tiled,
      ):
        solver._solver_iteration(m, d, ctx, nsolving)
      update_force.assert_called_once_with(m, d, ctx, track_changes=True)
      update_qfrc.assert_called_once_with(m, d, ctx, stable_fast=True)
      tiled.assert_not_called()

  @parameterized.parameters(32, 64, 128)
  @absltest.skipIf(not wp.get_device().is_cuda, "Sparse constraint gradient fusion requires CUDA.")
  def test_sparse_constraint_gradient_fusion(self, block_dim):
    """Fused evaluation preserves changed, stable, done and exhausted worlds across warps."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <replicate count="35" offset=".3 0 0">
            <body>
              <joint type="slide"/>
              <geom size=".1"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
      nworld=4,
      njmax=69,
      njmax_nnz=69,
    )
    ctx = solver.create_solver_context(m, d)
    m.block_dim.update_constraint_qfrc_gradient_sparse_tiled = block_dim
    d.ne.fill_(1)
    d.nf.fill_(1)
    d.nefc.fill_(d.njmax)
    d.efc.J_rownnz.fill_(1)
    d.efc.J_rowadr.assign(np.tile(np.arange(d.njmax), (d.nworld, 1)))
    columns = np.arange(d.njmax) % m.nv
    d.efc.J_colind.assign(np.tile(columns, (d.nworld, 1, 1)))
    d.efc.J.fill_(1.0)
    # row 1 is a DOF friction row, which has no JTDAJ block; every other row is its own block
    block_rows = np.delete(np.arange(d.njmax), 1)
    d.efc.jtdaj_adr.assign(np.tile(np.append(block_rows, 0), (d.nworld, 1)))
    d.efc.jtdaj_nrow.fill_(1)
    d.efc.jtdaj_nblock.fill_(block_rows.size)
    frictionadr = np.full(m.nv, -1)
    frictionadr[columns[1]] = 1
    d.dof_frictionadr.assign(np.tile(frictionadr, (d.nworld, 1)))
    d.efc.D.fill_(2.0)
    d.efc.frictionloss.fill_(1.0)
    jaref = np.full((d.nworld, d.njmax), -1.0)
    jaref[:, 1] = 2.0
    jaref[:, 2::2] = 1.0
    expected_state = np.where(jaref < 0, types.ConstraintState.QUADRATIC, types.ConstraintState.SATISFIED)
    expected_state[:, 1] = types.ConstraintState.LINEARPOS
    old_state = expected_state.copy()
    old_state[0, 1] = types.ConstraintState.LINEARNEG  # force changes without a quadratic flip
    old_state[0, 2:] = types.ConstraintState.SATISFIED
    padded_state = np.full(d.efc.state.shape, -1, dtype=int)
    padded_state[:, : d.njmax] = old_state
    d.efc.state.assign(padded_state)
    d.efc.force.fill_(wp.inf)
    d.efc.Ma.fill_(3.0)
    d.qfrc_smooth.fill_(1.0)
    ctx.Jaref.assign(jaref)
    # the step left to the line minimum, grad_scale - alpha for alphas 0.1, 0.5, 0.2, 0.3
    ctx.ls_remaining.assign(np.array([np.inf, 1.5, 6.8, np.inf]))
    ctx.done.assign(np.array([False, False, True, False]))
    ctx.ls_exhausted.assign(np.array([False, False, False, True]))
    d.qfrc_constraint.fill_(9.0)
    ctx.grad.fill_(8.0)
    ctx.grad_dot.assign(np.array([np.inf, 14.0, 5.0, np.inf]))
    ctx.newton_decrement.assign(np.array([np.inf, 8.0, 6.0, np.inf]))
    ctx.grad_scale.assign(np.array([np.inf, 2.0, 7.0, np.inf]))
    ctx.quad_changed_ids.fill_(-1)
    ctx.quad_changed_count.fill_(-1)
    ctx.state_changed_count.fill_(-1)
    ctx.search_unchanged.zero_()
    ctx.h_downdate_count.zero_()
    ctx.h_inc_count.fill_(-1)
    ctx.h_skip_rebuild.zero_()
    ctx.h_rebuild_any.zero_()

    wp.launch_tiled(
      solver._update_constraint_qfrc_gradient_sparse_tiled(m.nv),
      dim=d.nworld,
      inputs=[
        m.opt.impratio_invsqrt,
        d.ne,
        d.nf,
        d.nefc,
        d.qfrc_smooth,
        d.contact.friction,
        d.contact.dim,
        d.contact.efc_address,
        d.efc.type,
        d.efc.id,
        d.efc.jtdaj_adr,
        d.efc.jtdaj_nrow,
        d.efc.jtdaj_nblock,
        d.efc.J_rownnz,
        d.efc.J_rowadr,
        d.efc.J_colind,
        d.efc.J,
        d.efc.D,
        d.efc.frictionloss,
        d.efc.Ma,
        d.dof_frictionadr,
        d.njmax,
        ctx.Jaref,
        ctx.ls_exhausted,
        ctx.ls_remaining,
        ctx.done,
      ],
      outputs=[
        d.qfrc_constraint,
        d.efc.force,
        d.efc.state,
        ctx.quad_changed_ids,
        ctx.quad_changed_count,
        ctx.state_changed_count,
        ctx.grad,
        ctx.grad_dot,
        ctx.newton_decrement,
        ctx.grad_scale,
        ctx.search_unchanged,
        ctx.h_downdate_count,
        ctx.h_inc_count,
        ctx.h_skip_rebuild,
        ctx.h_rebuild_any,
      ],
      block_dim=m.block_dim.update_constraint_qfrc_gradient_sparse_tiled,
    )

    expected_force = np.maximum(-2.0 * jaref, 0.0)
    expected_force[:, 1] = -1.0
    expected_qfrc = np.bincount(columns, weights=expected_force[0], minlength=m.nv)
    expected_grad = 2.0 - expected_qfrc
    for worldid in (0, 3):
      np.testing.assert_allclose(d.qfrc_constraint.numpy()[worldid, : m.nv], expected_qfrc)
      np.testing.assert_allclose(ctx.grad.numpy()[worldid, : m.nv], expected_grad)
      self.assertAlmostEqual(ctx.grad_dot.numpy()[worldid], expected_grad @ expected_grad)
    np.testing.assert_array_equal(d.qfrc_constraint.numpy()[1:3], 9.0)
    np.testing.assert_array_equal(ctx.grad.numpy()[1:3], 8.0)
    np.testing.assert_allclose(ctx.grad_dot.numpy()[1:3], [7.875, 5.0])
    np.testing.assert_allclose(ctx.newton_decrement.numpy(), [0.0, 4.5, 6.0, 0.0])
    np.testing.assert_allclose(ctx.grad_scale.numpy(), [1.0, 1.5, 7.0, 1.0])
    np.testing.assert_array_equal(ctx.search_unchanged.numpy(), [False, True, True, False])
    np.testing.assert_array_equal(
      ctx.state_changed_count.numpy(), [np.count_nonzero(old_state[0] != expected_state[0]), 0, 0, 1]
    )
    flipped = np.flatnonzero(
      (old_state[0] == types.ConstraintState.QUADRATIC) != (expected_state[0] == types.ConstraintState.QUADRATIC)
    )
    np.testing.assert_array_equal(ctx.quad_changed_count.numpy(), [len(flipped), 0, 0, 0])
    np.testing.assert_array_equal(np.sort(ctx.quad_changed_ids.numpy()[0, : len(flipped)]), flipped)
    np.testing.assert_array_equal(ctx.h_downdate_count.numpy(), [0, 0, 0, 0])
    np.testing.assert_array_equal(ctx.h_inc_count.numpy(), [len(flipped), 0, 0, 0])
    np.testing.assert_array_equal(ctx.h_skip_rebuild.numpy(), [True, True, True, True])
    np.testing.assert_array_equal(ctx.h_rebuild_any.numpy(), [0])
    for worldid in (0, 1, 3):
      np.testing.assert_array_equal(d.efc.state.numpy()[worldid, : d.njmax], expected_state[worldid])
      np.testing.assert_allclose(d.efc.force.numpy()[worldid], expected_force[worldid])
    np.testing.assert_array_equal(d.efc.state.numpy()[2, : d.njmax], old_state[2])
    np.testing.assert_array_equal(d.efc.state.numpy()[:, d.njmax :], -1)
    self.assertTrue(np.isinf(d.efc.force.numpy()[2]).all())

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_init_linesearch(self, cone, jacobian):
    """Test linesearch initialization."""
    for keyframe in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "constraints.xml",
        keyframe=keyframe,
        overrides={
          "opt.iterations": 0,
          "opt.ls_iterations": 1,
          "opt.cone": cone,
          "opt.jacobian": jacobian,
        },
      )

      # One step to obtain more non-zeros results
      _world_solver(m)
      mjw.step(m, d)

      # Create a SolverContext to access internal solver arrays
      ctx = solver.create_solver_context(m, d)
      solver._solve(m, d, ctx)

      # Calculate target values
      nefc = d.nefc.numpy()[0]
      ctx_search_np = ctx.search.numpy()[0]
      if m.is_sparse:
        efc_J_np = np.zeros((nefc, m.nv))
        mujoco.mju_sparse2dense(
          efc_J_np,
          d.efc.J.numpy()[0, 0],
          d.efc.J_rownnz.numpy()[0, :nefc],
          d.efc.J_rowadr.numpy()[0, :nefc],
          d.efc.J_colind.numpy()[0, 0],
        )
      else:
        efc_J_np = d.efc.J.numpy()[0, :nefc, : m.nv]
      efc_Ma_np = d.efc.Ma.numpy()[0]
      ctx_Jaref_np = ctx.Jaref.numpy()[0][:nefc]
      efc_D_np = d.efc.D.numpy()[0][:nefc]
      qfrc_smooth_np = d.qfrc_smooth.numpy()[0]

      target_mv = np.zeros(mjm.nv)
      mujoco.mj_mulM(mjm, mjd, target_mv, ctx_search_np)
      target_jv = efc_J_np @ ctx_search_np
      target_quad_gauss = np.array(
        [
          0.0,
          np.dot(ctx_search_np, efc_Ma_np - qfrc_smooth_np),
          0.5 * np.dot(ctx_search_np, target_mv),
        ]
      )
      target_quad = np.transpose(
        np.vstack(
          [
            0.5 * ctx_Jaref_np * ctx_Jaref_np * efc_D_np,
            target_jv * ctx_Jaref_np * efc_D_np,
            0.5 * target_jv * target_jv * efc_D_np,
          ]
        )
      )

      # Reset and launch linesearch
      ctx.jv.fill_(wp.inf)
      ctx.search_unchanged.fill_(False)
      solver._linesearch(m, d, ctx)

      # mv and jv are always written
      ctx_mv = ctx.mv.numpy()[0]
      ctx_jv = ctx.jv.numpy()[0]
      _assert_eq(ctx_mv, target_mv, "mv")
      _assert_eq(ctx_jv[:nefc], target_jv[:nefc], "jv")

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC), jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  )
  def test_update_gradient_CG(self, cone, jacobian):
    """Test _update_gradient function is correct for the CG solver."""
    mjm, mjd, m, d = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=0,
      overrides={"opt.cone": cone, "opt.solver": SolverType.CG, "opt.jacobian": jacobian, "opt.iterations": 0},
    )

    # Create SolverContext and initialize
    ctx = solver.create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    with self.assertRaisesRegex(ValueError, "Hessian solve requires the Newton solver"):
      solver.solve_hessian(m, d, ctx)

    # Calculate Mgrad with Mujoco C
    mj_Mgrad = np.zeros(shape=(1, mjm.nv), dtype=float)
    mj_grad = np.tile(ctx.grad.numpy()[:, : mjm.nv], (1, 1))
    mujoco.mj_solveM(mjm, mjd, mj_Mgrad, mj_grad)

    ctx_Mgrad = ctx.Mgrad.numpy()[0, : mjm.nv]
    _assert_eq(ctx_Mgrad, mj_Mgrad[0], name="Mgrad")

  def test_linesearch_accepts_sub_float32_improvement(self):
    """Line search should not lose small improvements on large absolute costs."""
    _, _, m, d = test_data.fixture(
      "constraints.xml",
      overrides={
        "opt.cone": ConeType.PYRAMIDAL,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_DENSE,
        "opt.iterations": 0,
        "opt.ls_iterations": 50,
      },
    )

    ctx = solver.create_solver_context(m, d)
    _set_inertia_scale(m, d, ctx)

    d.ne = wp.array([0], dtype=int)
    d.nf = wp.array([0], dtype=int)
    d.nefc = wp.array([1], dtype=int)
    d.nacon = wp.array([0], dtype=int)
    d.M = wp.zeros(d.M.shape, dtype=float)
    d.qacc = wp.zeros(d.qacc.shape, dtype=float)
    d.efc.Ma = wp.zeros(d.efc.Ma.shape, dtype=float)
    d.qfrc_smooth = wp.zeros(d.qfrc_smooth.shape, dtype=float)

    efc_j = np.zeros(d.efc.J.shape, dtype=np.float32)
    efc_j[0, 0, 0] = 1.0
    d.efc.J = wp.array(efc_j, dtype=float)

    efc_d = np.zeros(d.efc.D.shape, dtype=np.float32)
    efc_d[0, 0] = 0.004
    d.efc.D = wp.array(efc_d, dtype=float)
    d.efc.frictionloss = wp.zeros(d.efc.frictionloss.shape, dtype=float)

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[0, 0] = 1.0
    ctx.search = wp.array(search, dtype=float)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[0, 0] = -1.0
    ctx.Jaref = wp.array(jaref, dtype=float)
    ctx.search_dot = wp.array([1.0], dtype=float)
    ctx.done = wp.array([False], dtype=bool)
    ctx.search_unchanged.fill_(False)
    _set_newton_ray(m, d, ctx)

    solver._linesearch(m, d, ctx)

    self.assertGreater(d.qacc.numpy()[0, 0], 0.5)
    self.assertGreater(ctx.improvement.numpy()[0], 0.001)

    qfrc_smooth = np.zeros(d.qfrc_smooth.shape, dtype=np.float32)
    qfrc_smooth[0, 0] = -0.0005
    d.qfrc_smooth = wp.array(qfrc_smooth, dtype=float)
    d.qacc = wp.zeros(d.qacc.shape, dtype=float)
    d.efc.Ma = wp.zeros(d.efc.Ma.shape, dtype=float)

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[0, 0] = -2.0
    ctx.search = wp.array(search, dtype=float)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[0, 0] = 1.0
    ctx.Jaref = wp.array(jaref, dtype=float)
    ctx.search_dot = wp.array([4.0], dtype=float)
    ctx.done = wp.array([False], dtype=bool)
    ctx.search_unchanged.fill_(False)
    _set_newton_ray(m, d, ctx)

    solver._linesearch(m, d, ctx)

    self.assertLess(d.qacc.numpy()[0, 0], -1.0)
    self.assertLess(ctx.improvement.numpy()[0], 0.001)
    self.assertGreater(ctx.improvement.numpy()[0], 0.0004)

  def test_linesearch_requires_cost_improvement_to_converge(self):
    """Line search should not converge at an unimproved bound."""
    _, _, m, d = test_data.fixture(
      "constraints.xml",
      overrides={
        "opt.cone": ConeType.PYRAMIDAL,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_DENSE,
        "opt.iterations": 0,
        "opt.ls_iterations": 50,
      },
    )
    ctx = solver.create_solver_context(m, d)

    # Exercise derivative convergence with a loose scaled tolerance.
    ctx.inertia_scale.fill_(1.0 / (1.0e9 * m.nv))
    d.ne = wp.array([1], dtype=int)
    d.nf = wp.array([0], dtype=int)
    d.nefc = wp.array([4], dtype=int)
    d.nacon = wp.array([0], dtype=int)
    d.M.zero_()
    d.qacc.zero_()
    d.efc.Ma.zero_()
    d.qfrc_smooth.zero_()

    efc_j = np.zeros(d.efc.J.shape, dtype=np.float32)
    efc_j[0, :4, 0] = [1.0, -1.0, -1.0, 1.0]
    d.efc.J.assign(efc_j)

    efc_d = np.zeros(d.efc.D.shape, dtype=np.float32)
    efc_d[0, :4] = [0.0030866014, 1.7318993, 4555.986, 0.14425136]
    d.efc.D.assign(efc_d)
    d.efc.frictionloss.zero_()

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[0, 0] = 1.0
    ctx.search.assign(search)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[0, :4] = [-4.634305, 1.5213286, 0.03916324, 1.388601]
    ctx.Jaref.assign(jaref)
    ctx.search_dot.fill_(1.0)
    ctx.done.fill_(False)
    ctx.search_unchanged.fill_(False)
    _set_newton_ray(m, d, ctx)

    solver._linesearch(m, d, ctx)

    self.assertGreater(d.qacc.numpy()[0, 0], 0.03)
    self.assertGreater(ctx.improvement.numpy()[0], 5.0e-4)

  def test_linesearch_converges_at_stationary_start(self):
    """Line search should converge when its start is already the line minimum."""
    # Captured from a box resting on a plane, warm-started at its float32 solution: the slope at
    # alpha = 0 and every cost change are rounding noise, so no step strictly improves the cost.
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          <body pos="0 0 0.049">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    ctx = solver.create_solver_context(m, d)
    _set_inertia_scale(m, d, ctx)

    efc_J = [
      [0.0, 1.0, 1.0, -5.3886324e-05, 0.05, -0.05],
      [0.0, -1.0, 1.0, -0.09994611, 0.05, 0.05],
      [-1.0, 0.0, 1.0, -0.05, 0.09994611, -0.05],
      [1.0, 0.0, 1.0, -0.05, 5.3886324e-05, 0.05],
      [0.0, 1.0, 1.0, -5.3886324e-05, -0.05, 0.05],
      [0.0, -1.0, 1.0, -0.09994611, -0.05, -0.05],
      [-1.0, 0.0, 1.0, -0.05, -5.3886324e-05, -0.05],
      [1.0, 0.0, 1.0, -0.05, -0.09994611, 0.05],
      [0.0, 1.0, 1.0, 0.09994611, 0.05, -0.05],
      [0.0, -1.0, 1.0, 5.3886324e-05, 0.05, 0.05],
      [-1.0, 0.0, 1.0, 0.05, 0.09994611, 0.05],
      [1.0, 0.0, 1.0, 0.05, 5.3886324e-05, -0.05],
      [0.0, 1.0, 1.0, 0.09994611, -0.05, 0.05],
      [0.0, -1.0, 1.0, 5.3886324e-05, -0.05, -0.05],
      [-1.0, 0.0, 1.0, 0.05, -5.3886324e-05, 0.05],
      [1.0, 0.0, 1.0, 0.05, -0.09994611, -0.05],
    ]
    efc_D = 2.27938
    jaref = [
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.26898763,
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.26898766,
      -0.2689877,
      -0.26898763,
      -0.26898763,
      -0.26898766,
    ]
    search = [-2.6907532e-09, 1.0365673e-08, -8.1853896e-17, -2.0852168e-08, -1.2571091e-07, 9.2155496e-08]
    search_dot = 2.4845367e-14
    efc_Ma = [-3.1322562e-09, -1.57873e-09, -2.102178e-09, -1.3895347e-10, 1.2078877e-10, -7.200439e-11]
    qfrc_smooth = [-1.323489e-23, 0.0, -9.81, 2.3210504e-25, -3.9414281e-25, -6.260127e-30]

    nefc = len(efc_J)
    d.nefc.fill_(nefc)
    d.ne.zero_()
    d.nf.zero_()
    d.efc.frictionloss.zero_()
    J = np.zeros(d.efc.J.shape, dtype=np.float32)
    J[0, :nefc, :6] = efc_J
    d.efc.J.assign(J)
    D = np.zeros(d.efc.D.shape, dtype=np.float32)
    D[0, :nefc] = efc_D
    d.efc.D.assign(D)
    Jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    Jaref[0, :nefc] = jaref
    ctx.Jaref.assign(Jaref)
    ctx.search.assign(np.array([search], dtype=np.float32))
    ctx.search_dot.fill_(search_dot)
    d.efc.Ma.assign(np.array([efc_Ma], dtype=np.float32))
    d.qfrc_smooth.assign(np.array([qfrc_smooth], dtype=np.float32))
    ctx.search_unchanged.zero_()
    ctx.done.fill_(False)
    d.overflow.zero_()
    ctx.alpha.fill_(wp.inf)
    _set_newton_ray(m, d, ctx)

    solver._linesearch(m, d, ctx)

    self.assertFalse(d.overflow.numpy()[0] & types.OverflowType.LS_ITERATIONS)
    self.assertEqual(ctx.alpha.numpy()[0], 0.0)

  def _slide_linesearch(self, efc_D, frictionloss, jaref):
    """Line search on friction rows of one slide joint whose slopes cancel exactly at alpha = 0."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" jacobian="dense" iterations="0"/>
        <worldbody>
          <body>
            <joint type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      njmax=5,
    )
    ctx = solver.create_solver_context(m, d)
    _set_inertia_scale(m, d, ctx)
    d.ne.zero_()
    d.nf.fill_(5)
    d.nefc.fill_(5)
    d.nacon.zero_()
    d.M.fill_(1.0)
    d.qacc.zero_()
    d.efc.Ma.zero_()
    d.qfrc_smooth.zero_()
    d.efc.J.fill_(1.0)
    d.efc.D.assign(np.array([efc_D], dtype=np.float32))
    d.efc.frictionloss.assign(np.array([frictionloss], dtype=np.float32))
    ctx.Jaref.assign(np.array([jaref], dtype=np.float32))
    ctx.search.fill_(2.0**-24)
    ctx.search_dot.fill_(2.0**-48)
    ctx.done.fill_(False)
    ctx.search_unchanged.fill_(False)
    d.overflow.zero_()
    ctx.alpha.fill_(wp.inf)

    solver._linesearch(m, d, ctx)
    return d, ctx

  def test_linesearch_converges_when_float32_drops_slope_terms(self):
    """Line search should converge at a minimum whose slope float32 cannot resolve."""
    # from newton-physics/newton#4212: the float32 reduction loses the small slope terms, and no
    # step strictly improves the cost
    stiffness = 2.0**8
    offset = 2.0**28
    large = stiffness * offset
    small = 8.0
    small_offset = 1.5 * 2.0**10
    d, ctx = self._slide_linesearch(
      [stiffness, 1.0, 1.0, 1.0, 1.0],
      [2 * large, small, large, 0.0, small],
      [offset, small_offset, -16 * large, 0.0, -small_offset],
    )

    self.assertFalse(d.overflow.numpy()[0] & types.OverflowType.LS_ITERATIONS)
    self.assertEqual(ctx.alpha.numpy()[0], 0.0)

  def test_linesearch_rejects_rounding_improvement_at_stationary_start(self):
    """Line search should not take a step whose cost improvement is float32 rounding."""
    # the slope at alpha = 0 is exactly zero, but rounding of the ~1e18 costs reports an improvement
    large = 2.0**36
    small = 8.0
    d, ctx = self._slide_linesearch(
      [1.0, 1.0, 1.0, 1.0, 1.0],
      [large, small, large, 0.0, small],
      [1.0e9, 1.0e9, -1.0e9, 1.0e9, -1.0e9],
    )

    self.assertEqual(ctx.alpha.numpy()[0], 0.0)
    self.assertEqual(d.qacc.numpy()[0, 0], 0.0)

  @parameterized.parameters(1, 2)
  def test_linesearch_accepts_converged_newton_point(self, nworld):
    """Linesearch should accept a Newton point at the minimizer whatever its derivative sign."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint type="slide"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={
        "opt.cone": ConeType.PYRAMIDAL,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_DENSE,
        "opt.iterations": 0,
        "opt.ls_iterations": 50,
      },
      nworld=nworld,
      njmax=2,
    )
    ctx = solver.create_solver_context(m, d)
    _set_inertia_scale(m, d, ctx)

    # cost 0.5 * (alpha - target)^2 from an equality row plus 0.5 * (alpha - 1)^2 from an
    # inequality row active for alpha < 1: Newton from 0 undershoots, and the second Newton step
    # lands exactly on the minimizer alpha = target, where the derivative is zero and bracketing
    # alone rejects it
    d.ne.fill_(1)
    d.nf.fill_(0)
    d.nefc.fill_(2)
    d.nacon.fill_(0)
    d.M.zero_()
    d.qacc.zero_()
    d.efc.Ma.zero_()
    d.qfrc_smooth.zero_()

    efc_j = np.zeros(d.efc.J.shape, dtype=np.float32)
    efc_j[:, :2, 0] = 1.0
    d.efc.J.assign(efc_j)

    efc_d = np.zeros(d.efc.D.shape, dtype=np.float32)
    efc_d[:, :2] = 1.0
    d.efc.D.assign(efc_d)
    d.efc.frictionloss.zero_()

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[:, 0] = 1.0
    ctx.search.assign(search)

    targets = np.array([4.0, 6.0][:nworld], dtype=np.float32)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[:, 0] = -targets
    jaref[:, 1] = -1.0
    ctx.Jaref.assign(jaref)
    ctx.search_dot.fill_(1.0)
    ctx.done.fill_(False)
    ctx.search_unchanged.fill_(False)
    _set_newton_ray(m, d, ctx, 0.5 * (targets + 1.0))

    solver._linesearch(m, d, ctx)

    np.testing.assert_allclose(d.qacc.numpy()[:, 0], targets, rtol=1e-6)

  @parameterized.parameters(
    # without bracket rounds only the trial at the minimizer converges
    (0, (4.0, 0.0, 0.0), (False, True, True)),
    (50, (4.0, 4.0, 4.0), (False, False, False)),
  )
  def test_linesearch_newton_first_trial(self, ls_iterations, alpha, overflow):
    """Newton linesearch takes its first trial at grad_scale and recovers from a wrong one."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint type="slide"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_DENSE, "opt.ls_iterations": ls_iterations},
      nworld=3,
      njmax=1,
    )
    ctx = solver.create_solver_context(m, d)
    _set_inertia_scale(m, d, ctx)

    # cost 0.5 * (alpha - 4)^2 from one equality row
    d.ne.fill_(1)
    d.nf.fill_(0)
    d.nefc.fill_(1)
    d.nacon.fill_(0)
    d.M.zero_()
    d.qacc.zero_()
    d.efc.Ma.zero_()
    d.qfrc_smooth.zero_()
    d.efc.J.fill_(1.0)
    d.efc.D.fill_(1.0)
    d.efc.frictionloss.zero_()
    ctx.search.fill_(1.0)
    ctx.Jaref.fill_(-4.0)
    ctx.search_dot.fill_(1.0)
    ctx.done.fill_(False)
    ctx.search_unchanged.fill_(False)
    d.overflow.zero_()
    ctx.alpha.fill_(wp.inf)

    # first trial at, short of and past the minimizer
    _set_newton_ray(m, d, ctx, [4.0, 1.0, 16.0])

    solver._linesearch(m, d, ctx)

    np.testing.assert_allclose(ctx.alpha.numpy(), alpha, rtol=1e-6)
    np.testing.assert_array_equal((d.overflow.numpy() & types.OverflowType.LS_ITERATIONS) != 0, overflow)

  @parameterized.product(
    case=(
      # Inactive at alpha=0 (Jaref > 0), active at lo_alpha_in = 2^-20 with |lo_in[1]| < 1e-6.
      dict(
        nf=0, qfrc_smooth=2.0**-20, efc_j=(-1.0, -1.0), jaref=(2.0**-22, 2.0**-21), expected=(2.5 * 2.0**-22, 1.5 * 2.0**-21)
      ),
      # Quadratic frictionloss (|x| < rf): unshifted cost(0) ulp >= 4.0 hides improvement.
      dict(nf=1, efc_j=(-(2.0**-13), -(2.0**-13)), frictionloss=16384.0, jaref=(8192.0, 12288.0), expected=(1.0, 1.5)),
      # Linear frictionloss (|x| >= rf): unshifted x = start + dx rounds to start.
      dict(nf=1, efc_j=(-(2.0**-13), 2.0**-12), frictionloss=8192.0, jaref=(16384.0, -16384.0), expected=(1.0, 2.0)),
      # Linear-to-quadratic crossing (+/-rf): unshifted cost(x) - cost(start) rounds to 0.
      dict(
        nf=1,
        efc_d=11.0,
        m=(15.0 * 2.0**-27, 3.75 * 2.0**-27),
        efc_j=(-3.0 * 2.0**-27, 1.5 * 2.0**-27),
        frictionloss=5.0,
        jaref=(float(np.float32(5.0) / np.float32(11.0)), -float(np.float32(5.0) / np.float32(11.0))),
        expected=(1.0, 2.0),
      ),
    ),
    nworld=(1, 2),
  )
  def test_linesearch_small_gtol_and_shifted_frictionloss(self, case, nworld):
    """Linesearch brackets slopes below 1e-6 and preserves sub-ulp frictionloss deltas."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" jacobian="dense"/>
        <worldbody>
          <body>
            <joint type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      njmax=1,
    )
    ctx = solver.create_solver_context(m, d)
    _set_inertia_scale(m, d, ctx)
    d.ne.zero_()
    d.nf.fill_(case["nf"])
    d.nefc.fill_(1)
    d.nacon.zero_()
    mass = np.zeros(d.M.shape, dtype=np.float32)
    mass[:, 0] = case.get("m", (1.0, 1.0))[:nworld]
    d.M.assign(mass)
    d.qacc.zero_()
    d.efc.Ma.zero_()
    d.qfrc_smooth.fill_(case.get("qfrc_smooth", 0.0))
    efc_j = np.zeros(d.efc.J.shape, dtype=np.float32)
    efc_j[:, 0, 0] = case["efc_j"][:nworld]
    d.efc.J.assign(efc_j)
    d.efc.D.fill_(case.get("efc_d", 1.0))
    d.efc.frictionloss.fill_(case.get("frictionloss", 0.0))
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[:, 0] = case["jaref"][:nworld]
    ctx.Jaref.assign(jaref)
    ctx.search.fill_(1.0)
    ctx.search_dot.fill_(1.0)
    ctx.done.fill_(False)
    ctx.search_unchanged.fill_(False)
    d.overflow.zero_()
    ctx.alpha.fill_(wp.inf)

    solver._linesearch(m, d, ctx)

    expected = np.array(case["expected"][:nworld], dtype=np.float32)
    np.testing.assert_allclose(ctx.alpha.numpy(), expected, rtol=1e-6)
    if nworld == 2:
      self.assertFalse(np.allclose(ctx.alpha.numpy()[0], ctx.alpha.numpy()[1]))

  def test_linesearch_iterations_overflow(self):
    """Linesearch records overflow when iteration limit reached without convergence."""
    _, _, m, d = test_data.fixture(
      "constraints.xml",
      overrides={
        "opt.cone": ConeType.PYRAMIDAL,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_DENSE,
        "opt.iterations": 0,
        "opt.ls_iterations": 0,
      },
    )
    ctx = solver.create_solver_context(m, d)

    ctx.inertia_scale.fill_(1.0 / (1.0e9 * m.nv))
    d.ne = wp.array([1], dtype=int)
    d.nf = wp.array([0], dtype=int)
    d.nefc = wp.array([4], dtype=int)
    d.nacon = wp.array([0], dtype=int)
    d.M.zero_()
    d.qacc.zero_()
    d.efc.Ma.zero_()
    d.qfrc_smooth.zero_()

    efc_j = np.zeros(d.efc.J.shape, dtype=np.float32)
    efc_j[0, :4, 0] = [1.0, -1.0, -1.0, 1.0]
    d.efc.J.assign(efc_j)

    efc_d = np.zeros(d.efc.D.shape, dtype=np.float32)
    efc_d[0, :4] = [0.0030866014, 1.7318993, 4555.986, 0.14425136]
    d.efc.D.assign(efc_d)
    d.efc.frictionloss.zero_()

    search = np.zeros(ctx.search.shape, dtype=np.float32)
    search[0, 0] = 1.0
    ctx.search.assign(search)
    jaref = np.zeros(ctx.Jaref.shape, dtype=np.float32)
    jaref[0, :4] = [-4.634305, 1.5213286, 0.03916324, 1.388601]
    ctx.Jaref.assign(jaref)
    ctx.search_dot.fill_(1.0)
    ctx.done.fill_(False)
    ctx.search_unchanged.fill_(False)
    _set_newton_ray(m, d, ctx)

    solver._linesearch(m, d, ctx)

    self.assertTrue(d.overflow.numpy()[0] & types.OverflowType.LS_ITERATIONS)

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    xml_jacobian=(
      ("humanoid/humanoid.xml", mujoco.mjtJacobian.mjJAC_DENSE),
      ("humanoid/humanoid.xml", mujoco.mjtJacobian.mjJAC_SPARSE),
      ("constraints.xml", mujoco.mjtJacobian.mjJAC_DENSE),
      ("constraints.xml", mujoco.mjtJacobian.mjJAC_SPARSE),
      # dense Jacobians are limited to 60 DOFs
      ("humanoid/n_humanoid.xml", mujoco.mjtJacobian.mjJAC_SPARSE),
    ),
  )
  def test_solve_cholesky(self, cone, xml_jacobian):
    """Newton from a cold start: one-tile (nv 27 padded, 48) and blocked (nv 81) Cholesky."""
    xml, jacobian = xml_jacobian
    for keyframe in range(3):
      _, mjd, m, d = test_data.fixture(
        xml,
        keyframe=keyframe,
        overrides={"opt.jacobian": jacobian, "opt.cone": cone, "opt.solver": SolverType.NEWTON, "opt.iterations": 50},
      )
      d.qacc_warmstart.zero_()
      d.qacc.fill_(wp.inf)
      d.efc.force.fill_(wp.inf)
      mjw.solve(m, d)
      _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
      _assert_eq(d.efc.force.numpy()[0, : mjd.nefc], mjd.efc_force, "efc_force")

  @parameterized.parameters(ConeType.PYRAMIDAL, ConeType.ELLIPTIC)
  def test_newton_decrement_is_search_slope(self, cone):
    """The Newton linesearch takes its slope at alpha = 0 from the decrement of the solve."""
    _, _, m, d = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=2,
      overrides={"opt.cone": cone},
      nworld=2,
    )
    ctx = solver.create_solver_context(m, d)
    ctx.newton_decrement.fill_(wp.inf)
    solver.init_context(m, d, ctx, grad=True)

    slope = np.sum(ctx.search.numpy() * ctx.grad.numpy()[:, : m.nv], axis=1)
    np.testing.assert_array_less(slope, 0.0)
    np.testing.assert_allclose(-ctx.newton_decrement.numpy() / ctx.grad_scale.numpy(), slope, rtol=1e-5)

  @parameterized.parameters(
    (ConeType.PYRAMIDAL, SolverType.CG, 10, 5, mujoco.mjtJacobian.mjJAC_DENSE),
    (ConeType.ELLIPTIC, SolverType.CG, 10, 5, mujoco.mjtJacobian.mjJAC_DENSE),
    (ConeType.PYRAMIDAL, SolverType.CG, 10, 5, mujoco.mjtJacobian.mjJAC_SPARSE),
    (ConeType.ELLIPTIC, SolverType.CG, 10, 5, mujoco.mjtJacobian.mjJAC_SPARSE),
    (ConeType.PYRAMIDAL, SolverType.NEWTON, 5, 10, mujoco.mjtJacobian.mjJAC_DENSE),
    (ConeType.ELLIPTIC, SolverType.NEWTON, 5, 10, mujoco.mjtJacobian.mjJAC_DENSE),
    (ConeType.PYRAMIDAL, SolverType.NEWTON, 5, 10, mujoco.mjtJacobian.mjJAC_SPARSE),
    (ConeType.ELLIPTIC, SolverType.NEWTON, 5, 10, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_solve(self, cone, solver_, iterations, ls_iterations, jacobian):
    """Tests solve."""
    for keyframe in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "constraints.xml",
        keyframe=keyframe,
        overrides={
          "opt.jacobian": jacobian,
          "opt.cone": cone,
          "opt.solver": solver_,
          "opt.iterations": iterations,
          "opt.ls_iterations": ls_iterations,
        },
      )

      mujoco.mj_forward(mjm, mjd)

      # with the loop per world where it applies, and with the launch per phase
      for megakernel in (True, False) if solver._megakernel_supported(m) else (True,):
        d.qacc.fill_(wp.inf)
        d.qfrc_constraint.fill_(wp.inf)
        d.efc.force.fill_(wp.inf)
        d.efc.state.fill_(-1)

        if solver_ == mujoco.mjtSolver.mjSOL_CG:
          mjw.factor_m(m, d)
        with contextlib.ExitStack() as stack:
          if not megakernel:
            stack.enter_context(mock.patch.object(solver, "_megakernel_supported", return_value=False))
          mjw.solve(m, d)

        def cost(qacc):
          jaref = np.zeros(mjd.nefc, dtype=float)
          cost = np.zeros(1)
          mujoco.mj_mulJacVec(mjm, mjd, jaref, qacc)
          _mj_constraint_update(mjm, mjd, jaref - mjd.efc_aref, cost)
          return cost

        mj_cost = cost(mjd.qacc)
        mjwarp_cost = cost(d.qacc.numpy()[0])
        self.assertLessEqual(mjwarp_cost, mj_cost * 1.025)

        # mjd holds the constraint update at the mjwarp solution
        _assert_eq(d.efc.force.numpy()[0, : mjd.nefc], mjd.efc_force, "efc_force")
        np.testing.assert_array_equal(d.efc.state.numpy()[0, : mjd.nefc], mjd.efc_state)

        if m.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON:
          _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
          _assert_eq(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, "qfrc_constraint")

  @absltest.skipIf(not wp.get_device().is_cuda, "Side streams only fork during CUDA graph capture")
  def test_solve_graph_capture_sparse(self):
    """A captured sparse solve forks jv onto a second stream, joins it and matches eager."""
    _, _, m, d = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=0,
      overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE, "opt.solver": SolverType.CG},
    )

    mjw.solve(m, d)
    qacc = d.qacc.numpy().copy()

    d.qacc.zero_()
    warp_util._SIDE_STREAMS.clear()
    # ending the capture raises if the fork was not joined
    with wp.ScopedCapture() as capture:
      mjw.solve(m, d)
    self.assertLen(warp_util._SIDE_STREAMS, 1)
    wp.capture_launch(capture.graph)

    _assert_eq(d.qacc.numpy(), qacc, "qacc")

  @parameterized.named_parameters(
    ("max3", (3,)),
    ("max4_mixed", (3, 4)),
    ("max6_mixed", (3, 4, 6)),
  )
  def test_solve_elliptic_sparse_diagonal_inertia(self, condims):
    """Fused sparse cone blocks match the reference Hessian and solve."""
    n = 12  # 72 dofs -> sparse path
    bodies = "".join(
      f'<body pos="{(i % 4) * 0.25 - 0.4:.3f} {(i // 4) * 0.25 - 0.3:.3f} 0.020">'
      f'<freejoint/><geom type="box" size="0.04 0.05 0.03" mass="0.5" condim="{condims[i % len(condims)]}"/></body>'
      for i in range(n)
    )
    xml = f"""
    <mujoco>
      <option cone="elliptic" solver="Newton" jacobian="sparse" iterations="20" ls_iterations="20" integrator="implicitfast"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 .1" friction="1 0.01 0.001" condim="1"/>
        {bodies}
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, _ = test_data.fixture(xml=xml)
    self.assertTrue(m.is_sparse)

    mjd.qvel[0::6] = 1.5  # slide -> cone middle zone
    mujoco.mj_forward(mjm, mjd)
    self.assertGreater(mjd.nefc, 0)
    self.assertEqual(set(mjd.contact.dim[: mjd.ncon]), set(condims))

    d = mjw.put_data(mjm, mjd)
    ctx = solver.create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    fused_h = ctx.h.numpy().copy()

    ctx.done.fill_(False)
    wp.launch(
      solver._update_gradient_init_h_sparse(),
      dim=(d.nworld, m.nv_pad, solver._INIT_H_SECTOR),
      inputs=[
        m.nv,
        m.dof_treeid,
        m.M_elemid,
        m.h_invperm,
        d.nf,
        d.M,
        d.tree_awake,
        d.efc.D,
        d.efc.state,
        d.dof_frictionadr,
        ctx.done,
      ],
      outputs=[ctx.h],
    )
    jtdaj_kernel = solver.JTDACJ_sparse(ConeType.PYRAMIDAL, 3, m.block_dim.update_gradient_JTDAJ_sparse)
    groups_per_world = solver.jtdaj_groups_per_world(d.nworld, d.njmax, jtdaj_kernel)
    wp.launch(
      jtdaj_kernel,
      dim=(d.nworld, groups_per_world, solver.JTDAJ_THREADS_PER_GROUP),
      inputs=[
        m.opt.impratio_invsqrt,
        m.h_perm,
        d.contact.friction,
        d.contact.dim,
        d.efc.id,
        d.efc.jtdaj_adr,
        d.efc.jtdaj_nrow,
        d.efc.jtdaj_nblock,
        d.efc.J_rownnz,
        d.efc.J_rowadr,
        d.efc.J_colind,
        d.efc.J,
        d.efc.D,
        d.efc.state,
        None,
        None,
        ctx.Jaref,
        ctx.done,
        groups_per_world,
      ],
      outputs=[ctx.h],
      block_dim=m.block_dim.update_gradient_JTDAJ_sparse,
    )
    reference_h = ctx.h.numpy()[:, : m.nv, : m.nv] + _elliptic_sparse_hessian_reference(m, d, ctx)
    np.testing.assert_allclose(fused_h[:, : m.nv, : m.nv], reference_h, rtol=1e-5, atol=1e-6)

    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    mjw.solve(m, d)

    qacc = d.qacc.numpy()[0]
    self.assertTrue(np.all(np.isfinite(qacc)), "Newton solve produced non-finite qacc")
    _assert_eq(qacc, mjd.qacc, "qacc")

  @absltest.skipIf(not wp.get_device().is_cuda, "CUDA occupancy queries are not used on CPU")
  @parameterized.parameters(
    (ConeType.ELLIPTIC, 6, 32),
    (ConeType.PYRAMIDAL, 3, 128),
  )
  def test_jtdaj_occupancy_reuses_launch_module(self, cone, max_condim, block_dim):
    """The occupancy query and JTDAJ launch must share one compiled module."""
    device = wp.get_device()

    kernel = solver.JTDACJ_sparse(cone, max_condim, block_dim)
    solver.jtdaj_groups_per_world(1, 100, kernel)
    self.assertIn((device.context, block_dim), kernel.module.execs)
    occupancy_module = kernel.module.load(device)
    launch_module = kernel.module.load(device, block_dim=block_dim)
    self.assertIs(occupancy_module, launch_module)
    self.assertEqual(len(kernel.module.execs), 1)

    inc_kernel = solver._update_gradient_h_incremental_sparse()
    solver.jtdaj_groups_per_world(1, 100, inc_kernel)
    occupancy_inc_module = inc_kernel.module.load(device)
    launch_inc_module = inc_kernel.module.load(device, block_dim=inc_kernel.module.options["block_dim"])
    self.assertIs(occupancy_inc_module, launch_inc_module)
    self.assertEqual(len(inc_kernel.module.execs), 1)

  @absltest.skipIf(not wp.get_device().is_cuda, "CUDA occupancy queries are not used on CPU")
  def test_update_qfrc_constraint_blocks_large_njmax(self):
    """Sparse Newton solve with large njmax and nworld=1 must launch within CUDA register limits."""
    _, mjd, m, d = test_data.fixture(
      "humanoid/humanoid.xml",
      overrides={"opt.solver": SolverType.NEWTON, "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE},
      nworld=1,
      njmax=1024,
    )

    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    with wp.ScopedCapture() as capture:
      mjw.solve(m, d)
    wp.capture_launch(capture.graph)
    wp.synchronize()
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    _assert_eq(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, "qfrc_constraint")

  def test_cg_tiled_kernels_are_unique(self):
    """Ensure CG tiled kernels with custom block_dim do not share solver.py's module."""
    shared_module = solver._solve_init_efc.module
    self.assertNotEqual(solver._solve_init_search_cg_tiled().module, shared_module)
    self.assertNotEqual(solver._solve_init_search_cg_tiled(False, True).module, shared_module)
    self.assertNotEqual(solver._update_gradient_grad_tiled.module, shared_module)
    self.assertNotEqual(solver._solve_search_update_cg_tiled(0).module, shared_module)
    self.assertNotEqual(solver._solve_search_update_cg_tiled(0, False, True, True).module, shared_module)

  @parameterized.parameters(1, 2)
  def test_elliptic_dense_hessian(self, nworld):
    """The dense Hessian kernel matches the reference cone curvature and J'DJ."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option cone="elliptic" jacobian="dense"/>
        <worldbody>
          <geom type="plane" size="5 5 .1" friction="1 0.01 0.001" condim="1"/>
          <body pos="-0.25 0 0.02">
            <freejoint/>
            <geom type="box" size="0.04 0.05 0.03" mass="0.5" condim="3"/>
          </body>
          <body pos="0 0 0.02">
            <freejoint/>
            <geom type="box" size="0.04 0.05 0.03" mass="0.5" condim="4"/>
          </body>
          <body pos="0.25 0 0.02">
            <freejoint/>
            <geom type="box" size="0.04 0.05 0.03" mass="0.5" condim="6"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertFalse(m.is_sparse)

    # slide the boxes so their contacts are in the cone state, differently per world
    qvel = np.zeros((nworld, mjm.nv))
    qvel[:, 0::6] = 1.5
    if nworld == 2:
      qvel[1, 1::6] = -0.8
    d.qvel.assign(qvel)
    mjw.forward(m, d)
    self.assertEqual(set(d.contact.dim.numpy()[: d.nacon.numpy()[0]]), {3, 4, 6})

    ctx = solver.create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    ctx.done.fill_(False)

    # the block dimension the solver launches the kernel with
    block_dim = solver._jtdaj_dense_block_dim(m)

    def dense_hessian(elliptic, block_dim=block_dim):
      ctx.h.fill_(wp.inf)
      wp.launch_tiled(
        solver._update_gradient_JTDAJ_dense_tiled(
          m.nv_pad, types.TILE_SIZE_JTDAJ_DENSE, d.njmax, m.M_colind.shape[0], elliptic
        ),
        dim=d.nworld,
        inputs=[
          m.nv,
          m.dof_treeid,
          m.M_colind,
          m.M_hinit_i,
          d.nefc,
          d.M,
          d.tree_awake,
          d.efc.J,
          d.efc.D,
          d.efc.state,
          ctx.done,
          ctx.cone_coef,
          ctx.cone_weight,
          ctx.cone_base,
        ],
        outputs=[ctx.h],
        block_dim=block_dim,
      )
      return np.triu(ctx.h.numpy()[:, : m.nv, : m.nv])

    # the elliptic variant adds exactly the cone curvature to M + J'DJ
    cone = dense_hessian(True) - dense_hessian(False)
    for worldid in range(nworld):
      self.assertTrue(np.any(cone[worldid] != 0.0))
    np.testing.assert_allclose(cone, _elliptic_dense_hessian_reference(m, d, ctx), rtol=1e-5, atol=1e-6)
    if nworld == 2:
      self.assertFalse(np.allclose(cone[0], cone[1]))

    # J'DJ over quadratic rows, with one 4x2 block per thread and with several
    d.efc.state.fill_(types.ConstraintState.SATISFIED.value)
    inertia = dense_hessian(False)
    d.efc.state.fill_(types.ConstraintState.QUADRATIC.value)
    efc_J = d.efc.J.numpy()[:, :, : m.nv].astype(np.float64)
    efc_D = d.efc.D.numpy().astype(np.float64)
    efc_D[np.arange(efc_D.shape[1])[None, :] >= d.nefc.numpy()[:, None]] = 0.0
    jtdaj = np.triu(np.einsum("wki,wk,wkj->wij", efc_J, efc_D, efc_J))
    self.assertTrue(np.any(jtdaj != 0.0))
    for lanes in (block_dim, 8):
      np.testing.assert_allclose(dense_hessian(False, lanes), inertia + jtdaj, rtol=1e-5, atol=1e-6)

  def test_elliptic_dense_njmax_below_chunk(self):
    """Dense elliptic Newton matches MuJoCo with njmax below the Hessian row chunk size."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option cone="elliptic" jacobian="dense"/>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body pos="-0.5 0 0.08">
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body pos="0 0 0.08">
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body pos="0.5 0 0.08">
            <freejoint/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    mjd.qvel[0::6] = 5.0
    mujoco.mj_forward(mjm, mjd)
    d = mjw.put_data(mjm, mjd, njmax=13)
    self.assertLess(d.njmax, types.TILE_SIZE_JTDAJ_DENSE)

    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)

    nefc = d.nefc.numpy()[0]
    self.assertTrue((d.efc.state.numpy()[0, :nefc] == types.ConstraintState.CONE).any())
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")

  def test_elliptic_truncated_contact(self):
    """Rows of an elliptic contact truncated by njmax get zero force and no curvature."""
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <option cone="elliptic" jacobian="dense"/>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body pos="0 0 0.02">
            <freejoint/>
            <geom type="box" size="0.04 0.05 0.03" mass="0.5"/>
          </body>
        </worldbody>
      </mujoco>
    """)
    m = mjw.put_model(mjm)
    m.opt.warn_overflow = 0
    d = mjw.make_data(mjm, njmax=11)  # 4 contacts of condim 3
    d.qvel.assign(np.array([[1.5, 0.0, 0.0, 0.0, 0.0, 0.0]]))

    # efc.state and efc.force persist across steps
    d.efc.state.fill_(types.ConstraintState.CONE)
    d.efc.force.fill_(1.0e3)
    mjw.forward(m, d)

    self.assertGreater(d.nefc.numpy()[0], d.njmax)
    efc_address = d.contact.efc_address.numpy()[: d.nacon.numpy()[0], :3]
    truncated = efc_address[(efc_address < 0).any(axis=1)]
    self.assertEqual(truncated.shape[0], 1)
    np.testing.assert_array_equal(truncated, -1)
    # Unused rows reserved by the rejected contact get zero force and SATISFIED state.
    valid_rows = set(efc_address[efc_address >= 0].tolist())
    rows = np.array([r for r in range(d.njmax) if r not in valid_rows], dtype=np.int32)
    self.assertGreater(rows.size, 0)
    np.testing.assert_array_equal(d.efc.state.numpy()[0, rows], types.ConstraintState.SATISFIED)
    np.testing.assert_array_equal(d.efc.force.numpy()[0, rows], 0.0)
    self.assertTrue(np.all(np.isfinite(d.qacc.numpy())))

  @parameterized.parameters("dense", "sparse")
  def test_elliptic_hessian_scale_invariance(self, jacobian):
    """Cone curvature is degree-0 homogeneous: scaling Jaref leaves Hessian unchanged."""
    mjm, mjd, m, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <option cone="elliptic" solver="Newton" jacobian="{jacobian}"/>
        <worldbody>
          <geom type="plane" size="1 1 .1" friction="1 0.01 0.001"/>
          <body pos="0 0 0.02"><freejoint/><geom type="box" size="0.04 0.05 0.03" mass="0.5"/></body>
        </worldbody>
      </mujoco>
      """
    )
    mjd.qvel[0] = 1.5
    mujoco.mj_forward(mjm, mjd)

    d = mjw.put_data(mjm, mjd)
    # the rebuild keeps the cone curvature in ctx.h
    with mock.patch.object(solver, "_incremental_elliptic", return_value=False):
      ctx = solver.create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    jaref = ctx.Jaref.numpy().copy()

    def _get_h(scale):
      ctx.Jaref = wp.array(jaref * scale, dtype=float, device=ctx.Jaref.device)
      solver._update_constraint(m, d, ctx)  # the dense cone rows are built from Jaref here
      solver._update_gradient(m, d, ctx)
      return ctx.h.numpy()[:, : m.nv, : m.nv].copy()

    np.testing.assert_allclose(_get_h(1e-8), _get_h(1.0), rtol=1e-5, atol=1e-6)

  @parameterized.parameters(ConeType.PYRAMIDAL, ConeType.ELLIPTIC)
  def test_island_solve(self, cone):
    """The island solver matches the world solver and MuJoCo on islands of every kind."""
    # unconstrained bodies (fly), single-body islands, a stack, a stack over two tiles per side, a
    # welded pair in the air and a 2-DOF arm with friction loss, its first hinge past its limit
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="10 10 .1"/>
          <body name="arm" pos="7 0 1">
            <joint type="hinge" axis="0 1 0" range="-.5 -.1" frictionloss=".5"/>
            <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
            <body pos=".3 0 0">
              <joint type="hinge" axis="0 1 0" frictionloss=".2"/>
              <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
            </body>
          </body>
          <body name="fly0" pos="0 0 2"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
          <body name="fly1" pos="1 0 2"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
          <body name="fly2" pos="0 1 2"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
          <body name="fly3" pos="1 1 2"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
          <replicate count="3" offset="1 0 0"><body name="s" pos="2 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body></replicate>
          <replicate count="3" offset="0 0 .099"><body name="k" pos="5 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body></replicate>
          <replicate count="6" offset="0 0 .099"><body name="b" pos="8 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body></replicate>
          <body name="w0" pos="6 0 1"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
          <body name="w1" pos="6.2 0 1"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
        </worldbody>
        <equality><weld body1="w0" body2="w1"/></equality>
      </mujoco>
      """,
      overrides={"opt.cone": cone},
    )
    self.assertTrue(m.is_sparse)
    # w1 spins relative to w0, so the weld loads every DOF of the last tree
    mjd.qvel[-3:] = (1.0, 2.0, 3.0)
    mujoco.mj_forward(mjm, mjd)
    d = mjw.put_data(mjm, mjd)

    def run(island_solve):
      m.opt.disableflags = (m.opt.disableflags & ~int(types.DisableBit.ISLAND)) | (
        0 if island_solve else int(types.DisableBit.ISLAND)
      )
      # island solve builds its rows in island order
      mjw.make_constraint(m, d)
      # the fixture warmstarts at the solution; start elsewhere so the solver has to iterate
      d.qacc_warmstart.zero_()
      d.qacc.fill_(wp.inf)
      d.qfrc_constraint.fill_(wp.inf)
      mjw.solve(m, d)
      force = d.efc.force.numpy()[0, : mjd.nefc][_rows_by_constraint(d)]
      return d.qacc.numpy()[0].copy(), d.qfrc_constraint.numpy()[0].copy(), force

    qacc0, qfrc0, force0 = run(False)
    qacc1, qfrc1, force1 = run(True)
    self.assertTrue(island.island_rows(m))
    self.assertGreater(np.abs(qacc0[-3:]).min(), 1.0)

    free = np.arange(2, 26)  # fly0..3
    np.testing.assert_array_equal(qacc1[free], d.qacc_smooth.numpy()[0, free])
    np.testing.assert_array_equal(qfrc1[free], 0.0)

    np.testing.assert_allclose(qacc1, qacc0, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(qfrc1, qfrc0, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(force1, force0, rtol=1e-4, atol=1e-4)
    _assert_eq(qacc1, mjd.qacc, "qacc")

    # a short rollout stays close to the monolithic solve (catches plumbing errors such as frozen
    # DOFs; the stacks are left out: their aligned box contacts flicker with rounding)
    qpos = []
    for island_solve in (False, True):
      m.opt.disableflags = (m.opt.disableflags & ~int(types.DisableBit.ISLAND)) | (
        0 if island_solve else int(types.DisableBit.ISLAND)
      )
      d2 = mjw.put_data(mjm, mjd)
      for _ in range(30):
        mjw.step(m, d2)
      qpos.append(np.delete(d2.qpos.numpy()[0], np.arange(51, 114)))  # k0..k2, b0..b5
    np.testing.assert_allclose(qpos[1], qpos[0], atol=5e-3)

  @parameterized.parameters(
    (ConeType.PYRAMIDAL, SolverType.CG, 25, 5),
    (ConeType.PYRAMIDAL, SolverType.NEWTON, 2, 4),
  )
  def test_solve_batch(self, cone, solver_, iterations, ls_iterations):
    """Tests solve (batch)."""
    mjm0, mjd0, _, _ = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=0,
      overrides={"opt.cone": cone, "opt.solver": solver_, "opt.iterations": iterations, "opt.ls_iterations": ls_iterations},
    )
    qacc_warmstart0 = mjd0.qacc_warmstart.copy()
    mujoco.mj_forward(mjm0, mjd0)
    mjd0.qacc_warmstart = qacc_warmstart0

    mjm1, mjd1, _, _ = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=2,
      overrides={"opt.cone": cone, "opt.solver": solver_, "opt.iterations": iterations, "opt.ls_iterations": ls_iterations},
    )
    qacc_warmstart1 = mjd1.qacc_warmstart.copy()
    mujoco.mj_forward(mjm1, mjd1)
    mjd1.qacc_warmstart = qacc_warmstart1

    mjm2, mjd2, _, _ = test_data.fixture(
      "humanoid/humanoid.xml",
      keyframe=1,
      overrides={"opt.cone": cone, "opt.solver": solver_, "opt.iterations": iterations, "opt.ls_iterations": ls_iterations},
    )
    qacc_warmstart2 = mjd2.qacc_warmstart.copy()
    mujoco.mj_forward(mjm2, mjd2)
    mjd2.qacc_warmstart = qacc_warmstart2

    nefc_active = mjd0.nefc + mjd1.nefc + mjd2.nefc
    ne_active = mjd0.ne + mjd1.ne + mjd2.ne

    mjm, mjd, m, _ = test_data.fixture(
      "humanoid/humanoid.xml",
      overrides={"opt.cone": cone, "opt.solver": solver_, "opt.iterations": iterations, "opt.ls_iterations": ls_iterations},
    )
    d = mjw.put_data(mjm, mjd, nworld=3, njmax=2 * nefc_active)

    d.nefc = wp.array([nefc_active, nefc_active, nefc_active], dtype=wp.int32, ndim=1)
    d.ne = wp.array([ne_active, ne_active, ne_active], dtype=wp.int32, ndim=1)

    qacc_warmstart = np.vstack(
      [
        np.expand_dims(qacc_warmstart0, axis=0),
        np.expand_dims(qacc_warmstart1, axis=0),
        np.expand_dims(qacc_warmstart2, axis=0),
      ]
    )

    def _csr_M(mjmw, mjdw):
      return np.asarray(mjdw.M, dtype=np.float32)

    M = np.stack([_csr_M(mjm0, mjd0), _csr_M(mjm1, mjd1), _csr_M(mjm2, mjd2)])
    qacc_smooth = np.vstack(
      [
        np.expand_dims(mjd0.qacc_smooth, axis=0),
        np.expand_dims(mjd1.qacc_smooth, axis=0),
        np.expand_dims(mjd2.qacc_smooth, axis=0),
      ]
    )
    qfrc_smooth = np.vstack(
      [
        np.expand_dims(mjd0.qfrc_smooth, axis=0),
        np.expand_dims(mjd1.qfrc_smooth, axis=0),
        np.expand_dims(mjd2.qfrc_smooth, axis=0),
      ]
    )

    # Reshape the Jacobians
    efc_J0 = mjd0.efc_J.reshape((mjd0.nefc, mjm0.nv))
    efc_J1 = mjd1.efc_J.reshape((mjd1.nefc, mjm1.nv))
    efc_J2 = mjd2.efc_J.reshape((mjd2.nefc, mjm2.nv))

    if m.is_sparse:
      nv = m.nv
      njmax = d.njmax
      J_rownnz = np.zeros((3, njmax), dtype=np.int32)
      J_rowadr = np.zeros((3, njmax), dtype=np.int32)
      J_colind = np.zeros((3, 1, njmax * nv), dtype=np.int32)
      J_vals = np.zeros((3, 1, njmax * nv), dtype=np.float32)

      for w, efc_Jw, nefc_w in [(0, efc_J0, mjd0.nefc), (1, efc_J1, mjd1.nefc), (2, efc_J2, mjd2.nefc)]:
        offset = 0
        for i in range(nefc_w):
          cols = np.nonzero(efc_Jw[i])[0]
          J_rowadr[w, i] = offset
          J_rownnz[w, i] = len(cols)
          J_colind[w, 0, offset : offset + len(cols)] = cols
          J_vals[w, 0, offset : offset + len(cols)] = efc_Jw[i, cols]
          offset += len(cols)

      d.efc.J = wp.from_numpy(J_vals, dtype=wp.float32)
      d.efc.J_rownnz = wp.from_numpy(J_rownnz, dtype=wp.int32)
      d.efc.J_rowadr = wp.from_numpy(J_rowadr, dtype=wp.int32)
      d.efc.J_colind = wp.from_numpy(J_colind, dtype=wp.int32)
    else:
      efc_J_fill = np.zeros((3, d.njmax_pad, m.nv_pad))
      efc_J_fill[0, : mjd0.nefc, : mjm0.nv] = efc_J0
      efc_J_fill[1, : mjd1.nefc, : mjm1.nv] = efc_J1
      efc_J_fill[2, : mjd2.nefc, : mjm2.nv] = efc_J2
      d.efc.J = wp.from_numpy(efc_J_fill, dtype=wp.float32)

    # Similarly for D and aref values
    efc_D0 = mjd0.efc_D[: mjd0.nefc]
    efc_D1 = mjd1.efc_D[: mjd1.nefc]
    efc_D2 = mjd2.efc_D[: mjd2.nefc]

    efc_D_fill = np.zeros((3, d.njmax))
    efc_D_fill[0, : mjd0.nefc] = efc_D0
    efc_D_fill[1, : mjd1.nefc] = efc_D1
    efc_D_fill[2, : mjd2.nefc] = efc_D2

    efc_aref0 = mjd0.efc_aref[: mjd0.nefc]
    efc_aref1 = mjd1.efc_aref[: mjd1.nefc]
    efc_aref2 = mjd2.efc_aref[: mjd2.nefc]

    efc_aref_fill = np.zeros((3, d.njmax))
    efc_aref_fill[0, : mjd0.nefc] = efc_aref0
    efc_aref_fill[1, : mjd1.nefc] = efc_aref1
    efc_aref_fill[2, : mjd2.nefc] = efc_aref2

    d.qacc_warmstart = wp.from_numpy(qacc_warmstart, dtype=wp.float32)
    d.M = wp.from_numpy(M, dtype=wp.float32)
    d.qacc_smooth = wp.from_numpy(qacc_smooth, dtype=wp.float32)
    d.qfrc_smooth = wp.from_numpy(qfrc_smooth, dtype=wp.float32)
    d.efc.D = wp.from_numpy(efc_D_fill, dtype=wp.float32)
    d.efc.aref = wp.from_numpy(efc_aref_fill, dtype=wp.float32)

    if solver_ == SolverType.CG:
      m0 = mjw.put_model(mjm0)
      d0 = mjw.put_data(mjm0, mjd0)
      mjw.factor_m(m0, d0)
      qLD0 = d0.qLD.numpy()

      m1 = mjw.put_model(mjm1)
      d1 = mjw.put_data(mjm1, mjd1)
      mjw.factor_m(m1, d1)
      qLD1 = d1.qLD.numpy()

      m2 = mjw.put_model(mjm2)
      d2 = mjw.put_data(mjm2, mjd2)
      mjw.factor_m(m2, d2)
      qLD2 = d2.qLD.numpy()

      qLD = np.vstack([qLD0, qLD1, qLD2])
      d.qLD = wp.from_numpy(qLD, dtype=wp.float32)

    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    solver.solve(m, d)

    def cost(m, d, qacc):
      jaref = np.zeros(d.nefc, dtype=float)
      cost = np.zeros(1)
      mujoco.mj_mulJacVec(m, d, jaref, qacc)
      _mj_constraint_update(m, d, jaref - d.efc_aref, cost)
      return cost

    mj_cost0 = cost(mjm0, mjd0, mjd0.qacc)
    mjwarp_cost0 = cost(mjm0, mjd0, d.qacc.numpy()[0])
    self.assertLessEqual(mjwarp_cost0, mj_cost0 * 1.025)

    mj_cost1 = cost(mjm1, mjd1, mjd1.qacc)
    mjwarp_cost1 = cost(mjm1, mjd1, d.qacc.numpy()[1])
    self.assertLessEqual(mjwarp_cost1, mj_cost1 * 1.025)

    mj_cost2 = cost(mjm2, mjd2, mjd2.qacc)
    mjwarp_cost2 = cost(mjm2, mjd2, d.qacc.numpy()[2])
    self.assertLessEqual(mjwarp_cost2, mj_cost2 * 1.025)

    if m.opt.solver == SolverType.NEWTON:
      _assert_eq(d.qacc.numpy()[0], mjd0.qacc, "qacc0")
      _assert_eq(d.qacc.numpy()[1], mjd1.qacc, "qacc1")
      _assert_eq(d.qacc.numpy()[2], mjd2.qacc, "qacc2")

      _assert_eq(d.qfrc_constraint.numpy()[0], mjd0.qfrc_constraint, "qfrc_constraint0")
      _assert_eq(d.qfrc_constraint.numpy()[1], mjd1.qfrc_constraint, "qfrc_constraint1")
      _assert_eq(d.qfrc_constraint.numpy()[2], mjd2.qfrc_constraint, "qfrc_constraint2")

      # Get world 0 forces - equality constraints at start, inequality constraints later
      nieq0 = mjd0.nefc - mjd0.ne
      nieq1 = mjd1.nefc - mjd1.ne
      nieq2 = mjd2.nefc - mjd2.ne
      world0_eq_forces = d.efc.force.numpy()[0, : mjd0.ne]
      world0_ineq_forces = d.efc.force.numpy()[0, ne_active : ne_active + nieq0]
      world0_forces = np.concatenate([world0_eq_forces, world0_ineq_forces])
      _assert_eq(world0_forces, mjd0.efc_force, "efc_force0")

      # Get world 1 forces
      world1_eq_forces = d.efc.force.numpy()[1, : mjd1.ne]
      world1_ineq_forces = d.efc.force.numpy()[1, ne_active : ne_active + nieq1]
      world1_forces = np.concatenate([world1_eq_forces, world1_ineq_forces])
      _assert_eq(world1_forces, mjd1.efc_force, "efc_force1")

      # Get world 2 forces
      world2_eq_forces = d.efc.force.numpy()[2, : mjd2.ne]
      world2_ineq_forces = d.efc.force.numpy()[2, ne_active : ne_active + nieq2]
      world2_forces = np.concatenate([world2_eq_forces, world2_ineq_forces])
      _assert_eq(world2_forces, mjd2.efc_force, "efc_force2")

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_frictionloss(self, jacobian):
    """Tests solver with frictionloss."""
    for keyframe in range(3):
      overrides = {"opt.jacobian": jacobian}
      _, mjd, m, d = test_data.fixture(
        "constraints.xml",
        keyframe=keyframe,
        overrides=overrides,
      )
      mjw.solve(m, d)

      _assert_eq(d.nf.numpy()[0], mjd.nf, "nf")
      _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
      _assert_eq(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, "qfrc_constraint")
      _assert_eq(d.efc.force.numpy()[0, : mjd.nefc], mjd.efc_force, "efc_force")

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    condim=(3, 4, 6),
    jacobian=(
      mujoco.mjtJacobian.mjJAC_DENSE,
      mujoco.mjtJacobian.mjJAC_SPARSE,
    ),
    nworld=(1, 2),
    load=(False, True),
  )
  def test_noslip(self, cone, condim, jacobian, nworld, load):
    """Tests noslip solver against MuJoCo."""
    # load: tilted gravity and a spinning sphere put force on every frictional row (condim 4, 6)
    gravity, spin = ("3 2 -9.81", ".5") if load else ("3 0 -9.81", "0")
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option noslip_iterations="3" noslip_tolerance="0" impratio="3"
                gravity="{gravity}"/>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="{condim}" friction="1 .05 .01"/>
          <body pos="0 0 .099">
            <freejoint/>
            <geom size=".1" condim="{condim}" friction="1 .05 .01"/>
          </body>
          <body pos="1 0 1">
            <joint axis="0 1 0" frictionloss=".5"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
          </body>
          <body pos="-1 0 1">
            <joint type="slide" frictionloss="2"/>
            <geom size=".05"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="0 0 0 0 0 {spin} 2 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.jacobian": jacobian, "opt.cone": cone},
      nworld=nworld,
    )
    # with load, world 1 spins faster instead of sliding (sliding matches MuJoCo only to 1.5e-4)
    dqvel = [0.0, 0.0, 0.0, 0.0, 0.0, 0.2, -1.0, 0.5] if load else [0.3, -0.2, 0.0, 0.0, 0.0, 0.5, -1.0, 0.5]
    mjds = _perturb_worlds(mjm, mjd, d, nworld, dqvel)

    # main solver forces without noslip, used to check that noslip has an effect
    mjm_slip = _noslip_model(mjm, noslip_iterations=0)
    mjd_slip = mujoco.MjData(mjm_slip)
    mujoco.mj_resetDataKeyframe(mjm_slip, mjd_slip, 0)
    mujoco.mj_forward(mjm_slip, mjd_slip)

    self.assertGreater(np.abs(mjd.qacc - mjd_slip.qacc).max(), 1e-6)

    d.nefc.fill_(-1)
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    d.efc.Ma.fill_(wp.inf)
    d.efc.state.fill_(-1)
    mjw.forward(m, d)

    for worldid, mjd_world in enumerate(mjds):
      nefc = d.nefc.numpy()[worldid]
      self.assertEqual(nefc, mjd_world.nefc)
      _assert_eq(d.qacc.numpy()[worldid], mjd_world.qacc, f"qacc{worldid}", tol=_NOSLIP_TOLERANCE)
      _assert_eq(
        d.qfrc_constraint.numpy()[worldid],
        mjd_world.qfrc_constraint,
        f"qfrc_constraint{worldid}",
        tol=_NOSLIP_TOLERANCE,
      )
      _assert_eq(
        np.sort(d.efc.force.numpy()[worldid, :nefc]),
        np.sort(mjd_world.efc_force),
        f"efc_force{worldid}",
        tol=_NOSLIP_TOLERANCE,
      )
      _assert_eq(d.efc.Ma.numpy()[worldid], _mul_m(mjm, mjd_world, mjd_world.qacc), f"Ma{worldid}", tol=_NOSLIP_TOLERANCE)
      efc_state = _noslip_states(
        d.efc.type.numpy()[worldid, :nefc],
        d.efc.id.numpy()[worldid, :nefc],
        d.efc.force.numpy()[worldid, :nefc],
        d.efc.state.numpy()[worldid, :nefc],
        d.contact.friction.numpy(),
      )
      mjd_efc_state = _noslip_states(
        mjd_world.efc_type,
        mjd_world.efc_id,
        mjd_world.efc_force,
        mjd_world.efc_state,
        mjd_world.contact.friction,
      )
      np.testing.assert_array_equal(efc_state, mjd_efc_state)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.product(
    condim=(3, 4, 6),
    jacobian=(
      mujoco.mjtJacobian.mjJAC_DENSE,
      mujoco.mjtJacobian.mjJAC_SPARSE,
    ),
    nworld=(1, 2),
  )
  def test_noslip_elliptic_singular(self, condim, jacobian, nworld):
    """Tests noslip solver with a singular elliptic friction block against MuJoCo."""
    # the sphere only translates in x and z: the frictional rows other than the x-tangent have
    # zero Jacobian, so their A diagonal is clamped to 1e-10 and the (scaled) friction block fails
    # the SPD check in the QCQP (det or Cholesky pivot < 1e-10), which returns a zero force
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option noslip_iterations="3" noslip_tolerance="0" impratio="3" cone="elliptic"
                gravity="3 0 -9.81"/>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="{condim}" friction="1 .05 .01"/>
          <body pos="0 0 .099">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide"/>
            <geom size=".1" condim="{condim}" friction="1 .05 .01"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="1 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.jacobian": jacobian},
      nworld=nworld,
    )
    mjds = _perturb_worlds(mjm, mjd, d, nworld, [-0.5, 0.0])

    self.assertEqual(mjd.ncon, 1)
    self.assertEqual(mjd.nefc, condim)
    self.assertGreater(mjd.efc_force[0], 0.0)

    # check that the friction block of A = J M^-1 J' is singular
    if mujoco.mj_isSparse(mjm):
      efc_J = np.zeros((mjd.nefc, mjm.nv))
      mujoco.mju_sparse2dense(efc_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
    else:
      efc_J = mjd.efc_J.reshape((mjd.nefc, mjm.nv))
    minv_jt = np.zeros((mjd.nefc, mjm.nv))
    mujoco.mj_solveM(mjm, mjd, minv_jt, efc_J)
    afriction = (efc_J @ minv_jt.T)[1:, 1:]
    self.assertLess(np.abs(np.diag(afriction)).min(), 1e-10)

    d.nefc.fill_(-1)
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    d.efc.Ma.fill_(wp.inf)
    mjw.forward(m, d)

    for worldid, mjd_world in enumerate(mjds):
      nefc = d.nefc.numpy()[worldid]
      self.assertEqual(nefc, mjd_world.nefc)
      _assert_eq(d.qacc.numpy()[worldid], mjd_world.qacc, f"qacc{worldid}", tol=_NOSLIP_TOLERANCE)
      _assert_eq(
        d.qfrc_constraint.numpy()[worldid],
        mjd_world.qfrc_constraint,
        f"qfrc_constraint{worldid}",
        tol=_NOSLIP_TOLERANCE,
      )
      _assert_eq(d.efc.force.numpy()[worldid, :nefc], mjd_world.efc_force, f"efc_force{worldid}", tol=_NOSLIP_TOLERANCE)
      _assert_eq(d.efc.Ma.numpy()[worldid], _mul_m(mjm, mjd_world, mjd_world.qacc), f"Ma{worldid}", tol=_NOSLIP_TOLERANCE)

    if nworld == 2:
      self.assertFalse(np.allclose(d.efc.force.numpy()[0, :condim], d.efc.force.numpy()[1, :condim]))

  @parameterized.product(cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC), nworld=(1, 2))
  def test_noslip_converged(self, cone, nworld):
    """Tests noslip solver at convergence with redundant contacts (box on plane)."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="200" noslip_tolerance="0" impratio="3"/>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="4"/>
          <body pos="0 0 .099">
            <freejoint/>
            <geom type="box" size=".1 .1 .1" condim="4"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel=".5 .2 0 0 0 1"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.cone": cone},
      nworld=nworld,
    )
    mjds = _perturb_worlds(mjm, mjd, d, nworld, [-0.3, 0.2, 0.0, 0.0, 0.0, -0.5])

    d.nefc.fill_(-1)
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    mjw.forward(m, d)

    # contact forces are not unique (4 contacts, 6 dofs), compare joint-space quantities, with
    # a looser tolerance for the slowly converging float32 Gauss-Seidel iterations
    for worldid, mjd_world in enumerate(mjds):
      self.assertEqual(d.nefc.numpy()[worldid], mjd_world.nefc)
      _assert_eq(d.qacc.numpy()[worldid], mjd_world.qacc, f"qacc{worldid}", tol=1e-2)
      _assert_eq(d.qfrc_constraint.numpy()[worldid], mjd_world.qfrc_constraint, f"qfrc_constraint{worldid}", tol=1e-2)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    solver_=(SolverType.CG, SolverType.NEWTON),
    jacobian=(
      mujoco.mjtJacobian.mjJAC_DENSE,
      mujoco.mjtJacobian.mjJAC_SPARSE,
    ),
  )
  def test_noslip_step_batch(self, cone, solver_, jacobian):
    """Tests stepping with noslip for multiple worlds against MuJoCo."""
    nworld, nstep = 2, 20
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="3" noslip_tolerance="0" impratio="3"
                gravity="3 0 -9.81"/>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="6" friction="1 .05 .01"/>
          <body pos="0 0 .099">
            <freejoint/>
            <geom size=".1" condim="6" friction="1 .05 .01"/>
          </body>
          <body pos="1 0 1">
            <joint axis="0 1 0" frictionloss=".5"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
          </body>
          <body pos="-1 0 1">
            <joint type="slide" frictionloss="2"/>
            <geom size=".05"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="0 0 0 0 0 0 2 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={
        "opt.jacobian": jacobian,
        "opt.cone": cone,
        "opt.solver": solver_,
        "opt.integrator": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
      },
      nworld=nworld,
    )

    # different initial velocity per world
    qvel = np.tile(mjd.qvel, (nworld, 1))
    qvel[1] *= 0.5
    d.qvel.assign(qvel)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(nstep):
      wp.capture_launch(capture.graph)

    for worldid in range(nworld):
      mjd_world = mujoco.MjData(mjm)
      mujoco.mj_resetDataKeyframe(mjm, mjd_world, 0)
      mjd_world.qvel[:] = qvel[worldid]
      mujoco.mj_step(mjm, mjd_world, nstep)

      _assert_eq(d.qpos.numpy()[worldid], mjd_world.qpos, f"qpos{worldid}", tol=_NOSLIP_TOLERANCE)
      _assert_eq(d.qvel.numpy()[worldid], mjd_world.qvel, f"qvel{worldid}", tol=_NOSLIP_TOLERANCE)

    self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_noslip_sleep(self, nworld):
    """Tests noslip solver with sleeping enabled against MuJoCo."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="3" noslip_tolerance="0" impratio="3" cone="elliptic"
                integrator="implicitfast">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="6"/>
          <body pos="0 0 .099">
            <freejoint/>
            <geom size=".1" condim="6"/>
          </body>
          <body pos="1 0 .099">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="1 .5 0 0 0 3 0 0 0 0 0 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
    )
    mjds = _perturb_worlds(mjm, mjd, d, nworld, [-0.5, 0.0, 0.0, 0.0, 0.0, -1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    nstep = 50
    for _ in range(nstep):
      wp.capture_launch(capture.graph)

    for worldid, mjd_world in enumerate(mjds):
      mujoco.mj_step(mjm, mjd_world, nstep)
      np.testing.assert_array_equal(d.tree_awake.numpy()[worldid], mjd_world.tree_awake)
      _assert_eq(d.qpos.numpy()[worldid], mjd_world.qpos, f"qpos{worldid}", tol=_NOSLIP_TOLERANCE)
      _assert_eq(d.qvel.numpy()[worldid], mjd_world.qvel, f"qvel{worldid}", tol=_NOSLIP_TOLERANCE)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    nworld=(1, 2),
    sparse_blocks=(False, True),
  )
  def test_noslip_inertia_blocks(self, jacobian, nworld, sparse_blocks):
    """Tests noslip solver for each inertia block kind with per-world masses against MuJoCo."""
    # the 7-dof tree exceeds the patched dense block size and joins the sparse LDL region
    blocks = mock.patch.multiple("mujoco_warp._src.types", M_BLOCK_DENSE_MAX=6)
    with blocks if sparse_blocks else contextlib.nullcontext():
      mjm, mjd, m, d = test_data.fixture(
        xml="""
      <mujoco>
        <option noslip_iterations="3" noslip_tolerance="0">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body>
            <joint frictionloss=".5"/>
            <geom pos=".2 0 0" size=".1" mass="1"/>
          </body>
          <body pos="1 0 0">
            <joint axis="1 0 0" frictionloss=".5"/>
            <joint axis="0 1 0" frictionloss=".5"/>
            <geom pos=".1 .1 .1" type="box" size=".1 .2 .1" mass=".7"/>
          </body>
          <body pos="2 0 0">
            <freejoint/>
            <geom type="box" size=".1 .2 .3" mass="2"/>
            <body pos=".2 0 0">
              <joint axis="0 1 0" frictionloss=".5"/>
              <geom pos=".1 0 0" size=".05" mass=".5"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
        qpos_noise=0.3,
        qvel_noise=1.0,
        # three sweeps do not converge, so the result depends on the row order: use MuJoCo's
        overrides={"opt.jacobian": jacobian, "opt.deterministic": types.DeterminismType.CONSTRAINT},
        nworld=nworld,
        batch_sizes={"body_mass": nworld},
      )
    block_adr = m.qLD_block_adr.numpy()[mjm.tree_dofadr]
    # the 2-dof scalar block takes the first 4 entries of qLD, ahead of the 7-dof tile block
    expected_blocks = [types.Q_LD_BLOCK_COMPACT, 0, types.Q_LD_BLOCK_SPARSE if sparse_blocks else 4]
    self.assertEqual(sorted(block_adr), sorted(expected_blocks))

    # main solver forces without noslip, used to check that noslip has an effect
    mjd_slip = copy.copy(mjd)
    mujoco.mj_forward(_noslip_model(mjm, noslip_iterations=0), mjd_slip)
    mujoco.mj_forward(mjm, mjd)
    self.assertGreater(np.abs(mjd.qacc - mjd_slip.qacc).max(), 1e-6)

    body_mass = m.body_mass.numpy()
    body_mass[nworld - 1] *= 1.0 + np.arange(mjm.nbody) / mjm.nbody
    m.body_mass.assign(body_mass)
    d.qacc.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    mjw.forward(m, d)

    qacc, efc_force = d.qacc.numpy(), d.efc.force.numpy()
    for w in range(nworld):
      mjm.body_mass[:] = body_mass[w]
      mujoco.mj_forward(mjm, mjd)
      _assert_eq(qacc[w], mjd.qacc, f"qacc{w}", tol=_NOSLIP_TOLERANCE)
      _assert_eq(efc_force[w, : mjd.nefc], mjd.efc_force, f"efc_force{w}", tol=_NOSLIP_TOLERANCE)
    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters(1, 2)
  def test_noslip_tolerance(self, nworld):
    """Tests noslip solver early termination."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="50" noslip_tolerance="1e-4" impratio="3"
                gravity="3 0 -9.81"/>
        <worldbody>
          <geom type="plane" size="5 5 .1" friction="1 .05 .01"/>
          <body pos="0 0 .099">
            <freejoint/>
            <geom size=".1" friction="1 .05 .01"/>
          </body>
          <body pos="1 0 1">
            <joint axis="0 1 0" frictionloss=".5"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
          </body>
          <body pos="-1 0 1">
            <joint type="slide" frictionloss="2"/>
            <geom size=".05"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="0 0 0 0 0 0 2 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
    )
    mjds = _perturb_worlds(mjm, mjd, d, nworld, [0.3, -0.2, 0.0, 0.0, 0.0, 0.5, -1.0, 0.5])

    d.solver_niter.fill_(-1)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)

    mjm_slip = _noslip_model(mjm, noslip_iterations=0)
    mjd_slip = mujoco.MjData(mjm_slip)
    mujoco.mj_resetDataKeyframe(mjm_slip, mjd_slip, 0)
    mujoco.mj_forward(mjm_slip, mjd_slip)
    noslip_niter = mjd.solver_niter[0] - mjd_slip.solver_niter[0]
    self.assertLess(noslip_niter, 50)

    for worldid, mjd_world in enumerate(mjds):
      self.assertEqual(d.solver_niter.numpy()[worldid], mjd_world.solver_niter[0])
      _assert_eq(d.qacc.numpy()[worldid], mjd_world.qacc, f"qacc{worldid}", tol=_NOSLIP_TOLERANCE)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  def test_noslip_cost_rounding(self):
    """Tests that float32 rounding of the cost change does not stall noslip updates."""
    nworld = 61
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="3" noslip_tolerance="0" impratio="3" gravity="3 2 -9.81"/>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="6" friction="1 .05 .01"/>
          <body pos="0 0 .099">
            <freejoint/>
            <geom size=".1" condim="6" friction="1 .05 .01"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.cone": ConeType.ELLIPTIC},
      nworld=nworld,
    )

    # a stalled update depends on rounding, so sweep the spin about the contact normal
    qvel = d.qvel.numpy()
    mjds = []
    for worldid in range(nworld):
      mjd_world = copy.copy(mjd)
      mjd_world.qvel[5] = 0.67 + 1.0e-3 * worldid
      mujoco.mj_forward(mjm, mjd_world)
      qvel[worldid] = mjd_world.qvel
      mjds.append(mjd_world)
    d.qvel.assign(qvel)

    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)

    qacc = d.qacc.numpy()
    for worldid, mjd_world in enumerate(mjds):
      _assert_eq(qacc[worldid], mjd_world.qacc, f"qacc{worldid}", tol=_NOSLIP_TOLERANCE)

  @parameterized.parameters(2, 3, 5)
  def test_qcqp(self, n):
    """Tests the QCQP solvers against a reference implementation of mju_QCQP."""
    rng = np.random.default_rng(n)
    A, b, d, r = [], [], [], []
    expected = []
    for case in range(8):
      An = rng.normal(size=(n, n))
      An = An @ An.T + 0.1 * np.eye(n)
      bn = rng.normal(size=n)
      dn = rng.uniform(0.5, 1.5, size=n)
      xn = -np.linalg.solve(An, bn)
      rn = np.linalg.norm(xn / dn)
      if case == 0:
        # singular: fails the SPD check
        An = np.zeros((n, n))
        An[0, 0] = 1.0
      elif case % 2:
        # unconstrained minimum outside of the constraint set
        rn *= 0.3
      else:
        # unconstrained minimum inside of the constraint set
        rn *= 2.0

      A.append(np.pad(An, (0, 5 - n)))
      b.append(np.pad(bn, (0, 5 - n)))
      d.append(np.pad(dn, (0, 5 - n)))
      r.append(rn)
      expected.append(_qcqp_reference(An, bn, dn, rn))

    ncase = len(expected)
    A_in = wp.array(np.array(A), dtype=types.mat55)
    b_in = wp.array(np.array(b), dtype=types.vec5)
    d_in = wp.array(np.array(d), dtype=types.vec5)
    r_in = wp.array(np.array(r), dtype=float)
    res_out = wp.zeros(ncase, dtype=types.vec5)
    active_out = wp.full(ncase, -1, dtype=int)
    wp.launch(_qcqp_kernel, dim=ncase, inputs=[n, A_in, b_in, d_in, r_in], outputs=[res_out, active_out])

    # mju_QCQP2 for n = 2, mju_QCQP3 for n = 3, mju_QCQP for n = 5
    res = res_out.numpy()
    active = active_out.numpy()
    for case, (res_expected, active_expected) in enumerate(expected):
      self.assertEqual(active[case], int(active_expected), f"active{case}")
      _assert_eq(res[case, :n], res_expected, f"res{case}", tol=1e-3)
      np.testing.assert_array_equal(res[case, n:], 0.0)

      if case == 0:
        np.testing.assert_array_equal(res[case], 0.0)
      elif case % 2:
        # solution on the constraint boundary
        self.assertTrue(active[case])
        _assert_eq(np.linalg.norm(res[case, :n] / d[case][:n]), r[case], f"norm{case}", tol=1e-3)
      else:
        self.assertFalse(active[case])

  @parameterized.parameters(2, 3, 5)
  def test_qcqp_ill_conditioned_and_degenerate(self, n):
    """Tests QCQP solvers on tiny radius, anisotropic scaling, and r <= 0."""
    # case 0: tiny radius (absolute 1e-10 tolerance would leave v far outside cone)
    A_tiny = np.eye(n)
    b_tiny = np.zeros(n)
    b_tiny[0] = -5e-6
    d_tiny = np.ones(n)
    r_tiny = 1e-6

    # case 1: anisotropic scaling (condim=6 rolling friction / ill-conditioned d)
    if n == 2:
      A_ill = np.array([[1.0, 0.05], [0.05, 0.02]])
      b_ill = np.array([-2.0, -50.0])
      d_ill = np.array([1.0, 1e-4])
      r_ill = 1.0
    elif n == 3:
      A_ill = np.array([[1.0, 0.05, -0.02], [0.05, 0.8, 0.03], [-0.02, 0.03, 0.05]])
      b_ill = np.array([-2.0, 1.5, -50.0])
      d_ill = np.array([1.0, 1.0, 1e-4])
      r_ill = 1.0
    else:
      A_ill = np.array(
        [
          [0.80, 0.12, -0.05, 0.02, -0.01],
          [0.12, 0.65, 0.08, -0.01, 0.03],
          [-0.05, 0.08, 2.50, 0.10, -0.08],
          [0.02, -0.01, 0.10, 1.20, 0.15],
          [-0.01, 0.03, -0.08, 0.15, 0.0365],
        ]
      )
      b_ill = np.array([15.0, -8.0, 12.0, -5.0, 18.0])
      d_ill = np.array([1.0, 1.0, 0.005, 1e-4, 1e-4])
      r_ill = 95.5

    # case 2, 3: non-positive radii return zero, inactive
    # case 4: float32 r * vPv underflow stays finite and flags active
    A_uf = np.eye(n)
    b_uf = np.zeros(n)
    b_uf[0] = -1e-13
    d_uf = np.ones(n)
    r_uf = 1e-14

    cases = [
      (A_tiny, b_tiny, d_tiny, r_tiny),
      (A_ill, b_ill, d_ill, r_ill),
      (A_tiny, b_tiny, d_tiny, 0.0),
      (A_tiny, b_tiny, d_tiny, -1.0),
      (A_uf, b_uf, d_uf, r_uf),
    ]
    A_in = wp.array(np.array([np.pad(c[0], (0, 5 - n)) for c in cases]), dtype=types.mat55)
    b_in = wp.array(np.array([np.pad(c[1], (0, 5 - n)) for c in cases]), dtype=types.vec5)
    d_in = wp.array(np.array([np.pad(c[2], (0, 5 - n)) for c in cases]), dtype=types.vec5)
    r_in = wp.array(np.array([c[3] for c in cases]), dtype=float)
    res_out = wp.zeros(len(cases), dtype=types.vec5)
    active_out = wp.full(len(cases), -1, dtype=int)
    wp.launch(_qcqp_kernel, dim=len(cases), inputs=[n, A_in, b_in, d_in, r_in], outputs=[res_out, active_out])

    res = res_out.numpy()
    active = active_out.numpy()

    # tiny radius: constrained at [r_tiny, 0, ...]
    self.assertEqual(active[0], 1)
    _assert_eq(res[0, 0], r_tiny, "tiny_r0", tol=1e-10)
    _assert_eq(res[0, 1:n], np.zeros(n - 1), "tiny_rest", tol=1e-10)

    # anisotropic scaling: constrained, matches reference and lies on cone boundary
    res_ref, active_ref = _qcqp_reference(A_ill, b_ill, d_ill, r_ill)
    self.assertEqual(active[1], int(active_ref))
    self.assertTrue(active[1])
    _assert_eq(np.linalg.norm(res[1, :n] / d_ill), r_ill, "ill_norm", tol=1e-3 * r_ill)
    _assert_eq(res[1, :n], res_ref, "ill_res", tol=1e-2 * r_ill)

    # non-positive radii
    for idx in (2, 3):
      self.assertEqual(active[idx], 0)
      np.testing.assert_array_equal(res[idx], 0.0)

    # r * vPv underflow: finite and active
    self.assertEqual(active[4], 1)
    self.assertTrue(np.all(np.isfinite(res[4])))

  def test_incremental_vs_full_hessian(self):
    """Tests that incremental Hessian updates produce same result as full recomputation."""
    total_any_changes = False
    for keyframe in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "humanoid/humanoid.xml",
        keyframe=keyframe,
        overrides={
          "opt.cone": ConeType.PYRAMIDAL,
          "opt.solver": SolverType.NEWTON,
          "opt.iterations": 5,
          "opt.ls_iterations": 10,
        },
      )

      def _run_solver(d, update_fn, track=False):
        """Run solver iterations with a given gradient update function."""
        d.qacc.zero_()
        d.qfrc_constraint.zero_()
        d.efc.force.zero_()
        ctx = solver.create_solver_context(m, d)
        solver.init_context(m, d, ctx, grad=True)
        any_changes = False
        ctx.search_unchanged.fill_(False)
        for _ in range(m.opt.iterations):
          solver._linesearch(m, d, ctx)
          if track:
            ctx.quad_changed_count.zero_()
          solver._update_constraint(m, d, ctx, track_changes=track)
          if track:
            wp.synchronize()
            if np.any(ctx.quad_changed_count.numpy() > 0):
              any_changes = True
          update_fn(m, d, ctx)
        return d.qacc.numpy().copy(), any_changes

      qacc_full, _ = _run_solver(mjw.put_data(mjm, mjd), solver._update_gradient)
      qacc_inc, any_changes = _run_solver(mjw.put_data(mjm, mjd), solver._update_gradient_incremental, track=True)
      total_any_changes = total_any_changes or any_changes

      _assert_eq(qacc_inc, qacc_full, f"qacc keyframe={keyframe}")

    self.assertTrue(total_any_changes, "no state changes detected across any keyframe")

  @staticmethod
  def _downdate_model_xml(
    n_capsules: int,
    friction: float,
    jacobian: str,
    extra_hinges: int = 0,
  ) -> str:
    """Articulated limb with well-conditioned H0 whose active set drops sharply after iter 1."""
    solimp = "0.9 0.98 0.001"
    geoms = []
    for k in range(n_capsules):
      z_off = -0.025 if k < 2 else -0.005 * (1 + (k % 3))
      x = -0.20 + 0.40 * ((k % 10) / 9.0)
      y = -0.15 + 0.30 * ((k // 10) / max(1, (n_capsules - 1) // 10))
      geoms.append(
        f'<geom name="c_{k}" type="capsule" size="0.03" '
        f'fromto="{x:.4f} {y:.4f} {z_off:.4f} {x + 0.03:.4f} {y + 0.02:.4f} {z_off + 0.001:.4f}" '
        f'contype="1" conaffinity="2" condim="3" friction="{friction} 0.005 0.0001" solimp="{solimp}"/>'
      )
    capsules = "\n".join(geoms)
    # Shallow stabilizing contacts on base, j1, j2 eliminate any iter-0 kinematic nullspace
    # (cond(H0) ~ 4.6e4) and also lift off after iter 1.
    base_geoms = (
      f'<geom name="b_c0" type="capsule" size="0.03" fromto="-0.08 -0.06 -0.005 0.08 0.06 -0.005" '
      f'contype="1" conaffinity="2" condim="3" friction="{friction} 0.005 0.0001" solimp="{solimp}"/>\n'
      f'<geom name="b_c1" type="capsule" size="0.03" fromto="-0.08 0.06 -0.005 0.08 -0.06 -0.005" '
      f'contype="1" conaffinity="2" condim="3" friction="{friction} 0.005 0.0001" solimp="{solimp}"/>'
    )
    j1_geom = (
      f'<geom name="j1_c" type="capsule" size="0.03" fromto="-0.02 -0.04 -0.005 0.02 0.04 -0.005" '
      f'contype="1" conaffinity="2" condim="3" friction="{friction} 0.005 0.0001" solimp="{solimp}"/>'
    )
    j2_geom = (
      f'<geom name="j2_c" type="capsule" size="0.03" fromto="-0.02 -0.04 -0.005 0.02 0.04 -0.005" '
      f'contype="1" conaffinity="2" condim="3" friction="{friction} 0.005 0.0001" solimp="{solimp}"/>'
    )
    hinges = "\n".join(
      f'<body name="aux_{i}" pos="-0.2 {0.02 * (i - extra_hinges // 2):.3f} 0.2">'
      f'<joint name="aux_j_{i}" type="hinge" axis="0 1 0" armature="0.05"/>'
      f'<inertial pos="0 0 0" mass="0.05" diaginertia="1e-3 1e-3 1e-3"/>'
      f"</body>"
      for i in range(extra_hinges)
    )
    return f"""
      <mujoco>
        <option timestep="0.005" iterations="50" ls_iterations="50" integrator="implicitfast"
                cone="pyramidal" impratio="1" solver="Newton" jacobian="{jacobian}">
          <flag eulerdamp="disable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="10 10 0.1" contype="2" conaffinity="1"
                condim="3" friction="{friction} 0.005 0.0001"/>
          <body name="base" pos="0 0 0.02">
            <freejoint/>
            <inertial pos="0 0 0" mass="5.0" diaginertia="0.05 0.05 0.05"/>
            {base_geoms}
            {hinges}
            <body name="j1" pos="0.1 0 0">
              <joint name="hinge_x" type="hinge" axis="1 0 0" armature="0.004"/>
              <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
              {j1_geom}
              <body name="j2" pos="0.1 0 0">
                <joint name="hinge_y" type="hinge" axis="0 1 0" armature="0.004"/>
                <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
                {j2_geom}
                <body name="heavy_limb" pos="0.2 0 0">
                  <joint name="hinge_z" type="hinge" axis="0 0 1" armature="0.004"/>
                  <inertial pos="0 0 0" mass="10.0" diaginertia="0.2 0.2 0.2"/>
                  {capsules}
                </body>
              </body>
            </body>
          </body>
        </worldbody>
      </mujoco>
    """

  @parameterized.product(
    jacobian=("sparse", "dense"),
    megakernel=(True, False),
    nworld=(1, 2),
  )
  def test_incremental_hessian_downdate_rebuild(self, jacobian, megakernel, nworld):
    """Massive active-set drop at ordinary friction rebuilds H instead of going NaN."""
    mjm, mjd, m, d = test_data.fixture(
      xml=self._downdate_model_xml(80, 0.30, jacobian),
      nworld=nworld,
      nconmax=2000,
      njmax=4000,
    )
    ref_qacc = [mjd.qacc.copy()]
    if nworld == 2:
      mjd1 = copy.copy(mjd)
      mjd1.qpos[2] += 0.004
      mujoco.mj_forward(mjm, mjd1)
      ref_qacc.append(mjd1.qacc.copy())
      qpos = d.qpos.numpy()
      qpos[1] = mjd1.qpos
      d.qpos.assign(qpos)
      mjw.fwd_position(m, d)
      mjw.fwd_velocity(m, d)
      mjw.fwd_actuation(m, d)
      mjw.fwd_acceleration(m, d)

    d.qacc_warmstart.zero_()
    d.qacc.fill_(wp.inf)
    d.solver_niter.fill_(-1)
    with contextlib.ExitStack() as stack:
      if not megakernel:
        stack.enter_context(mock.patch.object(solver, "_megakernel_supported", return_value=False))
      if nworld == 2 and not megakernel:
        with wp.ScopedCapture() as capture:
          mjw.solve(m, d)
        wp.capture_launch(capture.graph)
      else:
        mjw.solve(m, d)

    qacc = d.qacc.numpy()
    self.assertTrue(np.isfinite(qacc).all(), f"NaN/Inf qacc for {jacobian=}, {megakernel=}, {nworld=}")
    for w in range(nworld):
      scale = max(1.0, float(np.linalg.norm(ref_qacc[w])))
      rel_err = float(np.linalg.norm(qacc[w] - ref_qacc[w])) / scale
      self.assertLess(rel_err, 1e-3, f"world {w} qacc diverged from MuJoCo C: rel_err={rel_err:.2e}")
    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.product(
    jacobian=("sparse", "dense"),
    megakernel=(True, False),
  )
  def test_incremental_hessian_downdate_rebuild_multiwarp(self, jacobian, megakernel):
    """Blocked nv > H_ONE_TILE_MAX megakernel (block_dim > 32) and multi-launch rebuild cleanly."""
    mjm, mjd, m, d = test_data.fixture(
      xml=self._downdate_model_xml(80, 0.30, jacobian, extra_hinges=40),
      nworld=2,
      nconmax=2000,
      njmax=4000,
    )
    self.assertGreater(m.nv, types.H_ONE_TILE_MAX)
    if d.qacc.device.is_cuda:
      self.assertGreater(solver._megakernel_block_dim(m, d), 32)
    mjd1 = copy.copy(mjd)
    mjd1.qpos[2] += 0.004
    mujoco.mj_forward(mjm, mjd1)
    ref_qacc = [mjd.qacc.copy(), mjd1.qacc.copy()]
    qpos = d.qpos.numpy()
    qpos[1] = mjd1.qpos
    d.qpos.assign(qpos)
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.fwd_actuation(m, d)
    mjw.fwd_acceleration(m, d)

    d.qacc_warmstart.zero_()
    d.qacc.fill_(wp.inf)
    with contextlib.ExitStack() as stack:
      if not megakernel:
        stack.enter_context(mock.patch.object(solver, "_megakernel_supported", return_value=False))
      mjw.solve(m, d)

    qacc = d.qacc.numpy()
    self.assertTrue(np.isfinite(qacc).all(), f"NaN/Inf qacc for multiwarp {jacobian=}, {megakernel=}")
    for w in range(2):
      scale = max(1.0, float(np.linalg.norm(ref_qacc[w])))
      rel_err = float(np.linalg.norm(qacc[w] - ref_qacc[w])) / scale
      self.assertLess(rel_err, 1e-3, f"world {w} qacc diverged from MuJoCo C: rel_err={rel_err:.2e}")
    self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters("sparse", "dense")
  def test_incremental_hessian_downdate_friction_sweep(self, jacobian):
    """Ordinary friction sweep stays finite and matches MuJoCo C after active-set drops."""
    for friction in (0.20, 0.22, 0.25, 0.27, 0.30, 0.33, 0.36):
      mjm, mjd, m, d = test_data.fixture(
        xml=self._downdate_model_xml(80, friction, jacobian),
        nconmax=2000,
        njmax=4000,
      )
      d.qacc_warmstart.zero_()
      d.qacc.fill_(wp.inf)
      mjw.solve(m, d)
      qacc = d.qacc.numpy()[0]
      self.assertTrue(np.isfinite(qacc).all(), f"NaN/Inf qacc at {jacobian=}, {friction=}")
      rel_err = float(np.linalg.norm(qacc - mjd.qacc)) / max(1.0, float(np.linalg.norm(mjd.qacc)))
      self.assertLess(rel_err, 1e-3, f"qacc diverged at {jacobian=}, {friction=}: rel_err={rel_err:.2e}")

  @parameterized.product(jacobian=("sparse", "dense"), nworld=(1, 2))
  def test_incremental_hessian_dirty_nonfinite_fallback(self, jacobian, nworld):
    """A dirty downdated H that causes non-finite Cholesky triggers exact H rebuild fallback."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.005" cone="pyramidal" solver="Newton" jacobian="{jacobian}"/>
        <worldbody>
          <geom name="floor" type="plane" size="5 5 .1"/>
          <body pos="0 0 .045">
            <freejoint/>
            <geom type="box" size=".05 .05 .05" mass="1.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] -= 0.005
      d.qpos.assign(qpos)
      mjw.fwd_position(m, d)
      mjw.fwd_velocity(m, d)
      mjw.fwd_actuation(m, d)
      mjw.fwd_acceleration(m, d)

    d.qacc.zero_()
    ctx = solver.create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    search_ref = ctx.search.numpy().copy()

    # Poison world 0's H with negative entries while marking it dirty (< PRIMAL_MAX_DOWNDATE).
    h_np = ctx.h.numpy()
    h_np[0] = -100.0
    ctx.h.assign(h_np)
    downdates = np.zeros(nworld, dtype=np.int32)
    downdates[0] = 1
    ctx.h_downdate_count.assign(downdates)
    ctx.quad_changed_count.zero_()
    ctx.state_changed_count.fill_(1)
    ctx.search.fill_(wp.inf)

    solver._update_gradient_incremental(m, d, ctx, stable_fast=True)

    search_actual = ctx.search.numpy()
    self.assertTrue(np.isfinite(search_actual).all())
    self.assertEqual(int(ctx.h_downdate_count.numpy()[0]), 0)
    for w in range(nworld):
      np.testing.assert_allclose(search_actual[w], search_ref[w], rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(search_actual[0], search_actual[1]))

  def test_elliptic_incremental_hessian(self):
    """The incremental base Hessian plus the cone contacts solves like the rebuild."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="10 5 .1"/>
          <body pos="0 0 .095">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
          <body pos=".5 0 .095">
            <freejoint/>
            <geom type="box" size=".1 .1 .1" condim="4"/>
          </body>
          <body pos="1 0 .095">
            <freejoint/>
            <geom type="box" size=".1 .1 .1" condim="6"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
      overrides={"opt.cone": ConeType.ELLIPTIC, "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE},
    )
    self.assertTrue(solver._incremental_elliptic(m))

    # sliding boxes have contacts in the cone's middle zone; rising ones turn quadratic in the solve
    qvel = np.zeros((2, m.nv))
    qvel[0, 0::6] = 0.5
    qvel[0, 1::6] = 0.2
    qvel[1, 2::6] = 0.2
    d.qvel.assign(qvel)
    mjw.forward(m, d)
    # every contact dimension has a contact in the cone's middle zone
    state = d.efc.state.numpy()
    nacon = d.nacon.numpy()[0]
    head = d.contact.efc_address.numpy()[:nacon, 0]
    cone = state[d.contact.worldid.numpy()[:nacon], head] == types.ConstraintState.CONE
    self.assertEqual(set(d.contact.dim.numpy()[:nacon][(head >= 0) & cone]), {3, 4, 6})

    # the direction of the first solve against a Hessian assembled in numpy
    ctx = solver.create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    h = ctx.h.numpy()[:, : m.nv, : m.nv] + _elliptic_sparse_hessian_reference(m, d, ctx)
    h = np.triu(h) + np.triu(h, 1).transpose(0, 2, 1)
    search_ref = -np.linalg.solve(h.astype(np.float64), ctx.grad.numpy()[:, : m.nv, None])[..., 0]
    # Verify direct Hessian assembly and solve, including cone curvature.
    ctx.h.fill_(wp.inf)
    ctx.search.fill_(wp.inf)
    solver.solve_hessian(m, d, ctx)
    np.testing.assert_allclose(ctx.search.numpy(), search_ref, rtol=1e-3, atol=1e-3 * np.abs(search_ref).max(), equal_nan=False)

    def iterate(incremental):
      """Newton direction after an iteration, and the rows that changed the base Hessian."""
      d.qacc_warmstart.zero_()
      d.qacc.zero_()
      with mock.patch.object(solver, "_incremental_elliptic", return_value=incremental):
        ctx = solver.create_solver_context(m, d)
        solver.init_context(m, d, ctx, grad=True)
        ctx.search_unchanged.fill_(False)
        solver._linesearch(m, d, ctx)
        if incremental:
          ctx.quad_changed_count.zero_()
          ctx.state_changed_count.zero_()
        solver._update_constraint(m, d, ctx, track_changes=incremental)
        flips = int(ctx.quad_changed_count.numpy().sum()) if incremental else 0
        if incremental:
          solver._update_gradient_incremental(m, d, ctx)
        else:
          solver._update_gradient(m, d, ctx)
      return ctx.search.numpy(), flips

    search_full, _ = iterate(False)
    search_inc, flips = iterate(True)
    # rows entered or left the base Hessian
    self.assertGreater(flips, 0)
    np.testing.assert_allclose(search_inc, search_full, rtol=1e-3, atol=1e-3 * np.abs(search_full).max())

    def solve(d, incremental, megakernel=True):
      """A whole solve: worlds without a state change skip, worlds with a cone contact never do."""
      d.qacc_warmstart.zero_()
      d.qacc.fill_(wp.inf)
      with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(solver, "_incremental_elliptic", return_value=incremental))
        if not megakernel:
          stack.enter_context(mock.patch.object(solver, "_megakernel_supported", return_value=False))
        mjw.solve(m, d)
      return d.qacc.numpy(), d.solver_niter.numpy()

    qacc_full, niter_full = solve(d, False)
    # the megakernel, and one launch per phase with a thread per constraint row
    for megakernel in (True, False):
      qacc_inc, niter_inc = solve(d, True, megakernel)
      np.testing.assert_array_equal(niter_inc, niter_full)
      np.testing.assert_allclose(qacc_inc, qacc_full, rtol=1e-4, atol=1e-4 * np.abs(qacc_full).max())
    self.assertFalse(np.allclose(qacc_inc[0], qacc_inc[1]))

    # a context without the incremental base keeps the rebuild, also in the megakernel's place
    with mock.patch.object(solver, "_incremental_elliptic", return_value=False):
      ctx = solver.create_solver_context(m, d, inplace_cholesky=True)
    d.qacc_warmstart.zero_()
    d.qacc.fill_(wp.inf)
    solver.solve(m, d, ctx=ctx)
    np.testing.assert_array_equal(d.solver_niter.numpy(), niter_full)
    np.testing.assert_allclose(d.qacc.numpy(), qacc_full, rtol=1e-4, atol=1e-4 * np.abs(qacc_full).max())

    # enough worlds for the launch that fuses the constraint update with the gradient
    if wp.get_device().is_cuda:
      nworld = 4 * wp.get_device().sm_count
      d = mjw.put_data(mjm, mjd, nworld=nworld)
      d.qvel.assign(np.tile(qvel, (nworld // 2, 1)))
      mjw.forward(m, d)
      qacc_full, niter_full = solve(d, False)
      fused = solver._update_constraint_qfrc_gradient_sparse_tiled
      with mock.patch.object(solver, "_update_constraint_qfrc_gradient_sparse_tiled", wraps=fused) as fused_mock:
        qacc_inc, niter_inc = solve(d, True, megakernel=False)
      fused_mock.assert_called_with(m.nv, True)
      np.testing.assert_array_equal(niter_inc, niter_full)
      np.testing.assert_allclose(qacc_inc, qacc_full, rtol=1e-4, atol=1e-4 * np.abs(qacc_full).max())

  def test_elliptic_incremental_stable_skip(self):
    """A sparse elliptic world with no contact in the cone's middle zone skips the factorization."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option cone="elliptic" jacobian="sparse"/>
        <worldbody>
          <geom type="plane" size="10 5 .1"/>
          <body pos="0 0 .095">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
    )
    self.assertTrue(solver._incremental_elliptic(m))
    d.qacc_warmstart.zero_()
    d.qacc.zero_()
    ctx = solver.create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)
    nsolving = wp.ones(1, dtype=int)
    changed, done = [], []
    for _ in range(4):
      done.append(wp.clone(ctx.done))
      solver._solver_iteration(m, d, ctx, nsolving)
      changed.append(wp.clone(ctx.state_changed_count))
    changed = np.array([c.numpy()[0] for c in changed])
    done = np.array([c.numpy()[0] for c in done])
    # an iteration of a world that was still solving found no state change
    self.assertTrue(np.any((changed == 0) & ~done))
    state = d.efc.state.numpy()[0, : d.nefc.numpy()[0]]
    self.assertFalse(np.any(state == types.ConstraintState.CONE))
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")

  @parameterized.parameters(1, 2)
  def test_dense_hessian_incremental_strided(self, nworld):
    """Strided dense incremental H update matches exact rank-1 updates."""
    self.assertEqual(solver.jtdaj_groups_per_world(10**7, 12, solver._update_gradient_h_incremental, 2), 2)

    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="j0" frictionloss="1"/>
            <geom size="0.1"/>
            <body pos="0.2 0 0">
              <joint frictionloss="2"/>
              <geom size="0.1"/>
              <body pos="0.2 0 0">
                <joint name="j2"/>
                <joint name="j3" type="slide"/>
                <geom size="0.1"/>
              </body>
            </body>
          </body>
        </worldbody>
        <tendon>
          <fixed frictionloss="5">
            <joint joint="j0" coef="1"/>
            <joint joint="j2" coef="-0.5"/>
            <joint joint="j3" coef="0.25"/>
          </fixed>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertFalse(m.is_sparse)

    ctx = solver.create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)

    state = np.full((nworld, d.njmax), types.ConstraintState.QUADRATIC.value, dtype=int)
    state[:, 0] = types.ConstraintState.LINEARPOS.value
    d.efc.state.assign(state)
    ctx.done.fill_(False)
    ctx.h.fill_(wp.inf)
    solver._update_gradient(m, d, ctx)

    # the last world adds row 0 and removes row 2, world 0 stays idle when nworld == 2
    ids = np.zeros(ctx.quad_changed_ids.shape, dtype=int)
    counts = np.zeros(nworld, dtype=int)
    active_world = nworld - 1
    state[active_world, 0] = types.ConstraintState.QUADRATIC.value
    state[active_world, 2] = types.ConstraintState.LINEARPOS.value
    ids[active_world, :2] = [0, 2]
    counts[active_world] = 2
    d.efc.state.assign(state)
    ctx.quad_changed_ids.assign(ids)
    ctx.quad_changed_count.assign(counts)

    # fewer threads than upper-triangle elements, so each thread strides over several
    threads_per_world = 3
    self.assertLess(threads_per_world, m.nv * (m.nv + 1) // 2)
    wp.launch(
      solver._update_gradient_h_incremental,
      dim=(nworld, threads_per_world),
      inputs=[m.nv, d.efc.J, d.efc.D, d.efc.state, ctx.quad_changed_ids, ctx.quad_changed_count, threads_per_world],
      outputs=[ctx.h],
    )

    h_actual = ctx.h.numpy()
    J = d.efc.J.numpy()
    D = d.efc.D.numpy()
    nefc = d.nefc.numpy()
    m_dense = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(mjm, mjd, m_dense)
    for w in range(nworld):
      h_ref = m_dense.copy()
      for efcid in np.flatnonzero(state[w, : nefc[w]] == types.ConstraintState.QUADRATIC.value):
        row = J[w, efcid, : m.nv]
        h_ref += D[w, efcid] * np.outer(row, row)
      np.testing.assert_allclose(np.triu(h_actual[w, : m.nv, : m.nv]), np.triu(h_ref), rtol=1e-5, atol=1e-6)
    if nworld == 2:
      self.assertFalse(np.allclose(np.triu(h_actual[0, : m.nv, : m.nv]), np.triu(h_actual[1, : m.nv, : m.nv])))

  @parameterized.product(nworld=(1, 2), rows_from=("put_data", "make_constraint"))
  def test_sparse_hessian_dof_friction(self, nworld, rows_from):
    """Sparse Newton H, full and incremental, includes quadratic DOF and tendon friction rows."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="Newton" jacobian="sparse"/>
        <worldbody>
          <body>
            <joint name="j0" axis="0 1 0" frictionloss="0.5"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
            <body pos=".3 0 0">
              <joint axis="0 1 0" frictionloss="2" range="-1 1"/>
              <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
              <body pos=".3 0 0">
                <joint axis="1 0 0" frictionloss="0.01"/>
                <joint name="j3" type="slide" axis="1 0 0"/>
                <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
              </body>
            </body>
          </body>
        </worldbody>
        <tendon>
          <fixed frictionloss="20">
            <joint joint="j0" coef="1"/>
            <joint joint="j3" coef="-0.5"/>
          </fixed>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertTrue(m.is_sparse)
    mjd.qpos[1] = 0.99  # activate the second joint's limit
    mujoco.mj_forward(mjm, mjd)
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    mjds = [mjd]
    if nworld == 2:
      # perturb world 1 so the two worlds have distinct Hessians, using the slide joint because
      # moving the root hinge only rotates the whole chain and leaves the Hessian unchanged
      mjd1 = copy.copy(mjd)
      mjd1.qpos[3] = 0.1
      mujoco.mj_forward(mjm, mjd1)
      qpos = d.qpos.numpy()
      qpos[1] = mjd1.qpos
      d.qpos.assign(qpos)
      mjw.kinematics(m, d)
      mjw.com_pos(m, d)
      mjw.crb(m, d)
      mjds.append(mjd1)

    if rows_from == "make_constraint":
      mjw.make_constraint(m, d)
    ctx = solver.create_solver_context(m, d)
    solver.init_context(m, d, ctx, grad=True)

    nefc = d.nefc.numpy()
    efc_type = d.efc.type.numpy()
    friction_dof, friction_tendon = types.ConstraintType.FRICTION_DOF, types.ConstraintType.FRICTION_TENDON
    for w in range(nworld):
      self.assertEqual(set(efc_type[w, : nefc[w]]), {friction_dof, friction_tendon, types.ConstraintType.LIMIT_JOINT})

    rownnz = d.efc.J_rownnz.numpy()
    rowadr = d.efc.J_rowadr.numpy()
    colind = d.efc.J_colind.numpy()[:, 0]
    J = d.efc.J.numpy()[:, 0]
    D = d.efc.D.numpy()

    def _check_h(state):
      h_actual = ctx.h.numpy()
      for w in range(nworld):
        h = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(mjm, mjds[w], h)
        for efcid in np.flatnonzero(state[w, : nefc[w]] == types.ConstraintState.QUADRATIC.value):
          row = np.zeros(m.nv)
          adr = rowadr[w, efcid]
          row[colind[w, adr : adr + rownnz[w, efcid]]] = J[w, adr : adr + rownnz[w, efcid]]
          h += D[w, efcid] * np.outer(row, row)
        np.testing.assert_allclose(np.triu(h_actual[w, : m.nv, : m.nv]), np.triu(h), rtol=1e-5, atol=1e-6)
      if nworld == 2:
        self.assertFalse(np.allclose(np.triu(h_actual[0, : m.nv, : m.nv]), np.triu(h_actual[1, : m.nv, : m.nv])))

    # full rebuild with every row quadratic
    state = np.full((nworld, d.njmax), types.ConstraintState.QUADRATIC.value, dtype=int)
    d.efc.state.assign(state)
    ctx.done.fill_(False)
    ctx.h.fill_(wp.inf)
    solver._update_gradient(m, d, ctx)
    _check_h(state)

    # incremental update: release the first DOF friction row and the tendon friction row
    ids = np.zeros(ctx.quad_changed_ids.shape, dtype=int)
    counts = np.zeros(nworld, dtype=int)
    for w in range(nworld):
      types_w = efc_type[w, : nefc[w]]
      changed = [np.flatnonzero(types_w == friction_dof)[0], np.flatnonzero(types_w == friction_tendon)[0]]
      state[w, changed] = types.ConstraintState.LINEARPOS.value
      ids[w, : len(changed)] = changed
      counts[w] = len(changed)
    d.efc.state.assign(state)
    ctx.quad_changed_ids.assign(ids)
    ctx.quad_changed_count.assign(counts)
    solver._update_gradient_incremental(m, d, ctx)
    _check_h(state)

  def test_qfrc_constraint_early_convergence(self):
    """Sparse qfrc_constraint must survive for a world that converges before the batch.

    The sparse solve clears qfrc_constraint each iteration and only rewrites
    unconverged worlds; a world that converges early must keep its value rather
    than be zeroed by a later iteration's clear. Uses CG, which has no post-solve
    recovery. World 0 rests on the floor (converges immediately, contacts active);
    world 1 is kicked so it takes several more iterations.
    """
    xml = """
    <mujoco>
      <option jacobian="sparse" solver="CG" iterations="20" ls_iterations="10"/>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 .1"/>
        <body pos="0 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
        <body pos=".3 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
        <body pos=".6 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
        <body pos=".9 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    for _ in range(200):  # settle onto the floor: active contacts, warmstart near solution
      mujoco.mj_step(mjm, mjd)
    mujoco.mj_forward(mjm, mjd)
    mjd.qacc_warmstart = mjd.qacc

    m = mjw.put_model(mjm)
    self.assertTrue(m.is_sparse)
    d = mjw.put_data(mjm, mjd, nworld=2)

    qvel = d.qvel.numpy()
    qvel[1] += 5.0  # kick world 1 only
    d.qvel = wp.array(qvel, dtype=float)

    mjw.step(m, d)

    nefc = d.nefc.numpy()
    efc_force = d.efc.force.numpy()
    niter = d.solver_niter.numpy()
    qfrc = np.abs(d.qfrc_constraint.numpy()).sum(axis=1)

    # Precondition: both worlds have active constraint forces and converge at
    # different iteration counts (world 0 early), the setup that triggers the bug.
    for w in range(2):
      self.assertGreater(np.abs(efc_force[w, : nefc[w]]).sum(), 0.0, f"world {w} has no constraint force")
    self.assertLess(niter[0], niter[1], "worlds did not converge at staggered iterations")

    self.assertGreater(qfrc[0], 0.0, "early-converged world was zeroed")
    self.assertGreater(qfrc[1], 0.0)

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    nworld=(1, 2),
  )
  def test_discrete_warmstart_best(self, cone, nworld):
    """Tests discrete integrator warmstart selection against qacc_smooth with iterations=0."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1"/>
          <body name="box" pos="0 0 0.045">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1"/>
          </body>
          <body name="pend" pos="0.3 0 0.5">
            <joint name="hinge" axis="0 1 0" damping="0.5" frictionloss="0.5"/>
            <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.03" mass="0.5"/>
          </body>
        </worldbody>
        <equality>
          <joint joint1="hinge" polycoef="0.1 0 0 0 0"/>
        </equality>
      </mujoco>
      """,
      overrides={"opt.cone": cone},
      qvel_noise=0.5,
      nworld=nworld,
    )
    mjds = [mjd]
    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1] *= 0.6
      d.qvel.assign(qvel_np)
      mjd1 = copy.deepcopy(mjd)
      mjd1.qvel[:] = qvel_np[1]
      mjds.append(mjd1)

    qacc_opts = np.zeros((nworld, mjm.nv), dtype=np.float32)
    for w, mjd_w in enumerate(mjds):
      mujoco.mj_forward(mjm, mjd_w)
      qacc_opts[w] = mjd_w.qacc

    # With iterations=0, _solve performs only _warmstart_best selection.
    mjm.opt.iterations = 0
    m.opt.iterations = 0

    # Optimal warmstart has lower cost than qacc_smooth -> retained.
    for w, mjd_w in enumerate(mjds):
      mjd_w.qacc_warmstart[:] = qacc_opts[w]
      mujoco.mj_forward(mjm, mjd_w)
    d.qacc_warmstart.assign(qacc_opts)
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    mjw.forward(m, d)

    qacc_np = d.qacc.numpy()
    qfrc_con_np = d.qfrc_constraint.numpy()
    for w, mjd_w in enumerate(mjds):
      _assert_eq(qacc_np[w], qacc_opts[w], f"qacc_opt_warmstart_w{w}", tol=1e-4)
      _assert_eq(qacc_np[w], mjd_w.qacc, f"qacc_cpu_opt_w{w}", tol=1e-4)
      _assert_eq(qfrc_con_np[w], mjd_w.qfrc_constraint, f"qfrc_constraint_opt_w{w}", tol=1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(qacc_np[0], qacc_np[1]))

    # High-cost warmstart is rejected in favor of qacc_smooth.
    bad_warmstarts = np.zeros((nworld, mjm.nv), dtype=np.float32)
    for w, mjd_w in enumerate(mjds):
      bad_warmstarts[w] = mjd_w.qacc_smooth + 100.0
      mjd_w.qacc_warmstart[:] = bad_warmstarts[w]
      mujoco.mj_forward(mjm, mjd_w)
    d.qacc_warmstart.assign(bad_warmstarts)
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    mjw.forward(m, d)

    qacc_np = d.qacc.numpy()
    qacc_smooth_np = d.qacc_smooth.numpy()
    qfrc_con_np = d.qfrc_constraint.numpy()
    for w, mjd_w in enumerate(mjds):
      _assert_eq(qacc_np[w], qacc_smooth_np[w], f"qacc_rejected_warmstart_w{w}", tol=1e-5)
      _assert_eq(qacc_np[w], mjd_w.qacc, f"qacc_cpu_rejected_w{w}", tol=1e-4)
      _assert_eq(qfrc_con_np[w], mjd_w.qfrc_constraint, f"qfrc_constraint_rejected_w{w}", tol=1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(qacc_np[0], qacc_np[1]))

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    nworld=(1, 2),
  )
  def test_discrete_cg_parity_and_empty_efc(self, jacobian, nworld):
    """Tests discrete CG parity and empty-EFC world skip."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" iterations="50" ls_iterations="20">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1"/>
          <body name="b1" pos="0 0 0.045">
            <freejoint/>
            <geom size="0.05" mass="1"/>
          </body>
          <body name="b2" pos="0.2 0 0.3">
            <joint name="j1" axis="0 1 0" frictionloss="0.8"/>
            <geom type="capsule" fromto="0 0 0 0.15 0 0" size="0.025" mass="0.5"/>
            <body name="b3" pos="0.15 0 0">
              <joint name="j2" axis="0 1 0" frictionloss="0.4"/>
              <geom type="capsule" fromto="0 0 0 0.15 0 0" size="0.02" mass="0.3"/>
            </body>
          </body>
        </worldbody>
        <equality>
          <joint name="eq_j1" joint1="j1" polycoef="0.05 0 0 0 0"/>
        </equality>
      </mujoco>
      """,
      overrides={"opt.jacobian": jacobian},
      qvel_noise=0.5,
      nworld=nworld,
    )
    mjds = [mjd]
    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1] *= 0.6
      d.qvel.assign(qvel_np)
      mjd1 = copy.deepcopy(mjd)
      mjd1.qvel[:] = qvel_np[1]
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)

    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    d.solver_niter.fill_(-1)
    mjw.forward(m, d)

    nefc_np = d.nefc.numpy()
    niter_np = d.solver_niter.numpy()
    qacc_np = d.qacc.numpy()
    qfrc_con_np = d.qfrc_constraint.numpy()
    efc_force_np = d.efc.force.numpy()

    for w, mjd_w in enumerate(mjds):
      self.assertGreater(mjd_w.nefc, 0)
      self.assertGreater(mjd_w.solver_niter[0], 1)
      self.assertEqual(nefc_np[w], mjd_w.nefc)
      self.assertGreater(niter_np[w], 1)
      _assert_eq(qacc_np[w], mjd_w.qacc, f"qacc_w{w}", tol=1e-3)
      _assert_eq(qfrc_con_np[w], mjd_w.qfrc_constraint, f"qfrc_constraint_w{w}", tol=1e-2)
      _assert_eq(efc_force_np[w, : mjd_w.nefc], mjd_w.efc_force, f"efc_force_w{w}", tol=1e-2)
    if nworld == 2:
      self.assertFalse(np.allclose(qacc_np[0], qacc_np[1]))

    # With equality and frictionloss disabled (contact-only EFC), preconditioners match
    # identically and CG converges to the same qacc as MuJoCo C.
    mjm.opt.tolerance = 1e-4
    m.opt.tolerance.fill_(1e-4)
    mjm.dof_frictionloss[:] = 0.0
    for mjd_w in mjds:
      mjd_w.eq_active[:] = 0
      mujoco.mj_forward(mjm, mjd_w)
    m.dof_frictionloss.zero_()
    d.eq_active.zero_()
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    d.solver_niter.fill_(-1)
    mjw.forward(m, d)

    niter_np = d.solver_niter.numpy()
    qacc_np = d.qacc.numpy()
    for w, mjd_w in enumerate(mjds):
      self.assertGreater(mjd_w.solver_niter[0], 1)
      self.assertGreater(niter_np[w], 1)
      _assert_eq(qacc_np[w], mjd_w.qacc, f"qacc_contact_only_w{w}", tol=1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(qacc_np[0], qacc_np[1]))

    if nworld == 2:
      # Disable frictionloss and lift world 1 out of contact with equality disabled so nefc[1] == 0.
      m.dof_frictionloss.zero_()
      qpos_np = d.qpos.numpy()
      qpos_np[1, 2] = 2.0
      d.qpos.assign(qpos_np)
      eq_active_np = d.eq_active.numpy()
      eq_active_np[1, :] = False
      d.eq_active.assign(eq_active_np)

      for solver_type in (SolverType.CG, SolverType.NEWTON):
        m.opt.solver = solver_type
        d.qacc.fill_(wp.inf)
        d.qfrc_constraint.fill_(wp.inf)
        d.solver_niter.fill_(-1)
        mjw.forward(m, d)

        nefc_np = d.nefc.numpy()
        niter_np = d.solver_niter.numpy()
        qacc_np = d.qacc.numpy()
        qacc_smooth_np = d.qacc_smooth.numpy()
        qfrc_con_np = d.qfrc_constraint.numpy()

        self.assertGreater(nefc_np[0], 0)
        self.assertEqual(nefc_np[1], 0)
        self.assertEqual(niter_np[1], 0)
        _assert_eq(qacc_np[1], qacc_smooth_np[1], f"empty_efc_qacc_s{solver_type}", tol=1e-6)
        _assert_eq(qfrc_con_np[1], np.zeros(mjm.nv), f"empty_efc_qfrc_con_s{solver_type}", tol=1e-6)

  @parameterized.parameters(("dense", 1), ("sparse", 2))
  def test_discrete_cg_coupled_tendon(self, jacobian, nworld):
    """Discrete CG does not false-certify at 0 iterations on stiff coupled modes."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="CG" jacobian="{jacobian}"
                timestep="0.015625" gravity="0 0 0" tolerance="1e-5" iterations="50"/>
        <worldbody>
          <body>
            <joint name="j1" type="slide"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
          <body>
            <joint name="j2" type="slide"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <tendon>
          <fixed stiffness="1048576">
            <joint joint="j1" coef="1"/>
            <joint joint="j2" coef="-1"/>
          </fixed>
        </tendon>
        <equality>
          <joint joint1="j1" solimp="0.01 0.01 0.01" solref="0 -1e-6"/>
          <joint joint1="j2" solimp="0.01 0.01 0.01" solref="0 -1e-6"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjm_ref = copy.deepcopy(mjm)
    mjm_ref.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    mjm_ref.opt.tolerance = 0.0

    qfrc_list = [[0.0, 10.0 * (w + 1)] for w in range(nworld)]
    mjd_refs = []
    for w in range(nworld):
      ref_d = mujoco.MjData(mjm_ref)
      ref_d.qfrc_applied[:] = qfrc_list[w]
      mujoco.mj_forward(mjm_ref, ref_d)
      mjd_refs.append(ref_d)

    d.qfrc_applied.assign(wp.array(qfrc_list, dtype=float))
    d.qacc_warmstart.zero_()
    d.qacc.fill_(wp.inf)
    d.solver_niter.fill_(-1)
    mjw.forward(m, d)

    niter = d.solver_niter.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      self.assertGreater(niter[w], 0)
      _assert_eq(qacc[w], mjd_refs[w].qacc, "qacc", tol=1e-4)

    if nworld > 1:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

    # exact warmstart still certifies in 0 iterations
    d.qacc_warmstart.assign(wp.array([ref.qacc for ref in mjd_refs], dtype=float))
    d.qacc.fill_(wp.inf)
    d.solver_niter.fill_(-1)
    mjw.forward(m, d)
    niter_warm = d.solver_niter.numpy()
    for w in range(nworld):
      self.assertEqual(niter_warm[w], 0)

  def test_solver_context_inplace_cholesky(self):
    """In-place blocked Cholesky aliases hfactor to h only for padded non-incremental Newton."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option cone="elliptic"/>
        <worldbody>
          <replicate count="9" offset="0.2 0 0">
            <body>
              <freejoint/>
              <geom size="0.05"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
    )
    self.assertGreater(m.nv, types.H_ONE_TILE_MAX)
    h_shape = (d.nworld, m.nv_pad, m.nv_pad)

    # Non-incremental Newton with nv > H_ONE_TILE_MAX aliases hfactor to h only when requested.
    ctx_inplace = solver.create_solver_context(m, d, inplace_cholesky=True)
    ctx_default = solver.create_solver_context(m, d)
    self.assertEqual(ctx_inplace.hfactor.shape, h_shape)
    self.assertIs(ctx_inplace.hfactor, ctx_inplace.h)
    self.assertEqual(ctx_default.hfactor.shape, h_shape)
    self.assertIsNot(ctx_default.hfactor, ctx_default.h)

    # Incremental pyramidal Newton, CG, and small-nv solves never alias hfactor to h.
    m_pyr = dataclasses.replace(m, opt=dataclasses.replace(m.opt, cone=ConeType.PYRAMIDAL))
    ctx_pyr = solver.create_solver_context(m_pyr, d, inplace_cholesky=True)
    self.assertEqual(ctx_pyr.hfactor.shape, h_shape)
    self.assertIsNot(ctx_pyr.hfactor, ctx_pyr.h)

    m_cg = dataclasses.replace(m, opt=dataclasses.replace(m.opt, solver=SolverType.CG))
    ctx_cg = solver.create_solver_context(m_cg, d, inplace_cholesky=True)
    self.assertEqual(ctx_cg.h.shape, (d.nworld, 0, 0))
    self.assertEqual(ctx_cg.hfactor.shape, (d.nworld, 0, 0))

    m_small = dataclasses.replace(m, nv=types.H_ONE_TILE_MAX)
    self.assertEqual(solver.create_solver_context(m_small, d, inplace_cholesky=True).hfactor.shape, (d.nworld, 0, 0))

    # Runtime guards reject missing augmented RHS padding and skip_unchanged with aliased buffers.
    m_nopad = dataclasses.replace(m, nv_pad=m.nv)
    with self.assertRaisesRegex(ValueError, "inplace_cholesky requires an augmented padding column"):
      solver.create_solver_context(m_nopad, d, inplace_cholesky=True)

    with self.assertRaisesRegex(ValueError, "skip_unchanged requires separate h and hfactor buffers"):
      solver._cholesky_factorize_solve(m, d, ctx_inplace, skip_unchanged=True)

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    sleep=(False, True),
    nworld=(1, 2),
  )
  def test_solve_newton_elliptic_inplace_cholesky(self, jacobian, sleep, nworld):
    """Multi-iteration elliptic Newton solve matches MuJoCo C and separate hfactor."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option cone="elliptic">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          <replicate count="9" offset="0.25 0 0">
            <body pos="-0.75 0 0.03" euler="8 -6 12">
              <freejoint/>
              <geom type="box" size="0.05 0.04 0.04" condim="6"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=1.0,
      overrides={
        "opt.jacobian": jacobian,
        "opt.enableflags": types.EnableBit.SLEEP if sleep else 0,
        "opt.deterministic": types.DeterminismType.ALL,
      },
      nworld=nworld,
    )
    mjds = _perturb_worlds(mjm, mjd, d, nworld, 0.5)

    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    d.solver_niter.fill_(-1)

    # Verify graph-captured solve parity against MuJoCo C.
    with wp.ScopedCapture() as capture:
      mjw.forward(m, d)
    wp.capture_launch(capture.graph)

    qacc = d.qacc.numpy()
    qfrc = d.qfrc_constraint.numpy()
    self.assertTrue(np.all(d.nefc.numpy() > 0))
    self.assertTrue(np.all(d.solver_niter.numpy() > 1))
    for w, mjd_w in enumerate(mjds):
      _assert_eq(qacc[w, : mjm.nv], mjd_w.qacc, f"qacc_world_{w}", tol=_TOLERANCE)
      _assert_eq(qfrc[w, : mjm.nv], mjd_w.qfrc_constraint, f"qfrc_constraint_world_{w}", tol=_TOLERANCE)
    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0, : mjm.nv], qacc[1, : mjm.nv]))

    # Verify NaN-poisoned in-place Cholesky matches a separate hfactor buffer bitwise.
    if not sleep and nworld == 1:
      ctx_sep = solver.create_solver_context(m, d, inplace_cholesky=False)
      solver._solve(m, d, ctx_sep)
      qacc_sep = d.qacc.numpy().copy()
      qfrc_sep = d.qfrc_constraint.numpy().copy()
      force_sep = d.efc.force.numpy().copy()

      d.qacc.fill_(wp.inf)
      d.qfrc_constraint.fill_(wp.inf)
      d.efc.force.fill_(wp.inf)
      ctx_inplace = solver.create_solver_context(m, d, inplace_cholesky=True)
      ctx_inplace.h.fill_(wp.nan)
      solver._solve(m, d, ctx_inplace)
      nefc0 = d.nefc.numpy()[0]
      np.testing.assert_array_equal(d.qacc.numpy()[:, : m.nv], qacc_sep[:, : m.nv])
      np.testing.assert_array_equal(d.qfrc_constraint.numpy()[:, : m.nv], qfrc_sep[:, : m.nv])
      np.testing.assert_array_equal(d.efc.force.numpy()[0, :nefc0], force_sep[0, :nefc0])

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    solver_type=(SolverType.CG, SolverType.NEWTON),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_solve_njmax_overflow(self, cone, solver_type, jacobian):
    """Tests solve linesearch when ne > njmax_pad across cones and solvers."""
    xml = """
      <mujoco>
        <option iterations="5" ls_iterations="5"/>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          <body name="b1" pos="0 0 1">
            <freejoint/>
            <geom size="0.1" friction="0.8 0.8 0.01"/>
          </body>
          <body name="b2" pos="0.5 0 1">
            <freejoint/>
            <geom size="0.1" friction="0.8 0.8 0.01"/>
          </body>
        </worldbody>
        <equality>
          <weld body1="b1" body2="b2" active="false"/>
          <weld body1="b1" active="false"/>
          <weld body1="b2" active="false"/>
        </equality>
      </mujoco>
    """
    overrides = {"opt.cone": cone, "opt.solver": solver_type, "opt.jacobian": jacobian}

    qacc_by_nworld = {}
    for nworld in (1, 2):
      _, _, m, d = test_data.fixture(
        xml=xml,
        nworld=nworld,
        njmax=5,
        # Reserve enough sparse nnz so parallel equality threads overflow njmax first.
        njmax_nnz=200,
        overrides=overrides,
      )

      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      qpos[:, 2] = 0.05 if nworld == 1 else [0.05, 0.04]
      qpos[:, 9] = 0.06 if nworld == 1 else [0.06, 0.03]
      qvel[:, 0] = 1.0 if nworld == 1 else [1.0, 2.0]
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      d.eq_active.fill_(True)

      mjw.fwd_position(m, d)
      mjw.fwd_velocity(m, d)
      mjw.fwd_actuation(m, d)
      self.assertTrue(np.all(d.ne.numpy() > d.njmax_pad))

      d.qacc.fill_(wp.inf)
      d.qfrc_constraint.fill_(wp.inf)
      d.efc.force.fill_(wp.inf)
      d.efc.state.fill_(int(types.ConstraintState.QUADRATIC))
      mjw.solve(m, d)

      qacc = d.qacc.numpy()
      self.assertTrue(np.all(np.isfinite(qacc)))
      self.assertTrue(np.all(np.isfinite(d.qfrc_constraint.numpy())))
      qacc_by_nworld[nworld] = qacc

    # Without clamping ne to nefc in linesearch, world 0 reads into world 1's rows.
    np.testing.assert_array_equal(qacc_by_nworld[2][0], qacc_by_nworld[1][0])
    self.assertFalse(np.allclose(qacc_by_nworld[2][0], qacc_by_nworld[2][1]))


_FRICTION_CHAIN_XML = """
<mujoco>
  <option timestep="0.01" solver="Newton" cone="pyramidal" jacobian="dense">
    <flag warmstart="disable"/>
  </option>
  <worldbody>
    <body>
      <joint type="hinge" axis="0 1 0" frictionloss="1.5"/>
      <geom type="capsule" size="0.02" fromto="0 0 0 0.2 0 0" mass="1"/>
      <body pos="0.2 0 0">
        <joint type="hinge" axis="0 1 0" frictionloss="0.8"/>
        <geom type="capsule" size="0.02" fromto="0 0 0 0.2 0 0" mass="0.5"/>
        <body pos="0.2 0 0">
          <joint type="hinge" axis="1 0 0" frictionloss="2.0"/>
          <geom type="capsule" size="0.02" fromto="0 0 0 0.15 0 0" mass="0.3"/>
          <body pos="0.15 0 0">
            <joint type="hinge" axis="0 1 0" frictionloss="0.5"/>
            <geom type="capsule" size="0.02" fromto="0 0 0 0.1 0 0" mass="0.2"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class SolverFastPathTest(parameterized.TestCase):
  @parameterized.parameters(False, True)
  def test_fast_path_friction_transitions(self, sleep):
    """qfrc_constraint must stay consistent when friction rows cross linear zones."""
    mjm = mujoco.MjModel.from_xml_string(_FRICTION_CHAIN_XML)
    if sleep:
      # sleep routes every solve through the islands, even with nothing asleep
      mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    nworld = 64
    d = mjw.put_data(mjm, mjd, nworld=nworld)
    rng = np.random.default_rng(3)
    qvel = rng.uniform(-8.0, 8.0, size=(nworld, mjm.nv)).astype(np.float32)
    wp.copy(d.qvel, wp.array(qvel, dtype=float))

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    max_rel = 0.0
    cap_steps = 0
    for _ in range(20):
      wp.capture_launch(capture.graph)
      cap_steps += int(d.solver_niter.numpy().max() >= mjm.opt.iterations)
      nefc = d.nefc.numpy()
      J = d.efc.J.numpy()
      force = d.efc.force.numpy()
      got = d.qfrc_constraint.numpy()
      for w in range(nworld):
        n = nefc[w]
        if n == 0:
          continue
        ref = J[w, :n, : mjm.nv].astype(np.float64).T @ force[w, :n].astype(np.float64)
        scale = max(np.abs(ref).max(), 1.0)
        max_rel = max(max_rel, np.abs(ref - got[w]).max() / scale)
    self.assertLess(max_rel, 1e-4, f"qfrc_constraint inconsistent with J^T f: rel {max_rel:.3e}")
    # Friction chatter legitimately caps a couple of steps here even with full
    # per-iteration rebuilds; an exhausted stale ray that never re-anchors spins
    # to the cap on most steps (warmstart is off, so every solve starts far away).
    self.assertLess(cap_steps, 5, f"solver stalled: {cap_steps}/20 steps hit the iteration cap")


# Basic weld constraint model.
_WELD_XML = """
<mujoco>
  <worldbody>
    <body name="b1">
      <joint type="free"/>
      <geom size=".1"/>
    </body>
    <body name="b2" pos="1 0 0">
      <joint type="free"/>
      <geom size=".1"/>
    </body>
  </worldbody>
  <equality>
    <weld body1="b1" body2="b2"/>
  </equality>
</mujoco>"""

# Mixed-constraint model (taken from mujoco's island_efc.xml C test).
_RICH_MODEL_XML = """
<mujoco>
  <default>
    <geom size=".1"/>
  </default>

  <worldbody>
    <body>
      <joint type="slide" axis="0 0 1" range="0 1" limited="true"/>
      <geom/>
    </body>

    <body pos=".25 0 0">
      <joint type="slide" axis="1 0 0"/>
      <geom/>
    </body>

    <body pos="0 0 0.25">
      <joint type="slide" axis="0 0 1"/>
      <geom/>
      <body pos="0 -.15 0">
        <joint name="hinge1" axis="0 1 0"/>
        <geom type="capsule" size="0.03" fromto="0 0 0 -.2 0 0"/>
        <body pos="-.2 0 0">
          <joint axis="0 1 0"/>
          <geom type="capsule" size="0.03" fromto="0 0 0 -.2 0 0"/>
        </body>
      </body>
    </body>

    <body pos=".5 0 0">
      <joint type="slide" axis="0 0 1" frictionloss="15"/>
      <geom type="box" size=".08 .08 .02" euler="0 10 0"/>
    </body>

    <body pos="-.5 0 0">
      <joint axis="0 1 0" frictionloss=".01"/>
      <geom type="capsule" size="0.03" fromto="0 0 0 -.2 0 0"/>
    </body>

    <body pos="0 0 .5">
      <joint name="hinge2" axis="0 1 0"/>
      <geom type="box" size=".08 .02 .08"/>
    </body>

    <body pos=".5 0 .1">
      <freejoint/>
      <geom type="box" size=".03 .03 .03" pos="0.01 0.01 0.01"/>
    </body>

    <site name="0" pos="-.45 -.05 .35"/>
    <body pos="-.5 0 .3" name="connect">
      <freejoint/>
      <geom type="box" size=".05 .05 .05"/>
      <site name="1" pos=".05 -.05 .05"/>
    </body>
  </worldbody>

  <equality>
    <joint joint1="hinge1" joint2="hinge2"/>
    <connect body1="connect" body2="world" anchor="-.05 -.05 .05"/>
    <connect site1="0" site2="1"/>
  </equality>
</mujoco>"""

# Leg & hfield model (adapted from mujoco's 2humanoid100.xml C test).
_LEGS_HFIELD_XML = """
<mujoco>
  <option density="1.225" viscosity="1.8e-5" wind="0 0 1">
    <flag energy="enable"/>
  </option>

  <asset>
    <hfield name="hfield" nrow="3" ncol="3" size=".2 .2 .03 .03"
            elevation="1 0 1
                       0 1 0
                       1 0 1"/>
  </asset>

  <default>
    <joint armature="1" damping="10"/>
    <default class="hip0">
      <joint springref="30" stiffness="60"/>
    </default>
    <default class="hip1">
      <joint limited="true" range="-60 60" stiffness="10"/>
    </default>
  </default>

  <worldbody>
    <geom name="floor" type="plane" size="4 4 .1" margin="0.01" gap="0.005"/>
    <geom type="hfield" hfield="hfield" pos="-.4 .6 .05"/>
    <body name="head" pos="0 0 .7" gravcomp="0.5">
      <geom type="ellipsoid" size=".2 .2 .4" density="200"/>
      <freejoint/>
      <body euler="0 0 0" pos=".2 0 -.2">
        <joint name="hipz_0" class="hip1" axis="0 0 1"/>
        <joint name="hipy_0" class="hip0" axis="0 1 0"/>
        <geom type="capsule" size=".04" fromto="0 0 0 .2 0 -.25"/>
        <body pos=".2 0 -.25">
          <joint name="knee_0" axis="0 1 0"
                 limited="true" range="-160 -2" stiffness="40" springref="-30"/>
          <geom type="capsule" size=".03" fromto="0 0 0 -.2 0 -.25"/>
        </body>
      </body>
      <body euler="0 0 180" pos="-.2 0 -.2">
        <joint name="hipz_1" class="hip1" axis="0 0 1"/>
        <joint name="hipy_1" class="hip0" axis="0 1 0"/>
        <geom type="capsule" size=".04" fromto="0 0 0 .2 0 -.25"/>
        <body pos=".2 0 -.25">
          <joint name="knee_1" axis="0 1 0"
                 limited="true" range="-160 -2" stiffness="40" springref="-30"/>
          <geom type="capsule" size=".03" fromto="0 0 0 -.2 0 -.25"/>
        </body>
      </body>
    </body>
    <body name="box1" pos=".5 0 .1">
      <freejoint/>
      <geom type="box" size=".05 .05 .05"/>
    </body>
    <body name="box2" pos="-.5 0 .1">
      <freejoint/>
      <geom type="box" size=".05 .05 .05"/>
    </body>
  </worldbody>
</mujoco>"""


# An actuated 2-hinge arm (tree 0, dofs 0-1) plus two free bodies (trees 1 and 2).
_COMPACT_ARM_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body>
      <joint name="j0" type="hinge"/>
      <geom type="capsule" fromto="0 0 0 0 0 .3" size=".05"/>
      <body pos="0 0 .3">
        <joint name="j1" type="hinge"/>
        <geom type="capsule" fromto="0 0 0 0 0 .3" size=".05"/>
      </body>
    </body>
    <body pos="1 0 1"><freejoint/><geom name="ball0" type="sphere" size=".1"/></body>
    <body pos="2 0 1"><freejoint/><geom name="ball1" type="sphere" size=".1"/></body>
  </worldbody>
  <actuator>
    <motor joint="j0"/>
    <motor joint="j1"/>
  </actuator>
</mujoco>
"""


# Two free spheres resting (penetrating) on a floor, plus an actuated hinge arm.
# Generates contacts so the constrained solver does real work.
_COMPACT_CONTACT_XML = """
<mujoco>
  <option jacobian="sparse" solver="Newton" iterations="20"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body>
      <joint name="j0" type="hinge"/>
      <geom type="capsule" fromto="0 0 .5 .3 0 .5" size=".05"/>
    </body>
    <body pos="1 0 .08"><freejoint/><geom type="sphere" size=".1"/></body>
    <body pos="2 0 .08"><freejoint/><geom type="sphere" size=".1"/></body>
  </worldbody>
  <actuator><motor joint="j0"/></actuator>
</mujoco>
"""


class SolverSleepTest(parameterized.TestCase):
  def test_held_inertia_scale(self):
    """Holding sleeping DOFs, the termination scale is the awake DOFs' inverse inertia trace."""
    self.enterContext(mock.patch.object(island, "island_rows", lambda m: False))
    _, _, m, d = test_data.fixture(xml=_COMPACT_CONTACT_XML, overrides={"opt.enableflags": types.EnableBit.SLEEP})
    d.tree_awake = wp.array([[1, 0, 1]], dtype=int)
    mjw.make_constraint(m, d)
    ctx = solver.create_solver_context(m, d)
    solver.init_context(m, d, ctx)
    diag = np.array([d.M.numpy()[0, m.M_rowadr.numpy()[i] + m.M_rownnz.numpy()[i] - 1] for i in range(m.nv)])
    awake = np.array([1, 0, 1])[m.dof_treeid.numpy()].astype(bool)
    np.testing.assert_allclose(ctx.inertia_scale.numpy()[0], 1.0 / diag[awake].sum(), rtol=1e-6)

  @parameterized.parameters(([1, 1, 1],), ([1, 0, 0],))
  def test_smooth_solve_sleep(self, awake):
    """Under SLEEP, awake trees match the full qacc_smooth (M is block-diagonal); the rest rest."""
    _, _, m, d = test_data.fixture(xml=_COMPACT_ARM_XML, overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE})
    self.assertTrue(m.is_sparse)
    mjw.forward(m, d)
    baseline = d.qacc_smooth.numpy()[0].copy()

    m.opt.enableflags |= types.EnableBit.SLEEP
    d.tree_awake = wp.array([awake], dtype=int)
    d.qacc_smooth.fill_(wp.inf)
    mjw.fwd_acceleration(m, d, factorize=True)

    dof_awake = np.array(awake)[m.dof_treeid.numpy()].astype(bool)
    out = d.qacc_smooth.numpy()[0]
    np.testing.assert_allclose(out[dof_awake], baseline[dof_awake], rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(out[~dof_awake], 0.0)

  def test_solve_sleep_populates_islands(self):
    """The world solver of a sleeping model updates the island mapping fields."""
    # the island solver keeps its own island order (make_constraint); the world solver's fallback
    self.enterContext(mock.patch.object(island, "island_rows", lambda m: False))
    mjm = mujoco.MjModel.from_xml_string(_COMPACT_CONTACT_XML)
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd)

    # Artificially set tree_island map on device
    d.tree_island = wp.array([[2, 2, 2]], dtype=int)
    d.nisland = wp.array([3], dtype=int)

    mjw.solve(m, d)

    # Assert that d.dof_island and d.efc.island are updated based on the new tree_island
    dof_island = d.dof_island.numpy()[0]
    np.testing.assert_array_equal(dof_island, [2] * m.nv)

    nefc = d.nefc.numpy()[0]
    efc_island = d.efc.island.numpy()[0]
    self.assertGreater(nefc, 0)
    np.testing.assert_array_equal(efc_island[:nefc], [2] * nefc)
    np.testing.assert_array_equal(efc_island[nefc:], [-1] * (d.njmax - nefc))

  def test_qfrc_constraint_initialization(self):
    """Verify that qfrc_constraint is initially zeroed when nefc==0."""
    xml = """
    <mujoco>
      <option solver="CG" jacobian="sparse"/>
      <worldbody>
        <geom type="plane" size="10 10 .001"/>
        <body name="sphere" pos="0 0 0.04">
          <freejoint/>
          <geom type="sphere" size="0.05" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml)

    # 1. Step once (starts in contact because Z=0.04 < radius=0.05)
    mjw.step(m, d)

    self.assertGreater(d.nefc.numpy()[0], 0, "Should have active constraints")
    self.assertGreater(np.max(np.abs(d.qfrc_constraint.numpy()[0])), 1.0, "Should have non-zero constraint forces")

    # 2. Teleport sphere up (no contacts)
    qpos_np = d.qpos.numpy()
    qpos_np[0, 2] = 1.0  # Move up to Z=1.0
    wp.copy(d.qpos, wp.array(qpos_np))
    d.qvel.zero_()

    # 3. Step again (will update nefc to 0 and should zero qfrc_constraint)
    mjw.step(m, d)

    self.assertEqual(d.nefc.numpy()[0], 0, "Should have no active constraints after teleport")
    qfrc_constraint_post = d.qfrc_constraint.numpy()[0]
    self.assertLess(
      np.max(np.abs(qfrc_constraint_post)),
      1e-5,
      f"qfrc_constraint should be zeroed, but got max abs: {np.max(np.abs(qfrc_constraint_post))}",
    )

  @parameterized.parameters(False, True)
  def test_discrete_cg_init_context_prec_fold(self, enable_ipc):
    """Verifies solver.init_context folds constraint/contact metric into ctx.tw_diag for 1D rods."""
    flag_xml = '<flag ipc="enable"/>' if enable_ipc else ""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005">
          {flag_xml}
        </option>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <flexcomp name="rod" type="grid" dim="1" count="3 1 1" spacing="0.05 0.05 1"
                    pos="0 0 0.002" radius="0.005" mass="0.05">
            <contact selfcollide="none"/>
            <elasticity young="1e4" damping="1e-2"/>
          </flexcomp>
        </worldbody>
        <equality>
          <connect body1="rod_0" anchor="0 0 0"/>
        </equality>
      </mujoco>
      """,
      qvel_noise=0.2,
    )

    mjw.forward(m, d)

    ctx = solver.create_solver_context(m, d)
    self.assertIsNotNone(ctx.tw_diag)
    ctx.tw_diag.zero_()
    solver.init_context(m, d, ctx, grad=True)
    self.assertGreater(np.linalg.norm(ctx.tw_diag.numpy()), 0.0)

    # Also verify covered 3D flex triples fold efc diagonals
    # into 1 / total_diag and match C MuJoCo qacc under solver="CG".
    mjm3, mjd3, m3, d3 = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005" tolerance="1e-10" iterations="200">
          {flag_xml}
        </option>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <flexcomp name="cube" type="grid" dim="3" count="2 2 2" spacing="0.05 0.05 0.05"
                    pos="0 0 0.022" radius="0.006" mass="0.2">
            <contact selfcollide="none"/>
            <elasticity young="2e4" poisson="0.3" damping="1e-2"/>
          </flexcomp>
        </worldbody>
        <equality>
          <connect body1="cube_0" anchor="0 0 0.022"/>
        </equality>
      </mujoco>
      """,
      qvel_noise=0.2,
    )
    mujoco.mj_forward(mjm3, mjd3)
    mjw.forward(m3, d3)
    ctx3 = solver.create_solver_context(m3, d3)
    self.assertIsNotNone(ctx3.tw_diag)
    solver.init_context(m3, d3, ctx3, grad=True)
    # Contact/equality DOFs have larger total diagonal -> strictly smaller 1/diag than qHDiagInv
    self.assertTrue(np.any(ctx3.tw_diag.numpy()[0] < d3.qHDiagInv.numpy()[0] - 1e-6))
    np.testing.assert_allclose(d3.qacc.numpy()[0], mjd3.qacc, atol=1e-3, rtol=1e-2)

  @parameterized.parameters(
    (1, "pyramidal", "Euler"),
    (2, "pyramidal", "Euler"),
    (2, "elliptic", "Euler"),
    (2, "pyramidal", "discrete"),
  )
  def test_newton_sparse_tiles_blocked_cholesky(self, nworld, cone, integrator):
    """Verifies Newton blocked Cholesky with sparse-tile and diagonal-tile awareness (nv > 96)."""
    # the world solver's (islands disabled)
    # 20 free spheres (nv = 120, ntiles = 8): first 3 spheres in ground contact + equality
    # constraint, the others in free fall.
    # Parameterized over pyramidal (incremental skip_unchanged path), elliptic (non-incremental
    # inplace_cholesky path) and the discrete integrator (tile pattern scanned from H).
    # Spheres 13 (tiles 4 and 5) and 19 (tile 7) have an offset center of mass, so M couples their
    # DOFs. Spheres 5 and 6 (tiles 1 and 2) are within contact margin but apart, so their contact
    # rows stay inactive.
    bodies_xml = []
    for i in range(20):
      z = 0.015 if i < 3 else 0.5
      geom_pos = "0.005 0 0" if i in (13, 19) else "0 0 0"
      margin = 0.05 if i in (5, 6) else 0.0
      bodies_xml.append(
        f'<body name="b{i}" pos="{i * 0.08} 0 {z}"><freejoint/>'
        f'<geom type="sphere" size="0.02" mass="0.1" pos="{geom_pos}" margin="{margin}"/><site name="s{i}"/></body>'
      )
    xml = f"""
    <mujoco>
      <option integrator="{integrator}" solver="Newton" cone="{cone}" timestep="0.005" iterations="20" tolerance="1e-10">
        <flag warmstart="disable" island="disable"/>
      </option>
      <worldbody>
        <geom type="plane" size="5 5 0.1"/>
        {"".join(bodies_xml)}
      </worldbody>
      <tendon>
        <spatial name="t9"><site site="s16"/><site site="s9"/></spatial>
        <spatial name="t14"><site site="s16"/><site site="s14"/></spatial>
      </tendon>
      <equality>
        <connect body1="b0" body2="b2" anchor="0 0 0"/>
        <!-- tile 6 couples tiles 3 and 5, which fills in tile (3, 5) -->
        <tendon tendon1="t9"/>
        <tendon tendon1="t14"/>
      </equality>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld, qvel_noise=0.5, nconmax=16, njmax=64)
    self.assertGreater(m.nv, solver._SPARSE_BLOCK_CHOLESKY_DIM)

    qpos_np = d.qpos.numpy().copy()
    qvel_np = d.qvel.numpy().copy()
    if nworld > 1:
      # Perturb world 1 so sphere 7 (in tile 2) is also in ground contact, producing distinct
      # per-world tile masks.
      qpos_np[1, 7 * 7 + 2] = 0.012
      qvel_np[1, 7 * 6 : 8 * 6] = np.array([-0.2, 0.15, -0.3, 0.4, -0.25, 0.1], dtype=np.float32)
      d.qpos.assign(qpos_np)
      d.qvel.assign(qvel_np)

    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    mjw.forward(m, d)

    ctx = solver.create_solver_context(m, d, inplace_cholesky=True)
    structural = True
    self.assertEqual(ctx.h_tile_nz is None, structural)
    self.assertIsNotNone(ctx.h_row_mask)
    self.assertIsNotNone(ctx.h_col_mask)
    self.assertIsNotNone(ctx.h_tile_is_diag)
    self.assertIsNotNone(ctx.h_rhs_work)
    if cone == "elliptic":
      self.assertEqual(ctx.hfactor.ptr, ctx.h.ptr)
    else:
      self.assertNotEqual(ctx.hfactor.ptr, ctx.h.ptr)
    solver.init_context(m, d, ctx, grad=True)
    if nworld > 1:
      self.assertFalse(np.array_equal(ctx.h_tile_is_diag.numpy()[0], ctx.h_tile_is_diag.numpy()[1]))

    if structural:
      # the structural tile pattern matches the one detected from the values of H
      ctx_value = solver.create_solver_context(m, d)
      ntiles = ctx.h_col_mask.shape[1]
      ctx_value.h_tile_nz = wp.empty((nworld, ntiles, ntiles), dtype=int)
      solver.init_context(m, d, ctx_value, grad=True)
      for mask in ("h_row_mask", "h_col_mask", "h_tile_is_diag"):
        np.testing.assert_array_equal(getattr(ctx, mask).numpy(), getattr(ctx_value, mask).numpy())

      # the multi-word marking for more than 64 tiles matches the one-word marking
      marks = []
      for nwords in (1, 2, 3):
        col_mask = wp.zeros((nworld, ntiles, nwords), dtype=wp.uint64)
        offdiag = wp.zeros((nworld, ntiles), dtype=int)
        wp.launch(
          solver._mark_h_tile_pattern_efc(nwords),
          dim=(nworld, d.njmax),
          inputs=[
            m.cap_tendonid,
            m.h_perm,
            d.nefc,
            d.contact.dim,
            d.contact.efc_address,
            d.efc.type,
            d.efc.id,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.efc.J_colind,
            d.efc.J,
            d.efc.state,
            ctx.done,
            d.nefc,
            d.nefc,
          ],
          outputs=[col_mask, offdiag],
        )
        marks.append((col_mask.numpy(), offdiag.numpy()))
      for k in (1, 2):
        np.testing.assert_array_equal(marks[0][0][..., 0], marks[k][0][..., 0])
        np.testing.assert_array_equal(marks[k][0][..., 1:], 0)
        np.testing.assert_array_equal(marks[0][1], marks[k][1])

    for w in range(nworld):
      mjd.qpos[:] = qpos_np[w]
      mjd.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(d.qacc.numpy()[w], mjd.qacc, atol=1e-3, rtol=1e-3)
      np.testing.assert_allclose(d.qfrc_constraint.numpy()[w], mjd.qfrc_constraint, atol=1e-3, rtol=1e-3)

  @staticmethod
  def _free_spheres_xml(
    n: int,
    cols: int,
    spacing: float,
    low_ids: tuple[int, ...],
    mass: float = 1.0,
    z_high: float = 0.5,
    contact_only_low: bool = False,
  ) -> str:
    """Builds XML for a grid of free spheres with optional low-height plane contacts."""
    parts = []
    for i in range(n):
      z = 0.045 if i in low_ids else z_high
      c = f' contype="{1 if i in low_ids else 0}" conaffinity="{1 if i in low_ids else 0}"' if contact_only_low else ""
      parts.append(
        f'<body name="b{i}" pos="{(i % cols) * spacing} {(i // cols) * spacing} {z}">'
        f'<freejoint/><geom size="0.05" mass="{mass}"{c}/><site name="s{i}"/></body>'
      )
    return "".join(parts)

  @parameterized.product(nworld=(1, 2), cone=("pyramidal", "elliptic"))
  def test_newton_sparse_tiles_multiblock_cholesky(self, nworld, cone):
    """Multi-block 32x32 sparse-tile Cholesky matches MuJoCo C."""
    # 86 free spheres (516 DOFs > CHOLESKY_LARGE_DIM=512) with ground contact and cross-tile links
    bodies = self._free_spheres_xml(86, cols=10, spacing=0.12, low_ids=(0, 2, 9, 14, 85), mass=0.1)
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option cone="{cone}" jacobian="sparse" timestep="0.005" iterations="20" tolerance="1e-10">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          {bodies}
        </worldbody>
        <tendon>
          <spatial name="t1">
            <site site="s9"/>
            <site site="s14"/>
            <site site="s85"/>
          </spatial>
        </tendon>
        <equality>
          <connect site1="s0" site2="s10"/>
          <tendon tendon1="t1"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
      qvel_noise=0.5,
      nconmax=32,
      njmax=128,
    )
    self.assertGreater(m.nv, types.CHOLESKY_LARGE_DIM)
    self.assertEqual(m.M_tile_size, types.TILE_SIZE_CHOLESKY_LARGE)

    qpos_np = d.qpos.numpy().copy()
    qvel_np = d.qvel.numpy().copy()
    if nworld > 1:
      qpos_np[1, 20 * 7 + 2] = 0.045
      qvel_np[1, 20 * 6 : 21 * 6] = np.array([-0.2, 0.15, -0.3, 0.4, -0.25, 0.1], dtype=np.float32)
      d.qpos.assign(qpos_np)
      d.qvel.assign(qvel_np)

    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    _world_solver(m)
    mjw.forward(m, d)

    qacc = d.qacc.numpy()
    qfrc_constraint = d.qfrc_constraint.numpy()
    if nworld > 1:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))
    for w in range(nworld):
      mjd.qpos[:] = qpos_np[w]
      mjd.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(qacc[w], mjd.qacc, atol=_TOLERANCE, rtol=_TOLERANCE)
      np.testing.assert_allclose(qfrc_constraint[w], mjd.qfrc_constraint, atol=_TOLERANCE, rtol=_TOLERANCE)

    if not wp.get_device().is_cpu:
      # Verify multiblock Cholesky + side-stream symbolic factorization under CUDA graph capture
      d.qacc.fill_(wp.inf)
      d.qfrc_constraint.fill_(wp.inf)
      with wp.ScopedCapture() as capture:
        mjw.forward(m, d)
      wp.capture_launch(capture.graph)
      wp.synchronize()
      np.testing.assert_allclose(d.qacc.numpy(), qacc, atol=1e-5, rtol=1e-5)

  @parameterized.parameters(1, 2)
  def test_mark_h_tile_pattern_efc_two_words(self, nworld):
    """NWORDS=2 EFC tile marking matches NWORDS=3 when tile indices exceed 64."""
    bodies = "".join(
      f'<body name="b{i}" pos="{i * 0.2} 0 0">'
      f'<joint name="j{i}" type="slide"/>'
      f'<geom size="0.05" mass="1" contype="0" conaffinity="0"/></body>'
      for i in range(140)
    )
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>{bodies}</worldbody>
        <tendon>
          <fixed name="t_cross">
            <joint joint="j0" coef="1"/>
            <joint joint="j1" coef="-1"/>
            <joint joint="j130" coef="1"/>
            <joint joint="j131" coef="-1"/>
            <joint joint="j138" coef="1"/>
          </fixed>
          <fixed name="t_w1">
            <joint joint="j2" coef="1"/>
            <joint joint="j134" coef="-1"/>
          </fixed>
        </tendon>
        <equality>
          <tendon tendon1="t_cross"/>
          <tendon tendon1="t_w1" active="false"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
      qpos_noise=0.1,
    )
    if nworld == 2:
      # Activate the second cross-word tendon only in world 1 so world masks differ
      eq_active = d.eq_active.numpy().copy()
      eq_active[1, 1] = True
      d.eq_active.assign(eq_active)
    _world_solver(m)
    mjw.forward(m, d)
    # Use tile_size=2 so 140 DOFs span 70 tiles (> 64), exercising word 1 and cross-word bits
    tile_size = 2
    ntiles = (m.nv + tile_size - 1) // tile_size
    self.assertGreater(ntiles, 64)
    done = wp.zeros(nworld, dtype=bool)
    results = {}
    for nwords in (2, 3):
      col_mask = wp.zeros((nworld, ntiles, nwords), dtype=wp.uint64)
      tile_offdiag = wp.zeros((nworld, ntiles), dtype=int)
      wp.launch(
        solver._mark_h_tile_pattern_efc(nwords, False, False, tile_size),
        dim=(nworld, d.njmax),
        inputs=[
          m.cap_tendonid,
          m.h_perm,
          d.nefc,
          d.contact.dim,
          d.contact.efc_address,
          d.efc.type,
          d.efc.id,
          d.efc.J_rownnz,
          d.efc.J_rowadr,
          d.efc.J_colind,
          d.efc.J,
          d.efc.state,
          done,
          d.nefc,
          d.nefc,
        ],
        outputs=[col_mask, tile_offdiag],
      )
      results[nwords] = (col_mask.numpy(), tile_offdiag.numpy())
    # Word 0 and word 1 masks and off-diagonal flags must match NWORDS=3 exactly
    np.testing.assert_array_equal(results[2][0], results[3][0][..., :2])
    np.testing.assert_array_equal(results[3][0][..., 2], 0)
    np.testing.assert_array_equal(results[2][1], results[3][1])
    # Verify tile 65 (DOFs 130, 131) has cross-word coupling to tile 0 and off-diagonal flag set
    self.assertNotEqual(results[2][0][0, 65, 0] & np.uint64(1), 0)
    self.assertEqual(results[2][1][0, 65], 1)
    # Verify tile 69 (DOF 138) couples to both tile 0 (word 0) and tile 65 (word 1)
    self.assertNotEqual(results[2][0][0, 69, 0] & np.uint64(1), 0)
    self.assertNotEqual(results[2][0][0, 69, 1] & np.uint64(1 << (65 - 64)), 0)
    if nworld == 2:
      self.assertFalse(np.array_equal(results[2][0][0], results[2][0][1]))

  @parameterized.parameters(1, 2)
  def test_newton_discrete_structural_tiles_and_eff_solve(self, nworld):
    """Structural discrete tile masks cover H; eff_solve_newton handles ctx, skip, and capture."""
    spheres = "".join(
      f'<body name="s{i}" pos="{0.5 + (i % 10) * 0.2:.2f} {(i // 10) * 0.2:.2f} 0.5">'
      f'<freejoint/><geom size="0.05" mass="0.2" contype="0" conaffinity="0"/>'
      f'<site name="site{i}"/></body>'
      for i in range(46)
    )
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" jacobian="sparse" timestep="0.005"/>
        <worldbody>
          <geom type="plane" size="5 5 0.1" solimp="0.9 0.95 0.001" solref="0.02 1"/>
          <flexcomp name="sheet" type="grid" count="9 9 1" spacing="0.05 0.05 0.05"
                    pos="0 0 0.015" dim="2" mass="0.5">
            <contact selfcollide="none"/>
            <elasticity young="1e4" poisson="0.3" thickness="0.005" elastic2d="stretch"/>
          </flexcomp>
          {spheres}
        </worldbody>
        <tendon>
          <spatial name="ten" stiffness="200" damping="1">
            <site site="site0"/>
            <site site="site45"/>
          </spatial>
        </tendon>
        <actuator>
          <position tendon="ten" kp="50"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      qvel_noise=0.1,
      nconmax=256,
      njmax=512,
    )
    self.assertGreater(m.nv, types.CHOLESKY_LARGE_DIM)
    self.assertTrue(m.is_sparse)
    self.assertTrue(solver.use_eff_solve_newton(m, d))

    # Give each world distinct velocities and controls
    qvel_np = d.qvel.numpy().copy()
    ctrl_np = np.zeros((nworld, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = 0.2
    if nworld == 2:
      qvel_np[1] *= -1.5
      ctrl_np[1, 0] = -0.3
      d.qvel.assign(qvel_np)
    d.ctrl.assign(ctrl_np)

    d.qacc.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    mjw.forward(m, d)
    # Ensure flex contacts are active
    self.assertGreater(d.nacon.numpy()[0], 0)

    # Build assembled discrete Hessian and compare structural vs value-detected tile masks
    ctx = solver.create_solver_context(m, d)
    ntiles = m.nv_pad // m.M_tile_size
    nwords = (ntiles + 63) // 64
    done = wp.zeros(nworld, dtype=bool)
    permuted = solver._use_h_perm(m)
    wp.launch(
      solver._update_gradient_init_h_sparse(False, False, permuted, True),
      dim=(nworld, m.nv_pad, solver._INIT_H_SECTOR),
      inputs=[
        m.nv,
        m.dof_treeid,
        m.M_elemid,
        m.h_invperm,
        d.nf,
        d.qH,
        d.tree_awake,
        d.efc.D,
        d.efc.state,
        d.dof_frictionadr,
        done,
      ],
      outputs=[ctx.h],
    )
    wp.launch(
      solver._scatter_m_h_sparse(False, permuted),
      dim=(nworld, m.nC),
      inputs=[m.dof_treeid, m.M_colind, m.M_hinit_i, m.h_perm, d.qH, d.tree_awake, done],
      outputs=[ctx.h],
    )
    # Synthetic rank-1 efm_con rows exercise _add_flexcon_metric_dense and
    # _mark_h_tile_pattern_efm_con (including h_perm and con_stride > 1) across distinct tiles.
    con_dof = wp.array(np.tile([[0, 3, m.nv - 7], [0, 0, 0]], (nworld, 1)), dtype=int)
    con_val = wp.array(np.tile([[1.0, -0.5, 0.75], [0.0, 0.0, 0.0]], (nworld, 1)), dtype=float)
    con_scale = wp.array(np.tile([10.0, 0.0], nworld), dtype=float)
    con_nnz = wp.array(np.tile([3, 0], nworld), dtype=int)
    con_worldid = wp.array(np.arange(nworld, dtype=np.int32), dtype=int)
    con_count = wp.array([nworld], dtype=int)
    efm_con = (con_dof, con_val, con_scale, None, con_nnz, 2, 3, con_worldid, con_count)
    solver._add_discrete_metric_h(m, d, ctx.h, done, efm_con=efm_con)
    h_perm_np = m.h_perm.numpy()
    p0 = int(h_perm_np[0]) if permuted else 0
    p2 = int(h_perm_np[m.nv - 7]) if permuted else m.nv - 7
    self.assertNotEqual(p0 // m.M_tile_size, p2 // m.M_tile_size)
    np.testing.assert_allclose(ctx.h.numpy()[:, min(p0, p2), max(p0, p2)], 7.5, atol=1e-6)

    # Structural masks (h_tile_nz=None) vs value-detected masks (h_tile_nz allocated)
    s_row = wp.zeros((nworld, ntiles, nwords), dtype=wp.uint64)
    s_col = wp.zeros((nworld, ntiles, nwords), dtype=wp.uint64)
    s_diag = wp.zeros((nworld, ntiles), dtype=int)
    solver._symbolic_cholesky_sparse_tiles(
      m, d, done, ctx.h, None, s_row, s_col, s_diag, efm_con=efm_con, permuted=permuted, include_efc=False
    )
    v_nz = wp.zeros((nworld, ntiles, ntiles), dtype=int)
    v_row = wp.zeros((nworld, ntiles, nwords), dtype=wp.uint64)
    v_col = wp.zeros((nworld, ntiles, nwords), dtype=wp.uint64)
    v_diag = wp.zeros((nworld, ntiles), dtype=int)
    solver._symbolic_cholesky_sparse_tiles(m, d, done, ctx.h, v_nz, v_row, v_col, v_diag, include_efc=False)
    # Every nonzero tile found by value detection must be covered by structural masks
    s_col_np, v_col_np = s_col.numpy(), v_col.numpy()
    self.assertTrue(np.any(v_col_np != 0))
    np.testing.assert_array_equal(s_col_np | v_col_np, s_col_np)
    np.testing.assert_array_equal(s_row.numpy() | v_row.numpy(), s_row.numpy())
    self.assertTrue(np.all(s_diag.numpy() <= v_diag.numpy()))

    # Verify eff_solve_newton parity against MuJoCo C qacc_smooth with ctx reuse and efm_con=None
    qacc_full = wp.full((nworld, m.nv), wp.inf, dtype=float)
    solver.eff_solve_newton(m, d, qacc_full, efm_con=None, ctx=ctx)
    qacc_full_np = qacc_full.numpy().copy()
    qpos_np = d.qpos.numpy()
    for w in range(nworld):
      mjd.qpos[:] = qpos_np[w]
      mjd.qvel[:] = qvel_np[w]
      mjd.ctrl[:] = ctrl_np[w]
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(qacc_full_np[w], mjd.qacc_smooth, atol=_TOLERANCE, rtol=1e-3)

    if nworld == 2:
      self.assertFalse(np.allclose(qacc_full_np[0], qacc_full_np[1]))
      sentinel = 1234.5
      qacc_skip = wp.full((nworld, m.nv), sentinel, dtype=float)
      skip = wp.array([True, False], dtype=bool)
      solver.eff_solve_newton(m, d, qacc_skip, efm_con=None, skip=skip, ctx=ctx)
      qacc_skip_np = qacc_skip.numpy()
      np.testing.assert_array_equal(qacc_skip_np[0], sentinel)
      np.testing.assert_allclose(qacc_skip_np[1], qacc_full_np[1], atol=1e-5, rtol=1e-5)

    if not wp.get_device().is_cpu:
      qacc_cap = wp.full((nworld, m.nv), wp.inf, dtype=float)
      with wp.ScopedCapture() as capture:
        solver.eff_solve_newton(m, d, qacc_cap, efm_con=None, ctx=ctx)
      wp.capture_launch(capture.graph)
      wp.synchronize()
      np.testing.assert_allclose(qacc_cap.numpy(), qacc_full_np, atol=1e-5, rtol=1e-5)

  def test_newton_runtime_option_flip_large_sparse(self):
    """Runtime solver/integrator flips and dense nv>512 models respect load-time tile layout."""
    bodies = self._free_spheres_xml(86, cols=10, spacing=0.25, low_ids=(0, 85), z_high=0.4)
    # Load with CG (nv=516 -> nv_pad=528, M_tile_size=16) and switch to Newton at runtime
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="CG" jacobian="sparse" timestep="0.005" iterations="20" tolerance="1e-10">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          {bodies}
        </worldbody>
        <equality><connect site1="s0" site2="s85"/></equality>
      </mujoco>
      """,
      nworld=2,
      qvel_noise=0.2,
      nconmax=32,
      njmax=128,
    )
    self.assertEqual(m.nv, 516)
    self.assertEqual(m.nv_pad, 528)
    self.assertEqual(m.M_tile_size, types.TILE_SIZE_JTDAJ_DENSE)

    m.opt.solver = SolverType.NEWTON
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    self.assertIsNone(solver.create_solver_context(m, d).h_col_list)
    d.qacc.fill_(wp.inf)
    _world_solver(m)
    mjw.forward(m, d)
    qacc = d.qacc.numpy()
    qpos_np = d.qpos.numpy()
    qvel_np = d.qvel.numpy()
    for w in range(2):
      mjd.qpos[:] = qpos_np[w]
      mjd.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(qacc[w], mjd.qacc, atol=_TOLERANCE, rtol=1e-3)

    # Load a flex model with Euler (M_tile_has_efmK=False) and flip to DISCRETE at runtime
    mjm_f, mjd_f, m_f, d_f = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="Euler" solver="Newton" jacobian="sparse" timestep="0.005"/>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          <flexcomp name="sheet" type="grid" count="14 14 1" spacing="0.05 0.05 0.05"
                    pos="0 0 0.2" dim="2" mass="0.5">
            <contact selfcollide="none"/>
            <elasticity young="1e4" poisson="0.3" thickness="0.005" elastic2d="stretch"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=1,
      qvel_noise=0.1,
    )
    self.assertGreater(m_f.nv, types.CHOLESKY_LARGE_DIM)
    self.assertGreater(m_f.nefmK, 0)
    self.assertFalse(m_f.M_tile_has_efmK)
    m_f.opt.integrator = types.IntegratorType.DISCRETE
    mjm_f.opt.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    # Without folded efm_K in M_tile_colmask, structural masks must fall back to value detection
    self.assertIsNotNone(solver.create_solver_context(m_f, d_f).h_tile_nz)
    d_f.qacc.fill_(wp.inf)
    d_f.qacc_smooth.fill_(wp.inf)
    _world_solver(m_f)
    mjw.forward(m_f, d_f)
    mjd_f.qpos[:] = d_f.qpos.numpy()[0]
    mjd_f.qvel[:] = d_f.qvel.numpy()[0]
    mujoco.mj_forward(mjm_f, mjd_f)
    np.testing.assert_allclose(d_f.qacc_smooth.numpy()[0], mjd_f.qacc_smooth, atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(d_f.qacc.numpy()[0], mjd_f.qacc, atol=1e-3, rtol=1e-3)

  def test_newton_sparse_tiles_multiblock_two_words(self):
    """End-to-end multi-block Cholesky matches MuJoCo C when ntiles > 64 (NWORDS == 2)."""
    bodies = self._free_spheres_xml(347, cols=20, spacing=0.25, low_ids=(0, 346), contact_only_low=True)
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option jacobian="sparse" timestep="0.005" iterations="20" tolerance="1e-10">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="10 10 0.1"/>
          {bodies}
        </worldbody>
        <tendon>
          <spatial name="t_cross">
            <site site="s0"/>
            <site site="s170"/>
            <site site="s346"/>
          </spatial>
        </tendon>
        <equality>
          <connect site1="s1" site2="s345"/>
          <tendon tendon1="t_cross"/>
        </equality>
      </mujoco>
      """,
      nworld=2,
      qvel_noise=0.2,
      nconmax=16,
      njmax=64,
    )
    self.assertEqual(m.M_tile_size, types.TILE_SIZE_CHOLESKY_LARGE)
    self.assertGreater(m.nv_pad // m.M_tile_size, 64)
    ctx = solver.create_solver_context(m, d)
    self.assertEqual(ctx.h_row_mask.shape[2], 2)
    self.assertIsNotNone(ctx.h_col_list)

    qvel_np = d.qvel.numpy().copy()
    qvel_np[1] *= -0.7
    d.qvel.assign(qvel_np)

    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    _world_solver(m)
    mjw.forward(m, d)
    self.assertGreater(d.nefc.numpy()[0], 0)

    qacc = d.qacc.numpy()
    qfrc = d.qfrc_constraint.numpy()
    qpos_np = d.qpos.numpy()
    self.assertFalse(np.allclose(qacc[0], qacc[1]))
    for w in range(2):
      mjd.qpos[:] = qpos_np[w]
      mjd.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(qacc[w], mjd.qacc, atol=_TOLERANCE, rtol=1e-3)
      np.testing.assert_allclose(qfrc[w], mjd.qfrc_constraint, atol=_TOLERANCE, rtol=1e-3)

  @parameterized.parameters(1, 2)
  def test_newton_discrete_constrained_structural_multiblock(self, nworld):
    """Constrained DISCRETE Newton with structural tiles + efm_K and no-contact eff_solve_newton."""
    spheres = "".join(
      f'<body name="s{i}" pos="{0.6 + (i % 10) * 0.2:.2f} {(i // 10) * 0.2:.2f} {0.045 if i == 0 else 0.4}">'
      f'<freejoint/><geom size="0.05" mass="0.2" contype="{1 if i == 0 else 0}" '
      f'conaffinity="{1 if i == 0 else 0}"/><site name="site{i}"/></body>'
      for i in range(46)
    )
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="Newton" jacobian="sparse" timestep="0.005"
                iterations="20" tolerance="1e-10">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" solimp="0.9 0.95 0.001" solref="0.02 1"/>
          <flexcomp name="sheet" type="grid" count="9 9 1" spacing="0.05 0.05 0.05"
                    pos="0 0 0.25" dim="2" mass="0.5">
            <contact selfcollide="none"/>
            <elasticity young="1e4" poisson="0.3" thickness="0.005" elastic2d="stretch"/>
          </flexcomp>
          {spheres}
        </worldbody>
        <equality>
          <connect site1="site0" site2="site45"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
      qvel_noise=0.1,
      nconmax=256,
      njmax=512,
    )
    self.assertGreater(m.nv, types.CHOLESKY_LARGE_DIM)
    self.assertEqual(m.M_tile_size, types.TILE_SIZE_CHOLESKY_LARGE)
    self.assertTrue(m.M_tile_has_efmK)
    # Exercises the non-contact 2D flex branch of use_eff_solve_newton
    self.assertTrue(solver.use_eff_solve_newton(m, d))
    ctx = solver.create_solver_context(m, d)
    self.assertIsNone(ctx.h_tile_nz)
    self.assertIsNotNone(ctx.h_col_list)

    qvel_np = d.qvel.numpy().copy()
    if nworld == 2:
      qvel_np[1] *= -1.3
      d.qvel.assign(qvel_np)

    d.qacc.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    mjw.forward(m, d)
    self.assertGreater(d.nefc.numpy()[0], 0)

    qpos_np = d.qpos.numpy()
    qacc = d.qacc.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qfrc = d.qfrc_constraint.numpy()
    for w in range(nworld):
      mjd.qpos[:] = qpos_np[w]
      mjd.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(qacc_smooth[w], mjd.qacc_smooth, atol=_TOLERANCE, rtol=1e-3)
      np.testing.assert_allclose(qacc[w], mjd.qacc, atol=_TOLERANCE, rtol=1e-3)
      np.testing.assert_allclose(qfrc[w], mjd.qfrc_constraint, atol=_TOLERANCE, rtol=1e-3)

    ctx.done.zero_()
    ctx.efm_con = None
    solver._update_gradient(m, d, ctx)
    self.assertTrue(np.all(np.isfinite(ctx.search.numpy())))

  def test_newton_sparse_tiles_multiblock_incremental_skip(self):
    """Multi-block Cholesky handles separate hfactor with skip_unchanged and skip_noflip."""
    bodies = self._free_spheres_xml(86, cols=10, spacing=0.25, low_ids=(0, 40))
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option cone="pyramidal" jacobian="sparse" timestep="0.005">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          {bodies}
        </worldbody>
        <equality><connect site1="s0" site2="s85"/></equality>
      </mujoco>
      """,
      nworld=2,
      qvel_noise=0.3,
      nconmax=32,
      njmax=128,
    )
    _world_solver(m)
    mjw.forward(m, d)
    ctx = solver.create_solver_context(m, d, inplace_cholesky=False)
    self.assertNotEqual(ctx.hfactor.ptr, ctx.h.ptr)
    self.assertIsNotNone(ctx.h_col_list)

    # Initial factorization populates h, hfactor, and symbolic masks
    ctx.done.zero_()
    solver._update_gradient(m, d, ctx)
    h_ref = ctx.h.numpy().copy()
    # Symmetrize upper triangle of h_ref for exact NumPy reference solves
    h_sym = [np.triu(h_ref[w, : m.nv, : m.nv]) + np.triu(h_ref[w, : m.nv, : m.nv], 1).T for w in range(2)]

    # Test skip_unchanged=True, skip_noflip=False: poison world 0's h so it must reuse hfactor
    rng = np.random.default_rng(0)
    new_grad_nv = rng.standard_normal((2, m.nv)).astype(np.float32)
    new_grad = np.zeros(ctx.grad.shape, dtype=np.float32)
    new_grad[:, : m.nv] = new_grad_nv
    h_poison = h_ref.copy()
    h_poison[0] = np.nan
    ctx.h.assign(h_poison)
    ctx.grad.assign(new_grad)
    ctx.quad_changed_count.assign(np.array([0, 1], dtype=np.int32))
    ctx.state_changed_count.assign(np.array([1, 1], dtype=np.int32))
    ctx.search.fill_(wp.inf)
    solver._cholesky_factorize_solve(m, d, ctx, skip_unchanged=True, skip_noflip=False)

    search_np = ctx.search.numpy()
    sdot_np = ctx.search_dot.numpy()
    ndec_np = ctx.newton_decrement.numpy()
    for w in range(2):
      expected = np.linalg.solve(h_sym[w], -new_grad_nv[w])
      np.testing.assert_allclose(search_np[w], expected, atol=1e-3, rtol=1e-3)
      np.testing.assert_allclose(sdot_np[w], float(expected @ expected), atol=1e-3, rtol=1e-3)
      np.testing.assert_allclose(ndec_np[w], -float(expected @ new_grad_nv[w]), atol=1e-3, rtol=1e-3)

    # Test skip_unchanged=True, skip_noflip=True: world 0 has state_changed=0 and stays untouched
    sentinel = 987.5
    ctx.search.fill_(sentinel)
    ctx.quad_changed_count.assign(np.array([0, 1], dtype=np.int32))
    ctx.state_changed_count.assign(np.array([0, 1], dtype=np.int32))
    solver._cholesky_factorize_solve(m, d, ctx, skip_unchanged=True, skip_noflip=True)
    search_noflip = ctx.search.numpy()
    np.testing.assert_array_equal(search_noflip[0], sentinel)
    np.testing.assert_allclose(search_noflip[1], np.linalg.solve(h_sym[1], -new_grad_nv[1]), atol=1e-3, rtol=1e-3)

  def test_newton_sparse_tiles_multiblock_shared_threadblocks(self):
    """One threadblock taking a whole panel solves like one threadblock per tile."""
    bodies = self._free_spheres_xml(86, cols=10, spacing=0.25, low_ids=(0, 40))
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option jacobian="sparse" timestep="0.005">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          {bodies}
        </worldbody>
        <equality>
          <connect site1="s0" site2="s85"/>
          <connect site1="s20" site2="s85"/>
          <connect site1="s40" site2="s85"/>
        </equality>
      </mujoco>
      """,
      nworld=2,
      qvel_noise=0.3,
      nconmax=32,
      njmax=128,
    )
    _world_solver(m)
    mjw.forward(m, d)
    ctx = solver.create_solver_context(m, d)
    ctx.done.zero_()
    solver._update_gradient(m, d, ctx)
    # some panel has more tiles than the threadblock that will share it with the chained one
    self.assertGreater(ctx.h_col_cnt.numpy().max(), 2)
    h = ctx.h.numpy()[:, : m.nv, : m.nv]
    grad = np.zeros(ctx.grad.shape, dtype=np.float32)
    grad[:, : m.nv] = np.random.default_rng(0).standard_normal((d.nworld, m.nv))
    ctx.grad.assign(grad)

    expected = [np.linalg.solve(np.triu(h[w]) + np.triu(h[w], 1).T, -grad[w, : m.nv]) for w in range(d.nworld)]
    for threadblocks in (solver._CHOLESKY_MULTIBLOCK_THREADBLOCKS, 2 * d.nworld, d.nworld):
      ctx.search.fill_(wp.inf)
      with mock.patch.object(solver, "_CHOLESKY_MULTIBLOCK_THREADBLOCKS", threadblocks):
        solver._cholesky_factorize_solve(m, d, ctx)
      search = ctx.search.numpy()
      for w in range(d.nworld):
        np.testing.assert_allclose(search[w], expected[w], atol=1e-3, rtol=1e-3)
      self.assertFalse(np.allclose(search[0], search[1]))

  def test_newton_full_tile_pattern_blocked_cholesky(self):
    """A single chain couples every tile through M, so no tile can be skipped."""
    nlink = 100
    chain = (
      "".join(
        f'<body pos="0 0 -0.1"><joint axis="0 1 0" range="-0.05 0.05" armature="1"/>'
        f'<geom type="capsule" size="0.01" fromto="0 0 0 0 0 -0.1" mass="0.1"/>'
        for _ in range(nlink)
      )
      + "</body>" * nlink
    )
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag warmstart="disable"/>
        </option>
        <worldbody>{chain}</worldbody>
      </mujoco>
      """,
      qpos_noise=0.1,
      nconmax=16,
      njmax=256,
    )
    self.assertGreater(m.nv, solver._SPARSE_BLOCK_CHOLESKY_DIM)
    self.assertTrue(m.M_tile_full)
    self.assertIsNone(solver.create_solver_context(m, d).h_col_mask)

    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    mujoco.mj_forward(mjm, mjd)
    self.assertGreater(mjd.nefc, 0)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, atol=1e-2, rtol=1e-3)

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    sleep=(False, True),
    field=("J", "D"),
  )
  def test_dense_newton_stale_efc_padding(self, cone, sleep, field):
    """Stale NaN in efc.J or efc.D padding rows >= nefc must not poison dense Newton."""
    mjm, mjd, m, d_ref = test_data.fixture(
      xml="""
        <mujoco>
          <option jacobian="dense"/>
          <worldbody>
            <geom type="plane" size="5 5 0.1"/>
            <body pos="0 0 0.09">
              <freejoint/>
              <geom size="0.1"/>
            </body>
          </worldbody>
        </mujoco>
      """,
      overrides={"opt.cone": cone, "opt.enableflags": mjw.EnableBit.SLEEP if sleep else 0},
    )
    d_tst = mjw.put_data(mjm, mjd)

    # Populate nefc and poison stale padding rows >= nefc.
    mjw.forward(m, d_tst)
    nefc = int(d_tst.nefc.numpy()[0])
    self.assertGreater(nefc, 0)
    self.assertLess(nefc, d_tst.efc.J.shape[1])
    if field == "J":
      J_np = d_tst.efc.J.numpy()
      J_np[:, nefc:, :] = np.nan
      d_tst.efc.J.assign(J_np)
    else:
      D_np = d_tst.efc.D.numpy()
      state_np = d_tst.efc.state.numpy()
      D_np[:, nefc:] = np.nan
      state_np[:, nefc:] = int(types.ConstraintState.QUADRATIC)
      d_tst.efc.D.assign(D_np)
      d_tst.efc.state.assign(state_np)

    mjw.step(m, d_ref)
    mjw.step(m, d_tst)
    np.testing.assert_allclose(d_tst.qacc.numpy(), d_ref.qacc.numpy(), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(d_tst.qvel.numpy(), d_ref.qvel.numpy(), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(d_tst.qpos.numpy(), d_ref.qpos.numpy(), atol=1e-6, rtol=1e-6)

  @parameterized.named_parameters(
    (
      "discrete_dense_pyramidal",
      mujoco.mjtIntegrator.mjINT_DISCRETE,
      mujoco.mjtJacobian.mjJAC_DENSE,
      ConeType.PYRAMIDAL,
      False,
    ),
    ("discrete_dense_elliptic", mujoco.mjtIntegrator.mjINT_DISCRETE, mujoco.mjtJacobian.mjJAC_DENSE, ConeType.ELLIPTIC, False),
    (
      "discrete_sparse_pyramidal",
      mujoco.mjtIntegrator.mjINT_DISCRETE,
      mujoco.mjtJacobian.mjJAC_SPARSE,
      ConeType.PYRAMIDAL,
      False,
    ),
    (
      "discrete_sparse_elliptic",
      mujoco.mjtIntegrator.mjINT_DISCRETE,
      mujoco.mjtJacobian.mjJAC_SPARSE,
      ConeType.ELLIPTIC,
      False,
    ),
    (
      "discrete_sparse_blocked_cholesky",
      mujoco.mjtIntegrator.mjINT_DISCRETE,
      mujoco.mjtJacobian.mjJAC_SPARSE,
      ConeType.PYRAMIDAL,
      True,
    ),
    ("euler_dense_pyramidal", mujoco.mjtIntegrator.mjINT_EULER, mujoco.mjtJacobian.mjJAC_DENSE, ConeType.PYRAMIDAL, False),
    ("euler_sparse_pyramidal", mujoco.mjtIntegrator.mjINT_EULER, mujoco.mjtJacobian.mjJAC_SPARSE, ConeType.PYRAMIDAL, False),
  )
  def test_sleep_asleep_M_nan(self, integrator, jacobian, cone, blocked_cholesky):
    """NaN in frozen M of asleep trees under sleep must not poison awake or asleep DOFs."""
    if blocked_cholesky:
      # 97 asleep DOFs (> _SPARSE_BLOCK_CHOLESKY_DIM, not a multiple of TILE_SIZE_JTDAJ_DENSE=16)
      # force an asleep DOF to share a diagonal tile with the awake ball on sparse-tile Cholesky.
      asleep_bodies = "\n".join(
        f'          <body name="p{i}" pos="{i * 0.5} 0 2">'
        f'<joint axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02"/></body>'
        for i in range(97)
      )
      mjm, mjd, m, _ = test_data.fixture(
        xml=f"""
          <mujoco>
            <option sleep_tolerance="1e-1">
              <flag sleep="enable"/>
            </option>
            <worldbody>
              <geom type="plane" size="50 50 0.1"/>
              {asleep_bodies}
              <body name="ball" pos="-2 0 0.09">
                <freejoint/>
                <geom size="0.1"/>
              </body>
            </worldbody>
          </mujoco>
        """,
        overrides={"opt.integrator": integrator, "opt.jacobian": jacobian, "opt.cone": cone},
      )
      self.assertGreater(m.nv, solver._SPARSE_BLOCK_CHOLESKY_DIM)
    else:
      mjm, mjd, m, _ = test_data.fixture(
        xml="""
          <mujoco>
            <option sleep_tolerance="1e-1">
              <flag sleep="enable"/>
            </option>
            <worldbody>
              <geom type="plane" size="5 5 0.1"/>
              <body name="pend" pos="0 0 2">
                <joint name="pj0" axis="0 1 0"/>
                <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05"/>
                <body pos="0 0 -0.5">
                  <joint name="pj1" axis="0 1 0"/>
                  <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05"/>
                </body>
              </body>
              <body name="ball" pos="2 0 0.09">
                <freejoint/>
                <geom size="0.1"/>
              </body>
            </worldbody>
            <tendon>
              <fixed name="t_sleep" stiffness="5.0" damping="1.0">
                <joint joint="pj0" coef="1.0"/>
                <joint joint="pj1" coef="-1.0"/>
              </fixed>
            </tendon>
          </mujoco>
        """,
        overrides={"opt.integrator": integrator, "opt.jacobian": jacobian, "opt.cone": cone},
      )

    awake_tree = mjm.ntree - 1
    asleep_dofs = [dof for dof in range(mjm.nv) if mjm.dof_treeid[dof] < awake_tree]
    awake_dofs = [dof for dof in range(mjm.nv) if mjm.dof_treeid[dof] == awake_tree]
    asleep_qpos = slice(0, len(asleep_dofs))
    awake_qpos = slice(len(asleep_dofs), mjm.nq)

    # Advance until sleeping trees are asleep while the contacting ball stays awake.
    for _ in range(100):
      mjd.qvel[awake_dofs] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
      mujoco.mj_step(mjm, mjd)
      if np.all(mjd.tree_asleep[:awake_tree] >= 0) and mjd.tree_asleep[awake_tree] < 0:
        break
    d_ref = mjw.put_data(mjm, mjd)
    d_tst = mjw.put_data(mjm, mjd)
    self.assertTrue(np.all(d_ref.tree_awake.numpy()[0, :awake_tree] == 0))
    self.assertEqual(int(d_ref.tree_awake.numpy()[0, awake_tree]), 1)

    qvel_asleep_init = d_tst.qvel.numpy()[:, asleep_dofs].copy()
    qpos_asleep_init = d_tst.qpos.numpy()[:, asleep_qpos].copy()

    # Poison frozen M entries belonging to asleep trees.
    M_np = d_tst.M.numpy()
    for dof in asleep_dofs:
      rowadr = int(mjm.M_rowadr[dof])
      rownnz = int(mjm.M_rownnz[dof])
      M_np[:, rowadr : rowadr + rownnz] = np.nan
    d_tst.M.assign(M_np)

    mjw.step(m, d_ref)
    mjw.step(m, d_tst)
    self.assertGreater(int(d_ref.nefc.numpy()[0]), 0)
    np.testing.assert_array_equal(d_tst.solver_niter.numpy(), d_ref.solver_niter.numpy())
    # Awake DOFs match reference.
    np.testing.assert_allclose(
      d_tst.qacc.numpy()[:, awake_dofs], d_ref.qacc.numpy()[:, awake_dofs], atol=1e-6, rtol=1e-6, equal_nan=False
    )
    np.testing.assert_allclose(
      d_tst.qvel.numpy()[:, awake_dofs], d_ref.qvel.numpy()[:, awake_dofs], atol=1e-6, rtol=1e-6, equal_nan=False
    )
    np.testing.assert_allclose(
      d_tst.qpos.numpy()[:, awake_qpos], d_ref.qpos.numpy()[:, awake_qpos], atol=1e-6, rtol=1e-6, equal_nan=False
    )
    # Asleep DOFs stay finite and unchanged.
    np.testing.assert_array_equal(d_tst.qacc.numpy()[:, asleep_dofs], np.zeros((d_tst.nworld, len(asleep_dofs))))
    np.testing.assert_array_equal(d_tst.efc.Ma.numpy()[:, asleep_dofs], np.zeros((d_tst.nworld, len(asleep_dofs))))
    np.testing.assert_array_equal(d_tst.qvel.numpy()[:, asleep_dofs], qvel_asleep_init)
    np.testing.assert_array_equal(d_tst.qpos.numpy()[:, asleep_qpos], qpos_asleep_init)


# TODO(team): remove once mujoco >= 4.1.1 is required.
_SKIP_PRIMALNOSLIP = absltest.skipIf(
  not util_pkg.check_version("mujoco>=4.1.1"),
  "Requires MuJoCo >= 4.1.1",
)


class ProximalSolverTest(parameterized.TestCase):
  """Tests for opt-in proximal primal NoSlip solver (EnableBit.PRIMALNOSLIP)."""

  @_SKIP_PRIMALNOSLIP
  @parameterized.product(
    case_name=("jnt_floss", "spatial_stiff", "tendon_floss", "contact_pyr", "contact_ell"),
    solver_type=(SolverType.NEWTON, SolverType.CG),
  )
  def test_proximal_discrete_coupled(self, case_name, solver_type):
    """Tests proximal primal NoSlip on discrete coupled reproducers vs C."""
    if case_name == "jnt_floss":
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" noslip_iterations="10" noslip_tolerance="1e-6">
            <flag energy="enable" primalnoslip="enable"/>
          </option>
          <worldbody>
            <body name="block">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
              <joint name="jz" type="slide" axis="0 0 1" frictionloss="2"/>
              <joint name="jx" type="slide" axis="1 0 0"/>
            </body>
          </worldbody>
          <tendon>
            <fixed damping="500">
              <joint joint="jz" coef="1"/>
              <joint joint="jx" coef="1"/>
            </fixed>
          </tendon>
        </mujoco>
        """,
        overrides={"opt.solver": solver_type},
      )
    elif case_name == "spatial_stiff":
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" noslip_iterations="10" noslip_tolerance="1e-6">
            <flag energy="enable" primalnoslip="enable"/>
          </option>
          <worldbody>
            <site name="anchor" pos="-1 0 -1"/>
            <body name="block">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
              <joint name="jz" type="slide" axis="0 0 1" frictionloss="3"/>
              <joint name="jx" type="slide" axis="1 0 0"/>
              <site name="attach"/>
            </body>
          </worldbody>
          <tendon>
            <spatial stiffness="80000" springlength="1.4142">
              <site site="anchor"/>
              <site site="attach"/>
            </spatial>
          </tendon>
        </mujoco>
        """,
        overrides={"opt.solver": solver_type},
      )
    elif case_name == "tendon_floss":
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" noslip_iterations="10" noslip_tolerance="1e-6">
            <flag energy="enable" primalnoslip="enable"/>
          </option>
          <worldbody>
            <body name="block">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
              <joint name="jz" type="slide" axis="0 0 1"/>
              <joint name="jx" type="slide" axis="1 0 0"/>
            </body>
          </worldbody>
          <tendon>
            <fixed name="t_fric" frictionloss="2">
              <joint joint="jz" coef="1"/>
            </fixed>
            <fixed name="t_couple" stiffness="40000" damping="500">
              <joint joint="jz" coef="1"/>
              <joint joint="jx" coef="1"/>
            </fixed>
          </tendon>
        </mujoco>
        """,
        overrides={"opt.solver": solver_type},
      )
    elif case_name == "contact_pyr":
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" cone="pyramidal" noslip_iterations="10" noslip_tolerance="1e-6">
            <flag energy="enable" primalnoslip="enable"/>
          </option>
          <worldbody>
            <frame euler="0 20 0">
              <geom type="plane" size="2 2 0.01" friction="0.8 0.8 0.01"/>
              <site name="anchor" pos="-1 -1 0.025"/>
              <body name="box" pos="0 0 0.025">
                <freejoint/>
                <geom type="box" size="0.05 0.05 0.025" mass="0.1" friction="0.8 0.8 0.01"/>
                <site name="attach"/>
              </body>
            </frame>
          </worldbody>
          <tendon>
            <spatial stiffness="20000" damping="40" springlength="1.4142">
              <site site="anchor"/>
              <site site="attach"/>
            </spatial>
          </tendon>
        </mujoco>
        """,
        overrides={"opt.solver": solver_type},
      )
    else:
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" cone="elliptic" noslip_iterations="10" noslip_tolerance="1e-6">
            <flag energy="enable" primalnoslip="enable"/>
          </option>
          <worldbody>
            <frame euler="0 20 0">
              <geom type="plane" size="2 2 0.01" friction="0.8 0.8 0.01"/>
              <site name="anchor" pos="-1 -1 0.025"/>
              <body name="box" pos="0 0 0.025">
                <freejoint/>
                <geom type="box" size="0.05 0.05 0.025" mass="0.1" friction="0.8 0.8 0.01"/>
                <site name="attach"/>
              </body>
            </frame>
          </worldbody>
          <tendon>
            <spatial stiffness="20000" damping="40" springlength="1.4142">
              <site site="anchor"/>
              <site site="attach"/>
            </spatial>
          </tendon>
        </mujoco>
        """,
        overrides={"opt.solver": solver_type},
      )
    mujoco.mj_forward(mjm, mjd)
    E0 = float(mjd.energy[0] + mjd.energy[1])
    q0 = mjd.qpos.copy()

    nstep = 50
    for _ in range(nstep):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)

    _assert_eq(d.qpos.numpy()[0], mjd.qpos, f"{case_name}.qpos", tol=5e-4)
    _assert_eq(d.qvel.numpy()[0], mjd.qvel, f"{case_name}.qvel", tol=2e-3)
    self.assertLess(np.abs(d.qpos.numpy()[0] - q0).max(), 5e-4)
    self.assertLess(np.abs(d.qvel.numpy()[0]).max(), 2e-3)
    dE = float((d.energy.numpy()[0, 0] + d.energy.numpy()[0, 1]) - E0)
    self.assertLessEqual(dE, 1e-4)

  @_SKIP_PRIMALNOSLIP
  def test_proximal_cone_edge(self):
    """Tests proximal primal NoSlip holding just inside the elliptic friction cone edge."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="Newton"
                cone="elliptic" impratio="1"
                noslip_iterations="10" noslip_tolerance="1e-6">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="50 50 0.1" friction="0.501 0.501 0.01"/>
          <body pos="0 0 0.0499">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1.0" friction="0.501 0.501 0.01"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    for _ in range(60):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)

    mjm.opt.gravity[0] = 4.905
    m.opt.gravity.assign(np.array([[4.905, 0.0, -9.81]], dtype=np.float32))
    x_mid = None
    for s in range(100):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)
      if s == 49:
        x_mid = float(d.qpos.numpy()[0, 0])

    self.assertLess(abs(float(d.qpos.numpy()[0, 0]) - x_mid), 5e-4)
    self.assertLess(abs(float(d.qvel.numpy()[0, 0])), 5e-3)
    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "cone_edge.qpos", tol=5e-4)

  @_SKIP_PRIMALNOSLIP
  @parameterized.product(
    solver_type=(SolverType.NEWTON, SolverType.CG),
    cone=(ConeType.ELLIPTIC, ConeType.PYRAMIDAL),
  )
  def test_proximal_sliding_consistency(self, solver_type, cone):
    """Sliding contacts match C (with islands) and elliptic normal force is impratio-invariant."""
    # 2-island sliding + sticking scene: Warp matches C (default islands ON).
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" impratio="1" tolerance="1e-6"
                noslip_iterations="10" noslip_tolerance="1e-6">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="20 20 0.1" friction="0.4 0.1 0.01"/>
          <body pos="-3 0 0.199">
            <freejoint/>
            <geom size="0.2" mass="1.0" friction="0.4 0.1 0.01"/>
          </body>
          <body pos="0 0 0.049">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1.0" friction="0.8 0.1 0.01"/>
            <site name="s0"/>
          </body>
          <body pos="0.3 0 0.049">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1.0" friction="0.8 0.1 0.01"/>
            <site name="s1"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="20" damping="2" springlength="0.25">
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      overrides={"opt.solver": solver_type, "opt.cone": cone},
    )
    qvel0 = np.zeros((1, mjm.nv), dtype=np.float32)
    qvel0[0, 0] = 10.0
    qvel0[0, 1] = 7.0
    xfrc0 = np.zeros((1, mjm.nbody, 6), dtype=np.float32)
    xfrc0[0, 2, 0] = 2.0
    d.qvel.assign(qvel0)
    d.xfrc_applied.assign(xfrc0)
    mjw.forward(m, d)

    mjd.qvel[:2] = [10.0, 7.0]
    mjd.xfrc_applied[2, 0] = 2.0
    mujoco.mj_forward(mjm, mjd)

    tol = 5e-3 if solver_type == SolverType.CG else 1e-3
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "sliding_2isl.qacc", tol=tol)

    if cone == ConeType.ELLIPTIC:
      fns = []
      for ir in (0.1, 1.0, 10.0, 100.0):
        _, _, ms, ds = test_data.fixture(
          xml=f"""
          <mujoco>
            <option timestep="0.005" integrator="discrete" impratio="{ir}" tolerance="1e-6"
                    noslip_iterations="10" noslip_tolerance="1e-6">
              <flag primalnoslip="enable"/>
            </option>
            <worldbody>
              <geom type="plane" size="50 50 0.1" friction="0.4 0.4 0.001"/>
              <body pos="0 0 0.199">
                <freejoint/>
                <geom size="0.2" mass="1.0" friction="0.4 0.4 0.001"/>
              </body>
            </worldbody>
          </mujoco>
          """,
          overrides={"opt.solver": solver_type, "opt.cone": cone},
        )
        qv = np.zeros((1, 6), dtype=np.float32)
        qv[0, 0] = 10.0
        qv[0, 1] = 7.0
        ds.qvel.assign(qv)
        mjw.forward(ms, ds)
        fns.append(float(ds.efc.force.numpy()[0, 0]))
      self.assertLess(max(fns) - min(fns), 5e-2)

  @_SKIP_PRIMALNOSLIP
  @parameterized.product(
    solver_type=(SolverType.NEWTON, SolverType.CG),
    use_discrete=(False, True),
    cap=(0, 1, 2, 5, 10, 20),
  )
  def test_proximal_iteration_cap_and_consistency(self, solver_type, use_discrete, cap):
    """opt.iterations strictly caps inner iterations and preserves qfrc_constraint == J^T * f."""
    integ = mujoco.mjtIntegrator.mjINT_DISCRETE if use_discrete else mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" cone="elliptic" impratio="1"
                noslip_iterations="10" noslip_tolerance="1e-6">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.6 0.1 0.01"/>
          <body pos="0 0 0.049">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1"/>
            <site name="s0" pos="0 0 0.05"/>
          </body>
          <body pos="0 0 0.148">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="0.8"/>
            <site name="s1"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="200" damping="10" frictionloss="2">
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      overrides={"opt.integrator": integ, "opt.solver": solver_type, "opt.iterations": cap},
    )
    xfrc = np.zeros_like(d.xfrc_applied.numpy())
    xfrc[0, 1, 0] = 4.0
    qvel = np.zeros_like(d.qvel.numpy())
    qvel[0, 0] = 0.2
    qvel[0, 6] = -0.3
    qws0 = d.qacc_warmstart.numpy().copy()
    d.xfrc_applied.assign(xfrc)
    d.qvel.assign(qvel)
    mjw.forward(m, d)

    mjd.xfrc_applied[1, 0] = 4.0
    mjd.qvel[0] = 0.2
    mjd.qvel[6] = -0.3
    mujoco.mj_forward(mjm, mjd)

    niter = int(d.solver_niter.numpy()[0])
    self.assertLessEqual(niter, cap)
    nefc = int(d.nefc.numpy()[0])
    self.assertEqual(nefc, mjd.nefc)

    # qfrc_constraint == J^T * efc_force
    aref_prox = d.efc.aref.numpy()[0, :nefc].copy()
    J = d.efc.J.numpy()[0, :nefc, : mjm.nv]
    f = d.efc.force.numpy()[0, :nefc]
    jtf = J.T @ f
    self.assertTrue(np.all(np.isfinite(d.qacc.numpy()[0])))
    _assert_eq(d.qfrc_constraint.numpy()[0], jtf, "qfrc_constraint == J^T*f", tol=1e-4)

    # efc_aref untouched vs noslip_iterations=0
    m0 = dataclasses.replace(m, opt=dataclasses.replace(m.opt, noslip_iterations=0))
    d.xfrc_applied.assign(xfrc)
    d.qvel.assign(qvel)
    d.qacc_warmstart.assign(qws0)
    mjw.forward(m0, d)
    np.testing.assert_allclose(aref_prox, d.efc.aref.numpy()[0, :nefc], atol=1e-6)

  @_SKIP_PRIMALNOSLIP
  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    integ=(mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtIntegrator.mjINT_DISCRETE),
  )
  def test_proximal_sleep_dense_and_sparse(self, cone, jacobian, integ):
    """Tests proximal solver with sleep (implicitfast and discrete), dense, and sparse vs C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.004" tolerance="1e-6" noslip_iterations="5" noslip_tolerance="1e-6" sleep_tolerance="0.1">
          <flag sleep="enable" primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.6 0.1 0.01"/>
          <body pos="-2 0 0.0499">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="0.2"/>
          </body>
          <body pos="0 0 0.0499">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="0.2"/>
            <site name="s0"/>
          </body>
          <body pos="0.3 0 0.0499">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="0.2"/>
            <site name="s1"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="1000" damping="10" springlength="0.25">
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
        </tendon>
        <keyframe>
          <key qvel="0 0 0 0 0 0 0.5 0 0 0 0 0 -0.5 0 0 0 0 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.solver": SolverType.NEWTON, "opt.cone": cone, "opt.jacobian": jacobian, "opt.integrator": integ},
    )
    qws0 = d.qacc_warmstart.numpy().copy()
    mjw.forward(m, d)
    mujoco.mj_forward(mjm, mjd)
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "sleep.step0.qacc", tol=2e-4)

    mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    d.qacc_warmstart.assign(qws0)
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(30):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    np.testing.assert_array_equal(d.tree_awake.numpy()[0], mjd.tree_awake)
    self.assertEqual(int(d.tree_awake.numpy()[0, 0]), 0)
    self.assertEqual(int(d.tree_awake.numpy()[0, 1]), 1)
    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "sleep.qpos", tol=1.5e-3)

  @_SKIP_PRIMALNOSLIP
  @parameterized.product(cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC), nbody=(10, 20))
  def test_proximal_sleep_large_nv(self, cone, nbody):
    """Tests proximal solves of models above H_ONE_TILE_MAX DOFs in a mixed sleep batch."""
    resting = "".join(
      f'<body pos="{0.3 * (i % 6) - 0.75} {0.4 + 0.3 * (i // 6)} 0.0499"><freejoint/>'
      '<geom type="box" size="0.05 0.05 0.05" mass="0.2"/></body>'
      for i in range(nbody - 2)
    )
    mjm = mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <option timestep="0.004" iterations="20" tolerance="1e-6"
                noslip_iterations="5" noslip_tolerance="1e-6" sleep_tolerance="0.1">
          <flag sleep="enable" primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.6 0.1 0.01"/>
          <body pos="0 0 0.0499">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="0.2"/>
            <site name="s0"/>
          </body>
          <body pos="0.3 0 0.0499">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="0.2"/>
            <site name="s1"/>
          </body>
          {resting}
        </worldbody>
        <tendon>
          <spatial stiffness="1000" damping="10" springlength="0.25">
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
        </tendon>
      </mujoco>
    """)
    mjm.opt.cone = cone
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE if nbody == 10 else mujoco.mjtJacobian.mjJAC_SPARSE
    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m = mjw.put_model(mjm)
    m.opt.deterministic = types.DeterminismType.ALL

    # world 0: every box pushed above static friction stays awake; world 1: the resting boxes sleep
    mjds = []
    for push in (True, False):
      mjd = mujoco.MjData(mjm)
      mjd.qvel[0], mjd.qvel[6] = 0.5, -0.5
      if push:
        mjd.xfrc_applied[1:, 0] = 1.4
      mjds.append(mjd)

    nsteps = 30
    create_ctx = solver.create_solver_context

    def run(worlds, poison):
      d = mjw.make_data(mjm, nworld=len(worlds), nconmax=8 * nbody, njmax=48 * nbody)

      def reset():
        for name in ("qpos", "qvel", "xfrc_applied"):
          arr = getattr(d, name)
          arr.assign(np.stack([getattr(mjds[w], name) for w in worlds]).astype(arr.numpy().dtype))
        d.qacc_warmstart.zero_()

      def poisoned_ctx(*args, **kwargs):
        # factor tiles the solve does not write must never be read
        ctx = create_ctx(*args, **kwargs)
        if poison and ctx.hfactor.shape[1] and ctx.hfactor.ptr != ctx.h.ptr:
          ctx.hfactor.fill_(float("nan"))
        return ctx

      reset()
      with mock.patch.object(solver, "create_solver_context", side_effect=poisoned_ctx):
        mjw.forward(m, d)
        with wp.ScopedCapture() as capture:
          mjw.step(m, d)
      reset()
      for _ in range(nsteps):
        wp.capture_launch(capture.graph)
      return d

    # Comparing the poisoned 2-world rollout bitwise against unpoisoned 1-world runs checks both
    # NaN-poison safety of unwritten factor tiles and 2-world batch isolation.
    d = run((0, 1), poison=True)
    for w in (0, 1):
      d1 = run((w,), poison=False)
      np.testing.assert_array_equal(d.qpos.numpy()[w], d1.qpos.numpy()[0])
      np.testing.assert_array_equal(d.qacc.numpy()[w], d1.qacc.numpy()[0])

    for _ in range(nsteps):
      mujoco.mj_step(mjm, mjds[1])
    awake = d.tree_awake.numpy()
    self.assertEqual(int(awake[0].sum()), mjm.ntree)
    np.testing.assert_array_equal(awake[1], mjds[1].tree_awake)
    self.assertGreater(int(d.nefc.numpy()[1]), 0)
    self.assertTrue(np.all(np.isfinite(d.qacc.numpy())))
    _assert_eq(d.qpos.numpy()[1], mjds[1].qpos, "sleep_large_nv.qpos", tol=1.5e-3)

  @_SKIP_PRIMALNOSLIP
  def test_proximal_sleep_linear_flip(self):
    """Tests a proximal sleep solve whose first iteration flips rows between linear states."""
    resting = "".join(
      f'<body pos="{0.4 * (i % 5) - 0.8} {0.5 + 0.4 * (i // 5)} 0.0499"><freejoint/>'
      '<geom type="box" size="0.05 0.05 0.05" mass="0.2"/></body>'
      for i in range(9)
    )
    mjm = mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <option timestep="0.004" tolerance="1e-8" noslip_iterations="5" noslip_tolerance="1e-8" sleep_tolerance="0.1">
          <flag sleep="enable" primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.6 0.1 0.01"/>
          <body pos="0 -0.5 0.5">
            <joint type="slide" axis="1 0 0" frictionloss="1.0" damping="0.1"/>
            <geom type="sphere" size="0.05" mass="0.5"/>
            <body pos="0.2 0 0">
              <joint type="hinge" axis="0 1 0" frictionloss="0.5" damping="0.05"/>
              <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.3"/>
            </body>
          </body>
          {resting}
        </worldbody>
      </mujoco>
    """)
    mjm.opt.cone = ConeType.PYRAMIDAL
    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m = mjw.put_model(mjm)
    m.opt.deterministic = types.DeterminismType.ALL
    # Settle the boxes to sleep in MuJoCo C; then wake the 2-dof tree with both frictionloss rows
    # warmstarted at one linear side and pushed to the other before any quadratic refactorization.
    mjd = mujoco.MjData(mjm)
    mujoco.mj_step(mjm, mjd, 25)
    d = mjw.put_data(mjm, mjd, nconmax=120, njmax=640)
    qpos = d.qpos.numpy().copy()
    tree_asleep = d.tree_asleep.numpy().copy()
    qvel = np.zeros_like(d.qvel.numpy())
    qvel[0, 0] = -0.5
    xfrc = np.zeros_like(d.xfrc_applied.numpy())
    xfrc[0, 1, 0] = -10.0
    qacc_warmstart = np.zeros_like(d.qacc_warmstart.numpy())
    qacc_warmstart[0, :2] = 100.0

    create_ctx = solver.create_solver_context

    def run(poison):
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      d.tree_asleep.assign(tree_asleep)
      d.xfrc_applied.assign(xfrc)
      d.qacc_warmstart.assign(qacc_warmstart)

      def poisoned_ctx(*args, **kwargs):
        ctx = create_ctx(*args, **kwargs)
        if poison is not None and ctx.hfactor.shape[1] and ctx.hfactor.ptr != ctx.h.ptr:
          ctx.hfactor.fill_(poison)
        return ctx

      with mock.patch.object(solver, "create_solver_context", side_effect=poisoned_ctx):
        mjw.forward(m, d)
      return d.qacc.numpy().copy()

    qacc = run(None)
    self.assertTrue(np.all(np.isfinite(qacc)))
    for poison in (float("nan"), 0.5, 1.0e-20):
      np.testing.assert_array_equal(run(poison), qacc)

  @_SKIP_PRIMALNOSLIP
  @parameterized.parameters(SolverType.NEWTON, SolverType.CG)
  def test_proximal_discrete_flex(self, solver_type):
    """Tests proximal primal NoSlip with flex + discrete + elliptic vs C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" cone="elliptic" noslip_iterations="2" noslip_tolerance="1e-6">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 0.1"/>
          <flexcomp name="box" type="grid" count="3 3 3" spacing="0.08 0.08 0.08"
                    dim="3" radius="0.01" mass="0.2" pos="0 0 0.12">
            <elasticity young="5e3" poisson="0.2"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver_type},
    )
    for _ in range(10):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)
    self.assertTrue(np.all(np.isfinite(d.qacc.numpy()[0])))
    tol = 5e-3 if solver_type == SolverType.CG else 1e-3
    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "flex.qpos", tol=tol)

  @_SKIP_PRIMALNOSLIP
  @parameterized.parameters(SolverType.CG, SolverType.NEWTON)
  def test_proximal_zero_step_force_balance(self, solver_type):
    """Shifted pass with zero inner iterations reverts shift cleanly and preserves force balance."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast" gravity="0 0 0"
                noslip_iterations="8" noslip_tolerance="0">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <body>
            <joint name="j0" frictionloss="20"
                   solimpfriction="0.9 0.9 0.001 0.5 2"/>
            <geom type="capsule" fromto="0 0 0 2 0 0" size="0.05" mass="100"/>
            <body pos="2 0 0">
              <joint name="j1"/>
              <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.01"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver_type},
    )
    qfrc_app = np.zeros_like(d.qfrc_applied.numpy())
    qfrc_app[0, 0] = 10.0
    d.qfrc_applied.assign(qfrc_app)
    mjw.forward(m, d)

    mjd.qfrc_applied[0] = 10.0
    mujoco.mj_forward(mjm, mjd)

    self.assertEqual(int(d.nefc.numpy()[0]), 1)
    Ma = d.efc.Ma.numpy()[0]
    qfrc_s = d.qfrc_smooth.numpy()[0]
    qfrc_c = d.qfrc_constraint.numpy()[0]
    bal = Ma - qfrc_s - qfrc_c
    self.assertLess(np.abs(bal).max(), 1e-2)
    self.assertLessEqual(abs(float(d.efc.force.numpy()[0, 0])), 10.001)
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "zero_step.qacc", tol=1e-3)

  @_SKIP_PRIMALNOSLIP
  @parameterized.product(
    solver_type=(SolverType.NEWTON, SolverType.CG),
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
  )
  def test_proximal_mixed_batch_independence(self, solver_type, cone):
    """Per-world convergence and shift state stay isolated across heterogeneous worlds."""
    nworld = 4
    det = types.DeterminismType.ALL
    _, _, m, d_batch = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" noslip_iterations="8" noslip_tolerance="1e-6" impratio="1">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.6 0.1 0.01"/>
          <body pos="0 0 0.049">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1" friction="0.6 0.1 0.01"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver_type, "opt.cone": cone, "opt.deterministic": det},
      nworld=nworld,
    )
    # World 0: already equilibrium/resting; World 1: free fall (nefc=0);
    # World 2: pure sliding; World 3: sticking with lateral force.
    qpos_b = d_batch.qpos.numpy().copy()
    qvel_b = d_batch.qvel.numpy().copy()
    xfrc_b = d_batch.xfrc_applied.numpy().copy()
    qpos_b[1, 2] = 2.0
    qvel_b[2, 0] = 8.0
    qvel_b[2, 1] = -3.0
    xfrc_b[3, 1, 0] = 3.0
    d_batch.qpos.assign(qpos_b)
    d_batch.qvel.assign(qvel_b)
    d_batch.xfrc_applied.assign(xfrc_b)

    with wp.ScopedCapture() as capture:
      mjw.forward(m, d_batch)
    wp.capture_launch(capture.graph)

    _, _, m1, d1 = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" noslip_iterations="8" noslip_tolerance="1e-6" impratio="1">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.6 0.1 0.01"/>
          <body pos="0 0 0.049">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1" friction="0.6 0.1 0.01"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver_type, "opt.cone": cone, "opt.deterministic": det},
      nworld=1,
    )
    qws0 = d1.qacc_warmstart.numpy().copy()
    for w in range(nworld):
      d1.qpos.assign(qpos_b[w : w + 1])
      d1.qvel.assign(qvel_b[w : w + 1])
      d1.xfrc_applied.assign(xfrc_b[w : w + 1])
      d1.qacc_warmstart.assign(qws0)
      mjw.forward(m1, d1)

      _assert_eq(d_batch.qacc.numpy()[w], d1.qacc.numpy()[0], f"batch_w{w}.qacc", tol=1e-6)
      _assert_eq(d_batch.qfrc_constraint.numpy()[w], d1.qfrc_constraint.numpy()[0], f"batch_w{w}.qfrc_c", tol=1e-6)
      nefc = int(d_batch.nefc.numpy()[w])
      self.assertEqual(nefc, int(d1.nefc.numpy()[0]))
      _assert_eq(d_batch.efc.force.numpy()[w, :nefc], d1.efc.force.numpy()[0, :nefc], f"batch_w{w}.efc_force", tol=1e-6)

  @_SKIP_PRIMALNOSLIP
  @parameterized.product(
    condim=(4, 6),
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    solver_type=(SolverType.NEWTON, SolverType.CG),
  )
  def test_proximal_condim46(self, condim, cone, solver_type):
    """Tests proximal primal NoSlip on condim 4 and 6 contacts vs C."""
    xml = f"""
    <mujoco>
      <option timestep="0.002" integrator="discrete" iterations="200" tolerance="1e-6"
              noslip_iterations="10" noslip_tolerance="0">
        <flag primalnoslip="enable"/>
      </option>
      <worldbody>
        <geom type="plane" size="5 5 0.1" condim="{condim}" friction="0.6 0.1 0.02"/>
        <body pos="0 0 0.1">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="1" condim="{condim}" friction="0.6 0.1 0.02"/>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, overrides={"opt.cone": cone, "opt.solver": solver_type})

    def run_warp(model_w):
      dw = mjw.make_data(mjm)
      for _ in range(5):
        mjw.step(model_w, dw)
      dw.qvel.zero_()
      dw.qacc_warmstart.zero_()
      xfrc = np.zeros_like(dw.xfrc_applied.numpy())
      xfrc[0, 1] = [0.2, 0.15, 0.0, 0.0, 0.0, 0.1]
      dw.xfrc_applied.assign(xfrc)
      for _ in range(5):
        mjw.step(model_w, dw)
      return dw

    m_soft = dataclasses.replace(m, opt=dataclasses.replace(m.opt, noslip_iterations=0))
    d_soft = run_warp(m_soft)
    d_prox = run_warp(m)

    for _ in range(5):
      mujoco.mj_step(mjm, mjd)
    mjd.qvel[:] = 0.0
    mjd.qacc_warmstart[:] = 0.0
    mjd.xfrc_applied[1] = [0.2, 0.15, 0.0, 0.0, 0.0, 0.1]
    for _ in range(5):
      mujoco.mj_step(mjm, mjd)

    expected_rows = condim if cone == ConeType.ELLIPTIC else 2 * (condim - 1)
    nefc = int(d_prox.nefc.numpy()[0])
    self.assertEqual(nefc, expected_rows)
    self.assertEqual(nefc, mjd.nefc)

    v_soft = d_soft.qvel.numpy()[0]
    v_prox = d_prox.qvel.numpy()[0]
    r = 0.1
    tan_soft = np.hypot(v_soft[0] - r * v_soft[4], v_soft[1] + r * v_soft[3])
    tan_prox = np.hypot(v_prox[0] - r * v_prox[4], v_prox[1] + r * v_prox[3])
    self.assertLess(tan_prox, 0.1 * tan_soft)
    self.assertLess(abs(float(v_prox[5])), 0.5 * abs(float(v_soft[5])))
    if condim == 6:
      roll_soft = np.hypot(v_soft[3], v_soft[4])
      roll_prox = np.hypot(v_prox[3], v_prox[4])
      self.assertLess(roll_prox, 0.7 * roll_soft)

    _assert_eq(d_prox.qpos.numpy()[0], mjd.qpos, "condim46.qpos", tol=5e-4)
    _assert_eq(v_prox, mjd.qvel, "condim46.qvel", tol=1e-3)
    _assert_eq(d_prox.efc.force.numpy()[0, :nefc], mjd.efc_force, "condim46.efc_force", tol=5e-3)

  @_SKIP_PRIMALNOSLIP
  @parameterized.product(
    solver_type=(SolverType.NEWTON, SolverType.CG),
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    nbody=(9, 18),
  )
  def test_proximal_large_nv(self, solver_type, cone, nbody):
    """Exercises blocked-dense (32 < nv <= 96) and sparse-tile (> 96) Newton Cholesky paths."""
    bodies = "".join(
      f'<body name="b{i}" pos="{i * 0.15} 0 {0.049 if i < 4 else 0.5}"><freejoint/>'
      f'<geom type="box" size="0.04 0.04 0.05" mass="0.5" friction="0.6 0.2 0.01"/></body>'
      for i in range(nbody)
    )
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.004" tolerance="1e-6" noslip_iterations="4" noslip_tolerance="1e-6" impratio="2">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.6 0.2 0.01"/>
          {bodies}
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver_type, "opt.cone": cone, "opt.integrator": mujoco.mjtIntegrator.mjINT_DISCRETE},
      nconmax=32,
      njmax=128,
    )
    if nbody == 9:
      self.assertGreater(m.nv, types.H_ONE_TILE_MAX)
      self.assertLessEqual(m.nv, solver._SPARSE_BLOCK_CHOLESKY_DIM)
    else:
      self.assertGreater(m.nv, solver._SPARSE_BLOCK_CHOLESKY_DIM)
    xfrc = np.zeros_like(d.xfrc_applied.numpy())
    xfrc[0, 1:5, 0] = 1.5
    d.xfrc_applied.assign(xfrc)
    mjw.forward(m, d)

    mjd.xfrc_applied[1:5, 0] = 1.5
    mujoco.mj_forward(mjm, mjd)
    # float32 CG has ~1.5% variance vs float64 C on stiff pyramidal contacts even without proximal
    tol = 2e-2 if solver_type == SolverType.CG else 1.5e-3
    _assert_eq(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, "large_nv.qfrc_c", tol=tol)
    qa = d.qacc.numpy()[0]
    dt = mjm.opt.timestep
    for b in range(4):
      self.assertLess(abs((float(qa[6 * b]) - 0.05 * float(qa[6 * b + 4])) * dt), 1e-5)
    if solver_type == SolverType.NEWTON and cone == ConeType.PYRAMIDAL:
      # Back corners sit on the pyramidal facet (f3 == 0), so Warp without predictor exits early
      # with smaller contact slip than C; at noslip_tolerance=0 both reach the same fixed point.
      mjm0, mjd0, m0, d0 = test_data.fixture(
        xml=f"""
        <mujoco>
          <option timestep="0.004" tolerance="1e-6" noslip_iterations="20" noslip_tolerance="0"
                  impratio="2" solver="Newton" cone="pyramidal" integrator="discrete">
            <flag primalnoslip="enable"/>
          </option>
          <worldbody>
            <geom type="plane" size="5 5 0.1" friction="0.6 0.2 0.01"/>
            {bodies}
          </worldbody>
        </mujoco>
        """,
        nconmax=32,
        njmax=128,
      )
      mjd0.xfrc_applied[1:5, 0] = 1.5
      mujoco.mj_forward(mjm0, mjd0)
      d0.xfrc_applied.assign(xfrc)
      mjw.forward(m0, d0)
      _assert_eq(d0.qacc.numpy()[0], mjd0.qacc, "large_nv.noslip_tol0.qacc", tol=1e-4)
    else:
      _assert_eq(qa, mjd.qacc, "large_nv.qacc", tol=tol)

  @_SKIP_PRIMALNOSLIP
  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    noslip_iterations=(1, 2, 5),
    iterations=(2, 100),
  )
  def test_proximal_repro_cap2_newton(self, jacobian, noslip_iterations, iterations):
    """Post-shift Newton solve keeps qfrc_constraint == J^T f, honors iter cap, and matches C."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.005" integrator="implicitfast" solver="Newton" cone="pyramidal"
                tolerance="1e-6" iterations="{iterations}" noslip_iterations="{noslip_iterations}" noslip_tolerance="1e-6">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <body>
            <joint name="j0" type="slide" axis="1 0 0" frictionloss="5.0" solimpfriction="0.8 0.8 0.001 0.5 2"/>
            <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.jacobian": jacobian},
    )
    d.qfrc_applied.assign(np.array([[4.8]], dtype=np.float32))
    mjd.qfrc_applied[0] = 4.8
    mjw.forward(m, d)
    mujoco.mj_forward(mjm, mjd)

    nefc = int(d.nefc.numpy()[0])
    self.assertGreater(nefc, 0)
    if m.is_sparse:
      J = np.zeros((nefc, m.nv), dtype=np.float64)
      rownnz = d.efc.J_rownnz.numpy()[0]
      rowadr = d.efc.J_rowadr.numpy()[0]
      colind = d.efc.J_colind.numpy()[0, 0]
      jval = d.efc.J.numpy()[0, 0]
      for r in range(nefc):
        adr = int(rowadr[r])
        for k in range(int(rownnz[r])):
          J[r, int(colind[adr + k])] = float(jval[adr + k])
    else:
      J = d.efc.J.numpy()[0, :nefc, : m.nv].astype(np.float64)
    qfrc_jtf = J.T @ d.efc.force.numpy()[0, :nefc].astype(np.float64)
    _assert_eq(d.qfrc_constraint.numpy()[0], qfrc_jtf, "repro.qfrc_jtf", tol=5e-4)
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "repro.qacc", tol=5e-4)
    _assert_eq(d.efc.force.numpy()[0, :nefc], mjd.efc_force[:nefc], "repro.efc_force", tol=5e-4)
    self.assertEqual(int(d.efc.state.numpy()[0, 0]), types.ConstraintState.QUADRATIC.value)
    self.assertLessEqual(int(d.solver_niter.numpy()[0]), iterations)

  @_SKIP_PRIMALNOSLIP
  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)
  def test_proximal_graph_conditional_false_cap(self, jacobian):
    """graph_conditional=False matches graph_conditional=True and respects iterations=1 cap."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="implicitfast" solver="Newton" cone="pyramidal"
                tolerance="1e-6" iterations="1" noslip_iterations="5" noslip_tolerance="1e-6">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <body>
            <joint name="j0" type="slide" axis="1 0 0" frictionloss="5.0" solimpfriction="0.5 0.5 0.001 0.5 2"/>
            <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.jacobian": jacobian, "opt.graph_conditional": False},
    )
    d.qfrc_applied.assign(np.array([[4.5]], dtype=np.float32))
    mjd.qfrc_applied[0] = 4.5
    mjw.forward(m, d)
    mujoco.mj_forward(mjm, mjd)

    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "gc_false.qacc", tol=5e-4)
    _assert_eq(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, "gc_false.qfrc_c", tol=5e-4)
    nefc = int(d.nefc.numpy()[0])
    _assert_eq(d.efc.force.numpy()[0, :nefc], mjd.efc_force[:nefc], "gc_false.efc_force", tol=5e-4)
    self.assertEqual(int(d.efc.state.numpy()[0, 0]), types.ConstraintState.QUADRATIC.value)
    self.assertLessEqual(int(d.solver_niter.numpy()[0]), 1)

  @_SKIP_PRIMALNOSLIP
  @parameterized.parameters(SolverType.NEWTON, SolverType.CG)
  def test_proximal_alpha_zero_no_niter_increment(self, solver_type):
    """Alpha == 0.0 does not falsely increment solver_niter at opt.iterations=1."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast" gravity="0 0 0"
                iterations="1" noslip_iterations="5" noslip_tolerance="1e-6">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <body>
            <joint name="j0" type="slide" axis="1 0 0" frictionloss="10"/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver_type},
    )
    d.qfrc_applied.assign(np.array([[100.0]], dtype=np.float32))
    mjd.qfrc_applied[0] = 100.0
    mjw.forward(m, d)
    mujoco.mj_forward(mjm, mjd)
    self.assertLessEqual(int(d.solver_niter.numpy()[0]), 1)
    self.assertEqual(int(d.solver_niter.numpy()[0]), int(mjd.solver_niter[0]))
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "alpha0.qacc", tol=1e-3)

  @_SKIP_PRIMALNOSLIP
  @parameterized.product(
    solver_type=(SolverType.NEWTON, SolverType.CG),
    graph_conditional=(True, False),
  )
  def test_proximal_zero_alpha_skips_niter_increment(self, solver_type, graph_conditional):
    """Zero linesearch step (alpha == 0) exits without incrementing solver_niter."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast" gravity="0 0 0"
                iterations="1" ls_iterations="0" noslip_iterations="5" noslip_tolerance="1e-6">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <body>
            <joint type="slide" axis="1 0 0" frictionloss="10"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver_type, "opt.graph_conditional": graph_conditional},
    )
    # ls_iterations=0 forces alpha == 0 in Warp (C always tries one Newton step before looping).
    m.opt.warn_overflow = 0
    d.qfrc_applied.assign(np.array([[100.0]], dtype=np.float32))
    d.solver_niter.fill_(-1)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    # proximal=True exits before incrementing solver_niter; proximal=False would report 1.
    self.assertEqual(int(d.solver_niter.numpy()[0]), 0)
    np.testing.assert_array_equal(d.qacc.numpy()[0], np.zeros(mjm.nv, dtype=np.float32))

  @_SKIP_PRIMALNOSLIP
  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)
  def test_proximal_need_polish_incremental_and_search_unchanged(self, jacobian):
    """Incremental Newton need_polish rebuilds qfrc/grad/search and leaves done worlds untouched."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="Newton" cone="pyramidal"
                impratio="1" tolerance="1e-6" noslip_iterations="5" noslip_tolerance="1e-4">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.6 0.6 0.01"/>
          <body pos="0 0 0.049">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1.0" friction="0.6 0.6 0.01"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.jacobian": jacobian},
      nworld=2,
    )
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.solver_niter.fill_(-1)
    xfrc = np.zeros_like(d.xfrc_applied.numpy())
    xfrc[1, 1, 0] = 5.0
    d.xfrc_applied.assign(xfrc)
    mjw.forward(m, d)

    for w in range(2):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.xfrc_applied[1, 0] = 5.0 if w == 1 else 0.0
      mujoco.mj_forward(mjm, mjd_w)
      _assert_eq(d.qacc.numpy()[w], mjd_w.qacc, f"polish_w{w}.qacc", tol=1e-3)
      _assert_eq(d.qfrc_constraint.numpy()[w], mjd_w.qfrc_constraint, f"polish_w{w}.qfrc_c", tol=1e-3)

  @_SKIP_PRIMALNOSLIP
  def test_proximal_cg_box_stack_stability(self):
    """Hager-Zhang CG keeps stacked boxes on an incline settled across noslip_iterations=5."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG" cone="elliptic"
                impratio="1" tolerance="1e-6" noslip_iterations="5" noslip_tolerance="1e-6">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" euler="0 15 0" friction="0.6 0.6 0.01"/>
          <body pos="0 0 0.055" euler="0 15 0">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1.0" friction="0.6 0.6 0.01"/>
          </body>
          <body pos="0.026 0 0.150" euler="0 15 0">
            <freejoint/>
            <geom type="box" size="0.045 0.045 0.045" mass="1.0" friction="0.6 0.6 0.01"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=5,
    )
    # World 0: exact flat drop; worlds 1-4: small deterministic horizontal offsets (+-2.5e-4 m).
    qpos_init = d.qpos.numpy().copy()
    rng = np.random.default_rng(0)
    for w in range(1, 5):
      qpos_init[w, :2] += rng.uniform(-2.5e-4, 2.5e-4, size=2)
      qpos_init[w, 7:9] += rng.uniform(-2.5e-4, 2.5e-4, size=2)
    d.qpos.assign(qpos_init)
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    d.qpos.assign(qpos_init)
    d.qvel.zero_()
    d.qacc_warmstart.zero_()

    pos50 = None
    v_window = []
    max_niter = 0
    for step in range(250):
      wp.capture_launch(capture.graph)
      niter = int(d.solver_niter.numpy().max())
      if niter > max_niter:
        max_niter = niter
      if step == 49:
        q = d.qpos.numpy()
        pos50 = np.concatenate([q[:, :3], q[:, 7:10]], axis=1).copy()
      if step >= 150:
        v_window.append(d.qvel.numpy().copy())
    q_end = d.qpos.numpy()
    pos250 = np.concatenate([q_end[:, :3], q_end[:, 7:10]], axis=1)
    drift = np.max(np.abs(pos250 - pos50), axis=1)
    v_arr = np.stack(v_window, axis=0)
    rms_v = np.sqrt(np.mean(np.max(np.abs(v_arr), axis=2) ** 2, axis=0))
    self.assertTrue(np.all(np.isfinite(q_end)))
    self.assertTrue(np.all(np.isfinite(v_arr)))
    self.assertLess(max_niter, mjm.opt.iterations)
    for w in range(5):
      self.assertLess(float(drift[w]), 2e-4, f"world {w} post-settle drift")
      self.assertLess(float(rms_v[w]), 5e-4, f"world {w} windowed rms |qvel|")

  @_SKIP_PRIMALNOSLIP
  def test_proximal_cg_shared_update(self):
    """Shared CG update (proximal=True) uses HZ+ beta >= 0 and skips niter++ on alpha == 0."""
    solver_niter = wp.zeros(3, dtype=int)
    nsolving = wp.array([3], dtype=int)
    done = wp.zeros(3, dtype=bool)
    overflow = wp.zeros(3, dtype=int)
    search_dot = wp.full(3, wp.inf, dtype=float)

    grad = wp.array([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]], dtype=float)
    prev_grad = wp.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]], dtype=float)
    Mgrad = wp.array([[4.0, 4.0], [4.0, 4.0], [4.0, 4.0]], dtype=float)
    prev_Mgrad = wp.array([[2.0, 4.0], [2.0, 4.0], [2.0, 4.0]], dtype=float)
    search = wp.array([[2.0, -1.5], [2.0, 1.0], [2.0, 1.0]], dtype=float)
    alpha = wp.array([1.0, 1.0, 0.0], dtype=float)

    wp.launch_tiled(
      solver._solve_search_update_cg_tiled(types.OverflowType.NONE, True),
      dim=3,
      inputs=[
        2,
        wp.array([1.0e-6], dtype=float),
        100,
        None,
        None,
        None,
        wp.ones(3, dtype=float),
        prev_grad,
        prev_Mgrad,
        search,
        wp.ones(3, dtype=float),
        alpha,
        done,
        None,
      ],
      outputs=[solver_niter, overflow, grad, Mgrad, search, search_dot, prev_grad, prev_Mgrad, nsolving, done],
      block_dim=32,
    )

    # World 0: HZ beta = 1.0; World 1: negative beta_hz = -4.0 clamped to 0 (HZ+);
    # World 2: alpha == 0 exits without incrementing niter.
    np.testing.assert_allclose(search.numpy()[0], [-2.0, -5.5], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(search.numpy()[1], [-4.0, -4.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(solver_niter.numpy(), [1, 1, 0])
    np.testing.assert_array_equal(done.numpy(), [False, False, True])
    self.assertEqual(int(nsolving.numpy()[0]), 2)

  @_SKIP_PRIMALNOSLIP
  def test_proximal_sparse_tiles_zero_change_polish(self):
    """Sparse-tile (nv > 96, not tile-full) zero-change polish reuses hfactor and skips done."""
    bodies = "".join(
      f'<body name="b{i}" pos="{i * 0.15} 0 {0.049 if i < 4 else 0.5}"><freejoint/>'
      f'<geom type="box" size="0.04 0.04 0.05" mass="0.5" friction="0.6 0.2 0.01"/></body>'
      for i in range(18)
    )
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.004" jacobian="sparse" solver="Newton" cone="pyramidal"
                noslip_iterations="2">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.6 0.2 0.01"/>
          {bodies}
        </worldbody>
      </mujoco>
      """,
      nworld=2,
      nconmax=64,
      njmax=256,
    )
    self.assertGreater(m.nv, solver._SPARSE_BLOCK_CHOLESKY_DIM)
    self.assertFalse(m.M_tile_full)

    ctx = solver.create_solver_context(m, d, inplace_cholesky=True)
    solver.init_context(m, d, ctx, grad=False)
    solver._update_gradient(m, d, ctx)
    expected_search0 = ctx.search.numpy()[0].copy()

    # Poison world 0's ctx.h (must NOT be refactorized when quad_changed_count[0] == 0)
    h_np = ctx.h.numpy()
    h_np[0] = np.nan
    ctx.h.assign(h_np)

    # Perturb skipped world 1's grad and search so removing ctx_done_in guards in
    # _prepare_h_rhs_work or the sparse-tile solve is detected.
    grad_np = ctx.grad.numpy()
    grad_np[1] = 123.0
    ctx.grad.assign(grad_np)
    s_np = ctx.search.numpy()
    s_np[1] = -99.0
    ctx.search.assign(s_np)

    # Snapshot world 1's sparse-tile buffers (must NOT be clobbered when done[1] == True)
    hf_before = ctx.hfactor.numpy()[1].copy()
    rm_before = ctx.h_row_mask.numpy()[1].copy()
    cm_before = ctx.h_col_mask.numpy()[1].copy()
    td_before = ctx.h_tile_is_diag.numpy()[1].copy()
    rhs_before = ctx.h_rhs_work.numpy()[1].copy()
    s1_before = ctx.search.numpy()[1].copy()

    done_mask = wp.array([False, True], dtype=bool)
    zero_qc = wp.zeros(2, dtype=int)
    polish_ctx = dataclasses.replace(ctx, done=done_mask, quad_changed_count=zero_qc)
    solver._cholesky_factorize_solve(m, d, polish_ctx, skip_unchanged=True, skip_noflip=False)

    np.testing.assert_allclose(ctx.search.numpy()[0], expected_search0, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(ctx.hfactor.numpy()[1], hf_before)
    np.testing.assert_array_equal(ctx.h_row_mask.numpy()[1], rm_before)
    np.testing.assert_array_equal(ctx.h_col_mask.numpy()[1], cm_before)
    np.testing.assert_array_equal(ctx.h_tile_is_diag.numpy()[1], td_before)
    np.testing.assert_array_equal(ctx.h_rhs_work.numpy()[1], rhs_before)
    np.testing.assert_array_equal(ctx.search.numpy()[1], s1_before)

  @_SKIP_PRIMALNOSLIP
  def test_proximal_newton_zero_tol_negative_decrement(self):
    """Negative float32 newton_decrement roundoff clamps to 0 so tolerance == 0 does not exit."""
    done = wp.zeros(1, dtype=bool)
    nsolving = wp.array([1], dtype=int)
    wp.launch(
      solver._solve_done(0, True),
      dim=1,
      inputs=[
        wp.array([0.0], dtype=float),
        100,
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([-1e-7], dtype=float),
        wp.array([1.0], dtype=float),
        wp.array([1.0], dtype=float),
        done,
      ],
      outputs=[
        wp.zeros(1, dtype=int),
        wp.zeros(1, dtype=int),
        nsolving,
        done,
      ],
    )
    self.assertFalse(bool(done.numpy()[0]))
    self.assertEqual(int(nsolving.numpy()[0]), 1)

    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" cone="elliptic" noslip_iterations="2" noslip_tolerance="1e-6">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.6 0.1 0.01"/>
          <body pos="0 0 0.049">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1" friction="0.6 0.1 0.01"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    m.opt.tolerance.fill_(0.0)
    xfrc = np.zeros_like(d.xfrc_applied.numpy())
    xfrc[0, 1, 0] = 2.0
    d.xfrc_applied.assign(xfrc)
    mjw.forward(m, d)
    mjd.xfrc_applied[1, 0] = 2.0
    mujoco.mj_forward(mjm, mjd)
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "zero_tol.qacc", tol=1e-3)

  @_SKIP_PRIMALNOSLIP
  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    sleep=(False, True),
  )
  def test_proximal_stale_efc_padding_nan(self, cone, sleep):
    """Stale NaNs in efc.J/D/force/state padding rows >= nefc must not poison primal NoSlip."""
    mjm, mjd, m, d_ref = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="dense" noslip_iterations="5" noslip_tolerance="1e-6" gravity="2 0 -9.81">
          <flag primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.6 0.1 0.01"/>
          <body pos="0 0 0.049">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={
        "opt.cone": cone,
        "opt.enableflags": int(types.EnableBit.PRIMALNOSLIP | (types.EnableBit.SLEEP if sleep else 0)),
      },
    )
    d_tst = mjw.put_data(mjm, mjd)
    mjw.forward(m, d_tst)
    nefc = int(d_tst.nefc.numpy()[0])
    self.assertGreater(nefc, 0)
    self.assertLess(nefc, d_tst.efc.J.shape[1])

    J_np = d_tst.efc.J.numpy()
    J_np[:, nefc:, :] = np.nan
    d_tst.efc.J.assign(J_np)
    D_np = d_tst.efc.D.numpy()
    D_np[:, nefc:] = np.nan
    d_tst.efc.D.assign(D_np)
    f_np = d_tst.efc.force.numpy()
    f_np[:, nefc:] = np.nan
    d_tst.efc.force.assign(f_np)
    st_np = d_tst.efc.state.numpy()
    st_np[:, nefc:] = int(types.ConstraintState.QUADRATIC)
    d_tst.efc.state.assign(st_np)

    mjw.step(m, d_ref)
    mjw.step(m, d_tst)
    np.testing.assert_allclose(d_tst.qacc.numpy(), d_ref.qacc.numpy(), atol=1e-6, rtol=1e-6, equal_nan=False)
    np.testing.assert_allclose(d_tst.qpos.numpy(), d_ref.qpos.numpy(), atol=1e-6, rtol=1e-6, equal_nan=False)

  @_SKIP_PRIMALNOSLIP
  @parameterized.named_parameters(
    ("discrete_dense_pyr", mujoco.mjtIntegrator.mjINT_DISCRETE, mujoco.mjtJacobian.mjJAC_DENSE, ConeType.PYRAMIDAL, False),
    ("discrete_dense_ell", mujoco.mjtIntegrator.mjINT_DISCRETE, mujoco.mjtJacobian.mjJAC_DENSE, ConeType.ELLIPTIC, False),
    ("discrete_sparse_tile", mujoco.mjtIntegrator.mjINT_DISCRETE, mujoco.mjtJacobian.mjJAC_SPARSE, ConeType.PYRAMIDAL, True),
    ("ifast_dense_pyr", mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtJacobian.mjJAC_DENSE, ConeType.PYRAMIDAL, False),
  )
  def test_proximal_sleep_asleep_M_nan(self, integrator, jacobian, cone, blocked_cholesky):
    """NaN in frozen M of asleep trees under sleep + primalnoslip must not poison any DOFs."""
    if blocked_cholesky:
      asleep_bodies = "\n".join(
        f'<body name="p{i}" pos="{i * 0.5} 0 2"><joint axis="0 1 0"/>'
        f'<geom type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02"/></body>'
        for i in range(97)
      )
      xml = f"""
      <mujoco>
        <option sleep_tolerance="1e-1" noslip_iterations="5" noslip_tolerance="1e-6" gravity="2 0 -9.81">
          <flag sleep="enable" primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="50 50 0.1" friction="0.6 0.1 0.01"/>
          {asleep_bodies}
          <body name="box" pos="-2 0 0.049">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """
    else:
      xml = """
      <mujoco>
        <option sleep_tolerance="1e-1" noslip_iterations="5" noslip_tolerance="1e-6" gravity="2 0 -9.81">
          <flag sleep="enable" primalnoslip="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.6 0.1 0.01"/>
          <body name="pend" pos="0 0 2">
            <joint name="pj0" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05"/>
            <body pos="0 0 -0.5">
              <joint name="pj1" axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05"/>
            </body>
          </body>
          <body name="box" pos="2 0 0.049">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.05" mass="1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t_sleep" stiffness="5.0" damping="1.0">
            <joint joint="pj0" coef="1.0"/>
            <joint joint="pj1" coef="-1.0"/>
          </fixed>
        </tendon>
      </mujoco>
      """
    mjm, mjd, m, _ = test_data.fixture(
      xml=xml,
      overrides={"opt.integrator": integrator, "opt.jacobian": jacobian, "opt.cone": cone},
    )
    if blocked_cholesky:
      self.assertGreater(m.nv, solver._SPARSE_BLOCK_CHOLESKY_DIM)

    awake_tree = mjm.ntree - 1
    asleep_dofs = [dof for dof in range(mjm.nv) if mjm.dof_treeid[dof] < awake_tree]
    awake_dofs = [dof for dof in range(mjm.nv) if mjm.dof_treeid[dof] == awake_tree]
    for _ in range(100):
      mjd.qvel[awake_dofs[0]] = 0.5
      mujoco.mj_step(mjm, mjd)
      if np.all(mjd.tree_asleep[:awake_tree] >= 0) and mjd.tree_asleep[awake_tree] < 0 and mjd.nefc > 0:
        break

    d_ref = mjw.put_data(mjm, mjd)
    d_tst = mjw.put_data(mjm, mjd)
    self.assertTrue(np.all(d_ref.tree_awake.numpy()[0, :awake_tree] == 0))
    self.assertEqual(int(d_ref.tree_awake.numpy()[0, awake_tree]), 1)

    M_np = d_tst.M.numpy()
    for dof in asleep_dofs:
      rowadr = int(mjm.M_rowadr[dof])
      rownnz = int(mjm.M_rownnz[dof])
      M_np[:, rowadr : rowadr + rownnz] = np.nan
    d_tst.M.assign(M_np)

    mjw.step(m, d_ref)
    mjw.step(m, d_tst)
    self.assertGreater(int(d_ref.nefc.numpy()[0]), 0)
    self.assertGreater(int(d_ref.solver_niter.numpy()[0]), 0)
    np.testing.assert_allclose(
      d_tst.qacc.numpy()[:, awake_dofs], d_ref.qacc.numpy()[:, awake_dofs], atol=1e-6, rtol=1e-6, equal_nan=False
    )
    np.testing.assert_array_equal(d_tst.qacc.numpy()[:, asleep_dofs], np.zeros((d_tst.nworld, len(asleep_dofs))))

  @staticmethod
  def _make_h_perm_xml(integrator: str, cone: str, sleep: bool = False, flex_mass: float = 0.5) -> str:
    sleep_flag = '<flag sleep="enable"/>' if sleep else ""
    rf_physics = '<elasticity young="1e4" poisson="0.3"/>' if sleep else '<edge equality="true"/>'
    sleeper = ""
    if sleep:
      sleeper = '<body name="sleep_box" pos="1 0 .5"><joint type="slide" axis="1 0 0"/><geom size=".05" mass=".5"/></body>'
    return f"""
      <mujoco>
        <option cone="{cone}" integrator="{integrator}" solver="Newton" impratio="5">
          {sleep_flag}
        </option>
        <worldbody>
          <geom type="plane" size="2 2 .1"/>
          <body name="hand" pos="0 0 .28">
            <joint name="lift" type="slide" axis="0 0 1"/>
            <geom type="box" size=".12 .05 .02" mass="1"/>
            <body name="right_gripper" pos=".09 0 -.1">
              <joint name="right" type="slide" axis="-1 0 0"/>
              <geom type="box" size=".01 .05 .05" mass="1"/>
              <flexcomp name="rf" type="box" count="4 3 3" spacing=".03 .03 .03"
                        pos="-.04 0 -.05" dim="3" mass="{flex_mass}">
                {rf_physics}
                <contact selfcollide="none"/>
                <pin id="0 1 2 3 4 5 6 7 8"/>
              </flexcomp>
            </body>
            <body name="left_gripper" pos="-.09 0 -.1">
              <joint name="left" type="slide" axis="1 0 0"/>
              <geom type="box" size=".01 .05 .05" mass="1"/>
              <flexcomp name="lf" type="box" count="4 3 3" spacing=".03 .03 .03"
                        pos=".04 0 -.05" dim="3" mass="{flex_mass}">
                <elasticity young="1e4" poisson="0.3" damping="0.01"/>
                <contact selfcollide="none"/>
                <pin id="0 1 2 3 4 5 6 7 8"/>
              </flexcomp>
            </body>
          </body>
          <body name="box" pos="0 0 .05">
            <freejoint/>
            <geom type="box" size=".05 .05 .05" mass=".5" condim="4"/>
          </body>
          {sleeper}
        </worldbody>
        <equality>
          <joint joint1="right" joint2="left"/>
        </equality>
        <tendon>
          <fixed name="grasp" stiffness="10" damping="1">
            <joint joint="right" coef="1"/>
            <joint joint="left" coef="1"/>
          </fixed>
        </tendon>
        <actuator>
          <position name="lift" joint="lift" kp="200" dampratio="1"/>
          <position name="grasp" tendon="grasp" kp="150" dampratio="1"/>
        </actuator>
      </mujoco>
    """

  @staticmethod
  def _unpermuted_model(mjm: mujoco.MjModel, m: types.Model) -> types.Model:
    tile = m.M_tile_size
    ntiles = m.M_tile_colmask.shape[0]
    nwords = m.M_tile_colmask.shape[1]
    nat_colmask = np.zeros((ntiles, nwords), dtype=np.uint64)
    nat_offdiag = np.zeros(ntiles, dtype=np.int32)
    for i in range(mjm.nv):
      radr = int(mjm.M_rowadr[i])
      for k in range(int(mjm.M_rownnz[i])):
        c = int(mjm.M_colind[radr + k])
        if c // tile < i // tile:
          nat_colmask[i // tile, c // tile // 64] |= np.uint64(1) << np.uint64(c // tile % 64)
        elif c != i:
          nat_offdiag[i // tile] = 1
    ident = wp.array(np.arange(m.nv, dtype=np.int32), dtype=int)
    return dataclasses.replace(
      m,
      has_h_perm=False,
      h_perm=ident,
      h_invperm=ident,
      M_tile_colmask=wp.array(nat_colmask, dtype=wp.uint64),
      M_tile_offdiag=wp.array(nat_offdiag, dtype=int),
      M_tile_has_efmK=False,
    )

  def _assert_h_perm_solve_parity(
    self,
    m_p: types.Model,
    m_n: types.Model,
    d_p: mjw.Data,
    d_n: mjw.Data,
    inplace_cholesky: bool = False,
    clear_warmstart: bool = False,
  ):
    for d_cur in (d_p, d_n):
      if clear_warmstart:
        d_cur.qacc_warmstart.zero_()
      d_cur.qacc.fill_(wp.inf)
      d_cur.qfrc_constraint.fill_(wp.inf)
    ctx_p = solver.create_solver_context(m_p, d_p, inplace_cholesky=inplace_cholesky)
    ctx_n = solver.create_solver_context(m_n, d_n, inplace_cholesky=inplace_cholesky)
    solver._solve(m_p, d_p, ctx_p)
    solver._solve(m_n, d_n, ctx_n)
    qacc_p, qacc_n = d_p.qacc.numpy(), d_n.qacc.numpy()
    self.assertTrue(np.isfinite(qacc_p).all() and np.isfinite(qacc_n).all(), "Non-finite accelerations")
    qacc_scale = max(1.0, float(np.abs(qacc_n).max()))
    # light flex vertices amplify float32 roundoff in qacc past 1e-4
    np.testing.assert_allclose(qacc_p, qacc_n, rtol=1e-3, atol=1e-3 * qacc_scale)
    qfrc_p, qfrc_n = d_p.qfrc_constraint.numpy(), d_n.qfrc_constraint.numpy()
    self.assertTrue(np.isfinite(qfrc_p).all() and np.isfinite(qfrc_n).all(), "Non-finite constraint forces")
    qfrc_scale = max(1.0, float(np.abs(qfrc_n).max()))
    np.testing.assert_allclose(qfrc_p, qfrc_n, rtol=1e-4, atol=1e-4 * qfrc_scale)

  @parameterized.parameters(1, 2)
  def test_newton_h_perm_parity_discrete_elliptic(self, nworld: int):
    """Permuted sparse-tile Newton matches unpermuted for discrete/elliptic and mjw.step."""
    xml = self._make_h_perm_xml("discrete", "elliptic")
    mjm, mjd, m, _ = test_data.fixture(xml=xml)
    self.assertTrue(m.has_h_perm)
    mjd.ctrl[:] = [0.05, 0.04]
    for _ in range(3):
      mujoco.mj_step(mjm, mjd)
    mujoco.mj_forward(mjm, mjd)
    self.assertGreater(mjd.nefc, 0)

    m_unperm = self._unpermuted_model(mjm, m)

    def _make_batched_data() -> mjw.Data:
      d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=512, njmax=512)
      if nworld > 1:
        ctrl = d.ctrl.numpy()
        ctrl[1] = [0.02, 0.08]
        d.ctrl.assign(ctrl)
      mjw.fwd_position(m, d)
      mjw.fwd_velocity(m, d)
      mjw.fwd_actuation(m, d)
      mjw.fwd_acceleration(m, d)
      return d

    d_perm = _make_batched_data()
    d_nat = _make_batched_data()

    # Compare independently assembled Hessians before checking Cholesky parity.
    ctx_hp = solver.create_solver_context(m, d_perm, inplace_cholesky=False)
    ctx_hn = solver.create_solver_context(m_unperm, d_nat, inplace_cholesky=False)
    solver.init_context(m, d_perm, ctx_hp, grad=True)
    solver.init_context(m_unperm, d_nat, ctx_hn, grad=True)
    # Verify direct Hessian assembly and solve with DOF permutation.
    ctx_hp.h.fill_(wp.inf)
    ctx_hp.search.fill_(wp.inf)
    solver.solve_hessian(m, d_perm, ctx_hp)
    h_inv = m.h_invperm.numpy()
    h_perm = ctx_hp.h.numpy()
    h_nat = ctx_hn.h.numpy()
    for wid in range(nworld):
      h_p = h_perm[wid, : m.nv, : m.nv]
      h_p_sym = np.triu(h_p) + np.triu(h_p, 1).T
      h_n = h_nat[wid, : m.nv, : m.nv]
      h_n_sym = np.triu(h_n) + np.triu(h_n, 1).T
      h_n_perm = h_n_sym[np.ix_(h_inv, h_inv)]
      h_scale = max(1.0, float(np.abs(h_n_perm).max()))
      np.testing.assert_allclose(h_p_sym, h_n_perm, rtol=1e-5, atol=1e-5 * h_scale)
      search_ref = -np.linalg.solve(h_p_sym.astype(np.float64), ctx_hp.grad.numpy()[wid, h_inv])
      np.testing.assert_allclose(
        ctx_hp.search.numpy()[wid, h_inv], search_ref, rtol=1e-4, atol=1e-4 * np.abs(search_ref).max(), equal_nan=False
      )
      h_p[:] = np.triu(h_n_perm)

    # Reuse the natural-order system so assembly roundoff does not affect solve parity.
    # The permuted solver gathers the gradient from natural DOF order itself.
    ctx_hp.h.assign(h_perm)
    wp.copy(ctx_hp.grad, ctx_hn.grad)
    ctx_hp.search.fill_(wp.inf)
    ctx_hp.search_dot.fill_(wp.inf)
    ctx_hp.newton_decrement.fill_(wp.inf)
    solver._cholesky_factorize_solve(m, d_perm, ctx_hp)
    search_perm = ctx_hp.search.numpy()
    search_nat = ctx_hn.search.numpy()
    self.assertTrue(np.isfinite(search_perm).all())
    self.assertTrue(np.isfinite(search_nat).all())
    s_scale = max(1.0, float(np.abs(search_nat).max()))
    np.testing.assert_allclose(search_perm, search_nat, rtol=1e-4, atol=1e-4 * s_scale)
    np.testing.assert_allclose(ctx_hp.search_dot.numpy(), ctx_hn.search_dot.numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(ctx_hp.newton_decrement.numpy(), ctx_hn.newton_decrement.numpy(), rtol=1e-4, atol=1e-4)
    if nworld > 1:
      self.assertFalse(np.allclose(search_perm[0], search_perm[1]))

    # Compare direct solver solve for both inplace_cholesky=True and False.
    for inplace_cholesky in (True, False):
      self._assert_h_perm_solve_parity(
        m, m_unperm, _make_batched_data(), _make_batched_data(), inplace_cholesky=inplace_cholesky
      )

    # Check eff_solve_newton parity under discrete integrator.
    qacc_p = wp.full_like(d_perm.qacc_smooth, wp.inf)
    qacc_n = wp.full_like(d_nat.qacc_smooth, wp.inf)
    solver.eff_solve_newton(m, d_perm, qacc_p)
    solver.eff_solve_newton(m_unperm, d_nat, qacc_n)
    eff_scale = max(1.0, float(np.abs(qacc_n.numpy()).max()))
    # 1e-3 as in _assert_h_perm_solve_parity
    np.testing.assert_allclose(qacc_p.numpy(), qacc_n.numpy(), rtol=1e-3, atol=1e-3 * eff_scale)

    # Single-step rollout parity via mjw.step.
    mjw.step(m, d_perm)
    mjw.step(m_unperm, d_nat)
    np.testing.assert_allclose(d_perm.qpos.numpy(), d_nat.qpos.numpy(), rtol=1e-4, atol=1e-4)
    qvel_scale = max(1.0, float(np.abs(d_nat.qvel.numpy()).max()))
    np.testing.assert_allclose(d_perm.qvel.numpy(), d_nat.qvel.numpy(), rtol=1e-3, atol=1e-3 * qvel_scale)

  def test_newton_h_perm_pyramidal_structural_and_sleep(self):
    """Permuted structural tile masks, pyramidal solve, and a sleep solve match unpermuted."""
    xml = self._make_h_perm_xml("Euler", "pyramidal", sleep=True)
    mjm, mjd, m, _ = test_data.fixture(xml=xml)
    self.assertTrue(m.has_h_perm)
    mjd.ctrl[:] = [0.05, 0.04]
    for _ in range(3):
      mujoco.mj_step(mjm, mjd)
    mujoco.mj_forward(mjm, mjd)
    self.assertGreater(mjd.nefc, 0)

    m_unperm = self._unpermuted_model(mjm, m)
    ntiles = m.M_tile_colmask.shape[0]

    # Verify structural tile masks (permuted) are a conservative superset of value-detected masks.
    d_perm = mjw.put_data(mjm, mjd)
    ctx_s = solver.create_solver_context(m, d_perm, inplace_cholesky=False)
    self.assertIsNone(ctx_s.h_tile_nz)
    solver.init_context(m, d_perm, ctx_s, grad=True)
    ctx_v = solver.create_solver_context(m, d_perm, inplace_cholesky=False)
    ctx_v.h_tile_nz = wp.empty((d_perm.nworld, ntiles, ntiles), dtype=int)
    solver.init_context(m, d_perm, ctx_v, grad=True)
    for name, s_mask, v_mask in (
      ("h_row_mask", ctx_s.h_row_mask, ctx_v.h_row_mask),
      ("h_col_mask", ctx_s.h_col_mask, ctx_v.h_col_mask),
    ):
      s_arr = s_mask.numpy()
      v_arr = v_mask.numpy()
      np.testing.assert_array_equal(s_arr & v_arr, v_arr, err_msg=name)
    self.assertTrue(np.all(ctx_s.h_tile_is_diag.numpy() <= ctx_v.h_tile_is_diag.numpy()))

    # Direct pyramidal solve parity (clear warmstart so incremental updates and skip_unchanged run).
    d_p = mjw.put_data(mjm, mjd)
    d_n = mjw.put_data(mjm, mjd)
    self._assert_h_perm_solve_parity(m, m_unperm, d_p, d_n, clear_warmstart=True)
    self.assertTrue(np.all(d_p.solver_niter.numpy() > 1))

    # The world solver of a sleep-enabled model (deterministic keeps it from the island solver).
    m_det = dataclasses.replace(m, opt=dataclasses.replace(m.opt, deterministic=types.DeterminismType.ATOMICS))
    m_unperm_det = dataclasses.replace(
      m_unperm, opt=dataclasses.replace(m_unperm.opt, deterministic=types.DeterminismType.ATOMICS)
    )
    d_cp = mjw.put_data(mjm, mjd)
    d_cn = mjw.put_data(mjm, mjd)
    for d_cur in (d_cp, d_cn):
      d_cur.qacc.fill_(wp.inf)
      d_cur.qfrc_constraint.fill_(wp.inf)
    solver.solve(m_det, d_cp)
    solver.solve(m_unperm_det, d_cn)
    np.testing.assert_allclose(d_cp.qacc.numpy(), d_cn.qacc.numpy(), rtol=1e-5, atol=1e-5)

    # Discrete + sleep parity with at least one asleep tree (exercises _mask_sleeping_h permuted).
    # Heavier flexes improve Hessian conditioning for the solve comparison.
    xml_ds = self._make_h_perm_xml("discrete", "elliptic", sleep=True, flex_mass=1.0)
    mjm_ds, mjd_ds, m_ds, _ = test_data.fixture(xml=xml_ds)
    self.assertTrue(m_ds.has_h_perm)
    mjd_ds.ctrl[:] = [0.05, 0.04]
    for _ in range(15):
      mujoco.mj_step(mjm_ds, mjd_ds)
    mujoco.mj_forward(mjm_ds, mjd_ds)
    self.assertGreater(mjd_ds.nefc, 0)
    m_ds_unperm = self._unpermuted_model(mjm_ds, m_ds)
    d_sp = mjw.put_data(mjm_ds, mjd_ds, nconmax=512, njmax=1024)
    d_sn = mjw.put_data(mjm_ds, mjd_ds, nconmax=512, njmax=1024)
    for d_cur in (d_sp, d_sn):
      mjw.fwd_position(m_ds, d_cur)
      mjw.fwd_velocity(m_ds, d_cur)
      mjw.fwd_actuation(m_ds, d_cur)
      mjw.fwd_acceleration(m_ds, d_cur)
      self.assertGreater(int(d_cur.nefc.numpy()[0]), 0)
      self.assertTrue(np.any(d_cur.tree_awake.numpy() == 0))
    self._assert_h_perm_solve_parity(m_ds, m_ds_unperm, d_sp, d_sn)

  @parameterized.parameters(
    ("Euler", False, False),
    ("discrete", False, False),
    ("discrete", True, False),
    ("discrete", True, True),
  )
  def test_fused_diag_cg_parity(self, integrator, extra_body, disable_spring_damper):
    """Fused diagonal CG matches MuJoCo C across Euler, discrete, and disabled rod flexes."""
    extra_xml = '<body pos="0.4 0 0.2"><joint type="slide" axis="0 0 1"/><geom size="0.05"/></body>' if extra_body else ""
    rod_xml = (
      '<flexcomp name="rod" type="grid" dim="1" count="4 1 1" spacing="0.05 0.05 0.05" '
      'pos="-0.3 0 0.2" radius="0.01" mass="0.2"><elasticity young="1e3"/></flexcomp>'
      if disable_spring_damper
      else ""
    )
    flag_xml = (
      '<flag spring="disable" damper="disable" warmstart="disable"/>'
      if disable_spring_damper
      else '<flag warmstart="disable"/>'
    )
    xml = f"""
    <mujoco>
      <option integrator="{integrator}" solver="CG" timestep="0.005" tolerance="1e-10" iterations="200">
        {flag_xml}
      </option>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        {extra_xml}
        {rod_xml}
        <flexcomp name="cube" type="grid" dim="3" count="2 2 2" spacing="0.05 0.05 0.05"
                  pos="0 0 0.015" radius="0.01" mass="0.5">
          <contact condim="3" selfcollide="none"/>
          <elasticity young="1e3" damping="1e-2"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=2, qvel_noise=0.1)
    qvel_np = d.qvel.numpy().copy()
    qvel_np[1] *= 1.4
    d.qvel.assign(qvel_np)

    ctx = solver.create_solver_context(m, d)
    if extra_body and integrator == "discrete":
      self.assertLess(3 * m.nefmdof, m.nv)
    if disable_spring_damper or (extra_body and integrator == "discrete"):
      self.assertIsNone(solver._cg_diag_prec(m, d, ctx))
    else:
      self.assertIsNotNone(solver._cg_diag_prec(m, d, ctx))

    d.qacc.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    mjw.forward(m, d)
    qacc = d.qacc.numpy()
    qpos_np = d.qpos.numpy()
    for w in range(2):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos_np[w]
      mjd_w.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      np.testing.assert_allclose(qacc[w], mjd_w.qacc, atol=1e-3, rtol=1e-2)
    self.assertFalse(np.allclose(qacc[0], qacc[1]))

  def test_use_eff_solve_newton_general_csr_and_fluid(self):
    """use_eff_solve_newton handles general CSR (including fluid) and skips disabled passive."""
    base_xml = """
    <mujoco>
      <option integrator="discrete" solver="Newton" timestep="0.005" {opt}>
        <flag warmstart="disable" {flags}/>
      </option>
      <worldbody>
        <body name="carrier" pos="0 0 0.2">
          <joint type="hinge" axis="0 1 0"/>
          <geom size="0.02"/>
          <flexcomp name="pad" type="grid" dim="3" count="3 3 3" spacing="0.04 0.04 0.04"
                    radius="0.005" mass="0.5" dof="trilinear">
            <contact selfcollide="none"/>
            <elasticity young="1e3" damping="1e-2"/>
            <pin id="0 1 2 3"/>
          </flexcomp>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=base_xml.format(opt="", flags=""), nworld=2, qvel_noise=0.1)
    self.assertTrue(m.efm_general_csr)
    self.assertTrue(solver.use_eff_solve_newton(m, d))
    qvel_np = d.qvel.numpy().copy()
    qvel_np[1] *= 1.5
    d.qvel.assign(qvel_np)
    d.qacc.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    mjw.forward(m, d)
    qacc_smooth = d.qacc_smooth.numpy()
    for w in range(2):
      mjd_w = mujoco.MjData(mjm)
      mujoco.mj_copyData(mjd_w, mjm, mjd)
      mjd_w.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      np.testing.assert_allclose(qacc_smooth[w], mjd_w.qacc_smooth, atol=1e-3, rtol=1e-2)
    self.assertFalse(np.allclose(qacc_smooth[0], qacc_smooth[1]))

    mjm_fluid, mjd_fluid, m_fluid, d_fluid = test_data.fixture(
      xml=base_xml.format(opt='density="1.2" viscosity="0.01"', flags=""), nworld=1, qvel_noise=0.1
    )
    self.assertTrue(m_fluid.has_fluid)
    self.assertTrue(solver.use_eff_solve_newton(m_fluid, d_fluid))
    d_fluid.qacc_smooth.fill_(wp.inf)
    mjw.forward(m_fluid, d_fluid)
    mujoco.mj_forward(mjm_fluid, mjd_fluid)
    np.testing.assert_allclose(d_fluid.qacc_smooth.numpy()[0], mjd_fluid.qacc_smooth, atol=1e-3, rtol=1e-2)

    _, _, m_nopass, d_nopass = test_data.fixture(
      xml=base_xml.format(opt="", flags='spring="disable" damper="disable"'), nworld=1
    )
    self.assertFalse(solver.use_eff_solve_newton(m_nopass, d_nopass))

    # Cover nv > _SPARSE_BLOCK_CHOLESKY_DIM routing (2D flex, nworld <= 16, and M_tile_full).
    for has_2d_flex, m_tile_full, nworld, expected in (
      (True, False, 1, True),
      (True, False, 17, True),
      (False, False, 16, True),
      (False, False, 17, False),
      (True, True, 1, False),
      (False, True, 16, False),
    ):
      with self.subTest(has_2d_flex=has_2d_flex, M_tile_full=m_tile_full, nworld=nworld):
        m_case = dataclasses.replace(
          m, nv=solver._SPARSE_BLOCK_CHOLESKY_DIM + 1, has_2d_flex=has_2d_flex, M_tile_full=m_tile_full
        )
        self.assertEqual(solver.use_eff_solve_newton(m_case, dataclasses.replace(d, nworld=nworld)), expected)


def _capstan_finger_xml(tensionref, mode, solver_, jacobian):
  """Three-link finger with one tendon over three frictional sites."""
  if mode == "actuator":
    tendon = f'tensionref="{tensionref}"'
    actuator = '<motor tendon="flex" gear="-1"/>'
  else:
    tendon = f'tensionref="{tensionref}" stiffness="200" damping="2" springlength="0.08"'
    actuator = ""
  return f"""
    <mujoco>
      <option solver="{solver_}" integrator="implicitfast" jacobian="{jacobian}" tolerance="1e-6">
        <flag warmstart="disable"/>
      </option>
      <worldbody>
        <body pos="0 0 0.2">
          <site name="s0" pos="-0.02 0 0"/>
          <body>
            <joint axis="0 1 0" damping="0.02"/>
            <geom type="capsule" fromto="0 0 0 0.06 0 0" size="0.012" mass="0.05"/>
            <site name="s1" pos="0.01 0 -0.014"/>
            <site name="s2" pos="0.05 0 -0.014"/>
            <body pos="0.06 0 0">
              <joint axis="0 1 0" damping="0.02"/>
              <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.01" mass="0.03"/>
              <site name="s3" pos="0.025 0 -0.012"/>
              <body pos="0.05 0 0">
                <joint axis="0 1 0" damping="0.01"/>
                <geom type="capsule" fromto="0 0 0 0.04 0 0" size="0.008" mass="0.015"/>
                <site name="s4" pos="0.035 0 -0.01"/>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial name="flex" {tendon}>
          <site site="s0"/>
          <site site="s1" capstan="0.4"/>
          <site site="s2" capstan="0.4"/>
          <site site="s3" capstan="0.4"/>
          <site site="s4"/>
        </spatial>
      </tendon>
      <actuator>{actuator}</actuator>
    </mujoco>
  """


def _capstan_forces(mjm, efc_type, efc_id, efc_force, nefc):
  """Capstan friction forces per bend (zero for bends without a row)."""
  f = np.zeros(mjm.ncap)
  for i in range(nefc):
    if efc_type[i] == types.ConstraintType.FRICTION_CAPSTAN:
      f[efc_id[i]] = efc_force[i]
  return f


# TODO(team): remove version check once mujoco >= 4.1.1 is required
@absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
class CapstanSolverTest(parameterized.TestCase):
  """Capstan friction in the Newton and CG solvers, against MuJoCo."""

  def _assert_forward(self, mjm, mjd, m, d, nworld, perturb):
    """Forward in all worlds matches MuJoCo, world w > 0 perturbed by perturb(w, mjd)."""
    qpos = np.tile(mjd.qpos, (nworld, 1))
    qvel = np.tile(mjd.qvel, (nworld, 1))
    ctrl = np.tile(mjd.ctrl, (nworld, 1))
    mjds = []
    for w in range(nworld):
      mjdw = mujoco.MjData(mjm)
      mjdw.qpos[:], mjdw.qvel[:], mjdw.ctrl[:] = qpos[w], qvel[w], ctrl[w]
      perturb(w, mjdw)
      qpos[w], qvel[w], ctrl[w] = mjdw.qpos, mjdw.qvel, mjdw.ctrl
      mujoco.mj_forward(mjm, mjdw)
      mjds.append(mjdw)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.ctrl.assign(ctrl)
    d.qacc.fill_(wp.inf)
    d.qacc_warmstart.zero_()
    mjw.forward(m, d)

    qacc = d.qacc.numpy()
    efc_type, efc_id, efc_force, nefc = d.efc.type.numpy(), d.efc.id.numpy(), d.efc.force.numpy(), d.nefc.numpy()
    for w in range(nworld):
      mjdw = mjds[w]
      f_mj = _capstan_forces(mjm, mjdw.efc_type, mjdw.efc_id, mjdw.efc_force, mjdw.nefc)
      f_w = _capstan_forces(mjm, efc_type[w], efc_id[w], efc_force[w], nefc[w])
      self.assertGreater(np.max(np.abs(f_mj)), 0.0)
      np.testing.assert_allclose(f_w, f_mj, atol=_TOLERANCE * max(1.0, np.max(np.abs(f_mj))), err_msg=f"world {w}")
      np.testing.assert_allclose(qacc[w], mjdw.qacc, atol=_TOLERANCE * max(1.0, np.max(np.abs(mjdw.qacc))))
    if nworld > 1:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.product(
    solver_=("CG", "Newton"), jacobian=("dense", "sparse"), tensionref=("first", "last", "mean"), mode=("actuator", "elastic")
  )
  def test_capstan_finger(self, solver_, jacobian, tensionref, mode):
    """Capstan friction on one tendon matches MuJoCo for every reference rule."""
    mjm, mjd, m, d = test_data.fixture(xml=_capstan_finger_xml(tensionref, mode, solver_, jacobian), nworld=2)

    def perturb(w, mjdw):
      mjdw.qpos[:] = [0.2, 0.35, 0.25] if w == 0 else [0.3, 0.2, 0.4]
      mjdw.qvel[:] = [0.8, -0.4, 0.6] if w == 0 else [-0.5, 0.3, 0.2]
      if mjm.nu:
        mjdw.ctrl[:] = 15.0 if w == 0 else 9.0

    self._assert_forward(mjm, mjd, m, d, 2, perturb)

  @parameterized.product(solver_=("CG", "Newton"), cone=("pyramidal", "elliptic"), jacobian=("dense", "sparse"))
  def test_capstan_with_contacts(self, solver_, cone, jacobian):
    """Two frictional tendons, scalar frictionloss, joint limits and contacts together."""
    overrides = {
      "opt.solver": solver_,
      "opt.cone": cone,
      "opt.jacobian": jacobian,
      "opt.disableflags": int(types.DisableBit.WARMSTART),
      "opt.deterministic": int(types.DeterminismType.ALL),
    }
    mjm, mjd, m, d = test_data.fixture("tendon/capstan_finger.xml", nworld=2, overrides=overrides)

    def perturb(w, mjdw):
      mjdw.qpos[:] = [0.65, 0.45, 0.3, 0.05] if w == 0 else [0.55, 0.5, 0.35, 0.0]
      mjdw.qvel[:] = [0.3, -0.2, 0.4, 0.5] if w == 0 else [-0.2, 0.1, 0.3, -0.4]
      mjdw.ctrl[:] = [12.0, 3.0] if w == 0 else [8.0, 5.0]

    self._assert_forward(mjm, mjd, m, d, 2, perturb)

  def test_capstan_elliptic_unaligned_njmax(self):
    """Dense elliptic tiled JTDAJ stays in-bounds.

    Checks njmax % TILE_SIZE_K != 0.
    """
    slide_x = '<joint type="slide" axis="1 0 0"/>'
    balls = "\n".join(
      f'<body pos="{0.5 * i} 0 0.049"><joint type="slide" axis="0 0 1"/>'
      f"{slide_x if i == 0 else ''}"
      f'<geom size="0.05" condim="3" mass="1"/></body>'
      for i in range(5)
    )
    njmax = types.TILE_SIZE_JTDAJ_DENSE + 1
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton" cone="elliptic" jacobian="dense" tolerance="1e-6">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" friction="0.5 0.005 0.0001"/>
          {balls}
          <site name="s0" pos="0 1 0.5"/>
          <site name="p1" pos="0.2 1.15 0.5"/>
          <site name="p2" pos="0.4 0.85 0.5"/>
          <body pos="0.6 1 0.5">
            <joint type="slide" axis="1 0 0"/>
            <geom size="0.02" mass="1" contype="0" conaffinity="0"/>
            <site name="s1"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="200" springlength="0 0.4" tensionref="mean">
            <site site="s0"/>
            <site site="p1" capstan="0.4"/>
            <site site="p2" capstan="0.4"/>
            <site site="s1"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=2,
      njmax=njmax,
    )
    mjd.qvel[1], mjd.qvel[-1] = 2.0, 0.5
    mujoco.mj_forward(mjm, mjd)
    self.assertEqual((mjd.nefc, d.efc.type.shape), (njmax, (2, njmax)))
    self.assertGreater(d.njmax_pad, d.njmax)
    mjd1 = mujoco.MjData(mjm)
    mjd1.qvel[:] = mjd.qvel
    mjd1.qvel[1] = -2.0
    mujoco.mj_forward(mjm, mjd1)
    d.qvel.assign(np.stack([mjd.qvel, mjd1.qvel]).astype(np.float32))

    for arr in (d.nefc, d.efc.state):
      arr.fill_(-1)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    np.testing.assert_array_equal(d.nefc.numpy(), njmax)
    for w in range(2):
      self.assertIn(types.ConstraintState.CONE, d.efc.state.numpy()[w, :njmax])
    qacc_dense = d.qacc.numpy().copy()
    for w, ref in enumerate((mjd, mjd1)):
      np.testing.assert_allclose(qacc_dense[w], ref.qacc, atol=5e-3, rtol=5e-3)
    self.assertFalse(np.allclose(qacc_dense[0], qacc_dense[1]))

  def test_capstan_partial_njmax_overflow_forward(self):
    """Straddling a capstan block across njmax rejects the whole block cleanly.

    Checked on dense and sparse.
    """
    xml = """
    <mujoco>
      <worldbody>
        <site name="s0"/>
        <site name="p1" pos="0.2 0.2 0"/>
        <site name="p2" pos="0.4 -0.2 0"/>
        <site name="p3" pos="0.6 0.2 0"/>
        <body pos="0.8 0 0">
          <joint type="slide" axis="1 0 0" frictionloss="0.5"/>
          <geom size="0.05" mass="1"/>
          <site name="s1"/>
        </body>
      </worldbody>
      <tendon>
        <spatial stiffness="100" springlength="0 0.5">
          <site site="s0"/>
          <site site="p1" capstan="0.4"/>
          <site site="p2" capstan="0.4"/>
          <site site="p3" capstan="0.4"/>
          <site site="s1"/>
        </spatial>
      </tendon>
    </mujoco>
    """
    qpos = np.array([[0.0], [0.2]], dtype=np.float32)
    qvel = np.array([[0.5], [-0.5]], dtype=np.float32)
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjm_ref = mujoco.MjModel.from_xml_string(xml.replace(' capstan="0.4"', ""))
    mjds_ref = []
    for w in range(2):
      r = mujoco.MjData(mjm_ref)
      r.qpos[:], r.qvel[:] = qpos[w], qvel[w]
      mujoco.mj_forward(mjm_ref, r)
      mjds_ref.append(r)

    for jacobian in (mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE):
      mjm.opt.jacobian = jacobian
      m = mjw.put_model(mjm)
      m.opt.warn_overflow = 0
      d = mjw.make_data(mjm, nworld=2, njmax=3, njmax_nnz=20)
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      for arr, val in (
        (d.efc.type, 99),
        (d.efc.id, 99),
        (d.efc.D, wp.inf),
        (d.efc.pos, wp.inf),
        (d.efc.margin, wp.inf),
        (d.efc.vel, wp.inf),
        (d.efc.aref, wp.inf),
        (d.efc.frictionloss, 7.0),
        (d.capblock_efcadr, 0),
        (d.efc.J_rownnz if m.is_sparse else d.efc.J, 99 if m.is_sparse else wp.inf),
      ):
        arr.fill_(val)
      d.capblock_beta.assign(np.full((2, m.ncapblock, 8), 9.0, dtype=np.float32))
      mjw.forward(m, d)

      np.testing.assert_array_equal(d.nefc.numpy(), 4)
      np.testing.assert_array_equal(d.nf.numpy(), 4)
      np.testing.assert_array_equal(d.capblock_efcadr.numpy(), -1)
      np.testing.assert_array_equal(d.capblock_beta.numpy(), 0.0)
      tail = slice(1, d.njmax)
      np.testing.assert_array_equal(d.efc.type.numpy()[:, 0], types.ConstraintType.FRICTION_DOF)
      np.testing.assert_array_equal(d.efc.type.numpy()[:, tail], -1)
      np.testing.assert_array_equal(d.efc.id.numpy()[:, tail], -1)
      for arr in (d.efc.D, d.efc.pos, d.efc.margin, d.efc.vel, d.efc.aref, d.efc.frictionloss):
        np.testing.assert_array_equal(arr.numpy()[:, tail], 0.0)
      if m.is_sparse:
        self.assertTrue(np.all((d.overflow.numpy() & int(mjw.OverflowType.NJMAX_NNZ)) == 0))
        np.testing.assert_array_equal(d.efc.J_rownnz.numpy()[:, tail], 0)
        np.testing.assert_array_equal(d.efc.J_rowadr.numpy()[:, tail], d.njmax_nnz)
      else:
        np.testing.assert_array_equal(d.efc.J.numpy()[:, tail, : m.nv], 0.0)
      qacc = d.qacc.numpy()
      np.testing.assert_allclose(qacc, [r.qacc for r in mjds_ref], atol=1e-4, rtol=1e-4)
      np.testing.assert_allclose(d.qfrc_constraint.numpy(), [r.qfrc_constraint for r in mjds_ref], atol=1e-4, rtol=1e-4)
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters("CG", "Newton")
  def test_capstan_linesearch_light_scale(self, solver_):
    """Light capstan mechanism converges without an absolute 1e-6 floor on linesearch gtol."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="{solver_}" iterations="100" tolerance="1e-8" ls_tolerance="0.01">
          <flag warmstart="disable" island="disable"/>
        </option>
        <default>
          <geom contype="0" conaffinity="0"/>
          <site size="0.01"/>
        </default>
        <worldbody>
          <site name="b0" pos="-0.2 0 0.5"/>
          <site name="b1" pos="0.2 0 0.5"/>
          <body pos="-0.5 0 0"><joint type="slide" axis="0 0 -1"/><geom size="0.01" mass="1e-6"/><site name="s0"/></body>
          <body pos="0.5 0 0"><joint type="slide" axis="0 0 -1"/><geom size="0.01" mass="2e-6"/><site name="s1"/></body>
        </worldbody>
        <tendon>
          <spatial stiffness="1e-3" springlength="0 1.4">
            <site site="s0"/><site site="b0" capstan="0.4"/><site site="b1" capstan="0.4"/><site site="s1"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=2,
    )
    qpos0 = np.array([[0.05, 0.05], [0.02, 0.08]], dtype=np.float32)
    qvel0 = np.array([[0.5, -0.1], [-0.3, 0.7]], dtype=np.float32)
    d.qpos.assign(qpos0)
    d.qvel.assign(qvel0)
    d.qacc.fill_(wp.inf)
    d.efc.force.fill_(wp.inf)
    mjw.forward(m, d)
    qacc, efc_force = d.qacc.numpy(), d.efc.force.numpy()
    for w in range(2):
      mjdw = mujoco.MjData(mjm)
      mjdw.qpos[:], mjdw.qvel[:] = qpos0[w], qvel0[w]
      mujoco.mj_forward(mjm, mjdw)
      np.testing.assert_allclose(qacc[w], mjdw.qacc, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(efc_force[w, : mjdw.nefc], mjdw.efc_force, rtol=1e-4, atol=1e-9)
    self.assertFalse(np.allclose(qacc[0], qacc[1]))
    self.assertTrue(np.all(d.overflow.numpy() == 0))

  @parameterized.parameters("CG", "Newton")
  def test_capstan_rollout(self, solver_):
    """Fifty steps with capstan friction track MuJoCo."""
    mjm, _, m, d = test_data.fixture(xml=_capstan_finger_xml("mean", "actuator", solver_, "dense"), nworld=2)
    states = (
      ([0.2, 0.35, 0.25], [0.8, -0.4, 0.6], 15.0),
      ([0.1, 0.2, 0.15], [-0.5, 0.6, -0.3], 8.0),
    )
    mjds = []
    for qpos_w, qvel_w, ctrl_w in states:
      mjdw = mujoco.MjData(mjm)
      mjdw.qpos[:], mjdw.qvel[:], mjdw.ctrl[:] = qpos_w, qvel_w, ctrl_w
      mjds.append(mjdw)
    for field in ("qpos", "qvel", "ctrl"):
      getattr(d, field).assign(np.stack([getattr(mjdw, field) for mjdw in mjds]).astype(np.float32))
    for _ in range(50):
      for mjdw in mjds:
        mujoco.mj_step(mjm, mjdw)
      mjw.step(m, d)
    qpos, qvel = d.qpos.numpy(), d.qvel.numpy()
    for w, mjdw in enumerate(mjds):
      np.testing.assert_allclose(qpos[w], mjdw.qpos, atol=_TOLERANCE, err_msg=f"qpos world {w}")
      np.testing.assert_allclose(qvel[w], mjdw.qvel, atol=10 * _TOLERANCE, err_msg=f"qvel world {w}")
    self.assertFalse(np.allclose(qpos[0], qpos[1]))
    self.assertFalse(np.allclose(qvel[0], qvel[1]))

  @parameterized.product(
    solver_=("CG", "Newton"), tensionref=("first", "last", "mean"), integrator=("implicitfast", "discrete", "Euler")
  )
  def test_capstan_primalnoslip(self, solver_, tensionref, integrator):
    """Primal NoSlip on a partially sliding capstan chain beside a sticking joint matches MuJoCo."""
    xml = f"""
    <mujoco>
      <option solver="{solver_}" integrator="{integrator}" gravity="0 0 -10" tolerance="1e-8" iterations="500"
              noslip_iterations="50" noslip_tolerance="0">
        <flag primalnoslip="enable" island="disable"/>
      </option>
      <worldbody>
        <body pos="-1 0 0">
          <joint type="slide" axis="0 0 -1" damping="2"/>
          <geom size="0.04" mass="0.5" contype="0" conaffinity="0"/>
          <site name="s0"/>
        </body>
        <site name="p0" pos="-0.5 0 0.5"/>
        <body>
          <joint type="slide" axis="0 0 -1" damping="2"/>
          <geom size="0.04" mass="4" contype="0" conaffinity="0"/>
          <site name="s1"/>
        </body>
        <site name="p1" pos="0.5 0 0.5"/>
        <body pos="1 0 0">
          <joint type="slide" axis="0 0 -1" damping="2"/>
          <geom size="0.04" mass="1.5" contype="0" conaffinity="0"/>
          <site name="s2"/>
        </body>
        <body pos="0 3 0">
          <joint type="slide" axis="0 0 1" frictionloss="20"/>
          <geom size="0.04" mass="1" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
      <tendon>
        <spatial stiffness="400" springlength="2.76" tensionref="{tensionref}">
          <site site="s0"/>
          <site site="p0" capstan="0.05"/>
          <site site="s1" capstan="0.9"/>
          <site site="p1" capstan="0.9"/>
          <site site="s2"/>
        </spatial>
      </tendon>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=2)
    mjm_soft = copy.deepcopy(mjm)
    mjm_soft.opt.noslip_iterations = 0
    states = []
    for nstep in (40, 80):
      mjd_soft = mujoco.MjData(mjm_soft)
      for _ in range(nstep):
        mujoco.mj_step(mjm_soft, mjd_soft)
      mujoco.mj_forward(mjm_soft, mjd_soft)
      states.append(mjd_soft)

    def _set_state(w, dw):
      dw.qpos[:] = states[w].qpos
      dw.qvel[:] = states[w].qvel

    self._assert_forward(mjm, mjd, m, d, 2, _set_state)
    f_w = _capstan_forces(mjm, d.efc.type.numpy()[0], d.efc.id.numpy()[0], d.efc.force.numpy()[0], d.nefc.numpy()[0])
    f_soft = _capstan_forces(mjm, states[0].efc_type, states[0].efc_id, states[0].efc_force, states[0].nefc)
    self.assertGreater(np.max(np.abs(f_w - f_soft)), 4 * _TOLERANCE * max(1.0, np.max(np.abs(f_soft))))

  def test_capstan_dual_noslip_raises(self):
    """Direct dual noslip call on a capstan model raises NotImplementedError."""
    _, _, m, d = test_data.fixture("tendon/capstan.xml")
    with self.assertRaisesRegex(NotImplementedError, "dual noslip"):
      solver.noslip(m, d)

  @parameterized.parameters("CG", "Newton")
  def test_capstan_linked_large_beta(self, solver_):
    """High-capstan 5-bend chain (Sigma beta > 44) matches MuJoCo without overflow or NaN."""
    chain = '<site name="tip" pos="0.2 0 0"/>'
    for i in reversed(range(6)):
      z = -0.03 if i % 2 else 0.03
      chain = (
        f'<body pos="0.2 0 0"><joint axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" mass="0.2"/>'
        f'<site name="s{i}" pos="0 0 {z}"/>{chain}</body>'
      )
    bends = "".join(f'<site site="s{i}" capstan="12.0"/>' for i in range(1, 6))
    xml = f"""
    <mujoco>
      <option solver="{solver_}" jacobian="dense" integrator="discrete"/>
      <worldbody>{chain}</worldbody>
      <tendon>
        <spatial name="t" stiffness="200" springlength="0 0.5" tensionref="mean">
          <site site="s0"/>{bends}<site site="tip"/>
        </spatial>
      </tendon>
      <actuator><motor tendon="t"/></actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=2)

    def perturb(w, dw):
      dw.qpos[:] = [0.4, -0.5] * 3 if w == 0 else [-0.5, 0.4] * 3
      dw.qvel[:] = [1.0, -1.0] * 3 if w == 0 else [-2.0, 1.5, -1.5, 2.0, -1.0, 1.0]
      dw.ctrl[:] = 30.0 if w == 0 else -10.0

    self._assert_forward(mjm, mjd, m, d, 2, perturb)

  @parameterized.product(solver_=("CG", "Newton"), jacobian=("dense", "sparse"))
  def test_capstan_discrete_warmstart_best(self, solver_, jacobian):
    """Discrete warmstart selection counts capstan block costs and cuts solver iterations."""
    overrides = {
      "opt.solver": solver_,
      "opt.integrator": "discrete",
      "opt.jacobian": jacobian,
      "opt.disableflags": int(types.DisableBit.CONTACT),
    }
    mjm, _, m, d = test_data.fixture("tendon/capstan_finger.xml", nworld=2, overrides=overrides)
    mjm.wrap_capstan[mjm.wrap_capstan > 0] = 0.8
    mjm.tendon_stiffness[:] = 0.0
    mjm.tendon_damping[:] = 0.0
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=2)
    qpos = np.array([[0.2, 0.35, 0.25, 0.0], [0.3, 0.2, 0.4, 0.0]], dtype=np.float32)
    qvel = np.array([[0.8, -0.4, 0.6, 0.0], [-0.5, 0.3, 0.2, 0.0]], dtype=np.float32)
    ctrl = np.array([[15.0, 12.0], [9.0, 6.0]], dtype=np.float32)
    mjds = []
    for w in range(2):
      mjdw = mujoco.MjData(mjm)
      mjdw.qpos[:], mjdw.qvel[:], mjdw.ctrl[:] = qpos[w], qvel[w], ctrl[w]
      mujoco.mj_forward(mjm, mjdw)
      mjds.append(mjdw)
    warmstarts = np.stack([mjds[0].qacc.astype(np.float32), mjds[1].qacc_smooth.astype(np.float32) + 50.0])

    # iterations=0: world 0 keeps optimal warmstart; world 1 rejects bad warmstart for qacc_smooth.
    mjm.opt.iterations = m.opt.iterations = 0
    for w, mjdw in enumerate(mjds):
      mjdw.qacc_warmstart[:] = warmstarts[w]
      mujoco.mj_forward(mjm, mjdw)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.ctrl.assign(ctrl)
    d.qacc_warmstart.assign(warmstarts)
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    mjw.forward(m, d)
    _assert_eq(d.qacc.numpy()[0], mjds[0].qacc, "qacc_kept_w0", tol=1e-4)
    _assert_eq(d.qfrc_constraint.numpy()[0], mjds[0].qfrc_constraint, "qfrc_w0", tol=1e-3)
    _assert_eq(d.qacc.numpy()[1], d.qacc_smooth.numpy()[1], "qacc_rejected_w1", tol=1e-5)
    cap_f = _capstan_forces(mjm, mjds[0].efc_type, mjds[0].efc_id, mjds[0].efc_force, mjds[0].nefc)
    self.assertGreater(np.max(np.abs(cap_f)), 0.0)

    # iterations=30: optimal warmstart certifies in <=1 iteration, fewer than cold start or world 1.
    mjm.opt.iterations = m.opt.iterations = 30
    d.qacc_warmstart.zero_()
    mjw.forward(m, d)
    niter_cold = int(d.solver_niter.numpy()[0])
    d.qacc_warmstart.assign(np.stack([d.qacc.numpy()[0], d.qacc_smooth.numpy()[1] + 50.0]))
    mjw.forward(m, d)
    niter = d.solver_niter.numpy()
    self.assertLessEqual(int(niter[0]), 1)
    self.assertLess(int(niter[0]), niter_cold)
    self.assertLess(int(niter[0]), int(niter[1]))

  @parameterized.parameters(("Newton", "elliptic", "dense"), ("CG", "elliptic", "sparse"))
  def test_capstan_cone_poison_invariance(self, solver_, cone, jacobian):
    """Poisoning cone_*/search before solve is bit-identical to unpoisoned on CONE capstan rows."""
    overrides = {
      "opt.solver": solver_,
      "opt.cone": cone,
      "opt.jacobian": jacobian,
      "opt.disableflags": int(types.DisableBit.WARMSTART),
      "opt.deterministic": int(types.DeterminismType.ALL),
    }
    mjm, _, _, _ = test_data.fixture("tendon/capstan_finger.xml", nworld=2, overrides=overrides)
    mjm.wrap_capstan[mjm.wrap_capstan > 0] = [0.02, 5.0, 5.0, 0.02, 5.0, 5.0]
    m = mjw.put_model(mjm)
    qpos = np.array([[0.65, 0.45, 0.3, 0.05], [0.55, 0.5, 0.35, 0.0]], dtype=np.float32)
    qvel = np.array([[0.3, -0.2, 0.4, 0.5], [-0.2, 0.1, 0.3, -0.4]], dtype=np.float32)
    ctrl = np.array([[12.0, 3.0], [8.0, 5.0]], dtype=np.float32)

    def run(poison):
      d_run = mjw.make_data(mjm, nworld=2)
      d_run.qpos.assign(qpos)
      d_run.qvel.assign(qvel)
      d_run.ctrl.assign(ctrl)
      orig = solver.create_solver_context

      def poisoned(*args, **kwargs):
        ctx = orig(*args, **kwargs)
        if poison is not None:
          fval, ival = poison
          ctx.search.fill_(fval)
          if solver_ == "Newton" and cone == "elliptic" and jacobian == "dense":
            self.assertIsNotNone(ctx.cone_coef)
          if ctx.cone_coef is not None:
            ctx.cone_coef.fill_(types.vec6(fval, fval, fval, fval, fval, fval))
            ctx.cone_weight.fill_(fval)
            ctx.cone_base.fill_(ival)
        return ctx

      with mock.patch.object(solver, "create_solver_context", poisoned):
        mjw.forward(m, d_run)
      return d_run

    d_ref = run(None)
    nefc, etype, estate = d_ref.nefc.numpy(), d_ref.efc.type.numpy(), d_ref.efc.state.numpy()
    self.assertTrue(
      any(
        np.any(
          estate[w, : nefc[w]][etype[w, : nefc[w]] == int(types.ConstraintType.FRICTION_CAPSTAN)]
          == int(types.ConstraintState.CONE)
        )
        for w in range(2)
      )
    )
    for poison in ((float("nan"), -999), (1.0e20, 999)):
      d_p = run(poison)
      for name in ("qacc", "qfrc_constraint"):
        np.testing.assert_array_equal(getattr(d_p, name).numpy().view(np.uint32), getattr(d_ref, name).numpy().view(np.uint32))
      np.testing.assert_array_equal(d_p.efc.force.numpy().view(np.uint32), d_ref.efc.force.numpy().view(np.uint32))
      np.testing.assert_array_equal(d_p.efc.state.numpy(), estate)
      np.testing.assert_array_equal(d_p.solver_niter.numpy(), d_ref.solver_niter.numpy())

  def test_capstan_sparse_large_nv_and_put_data(self):
    """Capstan CONE rows work on sparse nv>96 blocked Cholesky.

    Covers full and padded put_data and jtdaj_adr exclusion.
    """
    pad = "".join(
      f'<body pos="{0.05 * i} 0.3 0.5"><joint axis="0 1 0"/><geom size="0.01" mass="0.01" contype="0" conaffinity="0"/></body>'
      for i in range(98)
    )
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton" integrator="Euler" jacobian="sparse" tolerance="1e-6"/>
        <worldbody>
          {pad}
          <body pos="0 0 0.2">
            <site name="f0" pos="-0.02 0 -0.015"/>
            <body>
              <joint axis="0 1 0" damping="0.02"/>
              <geom type="capsule" fromto="0 0 0 0.06 0 0" size="0.01" mass="0.05" contype="0" conaffinity="0"/>
              <site name="f1" pos="0.01 0 -0.015"/><site name="f2" pos="0.05 0 -0.015"/>
              <body pos="0.06 0 0">
                <joint axis="0 1 0" damping="0.02"/>
                <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.009" mass="0.03" contype="0" conaffinity="0"/>
                <site name="f3" pos="0.02 0 -0.012"/><site name="f4" pos="0.045 0 -0.012"/>
              </body>
            </body>
          </body>
        </worldbody>
        <tendon>
          <spatial name="flex" tensionref="first" stiffness="80" springlength="0.05">
            <site site="f0"/><site site="f1" capstan="0.02"/><site site="f2" capstan="50"/>
            <site site="f3" capstan="50"/><site site="f4"/>
          </spatial>
        </tendon>
        <actuator><motor tendon="flex" gear="-1"/></actuator>
      </mujoco>
      """,
      overrides={"opt.deterministic": int(types.DeterminismType.ALL)},
      nworld=2,
    )
    d.qacc_warmstart.zero_()
    mjd1 = mujoco.MjData(mjm)
    mjd.qpos[-2:], mjd.qvel[-2:], mjd.ctrl[:] = [0.35, 0.25], [5.0, 0.0], [2.0]
    mjd1.qpos[-2:], mjd1.qvel[-2:], mjd1.ctrl[:] = [0.25, 0.4], [-3.0, 2.0], [3.5]
    mjds = (mjd, mjd1)
    for ref in mjds:
      mujoco.mj_forward(mjm, ref)
    d.qpos.assign(np.stack([ref.qpos for ref in mjds]).astype(np.float32))
    d.qvel.assign(np.stack([ref.qvel for ref in mjds]).astype(np.float32))
    d.ctrl.assign(np.stack([ref.ctrl for ref in mjds]).astype(np.float32))
    for arr in (d.nefc, d.efc.type, d.efc.state):
      arr.fill_(-1)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    nefc = d.nefc.numpy()
    etype = d.efc.type.numpy()
    estate = d.efc.state.numpy()
    qacc = d.qacc.numpy()
    for w, ref in enumerate(mjds):
      nw = int(nefc[w])
      cap_states = estate[w, :nw][etype[w, :nw] == int(types.ConstraintType.FRICTION_CAPSTAN)]
      self.assertIn(types.ConstraintState.CONE, cap_states)
      np.testing.assert_allclose(qacc[w], ref.qacc, atol=_TOLERANCE * max(1.0, np.max(np.abs(ref.qacc))))
    self.assertFalse(np.allclose(qacc[0], qacc[1]))

    # put_data + sparse solve with partial block (omitted bend 0) at nv > 96.
    mjm.wrap_capstan[1] = 0.0
    mjd_p = mujoco.MjData(mjm)
    mjd_p.qpos[-2:], mjd_p.qvel[-2:], mjd_p.ctrl[:] = [0.35, 0.25], [5.0, 0.0], [2.0]
    mujoco.mj_forward(mjm, mjd_p)
    d_p = mjw.put_data(mjm, mjd_p)
    ten_nnz = int(mjm.ten_J_rownnz[0])
    self.assertEqual(int(d_p.nefc.numpy()[0]), 2)
    np.testing.assert_array_equal(d_p.efc.J_rownnz.numpy()[0, :2], [ten_nnz] * 2)
    d_p.efc.force.zero_()
    d_p.qacc.zero_()
    mjw.solve(mjw.put_model(mjm), d_p)
    np.testing.assert_allclose(d_p.qacc.numpy()[0], mjd_p.qacc, rtol=1e-3, atol=1e-3)

    # put_data + sparse Newton solve excludes capstan rows from jtdaj_adr.
    overrides = {
      "opt.solver": "Newton",
      "opt.cone": "elliptic",
      "opt.integrator": "Euler",
      "opt.jacobian": "sparse",
      "opt.disableflags": int(types.DisableBit.WARMSTART),
    }
    mjm2, mjd2, _, _ = test_data.fixture("tendon/capstan_finger.xml", overrides=overrides)
    mjm2.wrap_capstan[mjm2.wrap_capstan > 0] = [0.02, 5.0, 5.0, 0.02, 5.0, 5.0]
    m2 = mjw.put_model(mjm2)
    mjd2.qpos[:], mjd2.qvel[:], mjd2.ctrl[:] = [0.65, 0.45, 0.3, 0.05], [0.3, -0.2, 0.4, 0.5], [12.0, 3.0]
    mujoco.mj_forward(mjm2, mjd2)
    d2 = mjw.put_data(mjm2, mjd2)
    adr = d2.efc.jtdaj_adr.numpy()[0, : int(d2.efc.jtdaj_nblock.numpy()[0])]
    self.assertNotIn(types.ConstraintType.FRICTION_CAPSTAN, d2.efc.type.numpy()[0, adr])
    mjw.solve(m2, d2)
    nefc2 = int(d2.nefc.numpy()[0])
    mask2 = d2.efc.type.numpy()[0, :nefc2] == int(types.ConstraintType.FRICTION_CAPSTAN)
    self.assertIn(types.ConstraintState.CONE, d2.efc.state.numpy()[0, :nefc2][mask2])
    np.testing.assert_allclose(d2.qacc.numpy()[0], mjd2.qacc, atol=_TOLERANCE * max(1.0, np.max(np.abs(mjd2.qacc))))

  @parameterized.product(solver_=("CG", "Newton"), jacobian=("dense", "sparse"))
  def test_capstan_hinged_sheave(self, solver_, jacobian):
    """Hinged sheave, spinning helical drum, discrete rollout, and runtime wrap_capstan zeroing."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="{solver_}" jacobian="{jacobian}" integrator="discrete" gravity="0 0 -10"/>
        <worldbody>
          <body>
            <joint name="sheave_j" axis="0 1 0" frictionloss="0.5"/>
            <geom name="sheave" type="cylinder" size="0.15 0.3" euler="90 0 0" mass="0.5"/>
          </body>
          <site name="side_sh" pos="0 0 0.3"/>
          <body pos="-0.2 0 -0.6">
            <joint type="slide" axis="0 0 1"/><geom size="0.05" mass="1"/><site name="w_l" pos="0 0 0.1"/>
          </body>
          <body pos="0.2 0 -0.6">
            <joint type="slide" axis="0 0 1"/><geom size="0.05" mass="3"/><site name="w_r" pos="0 0 0.1"/>
          </body>
          <body pos="1 0 0">
            <joint name="drum_j" axis="0 1 0"/>
            <geom name="drum" type="cylinder" size="0.15 0.4" euler="90 0 0" mass="0.4"/>
          </body>
          <site name="side_dr" pos="1 0 0.3"/>
          <site name="d_l" pos="0.7 -0.2 -0.4"/>
          <site name="d_r" pos="1.3 0.25 -0.4"/>
        </worldbody>
        <tendon>
          <spatial stiffness="1500" springlength="0 0.5" tensionref="mean">
            <site site="w_l"/><geom geom="sheave" sidesite="side_sh" capstan="0.35"/><site site="w_r"/>
          </spatial>
          <spatial stiffness="1500" springlength="0 0.5" tensionref="first">
            <site site="d_l"/><geom geom="drum" sidesite="side_dr" capstan="0.4"/><site site="d_r"/>
          </spatial>
        </tendon>
        <actuator>
          <motor joint="sheave_j"/>
          <motor joint="drum_j"/>
        </actuator>
      </mujoco>
      """,
      nworld=2,
    )

    def perturb(w, dw):
      dw.qvel[:] = [3.0, 0.2, -0.2, 4.0] if w == 0 else [0.0, 0.5, -0.5, -2.0]
      dw.ctrl[:] = [0.0, 1.5] if w == 0 else [-12.0, -2.0]

    self._assert_forward(mjm, mjd, m, d, 2, perturb)

    # 20-step discrete rollout across both worlds.
    mjds = []
    for w in range(2):
      dw = mujoco.MjData(mjm)
      perturb(w, dw)
      mjds.append(dw)
    for field in ("qpos", "qvel", "ctrl"):
      getattr(d, field).assign(np.stack([getattr(dw, field) for dw in mjds]).astype(np.float32))
    d.qacc_warmstart.zero_()
    for _ in range(20):
      for dw in mjds:
        mujoco.mj_step(mjm, dw)
      mjw.step(m, d)
    qpos, qvel = d.qpos.numpy(), d.qvel.numpy()
    for w, dw in enumerate(mjds):
      np.testing.assert_allclose(qpos[w], dw.qpos, atol=_TOLERANCE, err_msg=f"qpos world {w}")
      np.testing.assert_allclose(qvel[w], dw.qvel, atol=10 * _TOLERANCE, err_msg=f"qvel world {w}")
    self.assertFalse(np.allclose(qpos[0], qpos[1]))
    self.assertFalse(np.allclose(qvel[0], qvel[1]))

    # Runtime wrap_capstan = 0 disables geom friction cleanly.
    m.wrap_capstan.zero_()
    mjm.wrap_capstan[:] = 0.0
    for dw in mjds:
      mujoco.mj_forward(mjm, dw)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    qacc = d.qacc.numpy()
    for w, dw in enumerate(mjds):
      np.testing.assert_allclose(qacc[w], dw.qacc, atol=_TOLERANCE, err_msg=f"qacc world {w}")
    self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.product(solver_=("CG", "Newton"), tensionref=("first", "mean"))
  def test_capstan_wrapping_chain_liftoff(self, solver_, tensionref):
    """3-idler wrapping chain with partial/full lift-off across worlds and dynamic crossing."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="{solver_}" jacobian="dense" gravity="0 0 -10"/>
        <worldbody>
          <site name="s0" pos="-0.8 0 -0.2"/>
          <body pos="-0.3 0 0.05">
            <joint type="slide" axis="0 0 1"/><geom name="i0" type="cylinder" size="0.1 0.3" euler="90 0 0"/>
            <site name="side0" pos="0 0 0.2"/>
          </body>
          <body pos="0 0 0.15">
            <joint type="slide" axis="0 0 1"/><geom name="i1" type="cylinder" size="0.1 0.3" euler="90 0 0"/>
            <site name="side1" pos="0 0 0.2"/>
          </body>
          <body pos="0.3 0 0.05">
            <joint type="slide" axis="0 0 1"/><geom name="i2" type="cylinder" size="0.1 0.3" euler="90 0 0"/>
            <site name="side2" pos="0 0 0.2"/>
          </body>
          <body pos="0.8 0 -0.4">
            <joint type="slide" axis="0 0 1"/><geom size="0.06" mass="2"/><site name="s1" pos="0 0 0.2"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="1500" springlength="0 1.4" tensionref="{tensionref}">
            <site site="s0"/>
            <geom geom="i0" sidesite="side0" capstan="0.25"/>
            <geom geom="i1" sidesite="side1" capstan="0.3"/>
            <geom geom="i2" sidesite="side2" capstan="0.2"/>
            <site site="s1"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=4,
    )
    qposes = ([0.05, 0.1, 0.05, -0.1], [0.15, -0.45, 0.15, -0.1], [-0.45, -0.45, 0.2, -0.1], [0.0, 0.02, 0.0, -0.15])

    def perturb(w, dw):
      dw.qpos[:] = qposes[w]
      if w == 3:
        dw.qvel[:] = [0.0, -2.5, 0.0, -0.5]

    self._assert_forward(mjm, mjd, m, d, 4, perturb)
    mjds = []
    for w in range(4):
      dw = mujoco.MjData(mjm)
      perturb(w, dw)
      mjds.append(dw)
    d.qpos.assign(np.stack([dw.qpos for dw in mjds]).astype(np.float32))
    d.qvel.assign(np.stack([dw.qvel for dw in mjds]).astype(np.float32))
    d.qacc_warmstart.zero_()
    for _ in range(25):
      for dw in mjds:
        mujoco.mj_step(mjm, dw)
      mjw.step(m, d)
    qpos, qvel = d.qpos.numpy(), d.qvel.numpy()
    for w, dw in enumerate(mjds):
      np.testing.assert_allclose(qpos[w], dw.qpos, atol=_TOLERANCE, err_msg=f"qpos world {w}")
      np.testing.assert_allclose(qvel[w], dw.qvel, atol=10 * _TOLERANCE, err_msg=f"qvel world {w}")
    for i in range(4):
      for j in range(i + 1, 4):
        self.assertFalse(np.allclose(qpos[i], qpos[j]))

  @parameterized.product(solver_=("CG", "Newton"), jacobian=("dense", "sparse"))
  def test_capstan_slack_state(self, solver_, jacobian):
    """Slack capstan blocks (c <= 0.0) report SATISFIED state in forward and inverse, matching C."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="{solver_}" jacobian="{jacobian}" gravity="0 0 0"/>
        <worldbody>
          <site name="s0" pos="-0.2 0 0.2"/>
          <body pos="0 0 0.2">
            <joint type="slide" axis="1 0 0"/><geom size="0.05" mass="1"/><site name="p1" pos="0 0 0.1"/>
          </body>
          <body pos="0.2 0 0.2">
            <joint type="slide" axis="1 0 0"/><geom size="0.05" mass="1"/><site name="p2" pos="0 0 -0.1"/>
          </body>
          <site name="s1" pos="0.4 0 0.2"/>
        </worldbody>
        <tendon>
          <spatial stiffness="200" springlength="0 1.2" tensionref="mean">
            <site site="s0"/><site site="p1" capstan="0.4"/><site site="p2" capstan="0.4"/><site site="s1"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=2,
    )
    qpos = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    qvel = np.array([[0.5, -0.5], [0.5, -0.5]], dtype=np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    for arr in (d.nefc, d.efc.type, d.efc.state):
      arr.fill_(-1)
    d.efc.force.fill_(wp.inf)
    mjw.forward(m, d)
    mjd0 = mujoco.MjData(mjm)
    mjd0.qpos[:], mjd0.qvel[:] = qpos[0], qvel[0]
    mujoco.mj_forward(mjm, mjd0)
    self.assertLessEqual(float(mjd0.ten_tref[0]), 0.0)
    mask_c = mjd0.efc_type[: mjd0.nefc] == int(types.ConstraintType.FRICTION_CAPSTAN)
    np.testing.assert_array_equal(mjd0.efc_state[: mjd0.nefc][mask_c], int(types.ConstraintState.SATISFIED))

    nefc, etype, estate = d.nefc.numpy(), d.efc.type.numpy(), d.efc.state.numpy()
    m0 = etype[0, : nefc[0]] == int(types.ConstraintType.FRICTION_CAPSTAN)
    m1 = etype[1, : nefc[1]] == int(types.ConstraintType.FRICTION_CAPSTAN)
    self.assertEqual((int(m0.sum()), int(m1.sum())), (2, 2))
    np.testing.assert_array_equal(estate[0, : nefc[0]][m0], int(types.ConstraintState.SATISFIED))
    np.testing.assert_array_equal(d.efc.force.numpy()[0, : nefc[0]][m0], 0.0)
    self.assertTrue(np.all(estate[1, : nefc[1]][m1] != int(types.ConstraintState.SATISFIED)))

    for arr in (d.nefc, d.efc.type, d.efc.state):
      arr.fill_(-1)
    mjw.inverse(m, d)
    n0 = int(d.nefc.numpy()[0])
    mi = d.efc.type.numpy()[0, :n0] == int(types.ConstraintType.FRICTION_CAPSTAN)
    np.testing.assert_array_equal(d.efc.state.numpy()[0, :n0][mi], int(types.ConstraintState.SATISFIED))

  @parameterized.product(graph_conditional=(True, False), primalnoslip=(False, True))
  def test_capstan_graph_capture(self, graph_conditional, primalnoslip):
    """Captured capstan steps (and ls_iterations=0 forward) match eager and MuJoCo."""
    flag_pns = "enable" if primalnoslip else "disable"
    ns_iter = 2 if primalnoslip else 0
    xml = f"""
    <mujoco>
      <option solver="Newton" integrator="implicitfast" tolerance="1e-6"
              iterations="12" ls_iterations="6" noslip_iterations="{ns_iter}" noslip_tolerance="1e-6">
        <flag primalnoslip="{flag_pns}" island="disable"/>
      </option>
      <default><geom contype="0" conaffinity="0"/><site size="0.01"/></default>
      <worldbody>
        <body pos="-0.5 0 0">
          <joint type="slide" axis="0 0 -1" damping="1"/><geom size="0.04" mass="0.8"/><site name="s0"/>
        </body>
        <site name="p0" pos="-0.2 0 0.6"/>
        <site name="p1" pos="0.2 0 0.6"/>
        <body pos="0.5 0 0">
          <joint type="slide" axis="0 0 -1" damping="1"/><geom size="0.04" mass="2.2"/><site name="s1"/>
        </body>
      </worldbody>
      <tendon>
        <spatial stiffness="400" damping="5" springlength="0 1.45" tensionref="mean">
          <site site="s0"/><site site="p0" capstan="0.4"/><site site="p1" capstan="0.35"/><site site="s1"/>
        </spatial>
      </tendon>
    </mujoco>
    """
    qpos0 = np.array([[0.05, 0.05], [0.02, 0.12]], dtype=np.float32)
    qvel0 = np.array([[0.4, -0.2], [-1.5, 2.5]], dtype=np.float32)
    ov = {"opt.graph_conditional": graph_conditional}
    mjm, _, m, d_cap = test_data.fixture(xml=xml, nworld=2, overrides=ov)
    m.opt.warn_overflow &= ~int(types.OverflowType.LS_ITERATIONS | types.OverflowType.ITERATIONS)

    def reset_state(d_target):
      d_target.qpos.assign(qpos0)
      d_target.qvel.assign(qvel0)
      d_target.qacc_warmstart.zero_()

    reset_state(d_cap)
    mjw.step(m, d_cap)  # warm up before capture
    reset_state(d_cap)
    with wp.ScopedCapture() as capture:
      mjw.step(m, d_cap)
    reset_state(d_cap)
    for _ in range(4):
      wp.capture_launch(capture.graph)

    _, _, _, d_eager = test_data.fixture(xml=xml, nworld=2, overrides=ov)
    reset_state(d_eager)
    for _ in range(4):
      mjw.step(m, d_eager)
    cap_qpos, cap_qvel = d_cap.qpos.numpy(), d_cap.qvel.numpy()
    np.testing.assert_allclose(cap_qpos, d_eager.qpos.numpy(), atol=1e-6)
    np.testing.assert_allclose(cap_qvel, d_eager.qvel.numpy(), atol=1e-5)
    np.testing.assert_allclose(d_cap.qacc.numpy(), d_eager.qacc.numpy(), atol=1e-4)
    for w in range(2):
      mjdw = mujoco.MjData(mjm)
      mjdw.qpos[:], mjdw.qvel[:] = qpos0[w], qvel0[w]
      for _ in range(4):
        mujoco.mj_step(mjm, mjdw)
      np.testing.assert_allclose(cap_qpos[w], mjdw.qpos, atol=5e-4)
      np.testing.assert_allclose(cap_qvel[w], mjdw.qvel, atol=5e-3)
    self.assertFalse(np.allclose(cap_qpos[0], cap_qpos[1]))

    if not primalnoslip:
      m.opt.ls_iterations = 0
      reset_state(d_cap)
      mjw.forward(m, d_cap)
      qacc_f = d_cap.qacc.numpy().copy()
      self.assertTrue(np.all(np.isfinite(qacc_f)))
      with wp.ScopedCapture() as cap_ls0:
        mjw.forward(m, d_cap)
      d_cap.qacc.zero_()
      wp.capture_launch(cap_ls0.graph)
      np.testing.assert_allclose(d_cap.qacc.numpy(), qacc_f, atol=1e-6)

    # Nested capture forcing the inner capstan zoom loop off-table inside _solve.
    mjmz, _, mz, dz_c = test_data.fixture(
      xml=f"""<mujoco><option solver="Newton" gravity="0 0 0" tolerance="1e-6" iterations="1" ls_iterations="6"
        ls_tolerance="1e-2" noslip_iterations="{ns_iter}" noslip_tolerance="1e-6">
        <flag primalnoslip="{flag_pns}" island="disable"/></option>
        <default><geom contype="0" conaffinity="0" size="0.05"/><site size="0.01"/></default>
        <worldbody><site name="s0" pos="-0.3 0 -0.3"/><site name="s1" pos="0.3 0 -0.3"/>
          <body pos="-0.1 0 0"><joint type="slide" axis="1 0 0"/><geom/><site name="p1"/></body>
          <body pos="0.1 0 0"><joint type="slide" axis="1 0 0"/><geom/><site name="p2"/></body></worldbody>
        <tendon><spatial stiffness="200" springlength="0 0.2" tensionref="mean" solreffriction="0.002 1"
          solimpfriction="0.99 0.99 0.001"><site site="s0"/><site site="p1" capstan="0.02"/>
          <site site="p2" capstan="3.0"/><site site="s1"/></spatial></tendon></mujoco>""",
      nworld=2,
      overrides=ov,
    )
    mz.opt.warn_overflow &= ~int(types.OverflowType.LS_ITERATIONS | types.OverflowType.ITERATIONS)

    def prep_z(dt, ct):
      for a in (dt.qpos, dt.qvel, dt.qacc_warmstart, ct.cap_ls_pts, ct.cap_ls_iter):
        a.zero_()
      dt.qfrc_applied.assign(np.array([[400.0, 15.0], [500.0, 20.0]], np.float32))
      mjw.forward(mz, dt)
      mjw.fwd_acceleration(mz, dt)
      dt.ten_tref.assign(dt.ten_tref.numpy() * 5.0)
      dt.qacc.fill_(wp.inf)
      dt.efc.force.fill_(wp.inf)

    dz_e = mjw.make_data(mjmz, nworld=2, nconmax=dz_c.naconmax // 2, njmax=dz_c.njmax)
    cc, ce = solver.create_solver_context(mz, dz_c, True), solver.create_solver_context(mz, dz_e, True)
    for dt, ct, mode in ((dz_c, cc, 0), (dz_c, cc, 1), (dz_c, cc, 2), (dz_e, ce, 0)):
      prep_z(dt, ct)
      if mode == 1:
        with wp.ScopedCapture() as cap_s:
          solver._solve(mz, dt, ct)
      else:
        wp.capture_launch(cap_s.graph) if mode == 2 else solver._solve(mz, dt, ct)
    tn, ta, qc = cc.cap_tab_n.numpy(), cc.cap_tab_a.numpy(), dz_c.qacc.numpy()
    self.assertTrue(all(tn[w, 0] >= 1 and 4.0 <= float(ta[w, 0, tn[w, 0]]) < 1e29 for w in range(2)))
    self.assertTrue(np.all(cc.cap_ls_iter.numpy() > 0) and np.all(np.abs(cc.cap_ls_pts.numpy()[:, 1:, 0, 1]) > 0))
    np.testing.assert_allclose(qc, dz_e.qacc.numpy(), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(dz_c.efc.force.numpy(), dz_e.efc.force.numpy(), rtol=1e-5, atol=1e-4)
    self.assertFalse(np.allclose(qc[0], qc[1]))

  def test_capstan_ls_bounds_clamp(self):
    """Capstan linesearch kernels clamp nacon/capacity and elliptic addresses.

    Uses true 1-element arrays for nacon/capacity.
    """
    z, fl, wa, ell = wp.zeros, wp.full, wp.array, types.ConeType.ELLIPTIC
    fr, ar = [1.0, 1.0, 0.1, 0.1, 0.1], [0, 1, 2, -1, -1, -1]
    f1, f2 = wa([fr], dtype=types.vec5), wa([fr, fr], dtype=types.vec5)
    d1, d2, a1, a2 = wa([3], dtype=int), wa([3, 3], dtype=int), wa([ar], dtype=int), wa([ar, ar], dtype=int)
    et = fl((1, 3), int(types.ConstraintType.CONTACT_ELLIPTIC), int)
    ja, jv = wa([[-3.0, 0.5, 0.5]], float), wa([[1.0, 2.0, 0.0]], float)
    seed = np.array([[[4.0, -4.0, 1.0], [-3.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], np.float32)
    z0, n3, tol, one = z(1, int), wa([3], int), wa([1e-6], float), wa([1.0], float)
    efd, eff, tn, ta, tq = fl((1, 3), 2.0, float), z((1, 3), float), z((1, 1), int), z((1, 1, 2), float), z((1, 1, 2), wp.vec3)

    def run_all(fric, dim, addr, eid, nacon, disc=False, rest=True, both_fused=False):
      mid = [one, 0, z0, z0, n3, fric, addr, et, fl((1, 3), eid, int), efd, eff, 3, wa([nacon], int)]
      qo, dp0, zf, zb = wa(seed.copy(), dtype=wp.vec3), fl(1, wp.inf, wp.vec3), z(1, float), z(1, bool)
      in0 = [
        1,
        tol,
        tol,
        *mid[:5],
        z((1, 1), float),
        fric,
        dim,
        *mid[6:11],
        z((1, 1), float),
        3,
        mid[12],
        one,
        ja,
        fl((1, 1), 1.0, float),
        one,
        z((1, 1), float),
        jv,
        zb,
        z((1, 1, 1), wp.vec3),
      ]
      out0 = [qo, zf, z(1, float), z((1, 4), float), z(1, bool), z(1, bool), z(1, int), z(1, wp.vec3), dp0, z(1, float)]
      wp.launch_tiled(solver._capstan_ls_p0_kernel(ell, disc), dim=1, inputs=in0, outputs=out0, block_dim=32)
      res = [qo.numpy(), dp0.numpy()[0]]
      if rest:
        ci, ai, li = z(1, bool), fl(1, wp.inf), fl(1, wp.inf, wp.vec3)
        ini = [
          *mid,
          ja,
          jv,
          wa(seed.copy(), dtype=wp.vec3),
          z((1, 1, 1), wp.vec3),
          tn,
          ta,
          tq,
          wa([[0.0, -1.0, 0.5]], wp.vec3),
          tol,
          wa([[0.0, -1.0, 1.0]], wp.vec3),
        ]
        outi = [ai, zf, fl((1, 4), 1.0, float), z(1, bool), ci, li, z(1, wp.vec3), z((1, 2), float)]
        wp.launch_tiled(solver._capstan_ls_init_bracket_kernel(4, ell, disc), dim=1, inputs=ini, outputs=outi, block_dim=32)
        c_i, a_i = bool(ci.numpy()[0]), float(ai.numpy()[0])
        res.append((c_i, a_i if a_i != np.inf else float(li.numpy()[0, 0])))
        for fused in (False, True) if both_fused else (False,):
          cz, az, lz = z(1, bool), fl(1, wp.inf), wa([[0.0, -1.0, 1.0]], wp.vec3)
          inz = [
            *mid,
            fl((1, 1), -1, int),
            ja,
            jv,
            wa(seed.copy(), dtype=wp.vec3),
            z((1, 3, 1), wp.vec3),
            tn,
            ta,
            tq,
            wa([[0.0, -0.5, 0.5]], wp.vec3),
            tol,
          ]
          outz = [
            az,
            zf,
            wa([[0.25, 0.75, 0.5, 0.0]], float),
            z(1, bool),
            cz,
            lz,
            wa([[0.5, 1.0, 1.0]], wp.vec3),
            wa([[0.0, 2.0]], float),
            z(1, int),
            z(1, int),
          ]
          wp.launch_tiled(solver._capstan_ls_zoom_kernel(4, ell, disc, fused), dim=1, inputs=inz, outputs=outz, block_dim=32)
          c_z, a_z = bool(cz.numpy()[0]), float(az.numpy()[0])
          res.append((c_z, a_z if a_z != np.inf else float(lz.numpy()[0, 0])))
      return res

    for fric, dim, addr, eid, nacon, rest in (
      (f2, d2, a2, 1, 1, True),
      (f1, d1, a1, 0, 0, True),
      (f1, d1, a1, 1, 5, True),
      (f1, d1, a1, -1, 5, True),
      (f1, d1, a1, 1 << 28, 5, True),
      (f1, d2, a2, 1, 5, True),
      (f2, d1, a2, 1, 5, False),
      (f2, d2, a1, 1, 5, True),
    ):
      out = run_all(fric, dim, addr, eid, nacon, rest=rest, both_fused=True)
      self.assertTrue(np.array_equal(out[0], seed) and np.all(out[1] == 0.0))
      if rest:
        self.assertEqual(out[2:], [(True, 1.0), (True, 0.5), (True, 0.5)])
    for row in ([0, -1, -1, -1, -1, -1], [0, 1, -1, -1, -1, -1], [0, 1 << 28, 1 << 28, -1, -1, -1]):
      for disc in (False, True):
        q, d0, (_, ai), (_, az) = run_all(f1, d1, wa([row], int), 0, 1, disc=disc)
        self.assertTrue(np.all(np.isfinite(q)) and np.all(np.isfinite(d0)) and np.isfinite(ai) and np.isfinite(az))
    _, d0, (ci, _), (_, az) = run_all(f1, d1, a1, 0, 1)
    self.assertTrue(float(np.linalg.norm(d0)) > 0.0 and not ci and abs(az - 0.5) > 1e-3)

  def test_capstan_failure_fallback(self):
    """Capstan failure fallback cases.

    Covers warmstart njmax clamp, sig=-1 linesearch setup deferral, and Hessian column-solve failure
    fallback.
    """
    _, _, m, d = test_data.fixture(
      xml="""<mujoco><option solver="Newton" gravity="0 0 0"/><default><geom size="0.05"/></default>
        <worldbody><site name="s0" pos="-0.2 0 0.2"/><site name="s1" pos="0.4 0 0.2"/>
          <body pos="0 0 0.2"><joint type="slide" axis="1 0 0"/><geom/><site name="p1" pos="0 0 0.1"/></body>
          <body pos="0.2 0 0.2"><joint type="slide" axis="1 0 0"/><geom/><site name="p2" pos="0 0 -0.1"/></body></worldbody>
        <tendon><spatial stiffness="200" springlength="0 0.2" tensionref="mean"><site site="s0"/>
          <site site="p1" capstan="0.4"/><site site="p2" capstan="0.4"/><site site="s1"/></spatial></tendon></mujoco>""",
    )
    mjw.fwd_position(m, d)
    e0, mp = int(d.capblock_efcadr.numpy()[0, 0]), solver.capstan.MAX_CAP_PIECES
    ja, jv = wp.full((1, d.njmax), 1.0, float), wp.full((1, d.njmax), -1.0, float)
    done, alpha, tn = wp.zeros(1, bool), wp.zeros(1, float), wp.full((1, 1), 5, int)
    ta, tq, ts = wp.zeros((1, 1, mp + 1), float), wp.zeros((1, 1, mp), wp.vec3), wp.zeros((1, 1, mp), int)
    csig, ch, pts = wp.full((1, 1), -1, int), wp.full((1, 1, 8, 8), 99.0, float), wp.full((1, 3, 1), 99.0, wp.vec3)
    blk = [d.capblock_efcadr, d.capblock_num, d.capblock_beta, d.capblock_weight]
    d.ten_tref.assign(np.array([[10.0]], np.float32))
    ws_in = [
      m.capblock_tendonid,
      wp.array([4], int),
      d.ten_tref,
      wp.full((1, 4), 1.0, float),
      wp.array([[0]], int),
      *blk[1:],
      wp.full((1, 1), 10.0, float),
      wp.zeros((1, 1), float),
    ]
    wp.launch(solver._warmstart_capstan_cost, (1, 1), ws_in, [pts])
    np.testing.assert_array_equal(pts.numpy()[0, 0, 0], 0.0)
    d.efc.force.fill_(1.0)
    pts.fill_(99.0)
    ls_in = [m.capblock_tendonid, d.ten_tref, d.efc.D, d.efc.force, *blk, ja, jv, done, csig]
    wp.launch(solver._capstan_ls_setup_kernel, (1, 1), ls_in, [pts, tn, ta, tq, ts])
    self.assertEqual((int(tn.numpy()[0, 0]), float(pts.numpy()[0, 0, 0, 2])), (0, 0.0))
    self.assertAlmostEqual(float(pts.numpy()[0, 0, 0, 1]), 2.0, places=5)
    d.capblock_beta.assign(np.array([[[10.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], np.float32))
    d.capblock_weight.assign(np.array([[[0.001, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], np.float32))
    d.ten_tref.assign(np.array([[1e6]], np.float32))
    efd, jov = d.efc.D.numpy().copy(), np.zeros((1, d.njmax), np.float32)
    efd[0, e0 : e0 + 2], jov[0, e0 : e0 + 2] = 1e36, [1e-30, -1e-30]
    d.efc.D.assign(efd)
    ja.assign(jov)
    for newton, st, h_exp in ((False, types.ConstraintState.CONE, 99.0), (True, types.ConstraintState.LINEARNEG, 0.0)):
      d.efc.force.fill_(wp.inf)
      d.efc.state.fill_(-1)
      ch.fill_(99.0)
      csig.fill_(0)
      ins = [m.capblock_tendonid, d.ten_tref, d.efc.D, *blk, ja, done, alpha, tn, ta, ts]
      outs = [d.efc.force, d.efc.state, csig, ch if newton else None, None, None, None]
      wp.launch(solver._update_constraint_capstan(newton), (1, 1), ins, outs)
      self.assertEqual(int(csig.numpy()[0, 0]) if newton else (int(csig.numpy()[0, 0]) & 0xF), -1 if newton else 4)
      np.testing.assert_array_equal(d.efc.state.numpy()[0, e0 : e0 + 2], int(st))
      np.testing.assert_array_equal(ch.numpy()[0, 0, :2, :2], h_exp)
    f_ov = d.efc.force.numpy()[0, e0 : e0 + 2]
    self.assertTrue(np.all(np.isfinite(f_ov)) and float(f_ov[1]) > 0.9)

  def test_capstan_eq_njmax_overflow(self):
    """Forward stays finite when equality constraints overflow njmax in a capstan model."""
    bodies = "".join(
      f'<body><joint name="j{i}" type="slide" axis="1 0 0"/><geom size="0.05" mass="1" contype="0" conaffinity="0"/></body>'
      for i in range(4)
    )
    eqs = "".join(f'<joint joint1="j{i}"/>' for i in range(4))
    mjm = mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <worldbody>
          {bodies}
          <site name="s0"/>
          <site name="p" pos="0.3 0.2 0"/>
          <body pos="0.6 0 0">
            <joint type="slide" axis="1 0 0"/><geom size="0.05" mass="1" contype="0" conaffinity="0"/><site name="s1"/>
          </body>
        </worldbody>
        <equality>{eqs}</equality>
        <tendon><spatial stiffness="50"><site site="s0"/><site site="p" capstan="0.4"/><site site="s1"/></spatial></tendon>
      </mujoco>
    """)
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=2, njmax=3)
    m.opt.warn_overflow = 0
    d.qpos.assign(np.full((2, mjm.nq), 0.1, dtype=np.float32))
    mjw.forward(m, d)
    self.assertGreater(int(d.ne.numpy()[0]), d.njmax)
    self.assertTrue(np.all(np.isfinite(d.qacc.numpy())))

  @parameterized.product(solver_=("Newton", "CG"), jacobian=("dense", "sparse"))
  def test_capstan_zero_slip_multibend(self, solver_, jacobian):
    """Multi-bend tendon keeps cap_beta>0 on a zero-Jslip bend.

    Matches C across q=0 and slip limits.
    """
    mu0, mu1 = 2.0 / (0.25 * np.pi), 0.5 / (0.5 * np.pi)
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="{solver_}" jacobian="{jacobian}" gravity="0 0 0" tolerance="1e-6" iterations="50" ls_iterations="20"/>
        <worldbody>
          <site name="s0" pos="0 1 0"/>
          <site name="peg0"/>
          <body pos="1 -1 0">
            <joint type="slide" axis="1 0 0"/><geom size="0.05" mass="1" contype="0" conaffinity="0"/><site name="peg1"/>
          </body>
          <site name="s1" pos="2 0 0"/>
        </worldbody>
        <tendon>
          <spatial name="vpath" tensionref="first">
            <site site="s0"/><site site="peg0" capstan="{mu0:.12g}"/><site site="peg1" capstan="{mu1:.12g}"/><site site="s1"/>
          </spatial>
          <spatial name="fixed_two_bend" tensionref="first" stiffness="10">
            <site site="s0"/><site site="peg0" capstan="1"/><site site="s1" capstan="1"/><site site="s0"/>
          </spatial>
        </tendon>
        <actuator><motor tendon="vpath" gear="-1"/></actuator>
      </mujoco>
      """,
      nworld=3,
    )
    qpos = np.array([[0.0], [1e-4], [-1e-4]], dtype=np.float32)
    d.qpos.assign(qpos)
    d.ctrl.assign(np.full((3, 1), 100.0, dtype=np.float32))
    for f_app in (100.0, 400.0, -400.0):
      d.qfrc_applied.assign(np.full((3, 1), f_app, dtype=np.float32))
      d.capblock_beta.fill_(wp.inf)
      d.qfrc_constraint.fill_(wp.inf)
      mjw.forward(m, d)
      if f_app == 100.0:
        beta = d.capblock_beta.numpy()
        np.testing.assert_allclose(beta[:, 0, :2], np.tile([2.0, 0.5], (3, 1)), rtol=1e-3)
        np.testing.assert_array_equal(beta[:, 1, :2], 0.0)
      qfrc_c = d.qfrc_constraint.numpy()[:, 0]
      for w in range(3):
        mjdw = mujoco.MjData(mjm)
        mjdw.qpos[0], mjdw.ctrl[0], mjdw.qfrc_applied[0] = qpos[w, 0], 100.0, f_app
        mujoco.mj_forward(mjm, mjdw)
        np.testing.assert_allclose(qfrc_c[w], mjdw.qfrc_constraint[0], rtol=1e-3, atol=1.0)

  @parameterized.product(solver_=("Newton", "CG"), integrator=("discrete", "Euler"))
  def test_capstan_mean_fast_slip(self, solver_, integrator):
    """Fast-sliding cylinder under tensionref=mean keeps Euler-Eytelwein ratio accurate in f32."""
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="{integrator}" solver="{solver_}" iterations="100" gravity="0 0 0">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <site name="a"/>
          <body pos="0.08 0 0.5">
            <joint axis="0 1 0"/>
            <geom name="g1" type="cylinder" size="0.08 0.02" euler="90 0 0" mass="1" contype="0" conaffinity="0"/>
          </body>
          <site name="ss1" pos="0.08 0 0.65"/>
          <body pos="0.58 0 0.5">
            <joint axis="0 1 0"/>
            <geom name="g2" type="cylinder" size="0.08 0.02" euler="90 0 0" mass="1" contype="0" conaffinity="0"/>
          </body>
          <site name="ss2" pos="0.58 0 0.65"/>
          <site name="c" pos="0.66 0 0"/>
        </worldbody>
        <tendon>
          <spatial
            stiffness="2000" springlength="0 1.7013274122871834"
            solreffriction="0.004 1" solimpfriction="0.9999 0.9999 0.001"
          >
            <site site="a"/><geom geom="g1" sidesite="ss1" capstan="0.5"/>
            <geom geom="g2" sidesite="ss2" capstan="0.5"/><site site="c"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=3,
    )
    e1 = float(np.exp(float(mjd.cap_beta[1])))
    cw2, cw1, cw0 = float(mjd.cap_weight[1]), float(mjd.cap_weight[0] - mjd.cap_weight[1]), float(1.0 - mjd.cap_weight[0])
    slope_m = cw0 * (1.0 - 1.0 / e1) / (cw0 + cw1 + cw2 / e1)
    qvs = np.array([100.0, 2000.0, 5000.0], dtype=np.float32)
    d.qvel.assign(np.stack([slope_m * qvs, qvs], axis=1).astype(np.float32))
    d.qacc_warmstart.zero_()
    for arr in (d.efc.force, d.cap_weight, d.ten_tref):
      arr.fill_(wp.inf)
    mjw.forward(m, d)
    efc_force, cap_weight, ten_tref = d.efc.force.numpy(), d.cap_weight.numpy(), d.ten_tref.numpy()
    for w in range(3):
      f0, f1 = float(efc_force[w, 0]), float(efc_force[w, 1])
      t0 = float(ten_tref[w, 0]) - float(cap_weight[w, 0]) * f0 - float(cap_weight[w, 1]) * f1
      t1, t2 = t0 + f0, t0 + f0 + f1
      self.assertTrue(t0 > 0.0 and t1 > 0.0 and t2 > 0.0, msg=f"w={w} T={[t0, t1, t2]}")
      self.assertAlmostEqual(t1 / t2, e1, delta=e1 * 1e-5, msg=f"w={w} qv2={qvs[w]}")

  @parameterized.parameters("dense", "sparse")
  def test_capstan_hessian_sleep_discrete(self, jacobian):
    """Non-compact DISCRETE + SLEEP excludes sleeping DOFs from capstan Hessian scatter."""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton" integrator="discrete" jacobian="{jacobian}">
          <flag sleep="enable" contact="disable"/>
        </option>
        <worldbody>
          <body pos="-1 0 0"><joint type="slide" axis="1 0 0"/><geom size="0.05" mass="1"/><site name="s0"/></body>
          <body pos="0 0.5 0"><joint type="slide" axis="1 0 0"/><geom size="0.05" mass="1"/><site name="s1"/></body>
          <site name="s2" pos="1 0 0"/>
        </worldbody>
        <tendon>
          <spatial stiffness="500" springlength="0.1">
            <site site="s0"/><site site="s1" capstan="0.4"/><site site="s2"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=2,
    )
    d.qvel.assign(np.array([[1.0, 0.0], [1.0, 0.5]], dtype=np.float32))
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.fwd_actuation(m, d)
    d.ten_tref.assign(np.array([[200.0], [200.0]], dtype=np.float32))
    d.tree_awake.assign(np.array([[1, 0], [1, 1]], dtype=np.int32))
    ctx = solver.create_solver_context(m, d, inplace_cholesky=False)
    ctx.done.zero_()
    ctx.grad.assign(np.array([[1.0, 2.0] + [0.0] * (ctx.grad.shape[1] - 2)] * 2, dtype=np.float32))
    states = (
      (types.ConstraintState.CONE, types.ConstraintState.QUADRATIC) if jacobian == "sparse" else (types.ConstraintState.CONE,)
    )
    for st in states:
      d.efc.state.fill_(int(st))
      ctx.cap_H.fill_(50.0)
      ctx.h.zero_()
      solver._update_gradient(m, d, ctx, grad=False)
      h = ctx.h.numpy()
      self.assertAlmostEqual(float(h[0, 0, 1]), 0.0, places=6)
      self.assertAlmostEqual(float(h[0, 1, 1]), 1.0, places=6)
      self.assertGreater(abs(float(h[1, 0, 1])), 1e-3)


if __name__ == "__main__":
  wp.init()
  absltest.main()
