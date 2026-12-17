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
"""Tests for the analytic backward of the discrete step with 3D flexes.

Gradients are compared with central finite differences of MuJoCo C (float64) on the same model.
"""

import copy
import dataclasses

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src.types import FLEX_STIFFNESS_3D
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import EqType
from mujoco_warp._src.types import OverflowType

# Norm of the gradient error over the norm of the finite-difference reference. Achieved errors
# are 1e-7 to 3e-5: the forward is float32 and its linear solve stops at a residual of 1e-5.
_REL_TOL = 1e-4

# Finite-difference steps of the Data inputs. The default law drops negative edge tension from
# its metric and stable Neo-Hookean clamps eigenvalues, both kinks of the step map, so the qpos
# step is small; the qvel step moves positions by the same amount over one timestep.
_INPUT_EPS = {"qpos": 1e-7, "qvel": 1e-7, "qfrc_applied": 1e-5, "xfrc_applied": 1e-5}


def _central(fn, x0, steps, mask=None):
  """Central differences of fn in the entries of x0 selected by mask."""
  grad = np.zeros_like(x0)
  for i in np.flatnonzero(np.ones(x0.shape, dtype=bool) if mask is None else mask):
    delta = np.zeros_like(x0)
    delta.flat[i] = steps.flat[i]
    grad.flat[i] = (fn(x0 + delta) - fn(x0 - delta)) / (2.0 * steps.flat[i])
  return grad


_SOLID_PARAMS = ("flex_stiffness", "flex_damping", "flexedge_length0")
_ALL_PARAMS = _SOLID_PARAMS + ("eq_solref", "eq_solimp")


def _flex_fixture(
  *,
  count: int = 2,
  snh: bool = False,
  solid: bool = True,
  eq: bool = False,
  pin: str = "",
  eq_pin: str = "",
  solver: str = "CG",
  nworld: int = 1,
  qpos_noise: float = 0.01,
  qvel_noise: float = 0.2,
  deterministic: DeterminismType | None = None,
  seed: int = 1,
  timestep: float = 0.005,
  option: str = "",
  young: float = 5e3,
  solref: str = "0.02 1",
  solimp: str = "0.8 0.95 0.05 0.5 2",
  batch_sizes: dict[str, int] | None = None,
):
  """Builds a stock 3D flex (and optional EqType.FLEX) test fixture.

  The solid flex "soft" has count^3 vertices and uses the default law or, with snh, stable
  Neo-Hookean (selected through MjSpec). With eq, an equality-only 2x2x2 flex "edges" sits beside
  it. pin and eq_pin are <pin id> lists, and option holds extra <option> attributes.
  """
  pin_xml = f'<pin id="{pin}"/>' if pin else ""
  eq_pin_xml = f'<pin id="{eq_pin}"/>' if eq_pin else ""
  soft = f"""
    <flexcomp name="soft" type="grid" count="{count} {count} {count}" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" mass="1"
              radius="0.001">
      <elasticity young="{young}" poisson="0.3" damping="0.02"/><contact selfcollide="none"/>{pin_xml}
    </flexcomp>
  """
  edges = f"""
    <flexcomp name="edges" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="{0.1 * (count - 1) + 0.3 if solid else 0.0} 0 1"
              dim="3" mass="1" radius="0.001">
      <edge equality="true" solref="{solref}" solimp="{solimp}"/><contact selfcollide="none"/>{eq_pin_xml}
    </flexcomp>
  """
  mjcf_solver = "Newton" if solver == "NEWTON" else solver
  spec = mujoco.MjSpec.from_string(
    f"""
    <mujoco>
      <option integrator="discrete" timestep="{timestep}" solver="{mjcf_solver}" {option}><flag contact="disable"/></option>
      <worldbody>{soft if solid else ""}{edges if eq else ""}</worldbody>
    </mujoco>
    """
  )
  if snh:
    spec.flexes[0].elastic3d = 1
  mjm = spec.compile()
  mjd = mujoco.MjData(mjm)
  rng = np.random.default_rng(seed)
  mjd.qpos[:] = mjm.qpos0 + qpos_noise * rng.standard_normal(mjm.nq)
  mjd.qvel[:] = qvel_noise * rng.standard_normal(mjm.nv)
  mujoco.mj_forward(mjm, mjd)
  m = mjw.put_model(mjm, batch_sizes=batch_sizes)
  if deterministic is not None:
    m.opt.deterministic = deterministic
  d = mjw.put_data(mjm, mjd, nworld=nworld)
  return mjm, mjd, m, d


def _perturb_length0(mjm, m, factor):
  """Scales flexedge_length0 in MuJoCo C and mujoco_warp by the same float32 factors."""
  len0 = (mjm.flexedge_length0 * factor).astype(np.float32)
  mjm.flexedge_length0[:] = len0
  m.flexedge_length0.assign(len0)


class _Rollout:
  """A taped mujoco_warp rollout with a linear loss, and the same loss in MuJoCo C."""

  def __init__(self, mjm, mjd, m, d, nstep, params=(), perturb=True):
    rng = np.random.default_rng(0)
    self.m, self.nstep, self.nworld, self.params = m, nstep, d.nworld, params
    # The C solve converges far below the finite-difference step; with equality rows the exact
    # Newton solver also removes CG warmstart jitter between the two sides of a difference:
    self.mjc = copy.deepcopy(mjm)
    self.mjc.opt.tolerance = 1e-13
    self.mjc.opt.iterations = 500
    if mjm.neq:
      self.mjc.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    self.mjd = mujoco.MjData(self.mjc)

    # World 1 gets its own state and applied forces. float32 values are exact in float64, so C
    # starts from the same numbers:
    self.inputs = {}
    for name in _INPUT_EPS:
      value = vars(d)[name].numpy()
      if perturb and d.nworld == 2:
        value[1] *= rng.uniform(0.5, 1.5, value[1].shape)
        vars(d)[name].assign(value)
      self.inputs[name] = value.astype(np.float64)
    self.eq_active = d.eq_active.numpy().copy() if mjm.neq else None
    self.d = [d] + [mjw.put_data(mjm, mjd, nworld=d.nworld) for _ in range(nstep)]
    for data in self.d[1:]:
      data.qpos.fill_(wp.inf)
      data.qvel.fill_(wp.inf)
      data.qacc.fill_(wp.inf)
      if self.eq_active is not None:
        data.eq_active.assign(self.eq_active)
    for name in params:
      vars(m)[name].requires_grad = True
    self.wqpos = rng.standard_normal((d.nworld, mjm.nq))
    self.wqvel = rng.standard_normal((d.nworld, mjm.nv))
    self.seed_qpos = wp.array(self.wqpos, dtype=float)
    self.seed_qvel = wp.array(self.wqvel, dtype=float)

  def backward(self):
    """Tapes the rollout and backpropagates loss = sum_w wqpos[w] . qpos[w] + wqvel[w] . qvel[w]."""
    with wp.Tape() as tape:
      for d, d_out in zip(self.d, self.d[1:]):
        mjw.step(self.m, d, d_out)
    tape.zero()
    wp.copy(self.d[-1].qpos.grad, self.seed_qpos)
    wp.copy(self.d[-1].qvel.grad, self.seed_qvel)
    tape.backward()

  def loss(self, world, **inputs):
    """Loss of one world in MuJoCo C, optionally with some of its Data inputs replaced."""
    mujoco.mj_resetData(self.mjc, self.mjd)
    if self.eq_active is not None:
      self.mjd.eq_active[:] = self.eq_active[world]
    for name, value in self.inputs.items():
      getattr(self.mjd, name)[:] = inputs.get(name, value[world])
    mujoco.mj_step(self.mjc, self.mjd, self.nstep)
    return self.wqpos[world] @ self.mjd.qpos + self.wqvel[world] @ self.mjd.qvel

  def fd_input(self, name, world):
    """Finite differences of one world's loss in a Data input."""
    x0 = self.inputs[name][world]
    eps = _INPUT_EPS[name] / (self.mjc.opt.timestep if name == "qvel" else 1.0)
    return _central(lambda x: self.loss(world, **{name: x}), x0, np.full(x0.shape, eps))

  def fd_param(self, name, eps=1e-6, mask=None):
    """Finite differences of the loss summed over worlds in a Model parameter."""
    array = getattr(self.mjc, name)
    base = array.copy()

    def fn(value):
      array[:] = value
      return sum(self.loss(world) for world in range(self.nworld))

    # One step per entry kind (its position in an element's or an equality's block), so that
    # zero-valued entries get the step of their nonzero peers:
    period = FLEX_STIFFNESS_3D if name == "flex_stiffness" else base[0].size
    kind = np.arange(base.size) % period
    scale = np.zeros(period)
    np.maximum.at(scale, kind, np.abs(base.ravel()))
    grad = _central(fn, base, eps * np.where(scale > 0.0, scale, scale.max())[kind].reshape(base.shape), mask)
    array[:] = base
    return grad

  def grad_param(self, name):
    """Gradient of a Model parameter, in the shape of the MuJoCo C field."""
    return vars(self.m)[name].grad.numpy().astype(np.float64).reshape(getattr(self.mjc, name).shape)


class FlexDiffTest(parameterized.TestCase):
  def _assert_grad(self, name, value, reference):
    error = np.linalg.norm(value - reference) / np.linalg.norm(reference)
    self.assertLess(error, _REL_TOL, f"{name}: relative error {error}")

  def _check_inputs(self, rollout, names=("qpos", "qvel")):
    """Checks the forward against C and the gradients of Data inputs against finite differences."""
    qpos, qvel = rollout.d[-1].qpos.numpy(), rollout.d[-1].qvel.numpy()
    grads = {name: vars(rollout.d[0])[name].grad.numpy().astype(np.float64) for name in names}
    for world in range(rollout.nworld):
      rollout.loss(world)
      # The float32 forward stops its solve at a residual of 1e-5 and C is converged to 1e-13:
      np.testing.assert_allclose(qpos[world], rollout.mjd.qpos, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qvel[world], rollout.mjd.qvel, rtol=1e-4, atol=1e-4)
      for name in names:
        self._assert_grad(f"{name}[{world}]", grads[name][world], rollout.fd_input(name, world))
    if rollout.nworld == 2:
      for name in names:
        self.assertFalse(np.allclose(grads[name][0], grads[name][1]))
    # Gradients of the overwritten outputs are consumed:
    np.testing.assert_array_equal(rollout.d[-1].qpos.grad.numpy(), 0.0)
    np.testing.assert_array_equal(rollout.d[-1].qvel.grad.numpy(), 0.0)

  def _check_params(self, rollout, eps=1e-6):
    """Checks the gradients of Model parameters other than flex_stiffness."""
    for name in rollout.params:
      if name != "flex_stiffness":
        # flex_damping enters the metric as h * damping; its step stays far below the timestep:
        fd = rollout.fd_param(name, 1e-7 if name == "flex_damping" else eps)
        self._assert_grad(name, rollout.grad_param(name), fd)

  def _check_stiffness(self, rollout, snh):
    """Checks flex_stiffness metric, SNH selector, and volume entries."""
    stiffness = rollout.mjc.flex_stiffness.reshape(-1, FLEX_STIFFNESS_3D)
    # Entry 21 selects the law. Where it is zero (default law) it is a switch, not a parameter:
    mask = ~((np.arange(FLEX_STIFFNESS_3D) == 21) & (stiffness == 0.0))
    grad = rollout.grad_param("flex_stiffness").reshape(stiffness.shape)
    fd = rollout.fd_param("flex_stiffness", mask=mask.ravel()).reshape(stiffness.shape)
    self._assert_grad("flex_stiffness[:21]", grad[:, :21], fd[:, :21])
    for entry in (21, 22, 23):
      if snh:
        self._assert_grad(f"flex_stiffness[{entry}]", grad[:, entry], fd[:, entry])
      else:
        np.testing.assert_array_equal(grad[:, entry], 0.0)
        np.testing.assert_array_equal(fd[:, entry], 0.0)

  @parameterized.product(snh=(False, True), solver=("CG", "NEWTON"), nworld=(1, 2))
  def test_solid(self, snh, solver, nworld):
    """State, flex_stiffness, flex_damping, and length0 gradients of a default-law or SNH solid."""
    mjm, mjd, m, d = _flex_fixture(snh=snh, pin="0" if snh else "", solver=solver, nworld=nworld)
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=_SOLID_PARAMS)
    rollout.backward()
    self._check_inputs(rollout)
    self._check_stiffness(rollout, snh=snh)
    self._check_params(rollout)

  @parameterized.parameters(1, 2)
  def test_stable_neo_hookean_clamped(self, nworld):
    """An inverted and a flattened tetrahedron whose projected SNH Hessian clamps eigenvalues."""
    spec = mujoco.MjSpec.from_string(
      """
      <mujoco>
        <option integrator="discrete" timestep="0.01" gravity="0 0 0" solver="CG"><flag contact="disable"/></option>
        <worldbody>
          <body name="v0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="1 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v2" pos="0 1 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v3" pos="0 0 1">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="tet" dim="3" body="v0 v1 v2 v3" vertex="0 0 0  0 0 0  0 0 0  0 0 0" element="0 1 2 3">
            <elasticity young="1200" poisson="0.3" damping="0.1"/><contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    # The last vertex is reflected through the base in world 0 and pressed into it in world 1, as
    # in flex_test.test_flex_3d_snh_passive:
    qpos = np.zeros((nworld, mjm.nq), dtype=np.float32)
    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qpos[0, 11] = -1.7
    qvel[0] = [0.3, -0.4, 0.2, -0.5, 0.2, -0.1, 0.4, -0.3, 0.5, -0.2, 0.6, -0.8]
    if nworld == 2:
      qpos[1] = [0.05, -0.02, 0.03, 0.12, 0.04, -0.05, -0.03, 0.08, 0.02, 0.04, -0.06, -1.0]
      qvel[1] = [-0.2, 0.5, -0.3, 0.4, -0.1, 0.3, -0.5, 0.2, -0.4, 0.3, -0.7, 0.9]
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=("flex_stiffness", "flex_damping", "flexedge_length0"), perturb=False)

    # The clamp is active: the cached Hessian differs from the Jacobian of the spring force:
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.flex(m, d)
    mjw.passive(m, d)
    hessian = d.flexedge_hessian.numpy()[0, 0]

    def spring(x):
      rollout.mjd.qpos[:] = x
      mujoco.mj_forward(rollout.mjc, rollout.mjd)
      return rollout.mjd.qfrc_spring.copy()

    i, j = 3 * mjm.flex_edge[0]
    jacobian = np.zeros((3, 3))
    for c in range(3):
      delta = np.zeros(mjm.nq)
      delta[j + c] = 1e-6
      jacobian[:, c] = -(spring(qpos[0] + delta) - spring(qpos[0] - delta))[i : i + 3] / 2e-6
    self.assertGreater(np.abs(jacobian - hessian).max(), 1.0)

    rollout.backward()
    self._check_inputs(rollout)
    self._check_stiffness(rollout, snh=True)
    self._check_params(rollout)

  @parameterized.product(solver=("CG", "NEWTON"), nworld=(1, 2))
  def test_edge_equality(self, solver, nworld):
    """EqType.FLEX rows coupled to a default-law solid (sparse with Newton)."""
    mjm, mjd, m, d = _flex_fixture(eq=True, eq_pin="0 1", solver=solver, nworld=nworld)
    # Override put_model's 1e-6 float32 clamp so CG converges to adjoint accuracy:
    m.opt.tolerance.fill_(1e-10)
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=("flex_damping", "flexedge_length0", "eq_solref", "eq_solimp"))
    rollout.backward()
    self._check_inputs(rollout)
    self._check_params(rollout)

  def test_edge_equality_dense_direct_solref(self):
    """Standalone EqType.FLEX on the dense CG path (nefmK=0, is_sparse=False) with solref < 0."""
    mjm, mjd, m, d = _flex_fixture(solid=False, eq=True, solref="-1000 -50")
    rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=("flexedge_length0", "eq_solref", "eq_solimp"))
    rollout.backward()
    self._check_inputs(rollout)
    self._check_params(rollout)

  @parameterized.named_parameters(
    dict(testcase_name="default_law", fixture={}, params=_SOLID_PARAMS),
    # Override put_model's 1e-6 float32 clamp so multi-step CG eq_solref matches C FD:
    dict(
      testcase_name="eq_flex",
      fixture={"solid": False, "eq": True, "eq_pin": "0"},
      params=("flexedge_length0", "eq_solref", "eq_solimp"),
      tolerance=1e-10,
    ),
    # SNH rest lengths are admitted only as a uniform scale of the rest shape:
    dict(
      testcase_name="snh_uniform_scale", fixture={"snh": True, "pin": "0", "solver": "NEWTON"}, params=_SOLID_PARAMS, scale=1.05
    ),
    # Keep SNH flex 0 at its compiled rest lengths and perturb equality-only flex 1 per edge:
    dict(
      testcase_name="mixed_snh_and_eq",
      fixture={"snh": True, "pin": "0", "eq": True, "eq_pin": "0", "solver": "NEWTON"},
      params=_ALL_PARAMS,
      flex=1,
    ),
  )
  def test_perturbed_rest_lengths(self, fixture, params, tolerance=None, scale=None, flex=None):
    """Multi-step C-FD gradients away from compiled flexedge_length0 across admitted models."""
    mjm, mjd, m, d = _flex_fixture(nworld=2, seed=11, **fixture)
    if tolerance is not None:
      m.opt.tolerance.fill_(tolerance)
    factor = np.ones(mjm.nflexedge)
    if scale is not None:
      factor[:] = scale
    else:
      adr, num = (0, mjm.nflexedge) if flex is None else (int(mjm.flex_edgeadr[flex]), int(mjm.flex_edgenum[flex]))
      factor[adr : adr + num] += 0.05 * np.random.default_rng(11).uniform(-1.0, 1.0, num)
    _perturb_length0(mjm, m, factor)
    rollout = _Rollout(mjm, mjd, m, d, nstep=4, params=params)
    rollout.backward()
    self._check_inputs(rollout)
    if "flex_stiffness" in params:
      self._check_stiffness(rollout, snh=fixture.get("snh", False))
    self._check_params(rollout)

  def test_mixed_eq_active_cg(self):
    """CG with one unconstrained world (eq_active=False, nefc=0) and one active world."""
    mjm, mjd, m, d = _flex_fixture(eq=True, eq_pin="0", nworld=2)
    # Override put_model's 1e-6 float32 clamp so CG eq_solref converges to adjoint accuracy:
    m.opt.tolerance.fill_(1e-10)
    d.eq_active.assign(np.array([[False], [True]], dtype=bool))
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=_ALL_PARAMS)
    rollout.backward()
    nefc = rollout.d[-1].nefc.numpy()
    self.assertEqual(int(nefc[0]), 0)
    self.assertGreater(int(nefc[1]), 0)
    self._check_inputs(rollout)
    self._check_stiffness(rollout, snh=False)
    self._check_params(rollout)

  @parameterized.parameters(1, 2)
  def test_applied_forces(self, nworld):
    """qfrc_applied and xfrc_applied gradients, with pinned vertices under a rotated parent."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
        <worldbody>
          <body name="parent" pos="0.2 -0.1 0.8" euler="25 -40 15">
            <flexcomp name="solid" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" dim="3" mass="1" radius="0.001">
              <elasticity young="5e3" poisson="0.3" damping="0.02"/><contact selfcollide="none"/><pin id="0"/>
            </flexcomp>
            <flexcomp name="edges" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0.35 0 0" dim="3" mass="1"
                      radius="0.001">
              <edge equality="true" solref="0.02 1" solimp="0.8 0.95 0.05 0.5 2"/><contact selfcollide="none"/><pin id="0"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=0.2,
      qfrc_noise=2.0,
      xfrc_noise=2.0,
      nworld=nworld,
    )
    rollout = _Rollout(mjm, mjd, m, d, nstep=2)
    rollout.backward()
    self._check_inputs(rollout, names=("qpos", "qvel", "qfrc_applied", "xfrc_applied"))

  def test_output_grads(self):
    """Output qacc/xpos/site_xpos grads, untaped fwd_kinematics refresh, and shared grads."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
        <worldbody>
          <body name="v0" pos="0 0 1">
            <inertial pos="0 0 0" mass="0.25" diaginertia="0.01 0.01 0.01"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="0.1 0 1">
            <inertial pos="0 0 0" mass="0.25" diaginertia="0.01 0.01 0.01"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
            <site name="tip" pos="0.02 -0.01 0.03"/>
          </body>
          <body name="v2" pos="0 0.1 1">
            <inertial pos="0 0 0" mass="0.25" diaginertia="0.01 0.01 0.01"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v3" pos="0 0 1.1">
            <inertial pos="0 0 0" mass="0.25" diaginertia="0.01 0.01 0.01"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="tet" dim="3" body="v0 v1 v2 v3" vertex="0 0 0  0 0 0  0 0 0  0 0 0" element="0 1 2 3">
            <elasticity young="5e3" poisson="0.3" damping="0.02"/><contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """,
      qpos_noise=0.02,
      qvel_noise=0.2,
    )
    ref = _Rollout(mjm, mjd, m, d, nstep=2, params=("flex_stiffness",))
    ref.backward()
    want_q = ref.d[0].qpos.grad.numpy().copy()
    want_k = ref.m.flex_stiffness.grad.numpy().copy()

    m.flex_stiffness.grad.zero_()
    rollout = _Rollout(mjm, mjd, m, mjw.put_data(mjm, mjd), nstep=2, params=("flex_stiffness",))
    with wp.Tape() as tape:
      for a, b in zip(rollout.d, rollout.d[1:]):
        mjw.step(m, a, b)
    for b in rollout.d[1:]:
      mjw.fwd_kinematics(m, b)
    tape.zero()
    wp.copy(rollout.d[-1].qpos.grad, rollout.seed_qpos)
    wp.copy(rollout.d[-1].qvel.grad, rollout.seed_qvel)
    tape.backward()
    np.testing.assert_allclose(rollout.d[0].qpos.grad.numpy(), want_q, rtol=1e-4, atol=1e-5 * np.abs(want_q).max())
    np.testing.assert_allclose(m.flex_stiffness.grad.numpy(), want_k, rtol=1e-4, atol=1e-5 * np.abs(want_k).max())

    # qacc, xpos, and site_xpos output gradients are mapped to d.qpos and d.qvel and consumed:
    rng = np.random.default_rng(7)
    wqacc = rng.standard_normal((1, mjm.nv))
    wxpos = rng.standard_normal((1, mjm.nbody, 3))
    wsite = rng.standard_normal((1, mjm.nsite, 3))
    rollout.d[0].qpos.grad.zero_()
    rollout.d[0].qvel.grad.zero_()
    with wp.Tape() as tape_out:
      for a, b in zip(rollout.d, rollout.d[1:]):
        mjw.step(m, a, b)
    tape_out.zero()
    wp.copy(rollout.d[-1].qpos.grad, rollout.seed_qpos)
    wp.copy(rollout.d[-1].qvel.grad, rollout.seed_qvel)
    rollout.d[-1].qacc.grad.assign(wqacc.astype(np.float32))
    rollout.d[-1].xpos.grad.assign(wxpos.astype(np.float32))
    rollout.d[-1].site_xpos.grad.assign(wsite.astype(np.float32))
    tape_out.backward()
    np.testing.assert_array_equal(rollout.d[-1].qacc.grad.numpy(), 0.0)
    np.testing.assert_array_equal(rollout.d[-1].xpos.grad.numpy(), 0.0)
    np.testing.assert_array_equal(rollout.d[-1].site_xpos.grad.numpy(), 0.0)

    def _loss(qp, qv):
      return float(
        rollout.loss(0, qpos=qp, qvel=qv)
        + wqacc[0] @ rollout.mjd.qacc
        + np.sum(wxpos[0] * rollout.mjd.xpos)
        + np.sum(wsite[0] * rollout.mjd.site_xpos)
      )

    dq_fd = _central(lambda x: _loss(x, rollout.inputs["qvel"][0]), rollout.inputs["qpos"][0], np.full(mjm.nq, 1e-7))
    dv_fd = _central(
      lambda x: _loss(rollout.inputs["qpos"][0], x),
      rollout.inputs["qvel"][0],
      np.full(mjm.nv, 1e-7 / mjm.opt.timestep),
    )
    self._assert_grad("qpos_with_qacc_xpos_site", rollout.d[0].qpos.grad.numpy()[0], dq_fd)
    self._assert_grad("qvel_with_qacc_xpos_site", rollout.d[0].qvel.grad.numpy()[0], dv_fd)

    # Shared qfrc_applied buffer between input and output accumulates and is not zeroed:
    d_in = mjw.make_data(mjm)
    d_out = dataclasses.replace(mjw.make_data(mjm), qfrc_applied=d_in.qfrc_applied)
    d_in.qpos.assign(rollout.inputs["qpos"].astype(np.float32))
    d_in.qvel.assign(rollout.inputs["qvel"].astype(np.float32))
    with wp.Tape() as tape_sh:
      mjw.step(m, d_in, d_out)
    d_out.qpos.grad.fill_(1.0)
    d_out.qfrc_applied.grad.fill_(0.3)
    tape_sh.backward()
    self.assertGreater(np.linalg.norm(d_in.qfrc_applied.grad.numpy()), 0.3)
    np.testing.assert_array_equal(d_out.qpos.grad.numpy(), 0.0)

  @parameterized.product(snh=(False, True), solver=("CG", "NEWTON"))
  @absltest.skipIf(not wp.get_device().is_cuda, "CUDA graph capture requires a CUDA device.")
  def test_graph_capture(self, snh, solver):
    """A rollout and its backward replay from a CUDA graph match eager with or without warm-up."""

    def _make_rollout():
      mjm, mjd, m, d = _flex_fixture(
        snh=snh, pin="0" if snh else "", eq=True, solver=solver, nworld=2, deterministic=DeterminismType.ALL, seed=2
      )
      return _Rollout(mjm, mjd, m, d, nstep=2, params=_ALL_PARAMS)

    ref = _make_rollout()
    ref.backward()
    want_inputs = (ref.d[0].qpos.grad.numpy(), ref.d[0].qvel.grad.numpy())
    want_params = [vars(ref.m)[p].grad.numpy() for p in _ALL_PARAMS]
    for arr in (*want_inputs, *want_params):
      self.assertGreater(np.linalg.norm(arr), 0.0)

    for warm_up in (True, False):
      with self.subTest(warm_up=warm_up):
        rollout = _make_rollout()
        if warm_up:
          rollout.backward()
        with wp.ScopedCapture() as capture:
          rollout.backward()
        # The captured tape.zero() keeps replays from accumulating:
        for _ in range(2):
          wp.capture_launch(capture.graph)
        wp.synchronize()
        got_inputs = (rollout.d[0].qpos.grad.numpy(), rollout.d[0].qvel.grad.numpy())
        got_params = [vars(rollout.m)[p].grad.numpy() for p in _ALL_PARAMS]
        for got, want in zip((*got_inputs, *got_params), (*want_inputs, *want_params)):
          np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)

  @parameterized.product(snh=(False, True), solver=("CG", "NEWTON"))
  def test_deterministic_atomics(self, snh, solver):
    """DeterminismType.ATOMICS gives bitwise-equal gradients across repeated backward runs."""

    def _run():
      mjm, mjd, m, d = _flex_fixture(
        count=3,
        snh=snh,
        pin="0" if snh else "",
        eq=True,
        solver=solver,
        nworld=2,
        deterministic=DeterminismType.ATOMICS,
        seed=3,
      )
      rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=_ALL_PARAMS)
      rollout.backward()
      return (
        rollout.d[0].qpos.grad.numpy().copy(),
        rollout.d[0].qvel.grad.numpy().copy(),
        *[vars(rollout.m)[p].grad.numpy().copy() for p in _ALL_PARAMS],
      )

    first = _run()
    second = _run()
    for arr in first:
      self.assertGreater(np.linalg.norm(arr), 0.0)
    for got, want in zip(second, first):
      np.testing.assert_array_equal(got, want)

  @parameterized.named_parameters(
    dict(testcase_name="rod", reason="dimension other than 3", flex='dim="1" count="4 1 1"'),
    dict(testcase_name="shell", reason="dimension other than 3", flex='dim="2" count="3 3 1"'),
    dict(testcase_name="interpolated", reason="interpolated flexes", flex='dim="3" count="3 3 3" dof="trilinear"'),
    dict(
      testcase_name="jointed_parent",
      reason="3-slider bodies",
      option='integrator="discrete" solver="CG"',
      parent='<joint/><geom size="0.02" mass="0.1"/>',
      pin='<pin id="0"/>',
    ),
    dict(
      testcase_name="nv_zero",
      reason="nv == 0",
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="Newton"><flag contact="disable"/></option>
        <worldbody><body name="b0" pos="0 0 0.2"/><body name="b1" pos="0.1 0 0.2"/></worldbody>
        <deformable>
          <flex name="f" dim="3" body="b0 b0 b1 b1" vertex="0 0 0  0 0.1 0  0 0 0  0 0 0.1" element="0 1 2 3"/>
        </deformable>
        <equality><flex flex="f"/></equality>
      </mujoco>
      """,
    ),
    dict(
      testcase_name="no_flex",
      reason="without a flex",
      xml='<mujoco><option integrator="discrete"/><worldbody><body><joint/><geom size="0.1"/></body></worldbody></mujoco>',
    ),
    dict(testcase_name="rigid_body", reason="rigid bodies", world='<body><freejoint/><geom size="0.05"/></body>'),
    dict(testcase_name="mocap", reason="mocap bodies", world='<body mocap="true"><geom size="0.05"/></body>'),
    dict(
      testcase_name="actuator",
      reason="actuators",
      option='integrator="discrete" solver="CG"',
      parent='<joint name="j"/><geom size="0.02" mass="0.1"/>',
      pin='<pin id="0"/>',
      root='<actuator><motor joint="j"/></actuator>',
    ),
    dict(
      testcase_name="tendon",
      reason="tendons",
      option='integrator="discrete" solver="CG"',
      parent='<joint name="j"/><geom size="0.02" mass="0.1"/>',
      pin='<pin id="0"/>',
      root='<tendon><fixed><joint joint="j" coef="1"/></fixed></tendon>',
    ),
    dict(testcase_name="contact", reason="contacts", flag="", world='<geom size="0.05" pos="0 0 1"/>'),
    dict(
      testcase_name="weld",
      reason="other than flex edge equality",
      root='<equality><weld body1="soft_0" body2="soft_1"/></equality>',
    ),
    dict(
      testcase_name="euler",
      reason="deformable bodies",
      option='integrator="Euler"',
    ),
    dict(testcase_name="pgs", reason="solvers other than CG and NEWTON", edits={"opt.solver": int(mujoco.mjtSolver.mjSOL_PGS)}),
    dict(testcase_name="noslip", reason="noslip solver", edits={"opt.noslip_iterations": 2}),
    dict(testcase_name="no_iterations", reason="opt.iterations <= 0", option='integrator="discrete" iterations="0"'),
    dict(testcase_name="damper_disabled", reason="disabled springs or dampers", flag='contact="disable" damper="disable"'),
    dict(testcase_name="sleep", reason="sleep", edits={"opt.enableflags": int(EnableBit.SLEEP)}),
    dict(testcase_name="ipc", reason="IPC", edits={"opt.enableflags": int(EnableBit.IPC)}),
    dict(testcase_name="joint_damping", reason="joint damping", edits={"dof_damping": 0.5}),
    dict(testcase_name="joint_stiffness", reason="joint stiffness", edits={"jnt_stiffness": 0.5}),
    dict(testcase_name="joint_limits", reason="joint limits", edits={"jnt_limited": 1}),
    dict(testcase_name="joint_friction", reason="joint friction loss", edits={"dof_frictionloss": 0.2}),
    dict(testcase_name="gravity_comp", reason="gravity compensation", edits={"body_gravcomp": 0.5}),
    dict(testcase_name="edge_damping", reason="flex edge stiffness or damping", edits={"flex_edgedamping": 1.0}),
    dict(testcase_name="plasticity", reason="flex plasticity", edits={"flex_plasticmode": 2}),
    dict(testcase_name="adhesion", reason="adhesion", edits={"flg_adhesion": True}),
    dict(testcase_name="surfacevel", reason="surface velocity", edits={"flg_surfacevel": True}),
    dict(testcase_name="callback", reason="passive callback", edits={"callback.passive": lambda m, d: None}),
    dict(
      testcase_name="strain_equality",
      reason="flex strain equality",
      inner='<edge equality="true"/>',
      edits={"flex_edgeequality": 2, "eq_type": int(EqType.FLEXSTRAIN)},
    ),
    dict(testcase_name="body_mass_gradient", reason="gradients for body_mass", edits={"body_mass.requires_grad": True}),
    dict(
      testcase_name="njmax",
      reason=r"d\.njmax \(1\) smaller",
      inner='<edge equality="true"/>',
      data_kwargs={"njmax": 1, "naconmax": 0},
    ),
    dict(
      testcase_name="njmax_nnz",
      reason=r"d\.njmax_nnz \(4\) smaller",
      option='integrator="discrete" jacobian="sparse"',
      inner='<edge equality="true"/>',
      data_kwargs={"njmax": 64, "njmax_nnz": 4, "naconmax": 0},
    ),
    dict(testcase_name="in_place", reason="distinct input and output", step_mode="in_place"),
    dict(testcase_name="aliased_state", reason="input qpos aliases output state", step_mode="aliased"),
  )
  def test_unsupported(
    self,
    reason,
    option='integrator="discrete"',
    flag='contact="disable"',
    parent="",
    flex='dim="3" count="2 2 2"',
    inner='<elasticity young="5e3" poisson="0.3" damping="0.02"/>',
    pin="",
    world="",
    root="",
    edits=None,
    data_kwargs=None,
    step_mode="out_of_place",
    xml=None,
  ):
    """A taped step of an unsupported model names the reason, and neither runs nor records."""
    mjm, mjd, m, d = test_data.fixture(
      xml=xml
      or f"""
      <mujoco>
        <option {option}><flag {flag}/></option>
        <worldbody>
          <body name="parent" pos="0 0 1">
            {parent}
            <flexcomp name="soft" type="grid" spacing="0.1 0.1 0.1" mass="1" radius="0.001" {flex}>
              {inner}
              <contact selfcollide="none"/>
              {pin}
            </flexcomp>
          </body>
          {world}
        </worldbody>
        {root}
      </mujoco>
      """,
    )
    for path, value in (edits or {}).items():
      owner, _, name = path.rpartition(".")
      owner = getattr(m, owner) if owner else m
      if isinstance(getattr(owner, name), wp.array):
        getattr(owner, name).fill_(value)
      else:
        setattr(owner, name, value)
    if data_kwargs is not None:
      d = mjw.make_data(mjm, **data_kwargs)
      d_out = mjw.make_data(mjm, **data_kwargs)
    else:
      d_out = mjw.put_data(mjm, mjd)
    qpos_before = d.qpos.numpy()
    if step_mode == "aliased":
      d_out = dataclasses.replace(d_out, qpos=d.qpos)
    else:
      d_out.qpos.fill_(wp.inf)
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, reason):
      if step_mode == "in_place":
        mjw.step(m, d)
      else:
        mjw.step(m, d, d_out)
    self.assertEmpty(tape.launches)
    self.assertEmpty(tape.gradients)
    np.testing.assert_array_equal(d.qpos.numpy(), qpos_before)
    if step_mode == "out_of_place":
      np.testing.assert_array_equal(d_out.qpos.numpy(), np.inf)

  def test_stable_neo_hookean_isotropy(self):
    """SNH stiffness, k23, and length0 are checked statically and during eager steps."""
    mjm, _, _, _ = _flex_fixture(snh=True)
    m = mjw.put_model(mjm)
    m.flex_stiffness.requires_grad = True
    d, d_out = mjw.make_data(mjm), mjw.make_data(mjm)
    stiffness = m.flex_stiffness.numpy().copy().reshape(-1, FLEX_STIFFNESS_3D)
    length0 = m.flexedge_length0.numpy().copy()

    with wp.Tape() as tape:
      # Scaling the metric and the Lame terms of every element (Young's modulus) stays isotropic:
      scaled = stiffness.copy()
      scaled[:, :23] *= 1.3
      m.flex_stiffness.assign(scaled.reshape(m.flex_stiffness.shape))
      mjw.step(m, d, d_out)
      self.assertLen(tape.launches, 1)

      for label, patch, reason in (
        ("anisotropic", lambda s: s.__setitem__((0, 1), s[0, 1] * 1.001), "anisotropic"),
        ("k23_mismatch", lambda s: s.__setitem__((0, 23), s[0, 23] * 1.01), r"flex_stiffness\[\.\.\., 23\] volume factor"),
        ("nonfinite", lambda s: s.__setitem__((1, 1), np.nan), "non-finite"),
        ("mixed_law", lambda s: s.__setitem__((0, 21), 0.0), "mixing default and stable Neo-Hookean"),
      ):
        with self.subTest(case=label):
          bad = stiffness.copy()
          patch(bad)
          m.flex_stiffness.assign(bad.reshape(m.flex_stiffness.shape))
          with self.assertRaisesRegex(NotImplementedError, reason):
            mjw.step(m, d, d_out)
          self.assertLen(tape.launches, 1)

    # Eager loop with only flexedge_length0.requires_grad=True re-runs the survey after an edit:
    rng = np.random.default_rng(0)
    per_edge_1pct = (length0 * (1.0 + 0.01 * rng.uniform(-1.0, 1.0, length0.size))).astype(np.float32)
    m_len = mjw.put_model(mjm)
    m_len.flexedge_length0.requires_grad = True
    d_len, d_len_out = mjw.make_data(mjm), mjw.make_data(mjm)
    with wp.Tape() as tape_len:
      m_len.flexedge_length0.assign((length0 * 1.05).astype(np.float32))
      mjw.step(m_len, d_len, d_len_out)
      self.assertLen(tape_len.launches, 1)

      for label, bad_len, reason in (
        ("length0_per_edge_1pct", per_edge_1pct, "flexedge_length0 is not a uniform scale"),
        ("length0_nonfinite", np.where(np.arange(length0.size) == 0, np.nan, length0).astype(np.float32), "non-finite"),
      ):
        with self.subTest(case=label):
          m_len.flexedge_length0.assign(bad_len)
          with self.assertRaisesRegex(NotImplementedError, reason):
            mjw.step(m_len, d_len, d_len_out)
          self.assertLen(tape_len.launches, 1)

    # State-only models (neither stiffness nor length0 requires_grad) also reject on the first step:
    for label, setup, reason in (
      (
        "static_length0_1pct",
        lambda mod: mod.flexedge_length0.assign(per_edge_1pct),
        "flexedge_length0 is not a uniform scale",
      ),
      (
        "static_k23_1pct",
        lambda mod: mod.flex_stiffness.assign(
          np.where(np.arange(stiffness.size) == 23, stiffness.ravel() * 1.01, stiffness.ravel()).reshape(
            mod.flex_stiffness.shape
          )
        ),
        r"flex_stiffness\[\.\.\., 23\] volume factor",
      ),
    ):
      with self.subTest(case=label):
        m_bad = mjw.put_model(mjm)
        setup(m_bad)
        d_b, d_b_out = mjw.make_data(mjm), mjw.make_data(mjm)
        with wp.Tape() as tape_b, self.assertRaisesRegex(NotImplementedError, reason):
          mjw.step(m_bad, d_b, d_b_out)
        self.assertEmpty(tape_b.launches)

    # Rigid flexes are skipped, and replacing m.flex_rigid re-runs the survey:
    m_rigid = mjw.put_model(mjm)
    anisotropic = stiffness.copy()
    anisotropic[0, 1] *= 1.001
    m_rigid.flex_stiffness.assign(anisotropic.reshape(m_rigid.flex_stiffness.shape))
    m_rigid.flex_rigid = wp.array(np.ones(m_rigid.nflex, dtype=bool), dtype=bool)
    d_r, d_r_out = mjw.make_data(mjm), mjw.make_data(mjm)
    with wp.Tape() as tape_r:
      mjw.step(m_rigid, d_r, d_r_out)
      self.assertLen(tape_r.launches, 1)
      m_rigid.flex_rigid = wp.array(np.zeros(m_rigid.nflex, dtype=bool), dtype=bool)
      with self.assertRaisesRegex(NotImplementedError, "anisotropic"):
        mjw.step(m_rigid, d_r, d_r_out)
      self.assertLen(tape_r.launches, 1)

    # Default-law model (has_flex_snh=False) with flex_stiffness.requires_grad=True re-runs the
    # survey so enabling SNH in place (writing slot 21) after the first taped step is rejected:
    mjm_def, _, _, _ = _flex_fixture()
    m_def = mjw.put_model(mjm_def)
    self.assertFalse(m_def.has_flex_snh)
    m_def.flex_stiffness.requires_grad = True
    d_def, d_def_out = mjw.make_data(mjm_def), mjw.make_data(mjm_def)
    with wp.Tape() as tape_def:
      mjw.step(m_def, d_def, d_def_out)
      self.assertLen(tape_def.launches, 1)
      with self.subTest(case="default_enables_snh_in_place"):
        m_def.flex_stiffness.assign(stiffness.reshape(m_def.flex_stiffness.shape))
        with self.assertRaisesRegex(NotImplementedError, r"enabled after put_model \(m\.has_flex_snh is False\)"):
          mjw.step(m_def, d_def, d_def_out)
        self.assertLen(tape_def.launches, 1)

  @parameterized.parameters(1, 2)
  def test_rigid_unaffected(self, nworld):
    """Rigid Euler models match MuJoCo C untaped and use the rigid-body backward when taped."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005"/>
        <worldbody>
          <body>
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.05"/>
            <body pos="0.3 0 0">
              <joint axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.05"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.5,
      qvel_noise=0.5,
      nworld=nworld,
    )
    self.assertEqual(mjm.nplastic, 0)
    rng = np.random.default_rng(4)
    q0 = d.qpos.numpy()
    v0 = d.qvel.numpy()
    if nworld == 2:
      q0[1] *= rng.uniform(0.5, 1.5, q0[1].shape)
      v0[1] *= rng.uniform(0.5, 1.5, v0[1].shape)
      d.qpos.assign(q0)
      d.qvel.assign(v0)
    d_out = mjw.put_data(mjm, mjd, nworld=nworld)
    d_in = mjw.put_data(mjm, mjd, nworld=nworld)
    d_in.qpos.assign(q0)
    d_in.qvel.assign(v0)
    mjw.step(m, d, d_out)
    mjw.step(m, d_in)
    np.testing.assert_allclose(d_out.qpos.numpy(), d_in.qpos.numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(d_out.qvel.numpy(), d_in.qvel.numpy(), rtol=1e-6, atol=1e-6)
    q_got, v_got = d_out.qpos.numpy(), d_out.qvel.numpy()
    mjd_c = mujoco.MjData(mjm)
    for w in range(nworld):
      mujoco.mj_resetData(mjm, mjd_c)
      mjd_c.qpos[:] = q0[w]
      mjd_c.qvel[:] = v0[w]
      mujoco.mj_step(mjm, mjd_c)
      np.testing.assert_allclose(q_got[w], mjd_c.qpos, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(v_got[w], mjd_c.qvel, rtol=1e-4, atol=1e-4)
    # The step rule routes on the integrator: Euler records the rigid-body backward.
    d_tape = mjw.make_data(mjm, nworld=nworld)
    with wp.Tape() as tape:
      mjw.step(m, d, d_tape)
    self.assertLen(tape.launches, 1)
    d_tape.qpos.grad.fill_(1.0)
    tape.backward()
    grad = d.qpos.grad.numpy()
    self.assertTrue(np.all(np.isfinite(grad)))
    self.assertGreater(np.abs(grad).max(), 0.0)
    self.assertFalse(d.plastic.requires_grad)
    self.assertIsNone(d.plastic.grad)
    # Flex parameter gradients exist only on the discrete flex path.
    m.eq_solref.requires_grad = True
    d_bad = mjw.make_data(mjm, nworld=nworld)
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, "only with IntegratorType.DISCRETE"):
      mjw.step(m, d, d_bad)
    self.assertEmpty(tape.launches)

  @parameterized.parameters(("CG", "nan_qpos"), ("CG", "nan_rhs"), ("NEWTON", "nan_rhs"))
  def test_nonfinite_isolation(self, solver, mode):
    """A non-finite world gets NaN gradients; the other world and batched params stay exact."""
    mjm, mjd, m, d = _flex_fixture(
      eq=True,
      solver=solver,
      nworld=2,
      option='iterations="200" tolerance="1e-10"',
      batch_sizes={"eq_solref": 2},
    )
    m.opt.warn_overflow = 0
    rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=_ALL_PARAMS)
    if mode == "nan_qpos":
      qpos = rollout.d[0].qpos.numpy()
      qpos[0, 0] = np.nan
      rollout.d[0].qpos.assign(qpos)
    else:
      wq = rollout.seed_qpos.numpy()
      wq[0, 0] = np.nan
      rollout.seed_qpos.assign(wq)
    with wp.Tape() as tape:
      mjw.step(m, rollout.d[0], rollout.d[1])
    tape.zero()
    if mode == "nan_qpos":
      nonconverged = int(OverflowType.ITERATIONS) | int(OverflowType.BADQACC)
      self.assertNotEqual(int(rollout.d[-1].overflow.numpy()[0]) & nonconverged, 0)
    # Clear forward overflow so we check that the backward itself short-circuits world 0:
    rollout.d[-1].overflow.zero_()
    wp.copy(rollout.d[-1].qpos.grad, rollout.seed_qpos)
    wp.copy(rollout.d[-1].qvel.grad, rollout.seed_qvel)
    tape.backward()

    dqpos = rollout.d[0].qpos.grad.numpy().astype(np.float64)
    dqvel = rollout.d[0].qvel.grad.numpy().astype(np.float64)
    self.assertTrue(np.isnan(dqpos[0]).all())
    self.assertTrue(np.isnan(dqvel[0]).all())
    self.assertEqual(int(rollout.d[-1].overflow.numpy()[0]) & int(OverflowType.ITERATIONS), 0)
    self._assert_grad("qpos[1]", dqpos[1], rollout.fd_input("qpos", 1))
    self._assert_grad("qvel[1]", dqvel[1], rollout.fd_input("qvel", 1))

    # Shared Model parameters use sum-over-worlds semantics and become NaN; batched eq_solref
    # isolates world 1:
    stiff_g = rollout.grad_param("flex_stiffness").reshape(-1, FLEX_STIFFNESS_3D)
    self.assertTrue(np.isnan(stiff_g[: mjm.flex_elemnum[0], :21]).all())
    self.assertTrue(np.isnan(m.flex_damping.grad.numpy()[0]))
    self.assertTrue(np.isnan(m.flexedge_length0.grad.numpy()).all())
    self.assertTrue(np.isnan(m.eq_solimp.grad.numpy()).all())
    solref_g = m.eq_solref.grad.numpy().astype(np.float64)
    self.assertTrue(np.isnan(solref_g[0]).all())
    base_sr = rollout.mjc.eq_solref.copy()

    def _loss_w1(sr):
      rollout.mjc.eq_solref[:] = sr
      val = rollout.loss(1)
      rollout.mjc.eq_solref[:] = base_sr
      return val

    fd_sr1 = _central(_loss_w1, base_sr, 1e-6 * np.abs(base_sr))
    self._assert_grad("eq_solref[1]", solref_g[1], fd_sr1)

  def test_cg_iteration_cap(self):
    """A capped CG adjoint flags only unconverged nonzero-RHS worlds and keeps finite params."""
    mjm, mjd, m, d = _flex_fixture(
      count=3,
      young=5e5,
      eq=True,
      solref="0.005 1",
      solimp="0.9 0.99 0.01 0.5 2",
      nworld=2,
      option='iterations="1" tolerance="1e-10"',
    )
    m.opt.warn_overflow = 0
    rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=_ALL_PARAMS)
    wq = rollout.seed_qpos.numpy()
    wv = rollout.seed_qvel.numpy()
    wq[0] = 0.0
    wv[0] = 0.0
    rollout.seed_qpos.assign(wq)
    rollout.seed_qvel.assign(wv)
    with wp.Tape() as tape:
      mjw.step(m, rollout.d[0], rollout.d[1])
    tape.zero()
    rollout.d[-1].overflow.zero_()
    wp.copy(rollout.d[-1].qpos.grad, rollout.seed_qpos)
    wp.copy(rollout.d[-1].qvel.grad, rollout.seed_qvel)
    tape.backward()
    ovf = rollout.d[-1].overflow.numpy()
    self.assertEqual(int(ovf[0]) & int(OverflowType.ITERATIONS), 0)
    self.assertNotEqual(int(ovf[1]) & int(OverflowType.ITERATIONS), 0)
    for name in _ALL_PARAMS:
      grad = vars(m)[name].grad.numpy()
      self.assertTrue(np.isfinite(grad).all(), msg=name)
      self.assertGreater(np.linalg.norm(grad), 0.0, msg=name)

  @parameterized.named_parameters(
    # With run_qacc_smooth=False the forward is also direct, so it is exact at iterations=1:
    dict(testcase_name="direct_forward_iter1", iterations=1, run_qacc_smooth=False),
    # With run_qacc_smooth=True the forward uses PCG and matches C FD once iterations converge it:
    dict(testcase_name="pcg_forward_iter100", iterations=100, run_qacc_smooth=True),
  )
  def test_newton_without_equality(self, iterations, run_qacc_smooth):
    """Newton without equality rows solves the adjoint with a direct Cholesky factorization."""
    mjm, mjd, m, d = _flex_fixture(count=3, young=1.5e4, solver="NEWTON", option='tolerance="1e-10"')
    m.opt.iterations = iterations
    m.opt.run_qacc_smooth = run_qacc_smooth
    m.opt.warn_overflow = 0
    rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=("flex_stiffness", "flex_damping"))
    rollout.backward()
    self.assertEqual(int(rollout.d[-1].overflow.numpy()[0]) & int(OverflowType.ITERATIONS), 0)
    self._check_inputs(rollout)
    self._assert_grad("flex_damping", rollout.grad_param("flex_damping"), rollout.fd_param("flex_damping", 1e-7))
    # One directional derivative along the metric entries of flex_stiffness:
    stiff = rollout.mjc.flex_stiffness.copy()
    direction = np.where(np.arange(stiff.size) % FLEX_STIFFNESS_3D < 21, stiff, 0.0)
    eps = 1e-6
    rollout.mjc.flex_stiffness[:] = stiff + eps * direction
    l_plus = rollout.loss(0)
    rollout.mjc.flex_stiffness[:] = stiff - eps * direction
    l_minus = rollout.loss(0)
    rollout.mjc.flex_stiffness[:] = stiff
    terms = (rollout.grad_param("flex_stiffness") * direction).ravel()
    self.assertLess(abs(terms.sum() - (l_plus - l_minus) / (2.0 * eps)) / np.linalg.norm(terms), _REL_TOL)

  @parameterized.parameters("CG", "NEWTON")
  def test_cotangent_scale_linearity(self, solver):
    """Adjoint normalisation stays linear across extreme float32 scales without NaN poisoning."""
    params = _ALL_PARAMS
    fixture = {"eq": True, "solver": solver, "timestep": 0.002, "option": 'iterations="200" tolerance="1e-10"'}
    mjm, _, m, d0 = _flex_fixture(**fixture)
    # Uniform pre-strain avoids near-complete cancellation across the 38 edges in eq_solref.grad.
    m.flexedge_length0.assign((0.95 * m.flexedge_length0.numpy()).astype(np.float32))
    for name in params:
      vars(m)[name].requires_grad = True
    d0.qpos.requires_grad = True
    d0.qvel.requires_grad = True
    d1 = mjw.make_data(mjm, nworld=1)
    d1.qpos.requires_grad = True
    d1.qacc.requires_grad = True
    with wp.Tape() as tape:
      mjw.step(m, d0, d1)

    rng = np.random.default_rng(17)
    wq = rng.standard_normal(d1.qpos.shape).astype(np.float32)
    wa = rng.standard_normal(d1.qacc.shape).astype(np.float32)

    def run_bwd(q_seed, a_seed):
      tape.zero()
      d1.overflow.zero_()
      if q_seed is not None:
        d1.qpos.grad.assign(q_seed)
      if a_seed is not None:
        d1.qacc.grad.assign(a_seed)
      tape.backward()
      out = {
        "qpos": d0.qpos.grad.numpy().astype(np.float64),
        "qvel": d0.qvel.grad.numpy().astype(np.float64),
      }
      for name in params:
        out[name] = vars(m)[name].grad.numpy().astype(np.float64)
      return out, int(d1.overflow.numpy()[0])

    # State and parameter linearity across tiny (1e-18) and huge (1e+18, 1e+19) cotangent scales:
    ref_q, ovf_q = run_bwd(wq, None)
    self.assertEqual(ovf_q & int(OverflowType.ITERATIONS), 0)
    for scale in (1e-18, 1e18):
      with self.subTest(seed="qpos", scale=scale):
        got, ovf = run_bwd((scale * wq).astype(np.float32), None)
        self.assertEqual(ovf & int(OverflowType.ITERATIONS), 0)
        for key, ref in ref_q.items():
          self.assertTrue(np.isfinite(got[key]).all(), msg=key)
          rel = np.linalg.norm(got[key] / scale - ref) / np.linalg.norm(ref)
          self.assertLess(rel, 1e-4, msg=f"{key} at scale={scale}")

    ref_a, ovf_a = run_bwd(None, wa)
    self.assertEqual(ovf_a & int(OverflowType.ITERATIONS), 0)
    with self.subTest(seed="qacc", scale=1e19):
      got, ovf = run_bwd(None, (1e19 * wa).astype(np.float32))
      self.assertEqual(ovf & int(OverflowType.ITERATIONS), 0)
      for key, ref in ref_a.items():
        self.assertTrue(np.isfinite(got[key]).all(), msg=key)
        rel = np.linalg.norm(got[key] / 1e19 - ref) / np.linalg.norm(ref)
        self.assertLess(rel, 1e-4, msg=f"{key} at qacc scale=1e19")

    # Two-world batch: a huge finite cotangent in world 0 must not poison world 1 or shared params:
    mjm2, _, m2, d2_0 = _flex_fixture(nworld=2, **fixture)
    m2.flexedge_length0.assign((0.95 * m2.flexedge_length0.numpy()).astype(np.float32))
    q2 = d2_0.qpos.numpy()
    v2 = d2_0.qvel.numpy()
    q2[1] = d0.qpos.numpy()[0]
    v2[1] = d0.qvel.numpy()[0]
    d2_0.qpos.assign(q2)
    d2_0.qvel.assign(v2)
    for name in params:
      vars(m2)[name].requires_grad = True
    d2_0.qpos.requires_grad = True
    d2_0.qvel.requires_grad = True
    d2_1 = mjw.make_data(mjm2, nworld=2)
    d2_1.qacc.requires_grad = True
    with wp.Tape() as tape2:
      mjw.step(m2, d2_0, d2_1)
    tape2.zero()
    wa2 = np.concatenate([(1e20 * wa).astype(np.float32), wa], axis=0)
    d2_1.qacc.grad.assign(wa2)
    tape2.backward()
    for name in params:
      self.assertTrue(np.isfinite(vars(m2)[name].grad.numpy()).all(), msg=f"shared {name} poisoned")
    dq2 = d2_0.qpos.grad.numpy().astype(np.float64)
    dv2 = d2_0.qvel.grad.numpy().astype(np.float64)
    self.assertTrue(np.isfinite(dq2).all())
    self.assertTrue(np.isfinite(dv2).all())
    self.assertLess(np.linalg.norm(dq2[1] - ref_a["qpos"][0]) / np.linalg.norm(ref_a["qpos"][0]), 1e-4)
    self.assertLess(np.linalg.norm(dv2[1] - ref_a["qvel"][0]) / np.linalg.norm(ref_a["qvel"][0]), 1e-4)

  @parameterized.parameters(False, True)
  def test_damping_gate_and_zero_damping_right_hand(self, snh):
    """Negative/non-finite flex_damping is rejected; flex_damping == 0 returns right-hand D_+."""
    mjm, _, _, _ = _flex_fixture(snh=snh)

    # Static gate (flex_damping.requires_grad=False): rejects negative/non-finite on first step.
    for label, bad_val, reason in (
      ("neg_mild", -0.001, "negative flex_damping"),
      ("neg_strong", -0.05, "negative flex_damping"),
      ("nan", np.nan, "non-finite flex_damping"),
      ("neg_inf", -np.inf, "non-finite flex_damping"),
    ):
      with self.subTest(case=f"static_{label}"):
        m_bad = mjw.put_model(mjm)
        m_bad.flex_damping.assign(np.array([bad_val], dtype=np.float32))
        d_b, d_b_out = mjw.make_data(mjm), mjw.make_data(mjm)
        with wp.Tape() as tape_b:
          with self.assertRaisesRegex(NotImplementedError, reason) as raised:
            mjw.step(m_bad, d_b, d_b_out)
          self.assertEmpty(tape_b.launches)
          if not np.isfinite(bad_val):
            self.assertNotIn("negative flex_damping", str(raised.exception))
          # A rejected array is re-read, so fixing it in place recovers without requires_grad.
          m_bad.flex_damping.assign(np.array([0.02], dtype=np.float32))
          mjw.step(m_bad, d_b, d_b_out)
          self.assertLen(tape_b.launches, 1)

    # Eager re-check while flex_damping.requires_grad=True rejects post-step-1 edits and recovers.
    m_opt = mjw.put_model(mjm)
    m_opt.flex_damping.requires_grad = True
    d_o, d_o_out, d_o_next = mjw.make_data(mjm), mjw.make_data(mjm), mjw.make_data(mjm)
    with wp.Tape() as tape_o:
      mjw.step(m_opt, d_o, d_o_out)
      self.assertLen(tape_o.launches, 1)
      for label, bad_val, reason in (
        ("inplace_neg", -0.001, "negative flex_damping"),
        ("inplace_nan", np.nan, "non-finite flex_damping"),
      ):
        with self.subTest(case=label):
          m_opt.flex_damping.assign(np.array([bad_val], dtype=np.float32))
          with self.assertRaisesRegex(NotImplementedError, reason):
            mjw.step(m_opt, d_o, d_o_next)
          self.assertLen(tape_o.launches, 1)
      m_opt.flex_damping.assign(np.array([0.02], dtype=np.float32))
      mjw.step(m_opt, d_o, d_o_next)  # the recorded step keeps d_o_out until backward
      self.assertLen(tape_o.launches, 2)

    # At flex_damping == 0: state grads match central C-FD; flex_damping.grad matches D_+.
    mjm_z, mjd_z, _, _ = _flex_fixture(snh=snh, seed=29)
    mjm_z.flex_damping[:] = 0.0
    m_z = mjw.put_model(mjm_z)
    d_z = mjw.put_data(mjm_z, mjd_z)
    rollout = _Rollout(mjm_z, mjd_z, m_z, d_z, nstep=1, params=("flex_damping",), perturb=False)
    rollout.backward()
    self._check_inputs(rollout)
    eps = 1e-6

    def _loss_d(val):
      rollout.mjc.flex_damping[:] = val
      return rollout.loss(0)

    fd_plus = (-3.0 * _loss_d(0.0) + 4.0 * _loss_d(eps) - _loss_d(2.0 * eps)) / (2.0 * eps)
    rollout.mjc.flex_damping[:] = 0.0
    grad_d = float(rollout.grad_param("flex_damping")[0])
    self.assertGreater(abs(fd_plus), 1e-3)
    self.assertLess(abs(grad_d - fd_plus) / abs(fd_plus), _REL_TOL)

    # Negative or non-finite opt.timestep (scalar or batched across worlds) is rejected.
    for label, ts_vals, reason in (
      ("neg_scalar", [-0.005], "negative opt.timestep"),
      ("neg_batched", [0.005, -0.005], "negative opt.timestep"),
      ("nan_scalar", [np.nan], "non-finite opt.timestep"),
    ):
      with self.subTest(case=f"timestep_{label}"):
        nw = len(ts_vals)
        m_ts = mjw.put_model(mjm)
        m_ts.opt.timestep = wp.array(ts_vals, dtype=float)
        d_ts, d_ts_out = mjw.make_data(mjm, nworld=nw), mjw.make_data(mjm, nworld=nw)
        with wp.Tape() as tape_ts, self.assertRaisesRegex(NotImplementedError, reason):
          mjw.step(m_ts, d_ts, d_ts_out)
        self.assertEmpty(tape_ts.launches)


if __name__ == "__main__":
  wp.init()
  absltest.main()
