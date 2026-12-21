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
# step is small; the qvel step moves positions by the same amount over one timestep. plastic holds
# the reference frames of 1D rod chains and is empty otherwise.
_INPUT_EPS = {"qpos": 1e-7, "qvel": 1e-7, "qfrc_applied": 1e-5, "xfrc_applied": 1e-5, "plastic": 1e-6}

_SOLID_PARAMS = ("flex_stiffness", "flex_damping", "flexedge_length0")
_ALL_PARAMS = _SOLID_PARAMS + ("eq_solref", "eq_solimp")


def _values(shape, scale=1.0, phase=0.0):
  """Return a deterministic, non-degenerate float32 array in [-scale, scale]."""
  idx = np.arange(1, int(np.prod(shape)) + 1, dtype=np.float64)
  return (scale * np.sin(idx * (1.3 + 0.7 * phase) + phase)).reshape(shape).astype(np.float32)


def _central(fn, x0, steps, mask=None):
  """Central differences of fn in the entries of x0 selected by mask."""
  grad = np.zeros_like(x0)
  for i in np.flatnonzero(np.ones(x0.shape, dtype=bool) if mask is None else mask):
    delta = np.zeros_like(x0)
    delta.flat[i] = steps.flat[i]
    grad.flat[i] = (fn(x0 + delta) - fn(x0 - delta)) / (2.0 * steps.flat[i])
  return grad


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
  phase: float = 0.5,
  timestep: float = 0.005,
  option: str = "",
  young: float = 5e3,
  solref: str = "",
  solimp: str = "0.8 0.95 0.05 0.5 2",
  deterministic: DeterminismType | None = None,
):
  """Builds a stock 3D flex (and optional EqType.FLEX) test fixture.

  The solid flex "soft" has count^3 vertices and uses the default law or, with snh, stable
  Neo-Hookean (selected through MjSpec). With eq, an equality-only 2x2x2 flex "edges" sits beside
  it. pin and eq_pin are <pin id> lists, and option holds extra <option> attributes. phase selects
  the initial state; it keeps edge tensions away from zero, where central differences straddle
  the tension clamp.
  """
  soft = f"""
        <flexcomp name="soft" count="{count} {count} {count}" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" radius="0.001">
          <elasticity young="{young}" poisson="0.3" damping="0.02"/>
          <contact selfcollide="none"/>
          {f'<pin id="{pin}"/>' if pin else ""}
        </flexcomp>
  """
  edges = f"""
        <flexcomp name="edges" count="2 2 2" spacing="0.1 0.1 0.1" pos="{0.1 * count + 0.2 if solid else 0.0} 0 1" dim="3"
                  radius="0.001">
          <edge equality="true" solimp="{solimp}" {f'solref="{solref}"' if solref else ""}/>
          <contact selfcollide="none"/>
          {f'<pin id="{eq_pin}"/>' if eq_pin else ""}
        </flexcomp>
  """
  spec = mujoco.MjSpec.from_string(
    f"""
    <mujoco>
      <option integrator="discrete" timestep="{timestep}" {'solver="CG"' if solver == "CG" else ""} {option}>
        <flag contact="disable"/>
      </option>
      <worldbody>
        {soft if solid else ""}
        {edges if eq else ""}
      </worldbody>
    </mujoco>
    """
  )
  if snh:
    spec.flexes[0].elastic3d = 1
  mjm = spec.compile()
  mjd = mujoco.MjData(mjm)
  mjd.qpos[:] = mjm.qpos0 + _values((mjm.nq,), 0.01, phase)
  mjd.qvel[:] = _values((mjm.nv,), 0.2, phase + 1.0)
  mujoco.mj_forward(mjm, mjd)
  m = mjw.put_model(mjm)
  if deterministic is not None:
    m.opt.deterministic = deterministic
  d = mjw.put_data(mjm, mjd, nworld=nworld)
  return mjm, mjd, m, d


def _tet_xml(option: str, size: float, mass: float, young: float, damping: float) -> str:
  """Returns the MJCF of one tetrahedron whose vertices are 3-slider bodies, with a site on v1."""
  bodies = "".join(
    f"""
        <body name="v{i}" pos="{pos}">
          <inertial pos="0 0 0" mass="{mass}" diaginertia="1 1 1"/>
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide"/>
          {'<site name="tip" pos="0.02 -0.01 0.03"/>' if i == 1 else ""}
        </body>"""
    for i, pos in enumerate(("0 0 0", f"{size} 0 0", f"0 {size} 0", f"0 0 {size}"))
  )
  return f"""
    <mujoco>
      <option integrator="discrete" solver="CG" {option}>
        <flag contact="disable"/>
      </option>
      <worldbody>{bodies}
      </worldbody>
      <deformable>
        <flex name="tet" dim="3" body="v0 v1 v2 v3" vertex="0 0 0  0 0 0  0 0 0  0 0 0" element="0 1 2 3">
          <elasticity young="{young}" poisson="0.3" damping="{damping}"/>
          <contact selfcollide="none"/>
        </flex>
      </deformable>
    </mujoco>
    """


class _Rollout:
  """A taped mujoco_warp rollout with a linear loss, and the same loss in MuJoCo C."""

  def __init__(self, mjm, mjd, m, d, nstep, params=(), perturb=True):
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
    for i, name in enumerate(_INPUT_EPS):
      value = vars(d)[name].numpy()
      if perturb and d.nworld == 2 and name != "plastic":
        value[1] *= 1.0 + _values(value[1].shape, 0.5, i + 1.0)
        vars(d)[name].assign(value)
      self.inputs[name] = value.astype(np.float64)
    self.eq_active = d.eq_active.numpy().copy() if mjm.neq else None
    self.d = [d] + [mjw.put_data(mjm, mjd, nworld=d.nworld) for _ in range(nstep)]
    for data in self.d[1:]:
      data.qpos.fill_(wp.inf)
      data.qvel.fill_(wp.inf)
      data.qacc.fill_(wp.inf)
      data.plastic.fill_(wp.inf)
      if self.eq_active is not None:
        data.eq_active.assign(self.eq_active)
    for name in params:
      vars(m)[name].requires_grad = True
    self.wqpos = _values((d.nworld, mjm.nq), 1.0, 3.0).astype(np.float64)
    self.wqvel = _values((d.nworld, mjm.nv), 1.0, 4.0).astype(np.float64)
    self.wplastic = _values((d.nworld, mjm.nplastic), 1.0, 5.0).astype(np.float64)
    self.seed_qpos = wp.array(self.wqpos, dtype=float)
    self.seed_qvel = wp.array(self.wqvel, dtype=float)
    self.seed_plastic = wp.array(self.wplastic, dtype=float)
    self.tape = None

  def pullback(self, **seeds):
    """Backpropagates the loss of wqpos, wqvel and wplastic on the last state plus output seeds."""
    self.tape.zero()
    wp.copy(self.d[-1].qpos.grad, self.seed_qpos)
    wp.copy(self.d[-1].qvel.grad, self.seed_qvel)
    if self.seed_plastic.size:
      wp.copy(self.d[-1].plastic.grad, self.seed_plastic)
    for name, seed in seeds.items():
      vars(self.d[-1])[name].grad.assign(seed)
    self.tape.backward()

  def backward(self):
    """Tapes the rollout and backpropagates the loss."""
    with wp.Tape() as self.tape:
      for d, d_out in zip(self.d, self.d[1:]):
        mjw.step(self.m, d, d_out)
    self.pullback()

  def grads(self):
    """Copies of the input state and Model parameter gradients."""
    arrays = (self.d[0].qpos, self.d[0].qvel, *(vars(self.m)[name] for name in self.params))
    return [a.grad.numpy().copy() for a in arrays]

  def loss(self, world, **inputs):
    """Loss of one world in MuJoCo C, optionally with some of its Data inputs replaced."""
    mujoco.mj_resetData(self.mjc, self.mjd)
    if self.eq_active is not None:
      self.mjd.eq_active[:] = self.eq_active[world]
    for name, value in self.inputs.items():
      getattr(self.mjd, name)[:] = inputs.get(name, value[world])
    mujoco.mj_step(self.mjc, self.mjd, self.nstep)
    return self.wqpos[world] @ self.mjd.qpos + self.wqvel[world] @ self.mjd.qvel + self.wplastic[world] @ self.mjd.plastic

  def fd_input(self, name, world, mask=None):
    """Finite differences of one world's loss in a Data input."""
    x0 = self.inputs[name][world]
    eps = _INPUT_EPS[name] / (self.mjc.opt.timestep if name == "qvel" else 1.0)
    return _central(lambda x: self.loss(world, **{name: x}), x0, np.full(x0.shape, eps), mask)

  def fd_param(self, name, eps=1e-6, mask=None, steps=None):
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
    if steps is None:
      steps = eps * np.where(scale > 0.0, scale, scale.max())[kind].reshape(base.shape)
    grad = _central(fn, base, steps, mask)
    array[:] = base
    return grad

  def grad_param(self, name):
    """Gradient of a Model parameter, in the shape of the MuJoCo C field."""
    return vars(self.m)[name].grad.numpy().astype(np.float64).reshape(getattr(self.mjc, name).shape)


class FlexTest(parameterized.TestCase):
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

  @parameterized.product(snh=(False, True), solver=("CG", "Newton"), nworld=(1, 2))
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
    spec = mujoco.MjSpec.from_string(_tet_xml('timestep="0.01" gravity="0 0 0"', size=1.0, mass=1.0, young=1200.0, damping=0.1))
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
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=_SOLID_PARAMS, perturb=False)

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

  @parameterized.product(solver=("CG", "Newton"), nworld=(1, 2))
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
    # Override put_model's 1e-6 float32 clamp so the converged CG eq_solimp matches C FD:
    m.opt.tolerance.fill_(1e-10)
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
      testcase_name="snh_uniform_scale", fixture={"snh": True, "pin": "0", "solver": "Newton"}, params=_SOLID_PARAMS, scale=1.05
    ),
    # Keep SNH flex 0 at its compiled rest lengths and perturb equality-only flex 1 per edge:
    dict(
      testcase_name="mixed_snh_and_eq",
      fixture={"snh": True, "pin": "0", "eq": True, "eq_pin": "0", "solver": "Newton"},
      params=_ALL_PARAMS,
      flex=1,
    ),
  )
  def test_perturbed_rest_lengths(self, fixture, params, tolerance=None, scale=None, flex=None):
    """Multi-step C-FD gradients away from compiled flexedge_length0 across admitted models."""
    mjm, mjd, m, d = _flex_fixture(nworld=2, phase=1.5, **fixture)
    if tolerance is not None:
      m.opt.tolerance.fill_(tolerance)
    factor = np.ones(mjm.nflexedge)
    if scale is not None:
      factor[:] = scale
    else:
      adr, num = (0, mjm.nflexedge) if flex is None else (int(mjm.flex_edgeadr[flex]), int(mjm.flex_edgenum[flex]))
      factor[adr : adr + num] += _values((num,), 0.05)
    # MuJoCo C and mujoco_warp get the same float32 rest lengths.
    length0 = (mjm.flexedge_length0 * factor).astype(np.float32)
    mjm.flexedge_length0[:] = length0
    m.flexedge_length0.assign(length0)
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
        <option integrator="discrete" timestep="0.005" solver="CG">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body name="parent" pos="0.2 -0.1 0.8" euler="25 -40 15">
            <flexcomp name="solid" count="2 2 2" spacing="0.1 0.1 0.1" dim="3" radius="0.001">
              <elasticity young="5e3" poisson="0.3" damping="0.02"/>
              <contact selfcollide="none"/>
              <pin id="0"/>
            </flexcomp>
            <flexcomp name="edges" count="2 2 2" spacing="0.1 0.1 0.1" pos="0.35 0 0" dim="3" radius="0.001">
              <edge equality="true" solimp="0.8 0.95 0.05 0.5 2"/>
              <contact selfcollide="none"/>
              <pin id="0"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    # Central differences straddle the tension clamp at the rest state, so start away from it.
    d.qpos.assign(d.qpos.numpy() + _values(d.qpos.shape, 0.01))
    d.qvel.assign(_values(d.qvel.shape, 0.2, 3.0))
    d.qfrc_applied.assign(_values(d.qfrc_applied.shape, 2.0, 1.0))
    d.xfrc_applied.assign(_values((*d.xfrc_applied.shape, 6), 2.0, 2.0))
    rollout = _Rollout(mjm, mjd, m, d, nstep=2)
    rollout.backward()
    self._check_inputs(rollout, names=("qpos", "qvel", "qfrc_applied", "xfrc_applied"))

  def test_output_grads(self):
    """Output qacc, xpos and site_xpos gradients, also after an untaped fwd_kinematics refresh."""
    mjm, mjd, m, d = test_data.fixture(xml=_tet_xml('timestep="0.005"', size=0.1, mass=0.25, young=5e3, damping=0.02))
    d.qpos.assign(d.qpos.numpy() + _values(d.qpos.shape, 0.02))
    d.qvel.assign(_values(d.qvel.shape, 0.2, 1.0))
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=("flex_stiffness",))
    rollout.backward()
    want_qpos, _, want_stiffness = rollout.grads()

    # The backward recomputes poses from the input state, so refreshed outputs change nothing:
    for d_out in rollout.d[1:]:
      mjw.fwd_kinematics(m, d_out)
    rollout.pullback()
    qpos_grad, _, stiffness_grad = rollout.grads()
    np.testing.assert_allclose(qpos_grad, want_qpos, rtol=1e-4, atol=1e-5 * np.abs(want_qpos).max())
    np.testing.assert_allclose(stiffness_grad, want_stiffness, rtol=1e-4, atol=1e-5 * np.abs(want_stiffness).max())

    # qacc, xpos, and site_xpos output gradients are mapped to d.qpos and d.qvel and consumed:
    seeds = {
      "qacc": _values((1, mjm.nv), 1.0, 5.0),
      "xpos": _values((1, mjm.nbody, 3), 1.0, 6.0),
      "site_xpos": _values((1, mjm.nsite, 3), 1.0, 7.0),
    }
    rollout.pullback(**seeds)
    for name in seeds:
      np.testing.assert_array_equal(vars(rollout.d[-1])[name].grad.numpy(), 0.0)

    def loss(qpos, qvel):
      value = rollout.loss(0, qpos=qpos, qvel=qvel)
      return value + sum(np.sum(seed[0] * getattr(rollout.mjd, name)) for name, seed in seeds.items())

    qpos, qvel = rollout.inputs["qpos"][0], rollout.inputs["qvel"][0]
    fd_qpos = _central(lambda x: loss(x, qvel), qpos, np.full(mjm.nq, 1e-7))
    fd_qvel = _central(lambda x: loss(qpos, x), qvel, np.full(mjm.nv, 1e-7 / mjm.opt.timestep))
    self._assert_grad("qpos", rollout.d[0].qpos.grad.numpy()[0], fd_qpos)
    self._assert_grad("qvel", rollout.d[0].qvel.grad.numpy()[0], fd_qvel)

  @parameterized.product(snh=(False, True), solver=("CG", "Newton"), warm_up=(True, False))
  @absltest.skipIf(not wp.get_device().is_cuda, "CUDA graph capture requires a CUDA device.")
  def test_graph_capture(self, snh, solver, warm_up):
    """A rollout and its backward replay from a CUDA graph match eager with or without warm-up."""

    def make_rollout():
      mjm, mjd, m, d = _flex_fixture(
        snh=snh, pin="0" if snh else "", eq=True, solver=solver, nworld=2, deterministic=DeterminismType.ALL, phase=2.0
      )
      return _Rollout(mjm, mjd, m, d, nstep=2, params=_ALL_PARAMS)

    ref = make_rollout()
    ref.backward()
    expected = ref.grads()
    for grad in expected:
      self.assertGreater(np.linalg.norm(grad), 0.0)

    rollout = make_rollout()
    if warm_up:
      rollout.backward()
    with wp.ScopedCapture() as capture:
      rollout.backward()
    # The captured tape.zero() keeps replays from accumulating:
    for _ in range(2):
      wp.capture_launch(capture.graph)
    wp.synchronize()
    for actual, grad in zip(rollout.grads(), expected):
      np.testing.assert_allclose(actual, grad, rtol=1e-5, atol=1e-5)

  @absltest.skipIf(not wp.get_device().is_cuda, "Requires concurrent floating-point atomics.")
  @parameterized.product(snh=(False, True), solver=("CG", "Newton"), mode=("atomics", "all"))
  def test_deterministic_atomics(self, snh, solver, mode):
    """ATOMICS gives bitwise-identical pullbacks; ALL gives bitwise-identical step + pullback."""
    mjm, mjd, m, d = _flex_fixture(
      count=3,
      snh=snh,
      pin="0" if snh else "",
      eq=True,
      solver=solver,
      nworld=2,
      deterministic=DeterminismType.ATOMICS if mode == "atomics" else DeterminismType.ALL,
      phase=3.0,
    )
    rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=_ALL_PARAMS)
    rollout.backward()
    expected = rollout.grads()
    for grad in expected:
      self.assertGreater(np.linalg.norm(grad), 0.0)
    for _ in range(3):
      if mode == "atomics":
        rollout.pullback()
      else:
        rollout.backward()
      for actual, grad in zip(rollout.grads(), expected):
        np.testing.assert_array_equal(actual, grad)

  @parameterized.named_parameters(
    dict(testcase_name="shell", reason="dimension other than 1 or 3", flex='dim="2" count="3 3 1"'),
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
        <option integrator="discrete" timestep="0.005">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body name="b0" pos="0 0 0.2"/>
          <body name="b1" pos="0.1 0 0.2"/>
        </worldbody>
        <deformable>
          <flex name="f" dim="3" body="b0 b0 b1 b1" vertex="0 0 0  0 0.1 0  0 0 0  0 0 0.1" element="0 1 2 3"/>
        </deformable>
        <equality>
          <flex flex="f"/>
        </equality>
      </mujoco>
      """,
    ),
    dict(
      testcase_name="no_flex",
      reason="without a flex",
      xml="""
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <body>
            <joint/>
            <geom size="0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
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
    dict(testcase_name="euler", reason="deformable bodies", option='integrator="Euler"'),
    dict(testcase_name="pgs", reason="solvers other than CG and NEWTON", edits={"opt.solver": int(mujoco.mjtSolver.mjSOL_PGS)}),
    dict(testcase_name="noslip", reason="noslip solver", edits={"opt.noslip_iterations": 2}),
    dict(testcase_name="no_iterations", reason="opt.iterations <= 0", option='integrator="discrete" iterations="0"'),
    dict(testcase_name="damper_disabled", reason="disabled springs or dampers", flag='contact="disable" damper="disable"'),
    dict(testcase_name="sleep", reason="sleep", edits={"opt.enableflags": int(EnableBit.SLEEP)}),
    dict(testcase_name="ipc", reason="IPC", edits={"opt.enableflags": int(EnableBit.IPC)}),
    dict(testcase_name="no_collision", reason="run_collision_detection=False", edits={"opt.run_collision_detection": False}),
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
    dict(testcase_name="control_callback", reason="control callback", edits={"callback.control": lambda m, d: None}),
    dict(
      testcase_name="strain_equality",
      reason="flex strain equality",
      inner='<edge equality="true"/>',
      edits={"flex_edgeequality": 2, "eq_type": int(EqType.FLEXSTRAIN)},
    ),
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
    dict(testcase_name="body_mass_gradient", reason="body_mass", requires_grad="body_mass"),
    dict(testcase_name="in_place", reason="separate d_out", in_place=True),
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
    requires_grad=None,
    in_place=False,
    xml=None,
  ):
    """A taped step of an unsupported model names the reason, and neither runs nor records."""
    mjm, mjd, m, d = test_data.fixture(
      xml=xml
      or f"""
      <mujoco>
        <option {option}>
          <flag {flag}/>
        </option>
        <worldbody>
          <body name="parent" pos="0 0 1">
            {parent}
            <flexcomp name="soft" spacing="0.1 0.1 0.1" radius="0.001" {flex}>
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
      owner = vars(m)[owner] if owner else m
      if isinstance(vars(owner)[name], wp.array):
        vars(owner)[name].fill_(value)
      else:
        vars(owner)[name] = value
    if requires_grad:
      vars(m)[requires_grad].requires_grad = True
    if data_kwargs is not None:
      d = mjw.make_data(mjm, **data_kwargs)
      d_out = mjw.make_data(mjm, **data_kwargs)
    else:
      d_out = mjw.put_data(mjm, mjd)
    qpos_before = d.qpos.numpy()
    d_out.qpos.fill_(wp.inf)
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, reason):
      if in_place:
        mjw.step(m, d)
      else:
        mjw.step(m, d, d_out)
    self.assertEmpty(tape.launches)
    np.testing.assert_array_equal(d.qpos.numpy(), qpos_before)
    # An undeclared Model field is caught when the forward reads it, after the state copy.
    if not requires_grad:
      self.assertEmpty(tape.gradients)
      np.testing.assert_array_equal(d_out.qpos.numpy(), np.inf)

  @parameterized.named_parameters(
    # Scaling the metric and the Lame terms of every element (Young's modulus) stays isotropic:
    dict(testcase_name="scaled_young", stiffness=((slice(None), slice(0, 23)), 1.3)),
    dict(testcase_name="uniform_length0", length0_scale=1.05),
    dict(testcase_name="rigid_anisotropic", stiffness=((0, 1), 1.001), rigid=True),
    dict(testcase_name="anisotropic", stiffness=((0, 1), 1.001), reason="anisotropic"),
    dict(testcase_name="k23_mismatch", stiffness=((0, 23), 1.01), reason=r"flex_stiffness\[\.\.\., 23\] volume factor"),
    dict(testcase_name="nonfinite_stiffness", stiffness=((1, 1), np.nan), reason="non-finite"),
    dict(testcase_name="mixed_law", stiffness=((0, 21), 0.0), reason="mixing default and stable Neo-Hookean"),
    dict(testcase_name="per_edge_length0", length0_spread=0.01, reason="flexedge_length0 is not a uniform scale"),
    dict(testcase_name="nonfinite_length0", length0_scale=np.nan, reason="non-finite"),
    dict(testcase_name="enabled_after_put_model", snh=False, reason=r"enabled after put_model \(m\.has_flex_snh is False\)"),
  )
  def test_stable_neo_hookean_gate(
    self, stiffness=None, length0_scale=1.0, length0_spread=0.0, rigid=False, snh=True, reason=None
  ):
    """SNH stiffness, k23 and rest lengths must keep the isotropic rest-shape form."""
    _, _, m_snh, _ = _flex_fixture(snh=True)
    mjm, _, m, d = _flex_fixture(snh=snh)
    self.assertEqual(m.has_flex_snh, snh)
    # A default-law model receives stable Neo-Hookean stiffness after put_model.
    values = m_snh.flex_stiffness.numpy().reshape(-1, FLEX_STIFFNESS_3D)
    if stiffness is not None:
      index, factor = stiffness
      values[index] *= factor
    m.flex_stiffness.assign(values.reshape(m.flex_stiffness.shape))
    length0 = m.flexedge_length0.numpy()
    m.flexedge_length0.assign(length0 * (length0_scale + _values(length0.shape, length0_spread)))
    m.flex_rigid.fill_(rigid)
    d_out = mjw.make_data(mjm)
    if reason is None:
      with wp.Tape() as tape:
        mjw.step(m, d, d_out)
      self.assertLen(tape.launches, 1)
    else:
      with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, reason):
        mjw.step(m, d, d_out)
      self.assertEmpty(tape.launches)

  @parameterized.named_parameters(
    dict(testcase_name="damping_negative", field="flex_damping", values=[-0.001], reason="negative flex_damping"),
    dict(testcase_name="damping_nan", field="flex_damping", values=[np.nan], reason="non-finite flex_damping"),
    dict(testcase_name="damping_negative_inf", field="flex_damping", values=[-np.inf], reason="non-finite flex_damping"),
    dict(testcase_name="timestep_negative", field="timestep", values=[-0.005], reason="negative opt.timestep"),
    dict(testcase_name="timestep_negative_world", field="timestep", values=[0.005, -0.005], reason="negative opt.timestep"),
    dict(testcase_name="timestep_nan", field="timestep", values=[np.nan], reason="non-finite opt.timestep"),
  )
  def test_unsupported_values(self, field, values, reason):
    """Negative or non-finite flex_damping and opt.timestep are rejected until fixed."""
    mjm, _, m, _ = _flex_fixture()
    owner = m if field == "flex_damping" else m.opt
    nworld = len(values)
    d, d_out = mjw.make_data(mjm, nworld=nworld), mjw.make_data(mjm, nworld=nworld)
    valid = vars(owner)[field]
    with wp.Tape() as tape:
      vars(owner)[field] = wp.array(values, dtype=float)
      with self.assertRaisesRegex(NotImplementedError, reason):
        mjw.step(m, d, d_out)
      self.assertEmpty(tape.launches)
      vars(owner)[field] = valid
      mjw.step(m, d, d_out)
      self.assertLen(tape.launches, 1)

  @parameterized.parameters(False, True)
  def test_zero_damping_right_hand(self, snh):
    """At flex_damping == 0 the flex_damping gradient is the right-hand derivative."""
    mjm, mjd, _, _ = _flex_fixture(snh=snh, phase=4.0)
    mjm.flex_damping[:] = 0.0
    rollout = _Rollout(mjm, mjd, mjw.put_model(mjm), mjw.put_data(mjm, mjd), nstep=1, params=("flex_damping",))
    rollout.backward()
    self._check_inputs(rollout)
    eps = 1e-6

    def loss(damping):
      rollout.mjc.flex_damping[:] = damping
      return rollout.loss(0)

    fd = (-3.0 * loss(0.0) + 4.0 * loss(eps) - loss(2.0 * eps)) / (2.0 * eps)
    self.assertGreater(abs(fd), 1e-3)
    self._assert_grad("flex_damping", rollout.grad_param("flex_damping"), np.array([fd]))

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
    for seed in (rollout.seed_qpos, rollout.seed_qvel):
      values = seed.numpy()
      values[0] = 0.0
      seed.assign(values)
    with wp.Tape() as rollout.tape:
      mjw.step(m, rollout.d[0], rollout.d[1])
    rollout.d[-1].overflow.zero_()
    rollout.pullback()
    overflow = rollout.d[-1].overflow.numpy()
    self.assertEqual(int(overflow[0]) & int(OverflowType.ITERATIONS), 0)
    self.assertNotEqual(int(overflow[1]) & int(OverflowType.ITERATIONS), 0)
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
    mjm, mjd, m, d = _flex_fixture(count=3, young=1.5e4, solver="Newton", option='tolerance="1e-10"')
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

  @parameterized.product(solver=("CG", "Newton"), seed=(("qpos", 1e-18), ("qpos", 1e18), ("qacc", 1e19), ("qacc", 1e20)))
  def test_cotangent_scale_linearity(self, solver, seed):
    """The adjoint solve stays linear across extreme float32 cotangent scales, per world."""
    name, scale = seed
    mjm, _, m, d = _flex_fixture(eq=True, solver=solver, timestep=0.002, option='iterations="200" tolerance="1e-10"', nworld=2)
    # Uniform pre-strain avoids near-complete cancellation across the 38 edges in eq_solref.grad.
    m.flexedge_length0.assign((0.95 * m.flexedge_length0.numpy()).astype(np.float32))
    # Both worlds start from the same state; world 0 gets the scaled cotangent.
    for state in (d.qpos, d.qvel):
      values = state.numpy()
      values[0] = values[1]
      state.assign(values)
    for param in _ALL_PARAMS:
      vars(m)[param].requires_grad = True
    d_out = mjw.make_data(mjm, nworld=2)
    with wp.Tape() as tape:
      mjw.step(m, d, d_out)
    cotangent = np.tile(_values((1, mjm.nv), 1.0, 5.0), (2, 1))

    def pullback(scales):
      tape.zero()
      d_out.overflow.zero_()
      vars(d_out)[name].grad.assign((cotangent * np.array(scales)[:, None]).astype(np.float32))
      tape.backward()
      self.assertFalse(np.any(d_out.overflow.numpy() & int(OverflowType.ITERATIONS)))
      return {"qpos": d.qpos.grad.numpy(), "qvel": d.qvel.grad.numpy(), **{p: vars(m)[p].grad.numpy() for p in _ALL_PARAMS}}

    reference = {key: grad.astype(np.float64) for key, grad in pullback((1.0, 1.0)).items()}
    for key, grad in pullback((scale, 1.0)).items():
      self.assertTrue(np.isfinite(grad).all(), msg=key)
      if key in ("qpos", "qvel"):
        # The scaled cotangent in world 0 leaves world 1 unchanged.
        self._assert_grad(f"{key}[0]", grad[0] / scale, reference[key][0])
        self._assert_grad(f"{key}[1]", grad[1], reference[key][1])


if __name__ == "__main__":
  wp.init()
  absltest.main()
