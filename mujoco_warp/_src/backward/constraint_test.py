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

"""Tests for contact and joint-constraint adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import diff
from mujoco_warp._src.backward import constraint as constraint_bwd
from mujoco_warp._src.backward import context as adjoint
from mujoco_warp._src.backward import io as io_bwd
from mujoco_warp._src.backward import solver as solver_bwd


class ConstraintAdjointTest(parameterized.TestCase):
  """Converged constraint derivatives agree with native finite differences."""

  def setUp(self):
    super().setUp()
    saved_rules = diff.RULES.copy()
    self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

  def _check_gradient(self, mjm, m, d, field):
    out = mjw.make_data(
      mjm, nworld=d.nworld, naconmax=d.naconmax, njmax=d.njmax, njmax_nnz=d.efc.J.shape[2] if m.is_sparse else None
    )
    out.qvel.fill_(wp.inf)
    seed = np.linspace(0.2, 0.8, m.nv, dtype=np.float32)[None] * np.arange(1, d.nworld + 1, dtype=np.float32)[:, None]
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    forces, states = out.efc.force.numpy().copy(), out.efc.state.numpy().copy()
    grads = {out.qvel: wp.array(seed)}

    def backward():
      tape.zero()
      tape.backward(grads=grads)

    backward()
    if wp.get_device().is_cuda:
      with wp.ScopedCapture() as capture:
        backward()
      wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(out.efc.force.numpy(), forces)
    np.testing.assert_array_equal(out.efc.state.numpy(), states)
    actual = getattr(d, field).grad.numpy()
    qpos, qvel = d.qpos.numpy(), d.qvel.numpy()
    expected = np.zeros((d.nworld, m.nv))
    projected = np.zeros_like(expected)
    for world in range(d.nworld):
      native = mujoco.MjData(mjm)
      native.qpos[:], native.qvel[:] = qpos[world], qvel[world]
      mujoco.mj_step(mjm, native)
      np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
      for column, direction in enumerate(np.eye(m.nv)):
        values, positions = [], []
        for sign in (-1, 1):
          mujoco.mj_resetData(mjm, native)
          native.qpos[:], native.qvel[:] = qpos[world], qvel[world]
          if field == "qpos":
            mujoco.mj_integratePos(mjm, native.qpos, direction, sign * 1e-6)
          else:
            native.qvel[column] += sign * 1e-6
          positions.append(native.qpos.copy())
          mujoco.mj_step(mjm, native)
          values.append(seed[world] @ native.qvel)
        expected[world, column] = (values[1] - values[0]) / 2e-6
        projected[world, column] = (
          actual[world] @ ((positions[1] - positions[0]) / 2e-6) if field == "qpos" else actual[world, column]
        )
    np.testing.assert_allclose(projected, expected, rtol=1e-5, atol=1e-5)
    if d.nworld == 2:
      self.assertFalse(np.allclose(*actual))
      self.assertFalse(np.allclose(*out.qvel.numpy()))
    return out

  @parameterized.product(nworld=(1, 2), layout=("sparse", "dense"))
  def test_ball_limit_and_equality(self, nworld, layout):
    """Scatter a rotating limit axis and a nonlinear equality into their own qpos coordinates."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <compiler angle="radian"/>
        <option jacobian="{layout}" gravity="0 0 0"/>
        <worldbody>
          <body><joint type="ball" limited="true" range="0 .25"/>
            <geom size=".12" mass=".7"/></body>
          <body pos="1 0 0"><joint name="a" type="slide" axis="0 0 1"/><geom size=".1" mass="1"/></body>
          <body pos="2 0 0"><joint name="b" type="slide" axis="0 1 0"/><geom size=".1" mass=".5"/></body>
        </worldbody>
        <equality><joint joint1="a" joint2="b" polycoef=".01 .6 .4 -.2 .1"/></equality>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=8,
    )
    rng = np.random.default_rng(481)
    qpos = d.qpos.numpy().astype(float)
    for w, x in enumerate(qpos):
      mujoco.mj_integratePos(mjm, x, np.array([0.23, -0.12, 0.15, 0.057, 0.08]), 1.0 + 0.1 * w)
    d.qpos.assign(qpos.astype(np.float32))
    d.qvel.assign(rng.normal(size=d.qvel.shape, scale=0.08).astype(np.float32))
    mjw.forward(m, d)
    d.qacc.assign(rng.normal(size=d.qvel.shape).astype(np.float32))
    seed = rng.normal(size=d.qvel.shape).astype(np.float32)
    bc = adjoint.create_backward_context(m, d)
    adjoint._reset_backward_context(m, d, bc)
    bc.lam.assign(seed)
    replay = io_bwd.solver_data(d, bc)
    solver_bwd.prepare_rows(m, replay, bc)
    constraint_bwd.noncontact_backward(m, replay, bc)
    aq, av = bc.res_qpos.numpy(), bc.res_qvel.numpy()
    qpos, qvel, qacc = (a.numpy().astype(float) for a in (d.qpos, d.qvel, d.qacc))
    for w in range(nworld):
      for direction in np.eye(m.nv):
        velocity = rng.normal(size=m.nv)
        values, positions = [], []
        for h in (-1e-6, 1e-6):
          mjd.qpos[:], mjd.qvel[:], mjd.qacc[:] = qpos[w], qvel[w] + h * velocity, qacc[w]
          mujoco.mj_integratePos(mjm, mjd.qpos, direction, h)
          positions.append(mjd.qpos.copy())
          mujoco.mj_inverse(mjm, mjd)
          self.assertEqual(mjd.nefc, 2)
          values.append(-seed[w] @ mjd.qfrc_constraint)
        actual = aq[w] @ ((positions[1] - positions[0]) / 2e-6) + av[w] @ velocity
        np.testing.assert_allclose(actual, (values[1] - values[0]) / 2e-6, rtol=2e-5, atol=1e-4)
    if nworld == 2:
      self.assertFalse(np.allclose(*av))

  @parameterized.product(nworld=(1, 2), jacobian=("dense", "sparse"))
  def test_fixed_tendon_friction(self, nworld, jacobian):
    """Tendon friction contributes a velocity derivative only on the sticking branch."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option jacobian="{jacobian}" timestep=".005" gravity="0 0 0" tolerance="1e-12"/>
        <worldbody><body><joint name="j" type="slide"/><geom size=".1" mass="1"/></body></worldbody>
        <tendon><fixed name="t"><joint joint="j" coef=".8"/></fixed></tendon>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=8,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=8)
    velocity = np.array([0.001, 0.5], np.float32)[:nworld]
    d.qvel.assign(velocity[:, None])
    seed = wp.ones_like(out.qvel)

    def run():
      with wp.Tape() as tape:
        mjw.step(m, d, out)
      tape.zero()
      tape.backward(grads={out.qvel: seed})

    run()
    if d.qvel.device.is_cuda:
      with wp.ScopedCapture() as capture:
        run()
    m.tendon_frictionloss.fill_(1.0)
    mjm.tendon_frictionloss[:] = 1.0
    if d.qvel.device.is_cuda:
      wp.capture_launch(capture.graph)
    else:
      run()
    np.testing.assert_array_equal(out.nf.numpy(), 1)
    actual = d.qvel.grad.numpy()[:, 0]
    for w in range(nworld):
      values = []
      for eps in (-1e-6, 1e-6):
        mujoco.mj_resetData(mjm, mjd)
        mjd.qvel[0] = float(velocity[w]) + eps
        mujoco.mj_step(mjm, mjd)
        values.append(mjd.qvel[0])
      np.testing.assert_allclose(actual[w], (values[1] - values[0]) / 2e-6, rtol=1e-5, atol=1e-6)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))

  @parameterized.parameters(1, 2)
  def test_island_friction(self, nworld):
    """Read both sparse and dense groups in an island-ordered Jacobian."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" solver="Newton" jacobian="sparse" tolerance="1e-12"/>
        <worldbody>
          <replicate count="41" offset=".2 0 0">
            <body>
              <joint type="slide" axis="1 0 0" frictionloss="1"/>
              <geom size=".05" mass="1" contype="0" conaffinity="0"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=48,
      njmax_nnz=384,
    )
    velocities = np.linspace(0.0001, 0.0004, m.nv, dtype=np.float32)[None, :]
    d.qvel.assign(velocities * np.array([[1.0], [-2.0]], dtype=np.float32)[:nworld])
    out = self._check_gradient(mjm, m, d, "qvel")
    self.assertTrue(out.island_order)
    nnz = out.efc.J_rownnz.numpy()[0, : out.nefc.numpy()[0]]
    self.assertTrue(np.any(nnz == 0))
    self.assertTrue(np.any(nnz > 0))

    # Deterministic row ordering switches to the world solver with the same model and sizes.
    other = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=48, njmax_nnz=384)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
      m.opt.deterministic = mjw.DeterminismType.CONSTRAINT
      mjw.step(m, d, other)
    self.assertTrue(out.island_order)
    self.assertFalse(other.island_order)
    self.assertLen({id(s.context) for _, s in diff.recorded_states(tape)}, 2)
    tape.zero()
    tape.backward(grads={out.qvel: wp.ones_like(out.qvel), other.qvel: wp.full_like(other.qvel, -1.0)})
    np.testing.assert_allclose(d.qvel.grad.numpy(), 0.0, atol=1e-5)

  @parameterized.product(
    nworld=(1, 2),
    integration=(("Euler", "dense"), ("implicitfast", "sparse")),
    contact=(("pyramidal", 3), ("elliptic", 3), ("elliptic", 4), ("elliptic", 6)),
  )
  def test_contact_velocity(self, nworld, integration, contact):
    integrator, jacobian = integration
    cone, condim = contact
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".005" solver="Newton" integrator="{integrator}" cone="{cone}" jacobian="{jacobian}"
                iterations="100" tolerance="1e-12"/>
        <worldbody>
          <geom type="plane" size="1 1 .1" friction=".6 .02 .03" condim="{condim}"/>
          <body pos="0 0 .19">
            <freejoint/>
            <geom type="sphere" size=".2" mass="1" friction=".6 .02 .03" condim="{condim}"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=2,
      njmax=8,
    )
    d.qvel.assign(np.array([[0.6, 0.2, -0.3, 0.1, 0.2, 0.3], [-0.4, 0.3, -0.2, -0.2, 0.1, -0.1]], np.float32)[:nworld])
    self._check_gradient(mjm, m, d, "qvel")

  @parameterized.product(nworld=(1, 2), cone=("pyramidal", "elliptic"))
  def test_contact_position(self, nworld, cone):
    """Contacts between siblings and across free roots both contribute to the position VJP."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".005" solver="Newton" cone="{cone}" iterations="100" tolerance="1e-12"/>
        <worldbody>
          <body pos="0 0 1">
            <freejoint/>
            <inertial pos=".02 0 .04" mass="2" diaginertia=".2 .3 .4"/>
            <body pos="0 .2 0">
              <joint axis="0 0 1"/>
              <geom pos="0 -.2 0" size=".2" mass="1"/>
            </body>
            <body pos=".37 -.1 .02">
              <joint axis="0 0 1"/>
              <geom pos="0 .2 0" size=".2" mass="1"/>
            </body>
          </body>
          <body pos=".73 .02 1.13">
            <freejoint/>
            <geom pos=".01 .01 -.01" size=".2" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=4,
      njmax=16,
    )
    d.qvel.assign(np.random.default_rng(31).normal(0.0, 0.2, size=(nworld, m.nv)).astype(np.float32))
    out = self._check_gradient(mjm, m, d, "qpos")
    self.assertEqual(out.nacon.numpy()[0], 2 * nworld)

  @parameterized.product(nworld=(1, 2), cone=("pyramidal", "elliptic"))
  def test_contact_scratch_reuse(self, nworld, cone):
    """Replay with active, separating and missing contacts and poisoned capacity tails."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".005" solver="Newton" cone="{cone}"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .09"><joint type="slide"/><geom size=".1" mass="1"/></body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=8,
      njmax=16,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=16)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    (bc,) = (s.context for _, s in diff.recorded_states(tape))
    seed = wp.array(np.array([[1.0], [-0.5]], np.float32)[:nworld])

    def run():
      mjw.step(m, d, out)
      tape.zero()
      tape.backward(grads={out.qvel: seed})

    run()
    if wp.get_device().is_cuda:
      with wp.ScopedCapture() as capture:
        run()
    for height, velocity in ((0.0, -0.2), (0.0, 2.0), (0.1, 0.0), (0.0, -0.2)):
      d.qpos.assign(np.array([[height], [0.1 - height]], np.float32)[:nworld])
      d.qvel.assign(np.array([[velocity], [-0.1]], np.float32)[:nworld])
      for buf in (bc.adj_contact_pos, bc.adj_contact_frame, bc.adj_efc_pos):
        buf.fill_(wp.nan)
      if wp.get_device().is_cuda:
        wp.capture_launch(capture.graph)
      else:
        run()
      count = out.nacon.numpy()[0]
      self.assertEqual(count, int(height == 0.0) if nworld == 1 else 1)
      for buf in (bc.adj_contact_pos, bc.adj_contact_frame):
        self.assertTrue(np.isfinite(buf.numpy()[:count]).all())
        self.assertTrue(np.isnan(buf.numpy()[count:]).all())
      if velocity > 0:
        self.assertEqual(bc.adj_efc_pos.numpy()[0, out.contact.efc_address.numpy()[0, 0]], 0.0)
      self.assertTrue(np.isfinite(d.qpos.grad.numpy()).all())
      self.assertTrue(np.isfinite(d.qvel.grad.numpy()).all())
      if nworld == 2:
        self.assertFalse(np.allclose(*d.qvel.grad.numpy()))

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), unsupported_collision=(False, True))
  def test_joint_equality(self, nworld, integrator, unsupported_collision):
    collision = 'contype="1" conaffinity="1"' if unsupported_collision else 'contype="0" conaffinity="0"'
    first_geom, second_geom = ("capsule", "cylinder") if unsupported_collision else ("sphere", "sphere")
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".005" solver="Newton" integrator="{integrator}" gravity="0 0 0"
                iterations="100" tolerance="1e-12"/>
        <worldbody>
          <body>
            <joint name="j0" type="slide"/>
            <geom type="{first_geom}" size=".1 .2" mass="1" {collision}/>
          </body>
          <body pos="1 0 0">
            <joint name="j1" type="slide"/>
            <geom type="{second_geom}" size=".1 .2" mass="1.4" {collision}/>
          </body>
        </worldbody>
        <equality>
          <joint joint1="j0" joint2="j1" polycoef="0 .8 .2 0 0"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=2,
    )
    d.qpos.assign(np.array([[0.2, -0.1], [-0.1, 0.3]], np.float32)[:nworld])
    d.qvel.assign(np.array([[0.3, -0.2], [-0.4, 0.2]], np.float32)[:nworld])
    # Unsupported contact pairs cannot participate when contact capacity is zero.
    self.assertEqual(d.naconmax, 0)
    self.assertGreater(d.njmax, 0)
    self._check_gradient(mjm, m, d, "qpos")

  @parameterized.parameters(1, 2)
  def test_ball_limit(self, nworld):
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <compiler angle="radian"/>
        <option timestep=".005" solver="Newton" jacobian="sparse"
                iterations="100" tolerance="1e-12"/>
        <worldbody><body>
          <joint type="ball" limited="true" range="0 .4" damping=".1"/>
          <geom type="box" size=".1 .2 .3" mass="1" contype="0" conaffinity="0"/>
        </body></worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=2,
    )
    qpos = d.qpos.numpy()
    for world in range(nworld):
      rotation = qpos[world].astype(float)
      mujoco.mju_quatIntegrate(rotation, np.array([0.3, -0.4, 0.5]), 0.65 + 0.1 * world)
      qpos[world] = rotation
    d.qpos.assign(qpos)
    d.qvel.assign(np.array([[0.3, -0.2, 0.4], [-0.2, 0.4, -0.3]], np.float32)[:nworld])
    for field in ("qpos", "qvel"):
      self._check_gradient(mjm, m, d, field)

  @parameterized.parameters(1, 2)
  def test_dof_friction(self, nworld):
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".005" solver="Newton" jacobian="dense"
                gravity="0 0 0" iterations="100" tolerance="1e-12"/>
        <worldbody>
          <body><joint type="slide" frictionloss="1"/>
            <geom size=".1" mass="1" contype="0" conaffinity="0"/>
          </body>
          <body pos="1 0 0"><joint type="slide" frictionloss=".5"/>
            <geom size=".1" mass="1.4" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=2,
    )
    d.qvel.assign(np.array([[0.0005, 0.5], [-0.0003, -0.7]], np.float32)[:nworld])
    self._check_gradient(mjm, m, d, "qvel")
    # Check the native active set: one quadratic (sticking) row and one saturated row.
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      native.qvel[:] = d.qvel.numpy()[world]
      mujoco.mj_step(mjm, native)
      self.assertEqual(native.efc_state[0], mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)
      self.assertNotEqual(native.efc_state[1], mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)

  @parameterized.product(
    layout=((1, 1, "dense"), (2, 1, "sparse"), (2, 2, "dense")),
    case=("limit", "friction_stick", "friction_slide", "equality", "geom_friction", "pair_friction"),
  )
  def test_constraint_parameters(self, layout, case):
    nworld, model_worlds, jacobian = layout
    fields = {
      "limit": ("jnt_solref", "jnt_solimp"),
      "friction_stick": ("dof_solref", "dof_solimp"),
      "friction_slide": ("dof_frictionloss",),
      "equality": ("eq_solref", "eq_solimp"),
      "geom_friction": ("geom_friction",),
      "pair_friction": ("pair_friction",),
    }[case]
    contact = case.endswith("_friction")
    joint = "<freejoint/>" if contact else '<joint name="j0" type="slide" limited="true" range="-.1 .1"/>'
    pair = '<pair geom1="floor" geom2="ball" condim="6" friction=".6 .4 .03 .02 .01"/>' if case == "pair_friction" else ""
    equality = '<joint joint1="j0" joint2="j1" polycoef="0 .8 .2 0 0" solref=".03 1" solimp=".7 .9 .05 .4 2"/>'
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".005" solver="Newton" cone="elliptic" jacobian="{jacobian}" gravity="0 0 {0 if case.startswith("friction") else -9.81}"
                iterations="100" tolerance="1e-12"/>
        <default>
          <joint solreflimit=".03 1" solimplimit=".7 .9 .05 .4 2"
                 solreffriction=".03 1" solimpfriction=".7 .9 .05 .4 2"
                 frictionloss="{1 if case.startswith("friction") else 0}"/>
        </default>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 .1" friction=".8 .02 .04" condim="6"
                contype="{int(contact)}" conaffinity="{int(contact)}"/>
          <body pos="0 0 .19">
            {joint}
            <geom name="ball" size=".2" mass="1" friction=".6 .05 .02" condim="6"
                  contype="{int(contact)}" conaffinity="{int(contact)}"/>
          </body>
          <body pos="1 0 0"><joint name="j1" type="slide"/>
            <geom size=".1" mass="1.4" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <contact>{pair}</contact>
        <equality>{equality if case == "equality" else ""}</equality>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=2 if contact else 0,
      njmax=12,
      batch_sizes={name: model_worlds for name in fields},
    )
    qpos = d.qpos.numpy()
    if case == "limit":
      qpos[:, 0] = [0.115, -0.135][:nworld]
    elif case == "equality":
      qpos[:] = np.array([[0.03, 0.02], [-0.025, 0.01]])[:nworld]
    elif contact and nworld == 2:
      qpos[1, 2] -= 0.004
    d.qpos.assign(qpos)
    qvel = np.linspace(0.2, 0.8, nworld * m.nv, dtype=np.float32).reshape(nworld, m.nv)
    if case == "friction_stick":
      qvel *= 0.001
    d.qvel.assign(qvel)
    for name in fields:
      field = getattr(m, name)
      if model_worlds == 2:
        values = field.numpy()
        values[1] *= 1.03
        field.assign(values)
      field.requires_grad = True
    out = mjw.make_data(mjm, nworld=nworld, naconmax=d.naconmax, njmax=d.njmax)
    out.qvel.fill_(wp.inf)
    seed = np.linspace(-0.3, 0.7, nworld * m.nv, dtype=np.float32).reshape(nworld, m.nv)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    for name in fields:
      getattr(m, name).grad.fill_(0.125)
    tape.backward(grads={out.qvel: wp.array(seed)})
    parameters = {name: getattr(m, name).numpy().astype(float) for name in fields}

    def reference(check_forward=False):
      loss = 0.0
      for world in range(nworld):
        for name in fields:
          getattr(mjm, name)[:] = parameters[name][world % model_worlds]
        native = mujoco.MjData(mjm)
        native.qpos[:], native.qvel[:] = qpos[world], qvel[world]
        mujoco.mj_step(mjm, native)
        self.assertGreater(native.nefc, 0)
        if check_forward:
          np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=5e-5 if contact else 1e-5, atol=1e-5)
        loss += seed[world] @ native.qvel
      return loss

    reference(check_forward=True)
    for name in fields:
      expected = np.zeros_like(parameters[name])
      for index in np.ndindex(expected.shape):
        original = parameters[name][index]
        values = []
        for sign in (-1, 1):
          parameters[name][index] = original + sign * 1e-6
          values.append(reference())
        parameters[name][index] = original
        expected[index] = (values[1] - values[0]) / 2e-6
      self.assertGreater(np.linalg.norm(expected), 1e-7, msg=name)
      np.testing.assert_allclose(getattr(m, name).grad.numpy() - 0.125, expected, rtol=2e-4, atol=1e-5, err_msg=name)


if __name__ == "__main__":
  wp.init()
  absltest.main()
