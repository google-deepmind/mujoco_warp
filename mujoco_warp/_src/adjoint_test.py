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

"""Tests for analytic step recording and backward-context reuse."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import adjoint
from mujoco_warp._src import diff


class AdjointTest(parameterized.TestCase):
  """Step adjoints compose across retained states and refreshed kinematics."""

  def setUp(self):
    super().setUp()
    saved_rules = diff.RULES.copy()
    self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

  @parameterized.product(nworld=(1, 2), layout=((4, "dense"), (4, "sparse"), (60, "dense"), (64, "sparse"), (129, "sparse")))
  def test_solve_backward(self, nworld, layout):
    """The adjoint solve handles padding, sparse layouts, and reused workspaces."""
    nv, jacobian = layout
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton" cone="elliptic" jacobian="{jacobian}" gravity="0 0 0"/>
        <worldbody>
          <replicate count="{nv}" offset=".2 0 0">
            <body>
              <joint type="slide" axis="1 0 0" armature=".2" frictionloss="1"/>
              <geom size=".05" mass="1" contype="0" conaffinity="0"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=nv,
    )
    qvel = np.zeros((nworld, nv), np.float32)
    if nworld == 2:
      qvel[1, ::2] = 0.1
    d.qvel.assign(qvel)
    mjw.forward(m, d)
    diagonal = []
    for velocity in qvel:
      mujoco.mj_resetData(mjm, mjd)
      mjd.qvel[:] = velocity
      mujoco.mj_forward(mjm, mjd)
      self.assertEqual(mjd.nefc, nv)
      quadratic = mjd.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
      diagonal.append(1.2 + mjd.efc_D * quadratic)
    diagonal = np.stack(diagonal)
    bc = mjw.create_backward_context(m, d)
    rhs = np.tile(np.linspace(-0.3, 0.7, nv, dtype=np.float32), (nworld, 1))
    if nworld == 2:
      rhs[1] *= -2
    for scale in (1.0, -0.5):
      bc.solver_ctx.done.fill_(True)
      bc.solver_ctx.grad.fill_(wp.nan)
      bc.solver_ctx.search.fill_(wp.inf)
      adjoint.solve_backward(m, bc.scratch, wp.array(scale * rhs, dtype=float), bc)
      actual = bc.solver_ctx.search.numpy()
      np.testing.assert_allclose(actual, scale * rhs / diagonal, rtol=1e-5, atol=1e-5)
      if nworld == 2:
        self.assertFalse(np.allclose(*actual))

  @parameterized.parameters(False, True)
  def test_fwd_kinematics_rejects_sleep(self, reuse_context):
    """Reject sleeping kinematics before changing outputs or recording a backward."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"><flag sleep="enable"/></option>
        <worldbody>
          <body><joint type="slide"/><geom size=".1"/><site/></body>
        </worldbody>
      </mujoco>
      """,
      nconmax=0,
      njmax=0,
    )
    bc = mjw.create_backward_context(m, d)
    d.xpos.fill_(wp.inf)
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, "sleep"):
      mjw.fwd_kinematics(m, d, bc=bc if reuse_context else None)
    self.assertEmpty(tape.launches)
    self.assertIsNone(d.qpos.grad)
    self.assertTrue(np.isinf(d.xpos.numpy()).all())

  def test_rule_registry_cleanup(self):
    saved_rules = diff.RULES.copy()
    case = AdjointTest("test_rule_registry_cleanup")
    case.setUp()
    try:
      diff.RULES.clear()
      diff.RULES["temporary_test_rule"] = diff.AdjointRule()
    finally:
      case.doCleanups()
    self.assertEqual(diff.RULES, saved_rules)

  @parameterized.parameters(1, 2)
  def test_create_backward_context(self, nworld):
    """Workspace allocation preserves public gradient buffers and owns independent scratch."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint type="slide"/>
            <geom size=".1" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=2,
      njmax=4,
    )
    position = np.array([[0.1], [-0.2]], np.float32)[:nworld]
    d.qpos.assign(position)
    d.qpos.requires_grad = True
    d.qpos.grad.fill_(0.25)
    gradient = d.qpos.grad
    bc = mjw.create_backward_context(m, d)
    self.assertIsInstance(bc, mjw.BackwardContext)
    for scratch, public in ((bc.adj_qpos, d.qpos), (bc.adj_qvel, d.qvel), (bc.adj_contact_pos, d.contact.pos), (bc.qLD, d.qLD)):
      self.assertEqual(scratch.shape, public.shape)
    self.assertNotEqual(bc.scratch.qpos.ptr, d.qpos.ptr)
    self.assertFalse(bc.scratch.qpos.requires_grad)
    np.testing.assert_array_equal(bc.scratch.qpos.numpy(), position)
    bc.scratch.qpos.fill_(wp.inf)
    self.assertIs(d.qpos.grad, gradient)
    np.testing.assert_array_equal(d.qpos.numpy(), position)
    np.testing.assert_array_equal(gradient.numpy(), 0.25)

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), reuse_context=(False, True))
  def test_rollout(self, nworld, integrator, reuse_context):
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".1" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" axis="1 0 0"/>
            <geom size=".1" mass="2" contype="0" conaffinity="0"/>
            <site pos=".1 .2 .3"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    d.qvel.assign(np.array([[0.2], [-0.3]], np.float32)[:nworld])
    d.ctrl.assign(np.array([[0.4], [-0.6]], np.float32)[:nworld])
    mjw.step(m, d)  # Initialize differentiation after the forward kernels have been used.
    before = [getattr(d, name).numpy().copy() for name in ("qpos", "qvel", "ctrl")]
    states = [d, *(mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2))]
    for state in states[1:]:
      state.qpos.fill_(wp.inf)
      state.qvel.fill_(wp.inf)
    bc = mjw.create_backward_context(m, d)
    context = bc if reuse_context else None
    with wp.Tape() as tape:
      for source, target in zip(states, states[1:]):
        mjw.step(m, source, target, bc=context)
      mjw.fwd_kinematics(m, states[-1], bc=context)
    if reuse_context:
      # The tape retains the workspace itself, including replaced scratch buffers.
      bc.adj_qpos = wp.full_like(bc.adj_qpos, wp.inf)
      bc.adj_qvel = wp.full_like(bc.adj_qvel, wp.inf)
    seed = np.zeros((nworld, 1, 3), np.float32)
    seed[:, 0, 0] = np.array([1.0, -0.7], np.float32)[:nworld]
    seeds = {states[-1].site_xpos: wp.array(seed, dtype=wp.vec3)}

    def backward():
      tape.zero()
      tape.backward(grads=seeds)

    backward()
    if reuse_context:
      self.assertTrue(np.isfinite(bc.adj_qpos.numpy()).all())
      self.assertTrue(np.isfinite(bc.adj_qvel.numpy()).all())
    if wp.get_device().is_cuda and reuse_context:
      with wp.ScopedCapture() as capture:
        backward()
      wp.capture_launch(capture.graph)
    for field, factor in ((d.qpos, 1.0), (d.qvel, 0.2), (d.ctrl, 0.015)):
      np.testing.assert_allclose(field.grad.numpy()[:, 0], factor * seed[:, 0, 0], rtol=1e-5, atol=1e-5)
    for name, value in zip(("qpos", "qvel", "ctrl"), before):
      np.testing.assert_array_equal(getattr(d, name).numpy(), value)
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      native.qpos[:], native.qvel[:], native.ctrl[:] = [value[world] for value in before]
      mujoco.mj_step(mjm, native, 2)
      mujoco.mj_kinematics(mjm, native)
      np.testing.assert_allclose(states[-1].site_xpos.numpy()[world], native.site_xpos, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*states[-1].qpos.numpy()))

  @parameterized.parameters("inplace", "alias", "solver", "context", "sleep", "sleep_no_islands")
  def test_invalid_step(self, case):
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint type="slide"/>
            <geom size=".1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nconmax=0,
      njmax=0,
    )
    bc = mjw.create_backward_context(m, d)
    out = mjw.make_data(mjm, nconmax=0, njmax=0)
    reason = "distinct"
    if case == "inplace":
      out = d
    elif case == "alias":
      out.qpos = d.qpos
    elif case == "solver":
      m.opt.solver = mjw.SolverType.CG
      reason = "Newton"
    elif case in ("sleep", "sleep_no_islands"):
      m.opt.enableflags |= mjw.EnableBit.SLEEP
      if case == "sleep_no_islands":
        m.opt.disableflags |= mjw.DisableBit.ISLAND
      reason = "sleep"
    else:
      bc = mjw.create_backward_context(m, mjw.make_data(mjm, nworld=2, nconmax=0, njmax=0))
      reason = "backward context"
    before = out.qpos.numpy().copy()
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, reason):
      mjw.step(m, d, out, bc=bc)
    self.assertEmpty(tape.launches)
    self.assertIsNone(d.qpos.grad)
    np.testing.assert_array_equal(out.qpos.numpy(), before)

  @parameterized.parameters("active", "zero_capacity", "contact_disabled", "constraint_disabled")
  def test_contactfilter_support(self, case):
    """Contact filters are rejected only when the forward collision stage can call them."""
    nconmax = 0 if case == "zero_capacity" else 2
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" solver="Newton"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 1">
            <joint type="slide"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nconmax=nconmax,
      njmax=2,
    )
    bc = mjw.create_backward_context(m, d)
    out = mjw.make_data(mjm, nconmax=nconmax, njmax=2)
    out.qpos.fill_(wp.inf)
    d.qvel.fill_(0.3)
    called = []

    def contactfilter(model, data):
      called.append((model, data))

    # Install the callback after fixed model metadata has been cached.
    m.callback.contactfilter = contactfilter
    if case == "active":
      with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, "contactfilter"):
        mjw.step(m, d, out, bc=bc)
      self.assertEmpty(tape.launches)
      self.assertIsNone(d.qpos.grad)
      np.testing.assert_array_equal(out.qpos.numpy(), wp.inf)
    else:
      if case == "contact_disabled":
        m.opt.disableflags |= mjw.DisableBit.CONTACT
      elif case == "constraint_disabled":
        m.opt.disableflags |= mjw.DisableBit.CONSTRAINT
      with wp.Tape() as tape:
        mjw.step(m, d, out, bc=bc)
      tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
      np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(out.qvel.numpy(), 0.3, rtol=1e-5, atol=1e-5)
      if case != "zero_capacity":
        m.opt.disableflags = 0
        with wp.Tape(), self.assertRaisesRegex(NotImplementedError, "contactfilter"):
          mjw.step(m, d, out, bc=bc)
    self.assertEmpty(called)

  @parameterized.parameters("actuator_groups", "speculative", "primal_noslip", "friction_mixing")
  def test_new_forward_options(self, option):
    """Reject newly merged forward modes whose adjoints are not implemented."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .09"><joint name="slide" type="slide"/><geom size=".1" mass="1"/></body>
        </worldbody>
        <actuator><motor joint="slide"/></actuator>
      </mujoco>
      """,
      nconmax=2,
      njmax=8,
    )
    bc = mjw.create_backward_context(m, d)
    out = mjw.make_data(mjm, nconmax=2, njmax=8)
    out.qpos.fill_(wp.inf)
    if option == "actuator_groups":
      m.opt.disableactuator = 1
      reason = "actuator groups"
    elif option == "speculative":
      m.opt.enableflags |= mjw.EnableBit.SPECULATIVE
      reason = "speculative contacts"
    elif option == "primal_noslip":
      m.opt.enableflags |= mjw.EnableBit.PRIMALNOSLIP
      reason = "primal noslip"
    else:
      m.opt.fricmix = mjw.FricMix.GEOMETRIC
      m.geom_friction.requires_grad = True
      reason = "friction mixing"
    with self.assertRaisesRegex(NotImplementedError, reason), wp.Tape() as tape:
      mjw.step(m, d, out, bc=bc)
    self.assertEmpty(tape.launches)
    self.assertIsNone(d.qpos.grad)
    np.testing.assert_array_equal(out.qpos.numpy(), wp.inf)

  @parameterized.parameters("actuator_zero", "actuator_changed", "passive_changed")
  def test_gravcomp_support(self, case):
    """Actuator-routed gravcomp is rejected independently of mutable body parameters."""
    actuator = case != "passive_changed"
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton"/>
        <worldbody>
          <body gravcomp="1">
            <joint name="slide" type="slide" actuatorgravcomp="{str(actuator).lower()}"/>
            <geom size=".1" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" forcerange="-.5 .5"/>
        </actuator>
      </mujoco>
      """,
      nconmax=0,
      njmax=0,
    )
    # Retain MuJoCo's compiled gravcomp bookkeeping, but warm the cache at zero compensation.
    m.body_gravcomp.zero_()
    mjm.body_gravcomp[:] = 0.0
    bc = mjw.create_backward_context(m, d)
    if case != "actuator_zero":
      gravcomp = m.body_gravcomp.numpy()
      gravcomp[0, 1] = 1.0
      m.body_gravcomp.assign(gravcomp)
      mjm.body_gravcomp[1] = 1.0
    out = mjw.make_data(mjm, nconmax=0, njmax=0)
    out.qpos.fill_(wp.inf)
    if actuator:
      with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, "jnt_actgravcomp"):
        mjw.step(m, d, out, bc=bc)
      self.assertEmpty(tape.launches)
      self.assertIsNone(d.qpos.grad)
      np.testing.assert_array_equal(out.qpos.numpy(), wp.inf)
    else:
      d.qvel.fill_(0.3)
      d.ctrl.fill_(0.2)
      with wp.Tape() as tape:
        mjw.step(m, d, out, bc=bc)
      tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
      np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0, rtol=1e-5, atol=1e-5)
      native = mujoco.MjData(mjm)
      native.qvel[:], native.ctrl[:] = d.qvel.numpy()[0], d.ctrl.numpy()[0]
      mujoco.mj_step(mjm, native)
      np.testing.assert_allclose(out.qvel.numpy()[0], native.qvel, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
  wp.init()
  absltest.main()
