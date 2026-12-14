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
from mujoco_warp._src import diff
from mujoco_warp._src.backward import context as adjoint
from mujoco_warp._src.backward import forward as forward_bwd
from mujoco_warp._src.backward.types import SavedKinematics
from mujoco_warp._src.backward.types import SavedStep


def _contexts(tape: wp.Tape):
  return {id(s.context): s.context for _, s in diff.recorded_states(tape) if isinstance(s, (SavedStep, SavedKinematics))}


def _slider(nworld, integrator="Euler"):
  """Creates a slider with analytical rollout derivatives and heterogeneous worlds."""
  mjm, _, m, d = test_data.fixture(
    xml=f"""
    <mujoco>
      <option timestep=".1" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
      <worldbody>
        <body><joint name="slide" type="slide" axis="1 0 0"/>
          <geom size=".1" mass="2" contype="0" conaffinity="0"/><site pos=".1 .2 .3"/>
        </body>
      </worldbody>
      <actuator><motor joint="slide"/></actuator>
    </mujoco>
    """,
    nworld=nworld,
    nconmax=0,
    njmax=0,
  )
  d.qvel.assign(np.array([[0.2], [-0.3]], np.float32)[:nworld])
  d.ctrl.assign(np.array([[0.4], [-0.6]], np.float32)[:nworld])
  return mjm, m, d


class AdjointTest(parameterized.TestCase):
  """Step adjoints compose across retained states and refreshed kinematics."""

  def setUp(self):
    super().setUp()
    saved_rules = diff.RULES.copy()
    self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

  def test_public_api_has_no_workspace(self):
    """Taped simulation needs no exposed workspace type, factory or keyword."""
    self.assertFalse(hasattr(mjw, "BackwardContext"))
    self.assertFalse(hasattr(mjw, "create_backward_context"))
    mjm, _, m, d = test_data.fixture(xml="<mujoco/>", nconmax=0, njmax=0)
    out = mjw.make_data(mjm, nconmax=0, njmax=0)
    with self.assertRaisesRegex(TypeError, "bc"):
      mjw.step(m, d, out, bc=None)
    with self.assertRaisesRegex(TypeError, "bc"):
      mjw.fwd_kinematics(m, d, bc=None)

  @parameterized.product(nworld=(1, 2), shared=(False, True))
  def test_held_wrench(self, nworld, shared):
    """A copied wrench contributes once per step and once through a direct output loss."""
    mjm, m, d = _slider(nworld)
    mid, out = (mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2))
    if shared:
      mid.xfrc_applied = d.xfrc_applied
    with wp.Tape() as tape:
      mjw.step(m, d, mid)
      mjw.step(m, mid, out)
    v = np.array([[0.7], [-1.1]], np.float32)[:nworld]
    # Include the world body, whose wrench cannot affect the velocity.
    direct = np.random.default_rng(9).normal(size=(nworld, m.nbody, 6)).astype(np.float32)
    grads = {out.qvel: wp.array(v), out.xfrc_applied: wp.array(direct, dtype=wp.spatial_vector)}

    def backward():
      tape.zero()
      d.xfrc_applied.grad.fill_(wp.spatial_vector(0.25))
      tape.backward(grads=grads)

    backward()
    if wp.get_device().is_cuda:
      with wp.ScopedCapture() as capture:
        backward()
      wp.capture_launch(capture.graph)
    expected = 0.25 + direct
    expected[:, 1, 0] += 2 * 0.1 * v[:, 0] / 2.0
    np.testing.assert_allclose(d.xfrc_applied.grad.numpy(), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(out.xfrc_applied.grad.numpy(), 0.0)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.xfrc_applied.grad.numpy()))

  @parameterized.parameters(1, 2)
  def test_changing_pose_seeds(self, nworld):
    """A captured backward can alternate zero and nonzero pose gradients per world."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" solver="Newton"/>
        <worldbody>
          <body>
            <joint axis="0 0 1"/>
            <geom size=".1" mass="1" contype="0" conaffinity="0"/>
            <site pos=".3 0 0"/>
          </body>
          <body mocap="true" pos="0 0 1"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    angle = np.array([0.4, -0.2], np.float32)[:nworld]
    d.qpos.assign(angle[:, None])
    seeds = {field: wp.zeros_like(field) for field in (out.site_xpos, out.xpos, out.xquat)}
    with wp.Tape() as tape:
      mjw.step(m, d, out)

    def backward():
      tape.zero()
      tape.backward(grads=seeds)

    backward()
    if wp.get_device().is_cuda:
      with wp.ScopedCapture() as capture:
        backward()
    for field in seeds:
      for scale in (1.0, 0.0, 1e-12, 0.0):
        seed = np.zeros_like(field.numpy())
        value = scale * np.array([1.0, 0.0], np.float32)[:nworld]
        if field is out.site_xpos:
          seed[:, 0, 1] = value
          expected = 0.3 * np.cos(angle) * value
        elif field is out.xquat:
          seed[:, 1, 3] = value
          expected = 0.5 * np.cos(0.5 * angle) * value
        else:
          seed[:, 2, 0] = value
          expected = np.zeros_like(value)
        seeds[field].assign(seed)
        if wp.get_device().is_cuda:
          wp.capture_launch(capture.graph)
        else:
          backward()
        np.testing.assert_allclose(d.qpos.grad.numpy()[:, 0], expected, rtol=1e-5, atol=0.0)
        np.testing.assert_array_equal(d.mocap_pos.grad.numpy()[:, 0, 0], value if field is out.xpos else 0.0)

  @parameterized.parameters(1, 2)
  def test_fwd_kinematics_rejects_sleep(self, nworld):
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
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    d.xpos.fill_(wp.inf)
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, "sleep"):
      mjw.fwd_kinematics(m, d)
    self.assertEmpty(tape.launches)
    self.assertIsNone(d.qpos.grad)
    self.assertTrue(np.isinf(d.xpos.numpy()).all())

  def test_rule_registry_cleanup(self):
    """Cleanup removes new rules and restores the saved registrations."""
    saved_rules = diff.RULES.copy()
    case = AdjointTest("test_rule_registry_cleanup")
    case.setUp()
    try:
      diff.RULES.clear()
      diff.RULES["temporary_test_rule"] = diff.BackwardRule()
    finally:
      case.doCleanups()
    self.assertEqual(diff.RULES, saved_rules)

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), kinematics_first=(False, True))
  def test_rollout(self, nworld, integrator, kinematics_first):
    """Step and FK share scratch in either recording order and across backward calls."""
    mjm, m, d = _slider(nworld, integrator)
    mjw.step(m, d)  # An untaped step needs no context.
    before = [getattr(d, name).numpy().copy() for name in ("qpos", "qvel", "ctrl")]
    states = [d, *(mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2))]
    for state in states[1:]:
      state.qpos.fill_(wp.inf)
      state.qvel.fill_(wp.inf)
    with wp.Tape() as tape:
      if kinematics_first:
        mjw.fwd_kinematics(m, d)
        (fk,) = _contexts(tape).values()
        self.assertIsNone(fk.adj_qpos)
      for source, target in zip(states, states[1:]):
        mjw.step(m, source, target)
      mjw.fwd_kinematics(m, states[-1])
    (bc,) = _contexts(tape).values()
    self.assertIsNone(bc.adj_qpos)
    if kinematics_first:
      self.assertIs(bc, fk)
    seed = np.zeros((nworld, 1, 3), np.float32)
    seed[:, 0, 0] = np.array([1.0, -0.7], np.float32)[:nworld]
    seeds = {states[-1].site_xpos: wp.array(seed, dtype=wp.vec3)}

    for _ in range(2):
      tape.zero()
      for value in (bc.adj_qpos, bc.adj_qvel, bc.res_qpos, bc.res_qvel):
        if value is not None:
          value.fill_(wp.inf)
      tape.backward(grads=seeds)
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

  @parameterized.parameters("solver", "sleep", "sleep_no_islands")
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
    out = mjw.make_data(mjm, nconmax=0, njmax=0)
    if case == "solver":
      m.opt.solver = mjw.SolverType.CG
      reason = "Newton"
    else:
      m.opt.enableflags |= mjw.EnableBit.SLEEP
      if case == "sleep_no_islands":
        m.opt.disableflags |= mjw.DisableBit.ISLAND
      reason = "sleep"
    before = out.qpos.numpy().copy()
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, reason):
      mjw.step(m, d, out)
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
        mjw.step(m, d, out)
      self.assertEmpty(tape.launches)
      self.assertIsNone(d.qpos.grad)
      np.testing.assert_array_equal(out.qpos.numpy(), wp.inf)
    else:
      if case == "contact_disabled":
        m.opt.disableflags |= mjw.DisableBit.CONTACT
      elif case == "constraint_disabled":
        m.opt.disableflags |= mjw.DisableBit.CONSTRAINT
      with wp.Tape() as tape:
        mjw.step(m, d, out)
      tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
      np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(out.qvel.numpy(), 0.3, rtol=1e-5, atol=1e-5)
      if case != "zero_capacity":
        m.opt.disableflags = 0
        with wp.Tape(), self.assertRaisesRegex(NotImplementedError, "contactfilter"):
          mjw.step(m, d, out)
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
      mjw.step(m, d, out)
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
    if not actuator:
      forward_bwd._model_info(m)
    if case != "actuator_zero":
      gravcomp = m.body_gravcomp.numpy()
      gravcomp[0, 1] = 1.0
      m.body_gravcomp.assign(gravcomp)
      mjm.body_gravcomp[1] = 1.0
    out = mjw.make_data(mjm, nconmax=0, njmax=0)
    out.qpos.fill_(wp.inf)
    if actuator:
      with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, "jnt_actgravcomp"):
        mjw.step(m, d, out)
      self.assertEmpty(tape.launches)
      self.assertIsNone(d.qpos.grad)
      np.testing.assert_array_equal(out.qpos.numpy(), wp.inf)
    else:
      d.qvel.fill_(0.3)
      d.ctrl.fill_(0.2)
      with wp.Tape() as tape:
        mjw.step(m, d, out)
      tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
      np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0, rtol=1e-5, atol=1e-5)
      native = mujoco.MjData(mjm)
      native.qvel[:], native.ctrl[:] = d.qvel.numpy()[0], d.ctrl.numpy()[0]
      mujoco.mj_step(mjm, native)
      np.testing.assert_allclose(out.qvel.numpy()[0], native.qvel, rtol=1e-5, atol=1e-5)


class ContextTest(parameterized.TestCase):
  """Private writable buffers preserve caller-owned forward state."""

  @parameterized.parameters(1, 2)
  def test_checkpoint_requires_warmstart(self, nworld):
    mjm, m, d = _slider(nworld)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    self.assertTrue(adjoint.can_replay_step(m))
    m.opt.disableflags |= mjw.DisableBit.WARMSTART
    self.assertFalse(adjoint.can_replay_step(m))
    with self.assertRaisesRegex(NotImplementedError, "Incomplete state"):
      adjoint.checkpoint_step(m, d, out)

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), contact=(False, True))
  def test_checkpoint_step(self, nworld, integrator, contact):
    """Checkpoint replay uses the original solver result without running Newton again."""
    kwargs = dict(nworld=nworld, nconmax=4 if contact else 0, njmax=16 if contact else 0)
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton" integrator="{integrator}" timestep=".005" cone="pyramidal"/>
        <worldbody>
          {'<geom type="plane" size="1 1 .1"/>' if contact else ""}
          <body pos="0 0 .09">
            <joint type="free" damping=".05"/>
            <geom size=".1" mass=".7"/>
            <inertial pos=".02 -.01 0" diaginertia=".02 .03 .04" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      **kwargs,
    )
    self.assertTrue(adjoint.can_replay_step(m))
    rng = np.random.default_rng(19)
    d.qvel.assign(rng.normal(size=d.qvel.shape).astype(np.float32) * 0.2)
    out = mjw.make_data(mjm, **kwargs)
    m.dof_armature.requires_grad = True
    m.dof_damping.requires_grad = True
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    seeds = [wp.array(rng.normal(size=x.shape), dtype=float) for x in (out.qpos, out.qvel)]
    tape.backward(grads=dict(zip((out.qpos, out.qvel), seeds)))
    inputs = (d.qpos, d.qvel, m.dof_armature, m.dof_damping)
    expected = [x.grad.numpy().copy() for x in inputs]
    tape.zero()

    replay = mjw.make_data(mjm, **kwargs)
    wp.copy(replay.efc.Ma, out.efc.Ma)
    wp.copy(replay.qacc, out.qacc_warmstart)
    replay.qpos.requires_grad = replay.qvel.requires_grad = True
    replay.solver_niter.fill_(-1)
    with wp.Tape() as replay_tape:
      adjoint.checkpoint_step(m, d, replay)
    replay_tape.backward(grads=dict(zip((replay.qpos, replay.qvel), seeds)))
    np.testing.assert_array_equal(replay.xpos.grad.numpy(), 0.0)
    np.testing.assert_array_equal(replay.solver_niter.numpy(), -1)
    np.testing.assert_array_equal(replay.efc.Ma.numpy(), out.efc.Ma.numpy())
    for field in ("qpos", "qvel", "qacc"):
      np.testing.assert_array_equal(getattr(replay, field).numpy(), getattr(out, field).numpy())
    for x, reference in zip(inputs, expected):
      np.testing.assert_allclose(x.grad.numpy(), reference, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qvel.grad.numpy()))

  @parameterized.parameters(1, 2)
  def test_checkpoint_replay(self, nworld):
    """One recorded step differentiates a sequence of restored states, also in a CUDA graph."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".1" gravity="0 0 0" solver="Newton"/>
        <worldbody>
          <body>
            <joint axis="0 0 1" armature=".1" damping=".1"/>
            <geom size=".1" mass="1" contype="0" conaffinity="0"/>
            <site pos=".5 0 0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    initial = np.array([[0.3, 1.5], [-0.6, -1.2]], dtype=np.float32)[:nworld]
    d.qpos.assign(initial[:, :1].copy())
    d.qvel.assign(initial[:, 1:].copy())

    def forward():
      mjw.step(m, d, out)
      mjw.fwd_kinematics(m, out)

    with wp.Tape() as tape:
      forward()
    qbar, vbar = wp.zeros_like(d.qpos, requires_grad=False), wp.zeros_like(d.qvel, requires_grad=False)
    seed = wp.full_like(out.site_xpos, wp.vec3(1.0, 0.0, 0.0), requires_grad=False)

    def replay():
      forward()
      tape.zero()
      tape.backward(grads={out.qpos: qbar, out.qvel: vbar, out.site_xpos: seed})
      wp.copy(qbar, d.qpos.grad)
      wp.copy(vbar, d.qvel.grad)

    if wp.get_device().is_cuda:
      with wp.ScopedCapture() as capture:
        replay()

    checkpoints = []
    for _ in range(4):
      checkpoints.append((wp.clone(d.qpos, requires_grad=False), wp.clone(d.qvel, requires_grad=False)))
      forward()
      wp.copy(d.qpos, out.qpos)
      wp.copy(d.qvel, out.qvel)
    for qpos, qvel in reversed(checkpoints):
      wp.copy(d.qpos, qpos)
      wp.copy(d.qvel, qvel)
      if wp.get_device().is_cuda:
        wp.capture_launch(capture.graph)
      else:
        replay()

    def loss(qpos, qvel):
      native = mujoco.MjData(mjm)
      native.qpos[0], native.qvel[0] = qpos, qvel
      total = 0.0
      for _ in checkpoints:
        mujoco.mj_step(mjm, native)
        mujoco.mj_kinematics(mjm, native)
        total += native.site_xpos[0, 0]
      return total

    gradient = np.column_stack((qbar.numpy(), vbar.numpy()))
    for world, state in enumerate(initial):
      for i, delta in enumerate(1e-6 * np.eye(2)):
        expected = (loss(*(state + delta)) - loss(*(state - delta))) / 2e-6
        np.testing.assert_allclose(gradient[world, i], expected, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*gradient))

  def test_fk_only_recording(self):
    """A tape containing only FK never allocates solver or dynamics buffers."""
    _, m, d = _slider(1)
    with wp.Tape() as tape:
      mjw.fwd_kinematics(m, d)
    (bc,) = _contexts(tape).values()
    self.assertIsNone(bc.solver_ctx)
    self.assertIsNone(bc.adj_qacc_step)
    self.assertIsNone(bc.adj_contact_pos)
    self.assertIsNone(bc.qpos)
    self.assertIsNone(bc.xpos)
    tape.backward(grads={d.site_xpos: wp.full_like(d.site_xpos, wp.vec3(1.0, 0.0, 0.0))})
    np.testing.assert_allclose(d.qpos.grad.numpy(), 1.0, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
  wp.init()
  absltest.main()
