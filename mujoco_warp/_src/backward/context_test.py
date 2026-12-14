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

import dataclasses
import gc
import weakref

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import diff
from mujoco_warp._src import smooth
from mujoco_warp._src.backward import context as adjoint
from mujoco_warp._src.backward.types import BackwardContext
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
    bc = adjoint.create_backward_context(m, d)
    self.assertIs(bc.lam, bc.solver_ctx.search)
    for unused in (bc.solver_ctx.mv, bc.solver_ctx.jv, bc.solver_ctx.quad):
      self.assertEqual(unused.size, 0)
    if d.island_order:
      self.assertEqual(bc.solver_ctx.h.size, 0)
      self.assertEqual(bc.solver_ctx.hfactor.size, 0)
    replay = dataclasses.replace(d, efc=dataclasses.replace(d.efc, force=bc.efc_force, state=bc.efc_state))
    rhs = np.tile(np.linspace(-0.3, 0.7, nv, dtype=np.float32), (nworld, 1))
    if nworld == 2:
      rhs[1] *= -2
    for scale in (1.0, -0.5):
      bc.solver_ctx.done.fill_(True)
      bc.solver_ctx.grad.fill_(wp.nan)
      bc.solver_ctx.search.fill_(wp.inf)
      adjoint.solve_backward(m, replay, wp.array(scale * rhs, dtype=float), bc)
      actual = bc.lam.numpy()
      np.testing.assert_allclose(actual, scale * rhs / diagonal, rtol=1e-5, atol=1e-5)
      if nworld == 2:
        self.assertFalse(np.allclose(*actual))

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

  def test_docstring_order(self):
    """Tests that docstring attribute order matches class attribute order."""
    mjw_class = BackwardContext
    attributes = mjw_class.__doc__.split("Attributes:")[1].splitlines()
    names = [line.strip().split(":")[0] for line in attributes if ":" in line]
    self.assertListEqual(names, [field.name for field in dataclasses.fields(mjw_class)])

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
        adj_qpos = fk.adj_qpos
        self.assertIsNone(fk.qDeriv)
      for source, target in zip(states, states[1:]):
        mjw.step(m, source, target)
      mjw.fwd_kinematics(m, states[-1])
    (bc,) = _contexts(tape).values()
    self.assertIsNotNone(bc.qDeriv)
    self.assertIsNone(bc.solver_ctx)
    self.assertEqual(bc.lam.shape, d.qvel.shape)
    if kinematics_first:
      self.assertIs(bc, fk)
      self.assertIs(bc.adj_qpos, adj_qpos)
    seed = np.zeros((nworld, 1, 3), np.float32)
    seed[:, 0, 0] = np.array([1.0, -0.7], np.float32)[:nworld]
    seeds = {states[-1].site_xpos: wp.array(seed, dtype=wp.vec3)}

    for _ in range(2):
      tape.zero()
      for value in (bc.adj_qpos, bc.adj_qvel, bc.res_qpos, bc.res_qvel):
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

  @parameterized.parameters("inplace", "alias", "solver", "shape", "sleep", "sleep_no_islands")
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
      out = mjw.make_data(mjm, nworld=2, nconmax=0, njmax=0)
      reason = "matching nworld"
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
    adjoint._model_supported(m)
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

  def test_recording_workspace_lifetime(self):
    """Independent recordings own separate workspaces and reset releases their scratch."""
    mjm, m, d = _slider(1)
    out = mjw.make_data(mjm, nconmax=0, njmax=0)
    with wp.Tape() as first:
      mjw.step(m, d, out)
    (workspace,) = _contexts(first).values()
    reference = weakref.ref(workspace)
    with wp.Tape() as second:
      mjw.step(m, d, out)
    (other,) = _contexts(second).values()
    self.assertIsNot(workspace, other)
    first.reset()
    del workspace
    gc.collect()
    self.assertIsNone(reference())
    with first:
      mjw.step(m, d, out)
    (fresh,) = _contexts(first).values()
    self.assertIsNot(fresh, other)

  def test_interleaved_contexts(self):
    """A recording can alternate models and batch sizes before returning to the first one."""
    mjm, m, d = _slider(1)
    other = dataclasses.replace(m)
    out = mjw.make_data(mjm, nconmax=0, njmax=0)
    single = mjw.make_data(mjm, nconmax=0, njmax=0)
    batch = mjw.make_data(mjm, nworld=2, nconmax=0, njmax=0)
    batch.qpos.assign(np.array([[0.2], [-0.4]], np.float32))
    with wp.Tape() as tape:
      mjw.fwd_kinematics(m, d)
      (first,) = _contexts(tape).values()
      mjw.fwd_kinematics(other, single)
      mjw.fwd_kinematics(m, batch)
      mjw.step(m=m, d=d, d_out=out)
    self.assertLen(_contexts(tape), 3)
    self.assertIsNotNone(first.adj_qvel)
    tape.backward(
      grads={
        out.qvel: wp.ones_like(out.qvel),
        single.site_xpos: wp.full_like(single.site_xpos, wp.vec3(2.0, 0.0, 0.0)),
        batch.site_xpos: wp.array([[[3.0, 0.0, 0.0]], [[-4.0, 0.0, 0.0]]], dtype=wp.vec3),
      }
    )
    np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(single.qpos.grad.numpy(), 2.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(batch.qpos.grad.numpy()[:, 0], [3.0, -4.0], rtol=1e-5, atol=1e-5)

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
    self.assertIsNone(bc.qDeriv)
    self.assertIsNone(bc.adj_contact_pos)
    self.assertIsNone(bc.qpos)
    self.assertCountEqual(bc.scratch, ("xpos", "xquat", "xanchor", "xaxis"))
    self.assertIsNot(bc.scratch["xpos"], d.xpos)
    tape.backward(grads={d.site_xpos: wp.full_like(d.site_xpos, wp.vec3(1.0, 0.0, 0.0))})
    np.testing.assert_allclose(d.qpos.grad.numpy(), 1.0, rtol=1e-5, atol=1e-5)

  @parameterized.parameters(1, 2)
  def test_tendon_kinematics_context(self, nworld):
    """FK alone can project tendon lengths without allocating a solver context."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <site name="origin"/>
          <body pos=".3 .4 0">
            <joint type="slide" axis="1 0 0"/><geom size=".1"/><site name="tip"/>
          </body>
        </worldbody>
        <tendon><spatial><site site="origin"/><site site="tip"/></spatial></tendon>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    qpos = np.array([[0.1], [-0.2]], np.float32)[:nworld]
    d.qpos.assign(qpos)
    d.ten_length.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.fwd_kinematics(m, d)
    (bc,) = _contexts(tape).values()
    self.assertIsNone(bc.solver_ctx)
    self.assertIsNone(bc.qDeriv)
    bc.kinematic_res_dof.fill_(wp.inf)
    bc.ceff.fill_(wp.inf)
    tape.backward(grads={d.ten_length: wp.ones_like(d.ten_length)})
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      native.qpos[:] = qpos[world]
      mujoco.mj_forward(mjm, native)
      np.testing.assert_allclose(d.ten_length.numpy()[world], native.ten_length, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(d.qpos.grad.numpy()[world], native.ten_J.ravel(), rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

  @parameterized.parameters(False, True)
  def test_shared_workspace_capture(self, capture_forward):
    """Both backward rules reuse scratch in backward-only and combined CUDA captures."""
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture")
    mjm, m, d = _slider(2)
    warm_out = mjw.make_data(mjm, nworld=2, nconmax=0, njmax=0)
    with wp.Tape():
      mjw.step(m, d, warm_out)  # Cache support metadata before capturing a new recording.
    states = [d, *(mjw.make_data(mjm, nworld=2, nconmax=0, njmax=0) for _ in range(2))]
    seed = wp.array([[[1.0, 0.0, 0.0]], [[-0.7, 0.0, 0.0]]], dtype=wp.vec3)
    tape = wp.Tape()

    def record():
      with tape:
        for source, target in zip(states, states[1:]):
          mjw.step(m, source, target)
        mjw.fwd_kinematics(m, states[-1])

    if not capture_forward:
      record()
    with wp.ScopedCapture() as capture:
      if capture_forward:
        record()
      tape.zero()
      tape.backward(grads={states[-1].site_xpos: seed})
    self.assertLen(_contexts(tape), 1)
    for _ in range(3):
      d.qvel.grad.fill_(wp.inf)
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(d.qvel.grad.numpy()[:, 0], [0.2, -0.14], rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(d.ctrl.grad.numpy()[:, 0], [0.015, -0.0105], rtol=1e-5, atol=1e-5)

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
    if nworld == 2:
      positions = d.xpos.numpy()
      positions[1, 0] = [0.2, -0.1, 0.3]
      d.xpos.assign(positions)
    bc = adjoint.create_backward_context(m, d)
    self.assertIsInstance(bc, adjoint.BackwardContext)
    for scratch, public in ((bc.adj_qpos, d.qpos), (bc.adj_qvel, d.qvel), (bc.adj_contact_pos, d.contact.pos), (bc.qLD, d.qLD)):
      self.assertEqual(scratch.shape, public.shape)
    self.assertNotEqual(bc.qpos.ptr, d.qpos.ptr)
    self.assertFalse(bc.qpos.requires_grad)
    replay = adjoint.step_backward_scratch(m, d, d, bc)
    self.assertIs(replay.M, d.M)
    self.assertIs(replay.efc.J, d.efc.J)
    self.assertIs(replay.sensordata, d.sensordata)
    self.assertIsNot(replay.efc.force, d.efc.force)
    self.assertIsNot(replay.efc.state, d.efc.state)
    np.testing.assert_array_equal(replay.xpos.numpy()[:, 0], d.xpos.numpy()[:, 0])
    np.testing.assert_array_equal(replay.xquat.numpy()[:, 0], d.xquat.numpy()[:, 0])
    bc.qpos.fill_(wp.inf)
    self.assertIs(d.qpos.grad, gradient)
    np.testing.assert_array_equal(d.qpos.numpy(), position)
    np.testing.assert_array_equal(gradient.numpy(), 0.25)

  @parameterized.parameters(1, 2)
  def test_step_reuses_only_unmodified_poses(self, nworld):
    """Refresh one of two outputs and differentiate dynamics without seeding the poses."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".03" solver="Newton" integrator="implicitfast"/>
        <worldbody>
          <body>
            <joint axis="0 1 0" damping=".1"/>
            <geom pos=".3 0 0" size=".05" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    d.qpos.assign(np.array([[0.4], [-0.3]], np.float32)[:nworld])
    d.qvel.assign(np.array([[1.2], [-0.7]], np.float32)[:nworld])
    first, second = (mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2))
    with wp.Tape() as tape:
      mjw.step(m, d, first)
      mjw.step(m, first, second)
      mjw.fwd_kinematics(dataclasses.replace(m), second)
    bc = adjoint.get_backward_context(tape, m, d, first)
    retained = adjoint.step_backward_scratch(m, d, first, bc, replay_poses=False)
    replayed = adjoint.step_backward_scratch(m, first, second, bc)
    self.assertIs(retained.xipos, first.xipos)
    self.assertIsNot(replayed.xipos, second.xipos)
    self.assertFalse(np.allclose(replayed.xipos.numpy(), second.xipos.numpy()))
    tape.backward(grads={second.qvel: wp.ones_like(second.qvel)})
    for world in range(nworld):
      velocities = []
      for sign in (-1, 1):
        native = mujoco.MjData(mjm)
        native.qpos[:] = d.qpos.numpy()[world].astype(float) + sign * 1e-6
        native.qvel[:] = d.qvel.numpy()[world]
        mujoco.mj_step(mjm, native, 2)
        velocities.append(native.qvel.copy())
      expected = (velocities[1] - velocities[0]) / 2e-6
      np.testing.assert_allclose(d.qpos.grad.numpy()[world], expected, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

  @parameterized.parameters(1, 2)
  def test_retained_geometry_replay(self, nworld):
    """Replay preserves static geom poses that ordinary kinematics deliberately skips."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="2 2 .1" pos=".2 -.1 .03" euler="13 -7 23"/>
          <body pos="1 .2 .4" euler="11 19 -17"><geom type="box" size=".1 .2 .3"/></body>
          <body pos="0 0 1"><freejoint/><geom size=".15"/></body>
          <body mocap="true" pos="-1 0 .2" euler="2 7 11"><geom type="box" size=".1 .2 .3"/></body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=4,
      njmax=16,
    )
    qpos = d.qpos.numpy()
    if nworld == 2:
      position = qpos[1].astype(float)
      mujoco.mj_integratePos(mjm, position, np.linspace(-0.3, 0.4, m.nv), 0.1)
      qpos[1] = position
    d.qpos.assign(qpos)
    smooth.kinematics(m, d)
    original_pos, original_quat = d.geom_xpos.numpy(), d.geom_xquat.numpy()
    bc = adjoint.create_backward_context(m, d)
    # A previous use of these buffers may have had different static poses.
    for pose in bc.scratch.values():
      pose.fill_(wp.inf)
    replay = adjoint.step_backward_scratch(m, d, d, bc)
    positions, rotations = replay.geom_xpos.numpy(), replay.geom_xquat.numpy()
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      native.qpos[:] = qpos[world]
      mujoco.mj_kinematics(mjm, native)
      np.testing.assert_allclose(positions[world], native.geom_xpos, rtol=1e-5, atol=1e-5)
      for geomid in range(m.ngeom):
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, rotations[world, geomid].astype(float))
        np.testing.assert_allclose(rotation, native.geom_xmat[geomid], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(d.geom_xpos.numpy(), original_pos)
    np.testing.assert_array_equal(d.geom_xquat.numpy(), original_quat)
    if nworld == 2:
      self.assertFalse(np.allclose(*positions))


if __name__ == "__main__":
  wp.init()
  absltest.main()
