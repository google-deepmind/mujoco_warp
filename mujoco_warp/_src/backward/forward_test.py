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

"""Tests for integration and actuator-control adjoints."""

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
from mujoco_warp._src.backward import forward as forward_bwd


class ForwardAdjointTest(parameterized.TestCase):
  """Damped integration preserves local control authority and saturation."""

  def setUp(self):
    super().setUp()
    saved_rules = diff.RULES.copy()
    self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

  @parameterized.product(nworld=(1, 2), layout=((7, False), (7, True), (35, False)))
  def test_integration_solve(self, nworld, layout):
    """Two independent right-hand sides use one factor, including across multiple blocks."""
    size, mixed = layout
    link = '<body pos=".12 0 0"><joint armature=".5"/><geom size=".04" mass=".3" contype="0" conaffinity="0"/>'
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <replicate count="2" offset="0 0 1">{link * size}{"</body>" * size}</replicate>
          {link + "</body>" if mixed else ""}
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      qpos_noise=0.1,
    )
    self.assertTrue(any(tile.elemid.size for tile in m.M_tiles))
    self.assertEqual(any(not tile.elemid.size for tile in m.M_tiles), mixed)
    bc = adjoint.create_backward_context(m, d)
    wp.copy(bc.qDeriv, d.M)
    rng = np.random.default_rng(12)
    rhs, bar = (wp.array(rng.normal(size=(nworld, m.nv)), dtype=float) for _ in range(2))
    expected_acc, expected_y = wp.empty_like(rhs), wp.empty_like(bar)
    smooth.factor_solve_i(m, d, bc.qDeriv, bc.qLD, bc.qLDiagInv, expected_acc, rhs)
    smooth.solve_LD(m, d, bc.qLD, bc.qLDiagInv, expected_y, bar)

    bc.qLD.fill_(wp.inf)
    bc.qacc_advance.fill_(wp.inf)
    bc.y_remap.fill_(wp.inf)
    forward_bwd._integration_solve(m, d, rhs, bar, bc)
    if wp.get_device().is_cuda:
      with wp.ScopedCapture() as capture:
        forward_bwd._integration_solve(m, d, rhs, bar, bc)
      bc.qacc_advance.fill_(wp.inf)
      bc.y_remap.fill_(wp.inf)
      wp.capture_launch(capture.graph)
    for actual, expected in ((bc.qacc_advance, expected_acc), (bc.y_remap, expected_y)):
      self.assertTrue(np.isfinite(actual.numpy()).all())
      np.testing.assert_array_equal(actual.numpy(), expected.numpy())
      if nworld == 2:
        self.assertFalse(np.allclose(*actual.numpy()))
    if not mixed:
      self.assertTrue(np.isinf(bc.qLD.numpy()).all())

  @parameterized.product(
    nworld=(1, 2), integrator=("Euler", "implicitfast"), forces=("zero", "sparse", "dense", "force", "torque")
  )
  def test_applied_wrench_gradients(self, nworld, integrator, forces):
    """Wrench and pose VJPs include welded descendants and stay within each body tree."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".003" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
        <default>
          <geom size=".05" mass="1" contype="0" conaffinity="0"/>
          <joint damping=".03"/>
        </default>
        <worldbody>
          <body pos=".2 -.1 .3" euler="15 -20 10">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 .3 .1 0"/>
            <body name="fixed" pos=".3 .1 0">
              <geom pos=".05 -.02 .03"/>
              <body pos=".2 -.1 .1">
                <joint type="ball"/>
                <geom type="box" size=".07 .05 .09"/>
              </body>
            </body>
            <body pos="-.1 .2 .1">
              <joint type="slide" axis="1 0 0"/>
              <geom/>
            </body>
          </body>
          <body name="free" pos="1 0 .5" euler="20 10 -15">
            <freejoint/>
            <geom type="box" size=".08 .1 .12"/>
          </body>
          <body pos="-1 0 0"><geom/></body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    rng = np.random.default_rng(19)
    qpos = d.qpos.numpy()
    for world in range(nworld):
      position = qpos[world].astype(float)
      mujoco.mj_integratePos(mjm, position, rng.normal(size=m.nv), 0.2)
      qpos[world] = position
    qvel = rng.normal(size=(nworld, m.nv)).astype(np.float32) * 0.2
    wrench = rng.normal(size=(nworld, m.nbody, 6)).astype(np.float32) * 0.3
    if forces == "zero":
      wrench.fill(0.0)
    elif forces == "sparse":
      keep = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, name) for name in ("fixed", "free")]
      wrench[:, [body for body in range(m.nbody) if body not in keep]] = 0.0
    elif forces == "force":
      wrench[:, :, 3:] = 0.0
    elif forces == "torque":
      wrench[:, :, :3] = 0.0
    seed = rng.normal(size=(nworld, m.nv)).astype(np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.xfrc_applied.assign(wrench)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.qvel.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    d.xfrc_applied.grad.fill_(wp.spatial_vector(0.25))
    d.qpos.grad.fill_(0.125)
    tape.backward(grads={out.qvel: wp.array(seed)})
    wrench_grad = d.xfrc_applied.grad.numpy() - 0.25
    position_grad = d.qpos.grad.numpy() - 0.125
    for world in range(nworld):
      native = mujoco.MjData(mjm)

      def evaluate(position, applied):
        mujoco.mj_resetData(mjm, native)
        native.qpos[:], native.qvel[:], native.xfrc_applied[:] = position, qvel[world], applied
        mujoco.mj_step(mjm, native)
        return seed[world] @ native.qvel

      evaluate(qpos[world], wrench[world])
      np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
      expected = np.empty((m.nbody, 6))
      for index in np.ndindex(expected.shape):
        values = []
        for sign in (-1, 1):
          applied = wrench[world].astype(float)
          applied[index] += sign * 1e-6
          values.append(evaluate(qpos[world], applied))
        expected[index] = (values[1] - values[0]) / 2e-6
      np.testing.assert_allclose(wrench_grad[world], expected, rtol=1e-5, atol=1e-5)
      for direction in np.eye(m.nv):
        values, positions = [], []
        for sign in (-1, 1):
          position = qpos[world].astype(float)
          mujoco.mj_integratePos(mjm, position, direction, sign * 1e-6)
          positions.append(position)
          values.append(evaluate(position, wrench[world]))
        tangent = (positions[1] - positions[0]) / 2e-6
        np.testing.assert_allclose(position_grad[world] @ tangent, (values[1] - values[0]) / 2e-6, rtol=1e-5, atol=1e-5)
    # Force derivatives remain meaningful even when no force is currently applied.
    self.assertGreater(np.linalg.norm(wrench_grad), 1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(*wrench_grad))
      self.assertFalse(np.allclose(*out.qvel.numpy()))
    if forces == "sparse" and wp.get_device().is_cuda:
      # Capture with zero wrenches, then change the loaded bodies without recapturing.
      d.xfrc_applied.zero_()
      cotangent = wp.array(seed)
      with wp.ScopedCapture() as capture:
        mjw.step(m, d, out)
        tape.zero()
        tape.backward(grads={out.qvel: cotangent})
      wp.capture_launch(capture.graph)
      unloaded = d.qpos.grad.numpy().copy()
      d.xfrc_applied.assign(wrench)
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(d.qpos.grad.numpy(), position_grad, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(d.xfrc_applied.grad.numpy(), wrench_grad, rtol=1e-5, atol=1e-5)
      d.xfrc_applied.zero_()
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(d.qpos.grad.numpy(), unloaded, rtol=1e-5, atol=1e-5)
      self.assertFalse(np.allclose(position_grad, unloaded))

  @parameterized.product(
    nworld=(1, 2),
    integrator=("Euler", "implicitfast"),
    dynamics=(
      ("integrator", False, False),
      ("filter", False, False),
      ("filterexact", False, False),
      ("filter", True, False),
      ("filterexact", True, True),
      ("integrator", True, True),
    ),
  )
  def test_activation_rollout(self, nworld, integrator, dynamics):
    """Pre-step activation and output cotangents remain distinct across retained states."""
    dyntype, early, limited = dynamics
    limits = 'actrange="-.5 .5"' if limited else ""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".04" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" damping=".2"/>
            <geom size=".1" mass="2" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="slide" dyntype="{dyntype}" dynprm=".1" gainprm="2"
                   biastype="affine" biasprm="0 0 -.1" actearly="{str(early).lower()}" {limits}/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    activation = np.array([[0.4], [-0.3]] if limited else [[0.12], [-0.2]], np.float32)[:nworld]
    control = np.array([[2.0], [-0.35]] if limited else [[0.35], [-0.45]], np.float32)[:nworld]
    velocity = np.array([[0.2], [-0.3]], np.float32)[:nworld]
    d.act.assign(activation)
    d.ctrl.assign(control)
    d.qvel.assign(velocity)
    d.act.requires_grad = d.ctrl.requires_grad = True
    states = [d, *(mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2))]
    weights = {"qpos": 0.3, "qvel": 0.7, "act": -0.2, "act_dot": 0.05}
    for state in states[1:]:
      for field in weights:
        getattr(state, field).fill_(wp.inf)
    with wp.Tape() as tape:
      for source, target in zip(states, states[1:]):
        mjw.step(m, source, target)
    d.act.grad.fill_(0.17)
    d.ctrl.grad.fill_(-0.23)
    output = states[-1]
    world_weights = np.array([[1.0], [-0.8]], np.float32)[:nworld]
    tape.backward(grads={getattr(output, field): wp.array(weight * world_weights) for field, weight in weights.items()})
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      native.act[:], native.ctrl[:], native.qvel[:] = activation[world], control[world], velocity[world]
      mujoco.mj_step(mjm, native, 2)
      for field in weights:
        np.testing.assert_allclose(getattr(output, field).numpy()[world], getattr(native, field), rtol=1e-5, atol=1e-5)
      for field, initial_grad in (("act", 0.17), ("ctrl", -0.23)):
        values = []
        for sign in (-1, 1):
          mujoco.mj_resetData(mjm, native)
          native.act[:], native.ctrl[:], native.qvel[:] = activation[world], control[world], velocity[world]
          getattr(native, field)[0] += sign * 1e-6
          mujoco.mj_step(mjm, native, 2)
          values.append(sum(weight * getattr(native, name)[0] for name, weight in weights.items()))
        expected = initial_grad + world_weights[world, 0] * (values[1] - values[0]) / 2e-6
        np.testing.assert_allclose(getattr(d, field).grad.numpy()[world, 0], expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(d.act.numpy(), activation)
    if nworld == 2:
      self.assertFalse(np.allclose(*output.act.numpy()))
      self.assertFalse(np.allclose(*d.act.grad.numpy()))
    # Backward's force/velocity replay must see the activation before integration.
    replay = adjoint.step_backward_scratch(m, d, states[1], adjoint.create_backward_context(m, d))
    self.assertFalse(np.allclose(states[1].act.numpy(), activation))
    np.testing.assert_array_equal(replay.act.numpy(), activation)

  @parameterized.parameters(1, 2)
  def test_free_body_tendon_implicit(self, nworld):
    """Full free-body integration blocks retain passive and actuator tendon couplings."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".03" solver="Newton" integrator="implicitfast" gravity="0 0 -2"/>
        <worldbody>
          <site name="anchor" pos="-.3 .4 1.1"/>
          <body pos=".2 -.1 .5">
            <joint type="free" damping=".2" armature=".03"/>
            <inertial pos="0 0 0" mass="1" diaginertia=".2 .3 .4"/>
            <geom type="box" size=".1 .2 .3" contype="0" conaffinity="0"/>
            <site name="end" pos=".15 .07 .05"/>
          </body>
        </worldbody>
        <tendon><spatial name="t0" stiffness="2" damping=".4" springlength=".6">
          <site site="anchor"/><site site="end"/>
        </spatial></tendon>
        <actuator><general tendon="t0" gaintype="affine" gainprm="1 0 -.03"
          biastype="affine" biasprm="0 -.2 -.2"/></actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    self.assertEqual(m.body_freeadr.size, 1)
    self.assertEqual(m.M_rownnz.numpy()[-1], 1)
    qpos = d.qpos.numpy()
    if nworld == 2:
      position = qpos[1].astype(float)
      mujoco.mj_integratePos(mjm, position, np.array([0.3, -0.2, 0.1, -0.4, 0.2, 0.3]), 0.2)
      qpos[1] = position
    qvel = np.array([[0.2, -0.3, 0.4, 0.5, -0.7, 0.3], [-0.3, 0.1, -0.2, -0.4, 0.6, -0.5]], np.float32)[:nworld]
    ctrl = np.array([[0.4], [-0.3]], np.float32)[:nworld]
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.ctrl.assign(ctrl)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.qvel.fill_(wp.inf)
    seed = np.linspace(-0.3, 0.7, nworld * m.nv, dtype=np.float32).reshape(nworld, m.nv)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qvel: wp.array(seed)})
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      native.qpos[:], native.qvel[:], native.ctrl[:] = qpos[world], qvel[world], ctrl[world]
      mujoco.mj_step(mjm, native)
      np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
      for field, columns in (("qpos", m.nv), ("qvel", m.nv), ("ctrl", m.nu)):
        gradient = getattr(d, field).grad.numpy()[world]
        for column in range(columns):
          values, positions = [], []
          for sign in (-1, 1):
            mujoco.mj_resetData(mjm, native)
            native.qpos[:], native.qvel[:], native.ctrl[:] = qpos[world], qvel[world], ctrl[world]
            if field == "qpos":
              mujoco.mj_integratePos(mjm, native.qpos, np.eye(m.nv)[column], sign * 1e-6)
            else:
              getattr(native, field)[column] += sign * 1e-6
            positions.append(native.qpos.copy())
            mujoco.mj_step(mjm, native)
            values.append(seed[world] @ native.qvel)
          actual = gradient @ ((positions[1] - positions[0]) / 2e-6) if field == "qpos" else gradient[column]
          np.testing.assert_allclose(actual, (values[1] - values[0]) / 2e-6, rtol=2e-4, atol=1e-5, err_msg=field)
    if nworld == 2:
      self.assertFalse(np.allclose(*out.qvel.numpy()))

  @parameterized.product(nworld=(1, 2), integration=("Euler", "Euler_explicit", "implicitfast"))
  def test_small_damping_velocity_gradient(self, nworld, integration):
    """Small force derivatives survive when their timestep-scaled value rounds out of M."""
    integrator = "Euler" if integration == "Euler_explicit" else integration
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".001" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint type="slide" damping=".003"/>
            <geom size=".1" mass="100" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={"dof_damping": nworld},
    )
    if integration == "Euler_explicit":
      m.opt.disableflags |= mjw.DisableBit.EULERDAMP
    damping = np.array([[0.003], [0.005]], np.float32)[:nworld]
    m.dof_damping.assign(damping)
    d.qvel.assign(np.array([[0.4], [-0.3]], np.float32)[:nworld])
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.qacc.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qacc: wp.ones_like(out.qacc)})
    # Seed acceleration so the small derivative is not hidden by an identity state update.
    np.testing.assert_allclose(d.qvel.grad.numpy(), -damping / 100.0, rtol=1e-5, atol=1e-9)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qvel.grad.numpy()))

  @parameterized.product(
    nworld=(1, 2),
    integrator=("Euler", "implicitfast"),
    mode=(
      "affine",
      "control",
      "unclamped_control",
      "force",
      "joint",
      "actuation_disabled",
      "damper_disabled",
      "actuator_damping",
      "stateful_bias",
    ),
  )
  def test_affine_velocity_gradient(self, nworld, integrator, mode):
    """Direct velocity derivatives include damping, multiple actuators, and force clamps."""
    ctrl_limit = 'ctrlrange="-.3 .3"' if mode in ("control", "unclamped_control") else ""
    force_limit = 'forcerange="-.1 .1"' if mode == "force" else ""
    joint_limit = 'actuatorfrcrange="-.1 .1"' if mode == "joint" else ""
    damping = 'damping=".0004 .0002 .0001"' if mode == "actuator_damping" else ""
    gain_type = "fixed" if mode == "stateful_bias" else "affine"
    dynamics = 'dyntype="filter" dynprm=".1" actearly="true"' if mode == "stateful_bias" else ""
    second_actuator = (
      '<general joint="slide" gear="-1" gainprm=".7" biastype="affine" biasprm="0 0 -.0005"/>'
      if mode != "actuator_damping"
      else ""
    )
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".001" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" damping=".003 .002 .001" {joint_limit}/>
            <geom size=".1" mass="100" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="slide" gear="2" gaintype="{gain_type}" gainprm="1 0 .0007"
                   biastype="affine" biasprm="0 0 -.0009" {ctrl_limit} {force_limit} {damping} {dynamics}/>
          {second_actuator}
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={"actuator_gainprm": nworld},
    )
    flags = {
      "unclamped_control": mjw.DisableBit.CLAMPCTRL,
      "actuation_disabled": mjw.DisableBit.ACTUATION,
      "damper_disabled": mjw.DisableBit.DAMPER,
    }
    m.opt.disableflags |= flags.get(mode, 0)
    mjm.opt.disableflags = int(m.opt.disableflags)
    gain = m.actuator_gainprm.numpy()
    if nworld == 2:
      gain[1, 0, 2] *= 1.5
      m.actuator_gainprm.assign(gain)
    velocity = np.array([[0.4], [-0.3]], np.float32)[:nworld]
    control = np.array([[0.6, 0.1], [-0.8, -0.2]], np.float32)[:nworld, : m.nu]
    d.qvel.assign(velocity)
    d.ctrl.assign(control)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.qacc.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qacc: wp.ones_like(out.qacc)})
    expected = np.empty((nworld, 1))
    for world in range(nworld):
      mjm.actuator_gainprm[:] = gain[world]
      native = mujoco.MjData(mjm)
      native.qvel[:], native.ctrl[:] = velocity[world], control[world]
      mujoco.mj_forward(mjm, native)
      np.testing.assert_allclose(out.qacc.numpy()[world], native.qacc, rtol=1e-5, atol=1e-7)
      values = []
      for sign in (-1, 1):
        native.qvel[:] = velocity[world].astype(float) + sign * 1e-6
        mujoco.mj_forward(mjm, native)
        values.append(native.qacc.copy())
      expected[world] = (values[1] - values[0]) / 2e-6
    np.testing.assert_allclose(d.qvel.grad.numpy(), expected, rtol=1e-4, atol=1e-9)
    if nworld == 2:
      self.assertFalse(np.allclose(*out.qacc.numpy()))

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), limit=("control", "force"))
  def test_damped_control(self, nworld, integrator, limit):
    limits = 'ctrlrange="-.5 .5"' if limit == "control" else 'forcerange="-.5 .5"'
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".04" gravity="0 0 0" integrator="{integrator}" solver="Newton"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" damping=".4" armature=".1"/>
            <geom size=".1" mass="2" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" {limits}/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    velocity = np.array([[0.4], [-0.3]], np.float32)[:nworld]
    control = np.array([[0.2], [0.8]], np.float32)[:nworld]
    d.qvel.assign(velocity)
    d.ctrl.assign(control)
    m.dof_damping.requires_grad = True
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.qpos.fill_(wp.inf)
    out.qvel.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qpos: wp.full_like(out.qpos, 0.3), out.qvel: wp.ones_like(out.qvel)})
    dt, mass, damping = mjm.opt.timestep, 2.1, 0.4
    denominator = mass + dt * damping
    weight = 1 + 0.3 * dt
    expected_ctrl = dt * weight / denominator * (np.abs(control) < 0.5)
    expected_velocity = np.full((nworld, 1), mass * weight / denominator)
    expected_damping = -dt * weight * (mass * velocity + dt * np.clip(control, -0.5, 0.5)) / denominator**2
    np.testing.assert_allclose(d.ctrl.grad.numpy(), expected_ctrl, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d.qvel.grad.numpy(), expected_velocity, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m.dof_damping.grad.numpy(), expected_damping.sum(0, keepdims=True), rtol=1e-5, atol=1e-5)
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      native.qvel[:], native.ctrl[:] = velocity[world], control[world]
      mujoco.mj_step(mjm, native)
      np.testing.assert_allclose(out.qpos.numpy()[world], native.qpos, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*out.qvel.numpy()))
      self.assertFalse(np.allclose(*d.ctrl.grad.numpy()))


if __name__ == "__main__":
  wp.init()
  absltest.main()
