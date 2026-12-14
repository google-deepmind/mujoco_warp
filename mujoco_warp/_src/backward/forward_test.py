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

import dataclasses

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
from mujoco_warp._src.types import OverflowType


def _arrays(obj):
  for name, a in vars(obj).items():
    if isinstance(a, wp.array) and a.size:
      yield name, a
    elif dataclasses.is_dataclass(a):
      for child, x in _arrays(a):
        yield f"{name}.{child}", x


@wp.kernel(enable_backward=True)
def _site_loss(
  # In:
  sites: wp.array2d[wp.vec3],
  # Out:
  loss_out: wp.array[float],
):
  w = wp.tid()
  x = sites[w, 0][0]
  loss_out[w] = x * x


@wp.struct
class _Sites:
  xpos: wp.array2d[wp.vec3]


@wp.struct
class _Observation:
  sites: _Sites
  scale: float


@wp.kernel(enable_backward=True)
def _observation_loss(
  # In:
  observation: _Observation,
  # Out:
  loss_out: wp.array[float],
):
  w = wp.tid()
  x = observation.sites.xpos[w, 0][0]
  loss_out[w] = observation.scale * x * x


@wp.kernel(enable_backward=True)
def _set_command(
  # In:
  command: wp.array2d[float],
  # Data out:
  ctrl_out: wp.array2d[float],
):
  w = wp.tid()
  ctrl_out[w, 0] = command[w, 0]


@wp.kernel(enable_backward=True)
def _loss(
  # Data in:
  qpos_in: wp.array2d[float],
  qvel_in: wp.array2d[float],
  site_xpos_in: wp.array2d[wp.vec3],
  # Out:
  loss_out: wp.array[float],
):
  w = wp.tid()
  p = site_xpos_in[w, 0]
  value = qpos_in[w, 0] * qvel_in[w, 0] + p[0] + 0.3 * p[2]
  wp.atomic_add(loss_out, 0, value)  # kernel_analyzer: ignore[atomic]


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

  def test_benchmark_api_registry(self):
    """The optional step output keeps both simulation functions discoverable by the CLI."""
    from mujoco_warp import testspeed

    self.assertIs(testspeed._FUNCS["step"], mjw.step)
    self.assertIs(testspeed._FUNCS["fwd_kinematics"], mjw.fwd_kinematics)
    self.assertEqual(testspeed._FUNCTION.default, "step")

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


class StateTest(parameterized.TestCase):
  @parameterized.parameters(1, 2)
  def test_step_out_of_place_disabled_sensors(self, nworld):
    """Disabled sensors retain the input measurement while history still advances."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".01"><flag sensor="disable"/></option>
        <worldbody><body><joint name="j" type="slide"/><geom size=".1"/></body></worldbody>
        <sensor><jointpos joint="j" nsample="4" delay=".02"/></sensor>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    readings = np.array([[2.0], [-3.0]], dtype=np.float32)[:nworld]
    d.sensordata.assign(readings)
    d.qpos.assign(readings * 0.1)
    out.sensordata.fill_(wp.inf)
    out.history.fill_(wp.inf)
    mjw.step(m, d, out)
    np.testing.assert_array_equal(d.sensordata.numpy(), readings)
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      native.qpos[:] = d.qpos.numpy()[world]
      native.sensordata[:] = readings[world]
      native.history[:] = d.history.numpy()[world]
      mujoco.mj_step(mjm, native)
      np.testing.assert_array_equal(out.sensordata.numpy()[world], native.sensordata)
      np.testing.assert_allclose(out.history.numpy()[world], native.history, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*out.sensordata.numpy()))

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast", "discrete"), mode=("contacts", "warmstart"))
  def test_step_out_of_place(self, nworld, integrator, mode):
    """Fresh and reused outputs retain inputs to skipped forward stages."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="{integrator}" solver="Newton" cone="elliptic"
                iterations="{1 if mode == "warmstart" else 50}" tolerance="1e-10"/>
        <worldbody>
          <geom type="plane" size="2 2 .1"/>
          <body pos="0 0 .09">
            <freejoint/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=4,
      njmax=8,
    )
    qvel = np.array([[0.2, -0.1, -0.3, 0.1, 0.2, -0.1], [-0.3, 0.2, -0.1, -0.2, 0.1, 0.3]], np.float32)[:nworld]
    warmstart = np.array([[1, 2, -3, 4, -5, 6], [-2, 3, -4, 5, 6, -1]], np.float32)[:nworld]
    # A capped solve makes the result depend on the copied warmstart.
    m.opt.warn_overflow &= ~OverflowType.ITERATIONS
    current = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=4, njmax=8)
    target = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
    for state in (d, current):
      state.qvel.assign(qvel)
      m.opt.run_qacc_smooth = True
      mjw.forward(m, state)
      state.qacc_warmstart.assign(warmstart)
    m.opt.run_collision_detection = mode != "contacts"
    m.opt.run_qacc_smooth = mode != "warmstart"
    fields = ("qpos", "qvel", "qacc", "qacc_warmstart", "qacc_smooth", "time")
    if mode == "warmstart":
      fields += ("qLD", "qLDiagInv")
      if integrator == "discrete":
        fields += ("qHLD", "qHDiagInv")
    for name in fields:
      vars(target)[name].fill_(wp.inf)

    for step_index in range(3):
      fresh = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
      for name in fields:
        vars(fresh)[name].fill_(wp.inf)
      before = {name: vars(current)[name].numpy().copy() for name in fields}
      if step_index == 1:
        with wp.ScopedCapture() as capture:
          mjw.step(m, current, fresh)
          mjw.step(m, current, target)
        wp.capture_launch(capture.graph)
      else:
        mjw.step(m, current, fresh)
        mjw.step(m, current, target)
      for name in fields:
        np.testing.assert_array_equal(vars(current)[name].numpy(), before[name], err_msg=f"input {name}")
      # Passing d as d_out is also an in-place step.
      mjw.step(m, d, d if step_index == 1 else None)
      for result in (fresh, target):
        for name in fields + ("solver_niter", "nacon", "nefc"):
          np.testing.assert_allclose(vars(result)[name].numpy(), vars(d)[name].numpy(), rtol=1e-5, atol=1e-5, err_msg=name)
        np.testing.assert_array_equal(result.overflow.numpy() & ~int(OverflowType.ITERATIONS), 0)
      if step_index == 0 and mode == "contacts":
        # The first frozen contact set is also the one generated by MuJoCo at this state.
        for world in range(nworld):
          mujoco.mj_resetData(mjm, mjd)
          mjd.qvel[:] = qvel[world]
          mjd.qacc_warmstart[:] = warmstart[world]
          mujoco.mj_step(mjm, mjd)
          for name in ("qpos", "qvel"):
            np.testing.assert_allclose(vars(d)[name].numpy()[world], getattr(mjd, name), rtol=1e-5, atol=1e-5)
      current, target = target, current
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qvel.numpy()))

  @parameterized.product(
    nworld=(1, 2),
    integrator=("Euler", "implicitfast", "discrete"),
    broadphase=(mjw.BroadphaseType.NXN, mjw.BroadphaseType.SAP_TILE),
  )
  def test_step_out_of_place_sleep(self, nworld, integrator, broadphase):
    """Out-of-place steps preserve sleeping caches and wake on applied forces."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="{integrator}" sleep_tolerance=".01">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 .1"/>
          <body pos="0 0 .099" euler="0 0 30">
            <joint type="slide" axis="1 0 0" damping=".1"/>
            <inertial pos=".02 .01 .03" euler="10 20 30" mass="1" diaginertia=".01 .02 .03"/>
            <geom pos=".01 .02 0" size=".1"/>
            <site name="tip" pos=".1 .2 .3" euler="20 30 40"/>
            <site pos=".2 0 0"/>
            <site pos=".3 0 0"/>
            <site pos=".4 0 0"/>
            <site pos=".5 0 0"/>
          </body>
          <body pos="1 0 1">
            <joint type="slide" axis="1 0 0" damping=".2"/>
            <geom size=".1" mass="2"/>
          </body>
        </worldbody>
        <sensor>
          <framepos objtype="site" objname="tip"/>
          <framelinvel objtype="site" objname="tip"/>
          <accelerometer site="tip"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=4,
      njmax=8,
      overrides={"opt.broadphase": broadphase},
    )
    qvel = np.array([[0, 0.2], [0, -0.3]], np.float32)[:nworld]
    current = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=4, njmax=8)
    target = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
    for state in (d, current):
      state.qvel.assign(qvel)
    references = [mujoco.MjData(mjm) for _ in range(nworld)]
    for world, reference in enumerate(references):
      reference.qvel[:] = qvel[world]
    fields = (
      "qpos",
      "qvel",
      "qacc",
      "time",
      "xpos",
      "xquat",
      "xipos",
      "xiquat",
      "xanchor",
      "xaxis",
      "geom_xpos",
      "geom_xquat",
      "site_xpos",
      "site_xquat",
      "subtree_com",
      "cdof",
      "cinert",
      "crb",
      "M",
      "cvel",
      "cdof_dot",
      "qfrc_bias",
      "cacc",
      "cfrc_int",
      "sensordata",
      "tree_asleep",
      "tree_awake",
      "body_awake",
      "nv_awake",
      "nacon",
      "nefc",
    )
    for step_index in range(20):
      force = np.zeros((nworld, mjm.nv), np.float32)
      if step_index >= 15:
        force[:, 0] = np.array([1, -2], np.float32)[:nworld]
      d.qfrc_applied.assign(force)
      current.qfrc_applied.assign(force)
      fresh = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
      fresh.qpos.fill_(wp.inf)
      fresh.qvel.fill_(wp.inf)
      before = {name: vars(current)[name].numpy().copy() for name in fields}
      if step_index in (14, 15):
        with wp.ScopedCapture() as capture:
          mjw.step(m, current, fresh)
          mjw.step(m, current, target)
        wp.capture_launch(capture.graph)
      else:
        mjw.step(m, current, fresh)
        mjw.step(m, current, target)
      for name in fields:
        np.testing.assert_array_equal(vars(current)[name].numpy(), before[name], err_msg=f"input {name}")
      mjw.step(m, d)
      for result in (fresh, target):
        for name in fields:
          np.testing.assert_allclose(vars(result)[name].numpy(), vars(d)[name].numpy(), rtol=1e-5, atol=1e-5, err_msg=name)
        np.testing.assert_array_equal(result.overflow.numpy(), 0)
      for world, reference in enumerate(references):
        reference.qfrc_applied[:] = force[world]
        mujoco.mj_step(mjm, reference)
        for name in ("qpos", "qvel", "sensordata"):
          np.testing.assert_allclose(vars(d)[name].numpy()[world], getattr(reference, name), rtol=1e-5, atol=1e-5)
      if step_index in (14, 15):
        np.testing.assert_array_equal(d.tree_awake.numpy()[:, 0], int(step_index == 15))
        np.testing.assert_array_equal(d.nacon.numpy(), nworld if step_index == 15 else 0)
        if step_index == 15:
          self.assertTrue(np.all(d.nefc.numpy() > 0))
      current, target = target, current
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.numpy()))

  @parameterized.product(nworld=(1, 2), solver=("CG", "Newton"))
  def test_step_out_of_place_ipc(self, nworld, solver):
    """Fresh and reused outputs preserve IPC contact history across steps."""
    mjm, _, m, reference = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".004" gravity="4 0 -9.81" integrator="discrete" solver="{solver}" iterations="400">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 .1" condim="3" friction=".8 .005 .0001"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".05 .05 1" radius=".004" mass=".09" pos="0 0 .0045">
            <contact selfcollide="none" condim="3" friction=".8 .005 .0001"/>
            <elasticity young="1e3" poisson=".3" thickness="1e-3" elastic2d="both"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=32,
      njmax=64,
    )
    if nworld == 2:
      qvel = reference.qvel.numpy()
      qvel[1, 0::3] = 0.5
      reference.qvel.assign(qvel)
    for _ in range(10):
      mjw.step(m, reference)
    self.assertGreater(float(reference.flexvert_lambda.numpy().max()), 0.0)

    current = mjw.make_data(mjm, nworld=nworld, nconmax=32, njmax=64)
    for name, value in _arrays(reference):
      wp.copy(diff.get(current, name), value)
    target = mjw.make_data(mjm, nworld=nworld, nconmax=32, njmax=64)
    fields = ("qpos", "qvel", "flexvert_lambda", "flexvert_conage")
    for step_index in range(3):
      fresh = mjw.make_data(mjm, nworld=nworld, nconmax=32, njmax=64)
      fresh.qpos.fill_(wp.inf)
      fresh.qvel.fill_(wp.inf)
      before = {name: vars(current)[name].numpy().copy() for name in fields}
      if step_index == 1:
        with wp.ScopedCapture() as capture:
          mjw.step(m, current, fresh)
          mjw.step(m, current, target)
        wp.capture_launch(capture.graph)
      else:
        mjw.step(m, current, fresh)
        mjw.step(m, current, target)
      for name in fields:
        np.testing.assert_array_equal(vars(current)[name].numpy(), before[name], err_msg=f"input {name}")
      mjw.step(m, reference)
      for result in (fresh, target):
        for name in fields:
          np.testing.assert_allclose(
            vars(result)[name].numpy(), vars(reference)[name].numpy(), rtol=1e-5, atol=1e-5, err_msg=name
          )
        np.testing.assert_array_equal(result.overflow.numpy(), 0)
      current, target = target, current
    if nworld == 2:
      self.assertFalse(np.allclose(*reference.qvel.numpy()))

  def test_retained_storage(self):
    """Reject incompatible and overlapping state buffers before they can be written."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody><body><joint type="slide"/><geom size=".1"/></body></worldbody>
      </mujoco>
      """,
      nworld=2,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nworld=2, nconmax=0, njmax=0)
    storage = wp.ones((3, 1), dtype=float)
    d.qpos = storage[:2]
    d.qvel.requires_grad = True
    existing = d.qvel.grad
    existing.fill_(0.25)
    with wp.Tape() as tape:
      with self.assertRaisesRegex(NotImplementedError, "separate d_out"):
        mjw.step(m, d)
      with self.assertRaisesRegex(NotImplementedError, "separate d_out"):
        mjw.step(m, d, d)
      with self.assertRaisesRegex(ValueError, "distinct qpos"):
        mjw.step(m, d, dataclasses.replace(out, qpos=storage[1:]))
      with self.assertRaisesRegex(ValueError, "distinct qvel"):
        mjw.step(m, d, dataclasses.replace(out, qvel=d.qpos))
      with self.assertRaisesRegex(ValueError, "distinct qvel"):
        mjw.step(m, d, dataclasses.replace(out, qvel=out.qpos))
      with self.assertRaisesRegex(ValueError, "matching nworld"):
        mjw.step(m, d, dataclasses.replace(out, nworld=1))
      with self.assertRaisesRegex(ValueError, "distinct dynamics"):
        mjw.step(m, d, dataclasses.replace(out, M=d.M))
    self.assertEmpty(tape.launches)
    self.assertEmpty(tape.gradients)
    self.assertIs(d.qvel.grad, existing)
    np.testing.assert_array_equal(existing.numpy(), 0.25)
    for data in (d, out):
      for name, field in _arrays(data):
        if field is not d.qvel:
          self.assertIsNone(field.grad, name)
    np.testing.assert_array_equal(d.qpos.numpy(), 1.0)
    np.testing.assert_array_equal(d.time.numpy(), 0.0)
    np.testing.assert_array_equal(out.time.numpy(), 0.0)

  @parameterized.parameters(1, 2)
  def test_disjoint_state_views(self, nworld):
    """Interleaved input and output columns have overlapping bounds but distinct elements."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".01" gravity="0 0 0"/>
        <worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    initial = np.arange(nworld, dtype=np.float32)
    storage = wp.array(np.column_stack([initial, np.full_like(initial, np.inf)]), requires_grad=True)
    d.qpos, out.qpos = storage[:, :1], storage[:, 1:]
    d.qvel.fill_(0.5)
    seed = np.array([[1.0], [-2.0]], dtype=np.float32)[:nworld]
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qpos: wp.array(seed)})
    np.testing.assert_array_equal(d.qpos.numpy()[:, 0], initial)
    np.testing.assert_allclose(out.qpos.numpy()[:, 0], initial + 0.005, atol=1e-6)
    np.testing.assert_allclose(d.qpos.grad.numpy(), seed, atol=1e-6)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

  @parameterized.parameters(1, 2)
  def test_shared_input(self, nworld):
    """Two rollouts from the same input accumulate seeds and consume their own outputs."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" timestep=".01"/>
        <worldbody><body><joint name="j" type="slide"/><geom size=".1" mass="2"/></body></worldbody>
        <actuator><motor joint="j" gear="2"/></actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    a, b = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2)]
    d.qpos.assign(np.arange(nworld, dtype=np.float32)[:, None])
    d.ctrl.fill_(0.25)
    tape = wp.Tape()
    attributes = set(vars(tape))
    with tape:
      mjw.step(m, d, a)
      with self.assertRaisesRegex(ValueError, "earlier states"):
        mjw.step(m, d, dataclasses.replace(b, qvel=a.qvel))
      self.assertIsNone(b.qpos.grad)
      mjw.step(m, d, b)
      with self.assertRaisesRegex(ValueError, "earlier states"):
        mjw.step(m, a, b)
      with self.assertRaisesRegex(ValueError, "earlier states"):
        mjw.step(m, b, d)
    self.assertEqual(set(vars(tape)), attributes)
    self.assertLen(tape.launches, 2)
    second, first = (state for _, state in diff.recorded_states(tape))
    self.assertIs(first.context, second.context)
    self.assertIs(first.d_bwd.qpos, d.qpos)
    self.assertIs(first.d_bwd.M, a.M)
    self.assertIs(first.d_bwd.efc.J, a.efc.J)
    self.assertIs(first.d_bwd.qacc, a.qacc)
    seed = np.array([[2.0], [-1.0]], dtype=np.float32)[:nworld]
    for scale in (1.0, 0.0, -3.0):
      tape.zero()
      tape.backward(
        grads={a.qvel: wp.array(seed * scale), b.qvel: wp.array(seed * (2 * scale)), b.ctrl: wp.array(seed * scale)}
      )
      np.testing.assert_allclose(d.qvel.grad.numpy(), 3 * seed * scale)
      np.testing.assert_allclose(d.ctrl.grad.numpy(), 1.03 * seed * scale, rtol=1e-6)
      np.testing.assert_allclose(d.qfrc_applied.grad.numpy(), 0.015 * seed * scale, rtol=1e-6)
      for out in (a, b):
        for arr in (out.qpos, out.qvel, out.ctrl, out.qfrc_applied, out.xfrc_applied):
          np.testing.assert_array_equal(arr.grad.numpy(), 0)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.ctrl.grad.numpy()))

  @parameterized.parameters(1, 2)
  def test_saved_kinematics(self, nworld):
    """Later calls may change the pose buffers before a recorded loss is differentiated."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco><worldbody>
        <body pos="0 0 1"><joint axis="0 0 1"/><geom size=".1"/>
          <body pos=".3 0 0"><joint axis="0 1 0"/><geom size=".05"/><site pos=".2 .1 .3"/></body>
        </body>
      </worldbody></mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    q = np.array([[0.4, -0.6], [-0.3, 0.7]], dtype=np.float32)[:nworld]
    d.qpos.assign(q)
    d.site_xpos.fill_(wp.vec3(wp.inf))
    with wp.Tape() as tape:
      mjw.fwd_kinematics(m, d)
    for a in (d.qfrc_applied, d.xfrc_applied):
      self.assertIsNone(a.grad)
    _, rule = next(diff.recorded_states(tape))
    self.assertIsNone(rule.context.solver_ctx)
    self.assertIsNot(rule.d_bwd.xpos, d.xpos)
    self.assertIsNot(rule.d_bwd.xquat, d.xquat)
    d.qpos.zero_()
    mjw.fwd_kinematics(m, d)
    seed = np.array([[0.6, -0.4, 0.3], [0.2, 0.1, -0.7]], dtype=np.float32)[:nworld]
    tape.backward(grads={d.site_xpos: wp.array(seed[:, None], dtype=wp.vec3)})
    actual = d.qpos.grad.numpy()
    for w in range(nworld):
      mjd.qpos[:] = q[w]
      mujoco.mj_forward(mjm, mjd)
      jac = np.zeros((3, m.nv))
      mujoco.mj_jacSite(mjm, mjd, jac, None, 0)
      np.testing.assert_allclose(actual[w], seed[w] @ jac, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))
    np.testing.assert_array_equal(d.site_xpos.grad.numpy(), 0)

  @parameterized.product(nworld=(1, 2), refresh_first=(False, True), struct=(False, True))
  def test_site_view_before_refresh(self, nworld, refresh_first, struct):
    """A native site loss keeps its own value and pose Jacobian across a later refresh."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" timestep=".01"/>
        <worldbody><body>
          <joint axis="0 0 1"/><geom size=".1" mass="1"/>
          <site/><site pos="1 0 0"/>
        </body></worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    qpos = np.array([0.3, -0.4], np.float32)[:nworld]
    d.qpos.assign(qpos[:, None])
    d.qvel.fill_(50.0)
    other = dataclasses.replace(out, qpos=wp.full_like(d.qpos, 1.2))
    loss = wp.empty(nworld, requires_grad=True)
    seed = wp.ones(nworld)

    def run():
      with wp.Tape() as tape:
        mjw.step(m, d, out)
        if refresh_first:
          mjw.fwd_kinematics(m, out)
        sites = out.site_xpos[:, 1:]
        if struct:
          obs = _Observation()
          obs.sites.xpos = sites
          obs.scale = 1.0
          wp.launch(_observation_loss, nworld, inputs=[obs], outputs=[loss])
        else:
          wp.launch(_site_loss, nworld, inputs=[sites], outputs=[loss])
        mjw.fwd_kinematics(m, other if refresh_first else out)
        if struct:
          self.assertIs(obs.sites.xpos, sites)
      tape.zero()
      tape.backward(grads={loss: seed})

    run()
    if d.qpos.device.is_cuda:
      with wp.ScopedCapture() as capture:
        run()
      qpos = qpos + 0.15
      d.qpos.assign(qpos[:, None])
      wp.capture_launch(capture.graph)
    dt = 0.01 if refresh_first else 0.0
    angle = qpos + 50.0 * dt
    np.testing.assert_allclose(loss.numpy(), np.cos(angle) ** 2, atol=1e-6)
    np.testing.assert_allclose(d.qpos.grad.numpy()[:, 0], -np.sin(2 * angle), atol=1e-6)
    np.testing.assert_allclose(d.qvel.grad.numpy()[:, 0], -dt * np.sin(2 * angle), atol=1e-6)
    if refresh_first:
      np.testing.assert_array_equal(other.qpos.grad.numpy(), 0.0)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), steps=(1, 2, 4, 7))
  def test_pose_loss(self, nworld, integrator, steps):
    """Backpropagate through the ordinary public API, including the terminal FK."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".006" integrator="{integrator}" solver="Newton" iterations="100" tolerance="1e-12"/>
        <worldbody>
          <body pos="0 0 1">
            <joint name="elbow" axis="0 1 0" armature=".2" damping=".17" stiffness=".3"/>
            <geom type="capsule" fromto="0 0 0 .25 0 0" size=".02" mass=".5"/>
            <site pos=".25 0 0"/>
          </body>
        </worldbody>
        <actuator><position joint="elbow" kp="4" kv=".25"/></actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    state = np.array([[0.43, -0.3, 0.11], [-0.2, 0.1, 0.4]], np.float32)[:nworld]
    fields = (d.qpos, d.qvel, d.ctrl)
    for i, f in enumerate(fields):
      f.assign(state[:, i : i + 1].copy())
    loss = wp.zeros(1, requires_grad=True)
    states = [d] + [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(steps)]
    with wp.Tape() as tape:
      for src, dst in zip(states, states[1:]):
        mjw.step(m, src, dst)
      d = states[-1]
      mjw.fwd_kinematics(m, d)
      wp.launch(_loss, nworld, inputs=[d.qpos, d.qvel, d.site_xpos], outputs=[loss])
    expected = {k: a.numpy().tobytes() for k, a in _arrays(d)}
    tape.backward(loss=loss)
    self.assertEqual(expected, {k: a.numpy().tobytes() for k, a in _arrays(d)})
    actual = np.concatenate([f.grad.numpy() for f in fields], axis=1)

    def evaluate(x):
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[0], mjd.qvel[0], mjd.ctrl[0] = x
      mujoco.mj_step(mjm, mjd, nstep=steps)
      mujoco.mj_forward(mjm, mjd)
      p = mjd.site_xpos[0]
      return mjd.qpos[0] * mjd.qvel[0] + p[0] + 0.3 * p[2]

    for w in range(nworld):
      x = state[w].astype(float)
      reference = [(evaluate(x + h) - evaluate(x - h)) / 2e-6 for h in np.eye(3) * 1e-6]
      np.testing.assert_allclose(actual[w], reference, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))
    tape.zero()
    for f in fields:
      np.testing.assert_array_equal(f.grad.numpy(), 0.0)
    tape.backward(loss=loss)
    np.testing.assert_allclose(np.concatenate([f.grad.numpy() for f in fields], axis=1), actual, rtol=1e-5, atol=1e-5)

  @parameterized.product(nworld=(1, 2), steps=(3, 7, 17))
  def test_intermediate_loss(self, nworld, steps):
    """An intervening loss reads cached poses. Two held controls keep separate gradients."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast" gravity="0 0 0" timestep=".005"/>
        <worldbody>
          <body><joint name="j" axis="0 1 0" armature=".1"/>
            <geom type="capsule" fromto="0 0 0 .2 0 0" size=".03" mass=".5"/>
            <site pos=".2 0 .1"/>
          </body>
        </worldbody>
        <actuator><position joint="j" kp="3" kv=".2"/></actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    state = np.array([[0.4, 0.21, -0.3, 0.17], [-0.3, 0.15, 0.11, 0.23]], np.float32)[:nworld]
    d.qpos.assign(state[:, :1].copy())
    d.qvel.assign(state[:, 1:2].copy())
    ctrl = [wp.array(state[:, i : i + 1].copy()) for i in (2, 3)]
    split = steps // 2
    loss = wp.zeros(1, requires_grad=True)
    states = [d] + [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(steps)]
    out = states[-1]

    def run():
      with wp.Tape() as tape:
        for i in range(steps):
          src = dataclasses.replace(states[i], ctrl=ctrl[int(i >= split)])
          dst = states[i + 1]
          mjw.step(m, src, dst)
          if i == split - 1:
            wp.launch(_loss, nworld, inputs=[dst.qpos, dst.qvel, dst.site_xpos], outputs=[loss])
        mjw.fwd_kinematics(m, out)
        wp.launch(_loss, nworld, inputs=[out.qpos, out.qvel, out.site_xpos], outputs=[loss])
      tape.zero()
      tape.backward(loss=loss)

    run()
    if d.qpos.device.is_cuda and steps == 7:
      with wp.ScopedCapture() as capture:
        run()
      for _ in range(2):
        d.qpos.assign(state[:, :1].copy())
        d.qvel.assign(state[:, 1:2].copy())
        loss.zero_()
        wp.capture_launch(capture.graph)
    actual = np.column_stack([a.grad.numpy() for a in (d.qpos, d.qvel, *ctrl)])

    def evaluate(x):
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[0], mjd.qvel[0], mjd.ctrl[0] = x[:3]
      mujoco.mj_step(mjm, mjd, nstep=split)
      intermediate = mjd.qpos[0] * mjd.qvel[0] + mjd.site_xpos[0, 0] + 0.3 * mjd.site_xpos[0, 2]
      mjd.ctrl[0] = x[3]
      mujoco.mj_step(mjm, mjd, nstep=steps - split)
      mujoco.mj_forward(mjm, mjd)
      return intermediate + mjd.qpos[0] * mjd.qvel[0] + mjd.site_xpos[0, 0] + 0.3 * mjd.site_xpos[0, 2]

    for w in range(nworld):
      x = state[w].astype(float)
      reference = [(evaluate(x + h) - evaluate(x - h)) / 2e-6 for h in np.eye(4) * 1e-6]
      np.testing.assert_allclose(actual[w], reference, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))


if __name__ == "__main__":
  wp.init()
  absltest.main()
