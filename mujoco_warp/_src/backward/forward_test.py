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
"""Tests for step and forward kinematics backward passes."""

import dataclasses
import inspect
from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import forward
from mujoco_warp._src import island
from mujoco_warp._src import smooth
from mujoco_warp._src import warp_util
from mujoco_warp._src.backward import collision_primitive as collision_primitive_bwd
from mujoco_warp._src.backward import forward as forward_bwd
from mujoco_warp._src.backward import solver as solver_bwd
from mujoco_warp._src.backward.types import BackwardContext
from mujoco_warp._src.types import OverflowType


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


def _arrays(obj):
  for name, a in vars(obj).items():
    if isinstance(a, wp.array) and a.size:
      yield name, a
    elif dataclasses.is_dataclass(a):
      for child, x in _arrays(a):
        yield f"{name}.{child}", x


class ForwardTest(parameterized.TestCase):
  @parameterized.parameters("active", "zero_capacity", "contact_disabled", "constraint_disabled")
  def test_contactfilter(self, case):
    """A callback installed after warmup is checked if collision can call it."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 1">
            <joint type="slide"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nconmax=0 if case == "zero_capacity" else 2,
      njmax=4,
    )
    out = mjw.make_data(mjm, nworld=d.nworld, naconmax=d.naconmax, njmax=d.njmax)
    self.assertEmpty(forward_bwd.step_supported(m, d, out))

    def contactfilter(model, data):
      self.fail("unexpected contact filter evaluation")

    m.callback.contactfilter = contactfilter
    d.qvel.fill_(0.3)
    if case == "active":
      initial = d.qpos.numpy().copy()
      with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, "contactfilter"):
        mjw.step(m, d, out)
      self.assertEmpty(tape.launches)
      self.assertIsNone(d.qpos.grad)
      np.testing.assert_array_equal(d.qpos.numpy(), initial)
      return
    if case == "contact_disabled":
      m.opt.disableflags |= mjw.DisableBit.CONTACT
    if case == "constraint_disabled":
      m.opt.disableflags |= mjw.DisableBit.CONSTRAINT
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qvel: wp.ones_like(d.qvel)})
    np.testing.assert_array_equal(d.qvel.grad.numpy(), 1.0)

  @parameterized.parameters(
    "gravity",
    "zero_gravity_comp",
    "actuator_groups",
    "speculative",
    "noslip",
    "implicitfast_free",
    "model_param",
    "mocap_grad",
    "solver",
    "tendon",
  )
  def test_unsupported_step(self, case):
    """Reject unsupported configurations before recording or updating state."""
    actuator_gravity = case in ("gravity", "zero_gravity_comp")
    tendon = '<tendon><fixed name="t"><joint joint="s" coef="1"/></fixed></tendon>' if case == "tendon" else ""
    free_body = '<body pos="1 0 1"><freejoint/><geom size=".1" mass="1"/></body>' if case == "implicitfast_free" else ""
    mocap_body = '<body mocap="true" pos="-1 0 1"><geom size=".1"/></body>' if case == "mocap_grad" else ""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .09" gravcomp="1">
            <joint name="s" type="slide" actuatorgravcomp="{str(actuator_gravity).lower()}"/>
            <geom size=".1" mass="1"/>
          </body>
          {free_body}
          {mocap_body}
        </worldbody>
        {tendon}
        <actuator>
          <motor joint="s" forcerange="-.5 .5"/>
        </actuator>
      </mujoco>
      """,
      nconmax=4,
      njmax=8,
    )
    if actuator_gravity:
      if case == "zero_gravity_comp":
        m.body_gravcomp.zero_()
      reason = "jnt_actgravcomp"
    elif case == "actuator_groups":
      m.opt.disableactuator = 1
      reason = "actuator groups"
    elif case == "speculative":
      m.opt.enableflags |= mjw.EnableBit.SPECULATIVE
      reason = "speculative"
    elif case == "noslip":
      m.opt.enableflags |= mjw.EnableBit.PRIMALNOSLIP
      reason = "noslip"
    elif case == "implicitfast_free":
      m.opt.integrator = mjw.IntegratorType.IMPLICITFAST
      reason = "implicitfast on free bodies"
    elif case == "model_param":
      m.body_mass.requires_grad = True
      reason = "body_mass"
    elif case == "mocap_grad":
      d.mocap_pos.requires_grad = True
      reason = "mocap_pos"
    elif case == "tendon":
      reason = "tendons"
    else:
      m.opt.solver = mjw.SolverType.CG
      reason = "Newton"
    out = mjw.make_data(mjm, nconmax=4, njmax=8)
    initial = d.qpos.numpy().copy()
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, reason):
      mjw.step(m, d, out)
    self.assertEmpty(tape.launches)
    if case not in ("model_param", "mocap_grad"):
      self.assertIsNone(d.qpos.grad)
    np.testing.assert_array_equal(d.qpos.numpy(), initial)

  @parameterized.parameters("enable", "disable")
  def test_sleep_unsupported(self, island_flag):
    """Reject sleep for out-of-place step and taped kinematics, regardless of island discovery."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag sleep="enable" island="{island_flag}"/>
        </option>
        <worldbody>
          <body>
            <joint/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nconmax=0, njmax=0)
    with self.assertRaisesRegex(NotImplementedError, "sleep"):
      mjw.step(m, d, out)
    np.testing.assert_array_equal(out.time.numpy(), 0.0)
    with wp.Tape() as tape:
      with self.assertRaisesRegex(NotImplementedError, "sleep"):
        mjw.step(m, d, out)
      with self.assertRaisesRegex(NotImplementedError, "sleep"):
        mjw.fwd_kinematics(m, d)
    self.assertEmpty(tape.launches)
    self.assertIsNone(d.qpos.grad)

  @parameterized.parameters(1, 2)
  def test_fwd_kinematics(self, nworld):
    """Standalone fwd_kinematics promotes only kinematics fields and matches mj_jacSite."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body pos="0 0 1">
            <joint axis="0 0 1"/>
            <geom size=".1"/>
            <body pos=".3 0 0">
              <joint axis="0 1 0"/>
              <geom size=".05"/>
              <site pos=".2 .1 .3"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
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
    for a in (d.qvel, d.qfrc_applied, d.xfrc_applied):
      self.assertIsNone(a.grad)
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

  def test_public_api(self):
    self.assertIs(mjw.step.__wrapped__, forward.step)
    self.assertEqual(tuple(inspect.signature(mjw.step).parameters), ("m", "d", "d_out"))
    self.assertEqual(tuple(inspect.signature(mjw.fwd_kinematics).parameters), ("m", "d"))
    for internal in ("BackwardContext", "create_backward_context"):
      self.assertNotIn(internal, vars(mjw))

  def test_benchmark_api_registry(self):
    """The optional step output keeps both simulation functions discoverable by the CLI."""
    from mujoco_warp import testspeed

    self.assertIs(testspeed._FUNCS["step"], mjw.step)
    self.assertIs(testspeed._FUNCS["fwd_kinematics"], mjw.fwd_kinematics)
    self.assertEqual(testspeed._FUNCTION.default, "step")

  @absltest.skipIf(not wp.get_device().is_cuda, "Requires concurrent floating-point atomics.")
  @parameterized.parameters("atomics", "all")
  def test_deterministic_gradients(self, mode):
    """ATOMICS gives bitwise-identical pullbacks; ALL gives bitwise-identical step + pullback."""
    nworld = 128
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .09">
            <joint name="z" type="slide" limited="true" range="-.1 -.001" damping=".3" stiffness="5" frictionloss=".01"/>
            <joint type="slide" axis="1 0 0"/>
            <geom type="capsule" size=".1 .12" euler="0 90 0" mass=".6"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="z"/>
          <motor joint="z" gear="2"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=4,
      njmax=16,
    )
    m.opt.deterministic = mjw.DeterminismType.ATOMICS if mode == "atomics" else mjw.DeterminismType.ALL
    qpos0 = np.linspace(-0.004, 0.004, d.qpos.size, dtype=np.float32).reshape(d.qpos.shape)
    d.qpos.assign(qpos0)
    d.qvel.assign((0.5 * np.sin(np.arange(1, d.qvel.size + 1) * 1.3)).reshape(d.qvel.shape).astype(np.float32))
    xfrc = 0.1 * np.sin(np.arange(1, nworld * m.nbody * 6 + 1) * 2.0 + 1.0)
    d.xfrc_applied.assign(xfrc.reshape(nworld, m.nbody, 6).astype(np.float32))
    out = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=16)
    seed = wp.array(np.sin(np.arange(1, out.qvel.size + 1) * 2.7 + 2.0).reshape(out.qvel.shape).astype(np.float32))
    names = ("qpos", "qvel", "ctrl", "xfrc_applied")
    arrays = (d.qpos, d.qvel, d.ctrl, d.xfrc_applied)

    if mode == "all":
      # Repeat full forward step + backward rollout end-to-end.
      def run_all():
        d.qpos.assign(qpos0)
        with wp.Tape() as tape:
          mjw.step(m, d, out)
        tape.zero()
        tape.backward(grads={out.qvel: seed})
        return [a.grad.numpy().copy() for a in arrays]

      expected = run_all()
      for name, grad in zip(names, expected):
        self.assertGreater(np.linalg.norm(grad), 0.0, msg=name)
      for _ in range(3):
        for name, actual, grad in zip(names, run_all(), expected):
          np.testing.assert_array_equal(actual, grad, err_msg=name)
      return

    with wp.Tape() as tape:
      mjw.step(m, d, out)

    def reverse():
      tape.zero()
      tape.backward(grads={out.qvel: seed})

    reverse()
    with wp.ScopedCapture() as capture:
      reverse()
    wp.capture_launch(capture.graph)
    expected = [a.grad.numpy().copy() for a in arrays]
    for name, grad in zip(names, expected):
      self.assertGreater(np.linalg.norm(grad), 0.0, msg=name)
    for _ in range(3):
      wp.capture_launch(capture.graph)
      for name, a, grad in zip(names, arrays, expected):
        np.testing.assert_array_equal(a.grad.numpy(), grad, err_msg=name)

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
        <actuator>
          <position joint="elbow" kp="4" kv=".25"/>
        </actuator>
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
      last = states[-1]
      mjw.fwd_kinematics(m, last)
      wp.launch(_loss, nworld, inputs=[last.qpos, last.qvel, last.site_xpos], outputs=[loss])
    expected = {k: a.numpy().tobytes() for k, a in _arrays(last)}
    tape.backward(loss=loss)
    self.assertEqual(expected, {k: a.numpy().tobytes() for k, a in _arrays(last)})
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

  @parameterized.product(nworld=(1, 2), writer=("kernel", "copy"), integrator=("Euler", "implicitfast"))
  def test_next_control(self, nworld, writer, integrator):
    """A new command in the output buffer must not change the previous step's clamp."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="{integrator}" timestep=".01" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" ctrlrange="-1 1"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    mid, out = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2)]
    controls = np.array([[0.32, 2.0], [-2.0, -0.45]], np.float32)[:nworld]
    d.ctrl.assign(controls[:, :1].copy())
    command = wp.array(controls[:, 1:].copy(), requires_grad=True)
    seed = wp.ones_like(out.qvel)

    def run():
      command.grad.zero_()
      with wp.Tape() as tape:
        mjw.step(m, d, mid)
        if writer == "kernel":
          wp.launch(_set_command, nworld, inputs=[command], outputs=[mid.ctrl])
        else:
          wp.copy(mid.ctrl, command)
        mjw.step(m, mid, out)
      tape.zero()
      tape.backward(grads={out.qvel: seed})

    run()
    if d.qpos.device.is_cuda:
      with wp.ScopedCapture() as capture:
        run()
      wp.capture_launch(capture.graph)
    actual = np.column_stack([d.ctrl.grad.numpy(), command.grad.numpy()])
    np.testing.assert_allclose(actual, 0.01 * (np.abs(controls) < 1.0), atol=1e-7)
    for w in range(nworld):
      mujoco.mj_resetData(mjm, mjd)
      for control in controls[w]:
        mjd.ctrl[0] = control
        mujoco.mj_step(mjm, mjd)
      np.testing.assert_allclose(out.qvel.numpy()[w], mjd.qvel, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))

  @parameterized.product(nworld=(1, 2), steps=(3, 7))
  def test_intermediate_loss(self, nworld, steps):
    """An intervening loss reads cached poses. Two held controls keep separate gradients."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast" gravity="0 0 0" timestep=".005"/>
        <worldbody>
          <body>
            <joint name="j" axis="0 1 0" armature=".1"/>
            <geom type="capsule" fromto="0 0 0 .2 0 0" size=".03" mass=".5"/>
            <site pos=".2 0 .1"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="j" kp="3" kv=".2"/>
        </actuator>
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


class StateTest(parameterized.TestCase):
  @parameterized.parameters(1, 2)
  def test_step_out_of_place_disabled_sensors(self, nworld):
    """Disabled sensors retain the input measurement while history still advances."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".01">
          <flag sensor="disable"/>
        </option>
        <worldbody>
          <body>
            <joint name="j" type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <sensor>
          <jointpos joint="j" nsample="4" delay=".02"/>
        </sensor>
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

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast", "discrete"))
  def test_step_out_of_place(self, nworld, integrator):
    """Fresh and reused out-of-place outputs match in-place stepping and preserve inputs."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="{integrator}" cone="elliptic" iterations="50" tolerance="1e-10"/>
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
    m.opt.warn_overflow &= ~OverflowType.ITERATIONS
    m.opt.run_qacc_smooth = True
    current = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=4, njmax=8)
    target = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
    for state in (d, current):
      state.qvel.assign(qvel)
      mjw.forward(m, state)
      state.qacc_warmstart.assign(warmstart)
    fields = ("qpos", "qvel", "qacc", "qacc_warmstart", "qacc_smooth", "time")
    for name in fields:
      vars(target)[name].fill_(wp.inf)

    for step_index in range(3):
      fresh = mjw.make_data(mjm, nworld=nworld, naconmax=current.naconmax, njmax=current.njmax)
      for name in ("qpos", "qvel"):
        vars(fresh)[name].fill_(wp.inf)
      before = {name: vars(current)[name].numpy().copy() for name in fields}
      capture_step = step_index == 1 and d.qpos.device.is_cuda
      if capture_step:
        with wp.ScopedCapture() as capture:
          mjw.step(m, current, fresh)
          mjw.step(m, current, target)
        wp.capture_launch(capture.graph)
      else:
        mjw.step(m, current, fresh)
        mjw.step(m, current, target)
      for name in fields:
        np.testing.assert_array_equal(vars(current)[name].numpy(), before[name], err_msg=f"input {name}")
      mjw.step(m, d, d if step_index == 1 else None)
      for result in (fresh, target):
        for name in (*fields, "solver_niter", "nacon", "nefc"):
          np.testing.assert_allclose(vars(result)[name].numpy(), vars(d)[name].numpy(), rtol=1e-5, atol=1e-5, err_msg=name)
        np.testing.assert_array_equal(result.overflow.numpy() & ~int(OverflowType.ITERATIONS), 0)
      if step_index == 0:
        for world in range(nworld):
          mujoco.mj_resetData(mjm, mjd)
          mjd.qvel[:] = qvel[world]
          mjd.qacc_warmstart[:] = warmstart[world]
          mujoco.mj_step(mjm, mjd)
          np.testing.assert_allclose(d.qpos.numpy()[world], mjd.qpos, rtol=1e-5, atol=1e-5)
          np.testing.assert_allclose(d.qvel.numpy()[world], mjd.qvel, rtol=1e-5, atol=1e-5)
      current, target = target, current
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qvel.numpy()))

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "discrete"))
  def test_step_out_of_place_skip_qacc_smooth(self, nworld, integrator):
    """Out-of-place steps that skip qacc_smooth (run_qacc_smooth=False) match in-place stepping."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="{integrator}" iterations="50" tolerance="1e-10"/>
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
    d.qvel.assign(qvel)
    mjw.forward(m, d)
    m.opt.run_qacc_smooth = False
    self.assertTrue(smooth.skip_qacc_smooth(m, d))
    current = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
    target = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
    mjw.step(m, d, current)
    mjw.step(m, d)
    fields = ("qpos", "qvel", "qacc", "qacc_warmstart", "qacc_smooth", "qLD", "qLDiagInv", "time")
    for _ in range(3):
      fresh = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=8)
      mjw.step(m, current, fresh)
      mjw.step(m, current, target)
      mjw.step(m, d)
      for result in (fresh, target):
        for name in (*fields, "nacon", "nefc"):
          np.testing.assert_allclose(vars(result)[name].numpy(), vars(d)[name].numpy(), rtol=1e-5, atol=1e-5, err_msg=name)
      current, target = target, current
    self.assertGreater(d.nefc.numpy().max(), 0)

  @parameterized.parameters("ipc", "no_collision")
  def test_step_out_of_place_unsupported(self, mode):
    """Reject unsupported out-of-place step modes both untaped and under a tape."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .09">
            <joint type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nconmax=2,
      njmax=4,
    )
    if mode == "ipc":
      m.opt.enableflags |= mjw.EnableBit.IPC
      reason = "IPC"
    else:
      m.opt.run_collision_detection = False
      reason = "run_collision_detection"
    out = mjw.make_data(mjm, nconmax=2, njmax=4)
    with self.assertRaisesRegex(NotImplementedError, reason):
      mjw.step(m, d, out)
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, reason):
      mjw.step(m, d, out)
    self.assertEmpty(tape.launches)
    self.assertIsNone(d.qpos.grad)
    np.testing.assert_array_equal(out.time.numpy(), 0.0)

  def test_retained_storage(self):
    """Reject incompatible and overlapping state buffers before they can be written."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
      nconmax=2,
      njmax=2,
    )
    out = mjw.make_data(mjm, nworld=2, nconmax=2, njmax=2)
    storage = wp.ones((4, 1), dtype=float)
    d.qpos = storage[2:4]
    xpos_storage = wp.zeros((2, 3), dtype=wp.vec3)
    d_xpos_slice = dataclasses.replace(d, xpos=xpos_storage[:, 0:2])
    d.qvel.requires_grad = True
    existing = d.qvel.grad
    existing.fill_(0.25)
    with wp.Tape() as tape:
      with self.assertRaisesRegex(NotImplementedError, "separate d_out"):
        mjw.step(m, d)
      with self.assertRaisesRegex(NotImplementedError, "separate d_out"):
        mjw.step(m, d, d)
      with self.assertRaisesRegex(ValueError, "distinct qpos"):
        mjw.step(m, d, dataclasses.replace(out, qpos=storage[1:3]))
      with self.assertRaisesRegex(ValueError, "distinct qpos"):
        mjw.step(m, d, dataclasses.replace(out, qpos=storage[::2]))
      with self.assertRaisesRegex(ValueError, "distinct xpos"):
        mjw.step(m, d_xpos_slice, dataclasses.replace(out, xpos=xpos_storage[:, 1:3]))
      with self.assertRaisesRegex(ValueError, "distinct qvel"):
        mjw.step(m, d, dataclasses.replace(out, qvel=d.qpos))
      with self.assertRaisesRegex(ValueError, "distinct qvel"):
        mjw.step(m, d, dataclasses.replace(out, qvel=out.qpos))
      with self.assertRaisesRegex(ValueError, "matching nworld"):
        mjw.step(m, d, dataclasses.replace(out, nworld=1))
      with self.assertRaisesRegex(ValueError, "distinct dynamics"):
        mjw.step(m, d, dataclasses.replace(out, M=d.M))
      with self.assertRaisesRegex(ValueError, "distinct cvel"):
        mjw.step(m, d, dataclasses.replace(out, cvel=d.cvel))
      with self.assertRaisesRegex(ValueError, "distinct force"):
        mjw.step(m, d, dataclasses.replace(out, efc=dataclasses.replace(out.efc, force=d.efc.force)))
    self.assertEmpty(tape.launches)
    self.assertEmpty(tape.gradients)
    self.assertIs(d.qvel.grad, existing)
    np.testing.assert_array_equal(existing.numpy(), 0.25)
    np.testing.assert_array_equal(d.qpos.numpy(), 1.0)
    np.testing.assert_array_equal(d.time.numpy(), 0.0)
    np.testing.assert_array_equal(out.time.numpy(), 0.0)

  @parameterized.parameters(1, 2)
  def test_disjoint_state_views(self, nworld):
    """Interleaved input and output columns have distinct elements."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".01" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint type="slide"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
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
        <worldbody>
          <body>
            <joint name="j" type="slide"/>
            <geom size=".1" mass="2"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="j" gear="2"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    a, b = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2)]
    d.qpos.assign(np.arange(nworld, dtype=np.float32)[:, None])
    d.ctrl.fill_(0.25)
    with wp.Tape() as tape:
      mjw.step(m, d, a)
      mjw.step(m, d, b)
    self.assertLen(tape.launches, 2)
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

  def test_cross_step_buffer_reuse(self):
    """Reject reusing or overlapping earlier recorded states on the same tape."""
    mjm, _, m, d0 = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".01"/>
        <worldbody>
          <body>
            <joint name="j" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 .2 0 0" size=".02"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="j"/>
        </actuator>
      </mujoco>
      """,
      nworld=2,
      nconmax=0,
      njmax=0,
    )
    d1, d2, d3 = [mjw.make_data(mjm, nworld=2, nconmax=0, njmax=0) for _ in range(3)]
    storage = wp.full((4, 1), 0.3, dtype=float)
    d0.qpos = storage[2:4]
    d0.qvel.fill_(0.2)
    initial_qpos = d0.qpos.numpy().copy()

    # A failed step does not protect its buffers on the same tape.
    m.body_mass.requires_grad = True
    with wp.Tape() as tape:
      with self.assertRaises(NotImplementedError):
        mjw.step(m, d0, d1)
      self.assertEmpty(tape.launches)
      m.body_mass.requires_grad = False

      mjw.step(m, d0, d1)
      d1_qpos = d1.qpos.numpy().copy()
      # Ping-pong, output reuse, strided overlap, and overwriting an earlier ctrl all fail.
      for src, dst in (
        (d1, d0),
        (d2, d1),
        (d1, dataclasses.replace(d2, qpos=storage[::2])),
        (d1, dataclasses.replace(d2, ctrl=d0.ctrl)),
      ):
        with self.assertRaisesRegex(ValueError, "preserve earlier states"):
          mjw.step(m, src, dst)
      self.assertLen(tape.launches, 1)
      np.testing.assert_array_equal(d0.qpos.numpy(), initial_qpos)
      np.testing.assert_array_equal(d1.qpos.numpy(), d1_qpos)

      # Distinct output succeeds; aliasing an earlier intermediate buffer fails.
      mjw.step(m, d1, d2)
      with self.assertRaisesRegex(ValueError, "preserve earlier states"):
        mjw.step(m, d2, dataclasses.replace(d3, cvel=d1.cvel))
      self.assertLen(tape.launches, 2)

    # Resetting the tape allows reusing the same buffers, and a held ctrl may be shared.
    tape.reset()
    held = dataclasses.replace(d2, ctrl=d0.ctrl)
    mid = dataclasses.replace(d1, ctrl=d0.ctrl)
    with tape:
      mjw.step(m, d0, mid)
      mjw.fwd_kinematics(m, mid)
      mjw.step(m, mid, held)
    self.assertLen(tape.launches, 3)

    # Overwriting a state recorded by an earlier fwd_kinematics also fails.
    with wp.Tape():
      mjw.fwd_kinematics(m, d0)
      with self.assertRaisesRegex(ValueError, "preserve earlier states"):
        mjw.step(m, d1, d0)

  @parameterized.parameters(1, 2)
  def test_control_callback_shared_ctrl(self, nworld):
    """Reject a shared ctrl buffer when a control callback can write through d_out."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="j" type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="j"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    ctrl = np.array([[0.25], [-0.5]], dtype=np.float32)[:nworld]
    d.ctrl.assign(ctrl)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    held = dataclasses.replace(out, ctrl=d.ctrl)
    # Shared read-only ctrl is allowed without a control callback.
    mjw.step(m, d, held)
    np.testing.assert_array_equal(d.ctrl.numpy(), ctrl)
    m.callback.control = lambda _, data: data.ctrl.fill_(0.875)
    out.time.fill_(-1.0)
    with self.assertRaisesRegex(ValueError, "distinct ctrl"):
      mjw.step(m, d, held)
    np.testing.assert_array_equal(d.ctrl.numpy(), ctrl)
    np.testing.assert_array_equal(out.time.numpy(), -1.0)
    # Independent ctrl lets the callback update only the output.
    out.ctrl.fill_(wp.inf)
    mjw.step(m, d, out)
    np.testing.assert_array_equal(d.ctrl.numpy(), ctrl)
    np.testing.assert_array_equal(out.ctrl.numpy(), 0.875)

  @parameterized.parameters(1, 2)
  def test_fixed_geom_after_pose_refresh(self, nworld):
    """Step backward uses the fixed geom pose of d_out rather than d."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" timestep=".01"/>
        <worldbody>
          <geom type="plane" size="1 1 .1" condim="1"/>
          <body pos="0 0 .09">
            <joint type="slide"/>
            <geom size=".1" condim="1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=2,
      njmax=4,
    )
    # Tilt the static floor only on d; forward executes on out with the flat floor.
    quat = d.geom_xquat.numpy().copy()
    quat[:, 0] = (np.cos(np.pi / 6), 0.0, np.sin(np.pi / 6), 0.0)
    d.geom_xquat.assign(quat)
    height = np.array([[0.0], [0.04]], dtype=np.float32)[:nworld]
    d.qpos.assign(height)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=2, njmax=4)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
      mjw.fwd_kinematics(m, out)
    tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})

    def velocity(q):
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[0] = q
      mujoco.mj_step(mjm, mjd)
      return mjd.qvel[0]

    expected = [(velocity(q + 1e-6) - velocity(q - 1e-6)) / 2e-6 for q in height[:, 0].astype(float)]
    np.testing.assert_allclose(d.qpos.grad.numpy()[:, 0], expected, rtol=1e-4, atol=1e-4)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

  @parameterized.parameters("contact", "constraint", "gravity")
  def test_disable_flags(self, mode):
    """Step backward respects disabled contacts, constraints, and gravity."""
    flag = {
      "contact": mjw.DisableBit.CONTACT,
      "constraint": mjw.DisableBit.CONSTRAINT,
      "gravity": mjw.DisableBit.GRAVITY,
    }[mode]
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".01"/>
        <worldbody>
          <geom type="plane" size="2 2 .1"/>
          <body pos="0 0 .09">
            <joint type="slide" limited="true" range="-.05 .1" stiffness="2" damping=".3"/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
      nconmax=4,
      njmax=8,
    )
    m.opt.disableflags |= int(flag)
    mjm.opt.disableflags = int(m.opt.disableflags)
    if mode == "constraint":
      self.assertIsNone(forward_bwd._create_backward_context(m, d).solver_ctx)
    d.qpos.assign(np.array([[-0.06], [0.02]], dtype=np.float32))
    d.qvel.assign(np.array([[-0.2], [0.3]], dtype=np.float32))
    out = mjw.make_data(mjm, nworld=2, nconmax=4, njmax=8)
    seed = np.array([[1.0], [-0.5]], dtype=np.float32)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    if mode in ("contact", "constraint"):
      with mock.patch.object(collision_primitive_bwd, "contact_qpos_vjp", side_effect=AssertionError("contact backward ran")):
        tape.backward(grads={out.qvel: wp.array(seed)})
    else:
      tape.backward(grads={out.qvel: wp.array(seed)})
    qpos, qvel = d.qpos.numpy(), d.qvel.numpy()
    for w in range(2):
      for is_vel, actual in ((False, d.qpos.grad.numpy()[w, 0]), (True, d.qvel.grad.numpy()[w, 0])):
        vals = []
        for sign in (-1, 1):
          mujoco.mj_resetData(mjm, mjd)
          mjd.qpos[0], mjd.qvel[0] = qpos[w, 0], qvel[w, 0]
          if is_vel:
            mjd.qvel[0] += sign * 1e-6
          else:
            mjd.qpos[0] += sign * 1e-6
          mujoco.mj_step(mjm, mjd)
          vals.append(seed[w, 0] * mjd.qvel[0])
        np.testing.assert_allclose(actual, (vals[1] - vals[0]) / 2e-6, rtol=1e-4, atol=1e-4)

  def test_empty_model(self):
    """Empty (nv=0, nq=0, ngeom=0) models differentiate without error."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody/>
      </mujoco>
      """,
      nworld=2,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nworld=2, nconmax=0, njmax=0)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward()

  def test_sparse_islands(self):
    """Sparse island-ordered models with mixed constrained and free worlds match FD."""
    nv = island.MIN_NV + 2
    nconmax, njmax = nv * 2, nv * 6
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".01" jacobian="sparse"/>
        <worldbody>
          <geom type="plane" size="20 20 .1"/>
          <replicate count="{nv}" offset=".3 0 0">
            <body pos="0 0 .095">
              <joint type="slide" damping=".2"/>
              <geom size=".1"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
      nconmax=nconmax,
      njmax=njmax,
    )
    qpos = np.zeros((2, m.nq), dtype=np.float32)
    qpos[1] = 1.0  # world 1 is above the plane (nefc == 0)
    d.qpos.assign(qpos)
    d.qvel.fill_(-0.2)
    out = mjw.make_data(mjm, nworld=2, nconmax=nconmax, njmax=njmax)
    seed = np.linspace(-0.5, 0.7, m.nv, dtype=np.float32)[None] * np.array([[1.0], [-1.5]], dtype=np.float32)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qvel: wp.array(seed)})
    self.assertTrue(m.is_sparse)
    self.assertTrue(out.island_order)
    self.assertGreater(int(out.nefc.numpy()[0]), 0)
    self.assertEqual(int(out.nefc.numpy()[1]), 0)
    for w in range(2):
      for dof in (0, nv // 2, nv - 1):
        vals = []
        for sign in (-1, 1):
          mujoco.mj_resetData(mjm, mjd)
          mjd.qpos[:], mjd.qvel[:] = qpos[w], -0.2
          mjd.qpos[dof] += sign * 1e-6
          mujoco.mj_step(mjm, mjd)
          vals.append(seed[w] @ mjd.qvel)
        np.testing.assert_allclose(d.qpos.grad.numpy()[w, dof], (vals[1] - vals[0]) / 2e-6, rtol=2e-4, atol=2e-4)


class ContextTest(parameterized.TestCase):
  def test_docstring_order(self):
    """Tests that docstring attribute order matches BackwardContext field order."""
    attributes = BackwardContext.__doc__.split("Attributes:")[1].splitlines()
    names = [line.strip().split(":")[0] for line in attributes if ":" in line]
    self.assertListEqual(names, [field.name for field in dataclasses.fields(BackwardContext)])

  @parameterized.parameters(1, 2)
  def test_create_backward_context(self, nworld):
    """Inline BackwardContext allocates expected cross-stage shapes with requires_grad=False."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .09">
            <joint type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=4,
      njmax=16,
    )
    bc = forward_bwd._create_backward_context(m, d)
    self.assertIsInstance(bc, BackwardContext)
    self.assertIsNotNone(bc.solver_ctx)
    self.assertIs(bc.lam, bc.solver_ctx.search)

    sizes = {**vars(m), **vars(d), "qld_total": d.qLD.shape[1]}
    for f in dataclasses.fields(bc):
      value = vars(bc)[f.name]
      if isinstance(value, wp.array):
        self.assertTrue(warp_util.is_array_spec(f.type), f.name)
        shape = tuple(actual if dim == "*" else sizes[dim] for actual, dim in zip(value.shape, f.type.shape, strict=True))
        self.assertEqual(value.shape, shape, f.name)
        self.assertEqual(value.dtype, f.type.dtype, f.name)
        self.assertFalse(value.requires_grad, f.name)

  @parameterized.parameters(1, 2)
  def test_retained_geometry_replay(self, nworld):
    """Replay preserves static geom poses that ordinary kinematics deliberately skips."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="2 2 .1" pos=".2 -.1 .03" euler="13 -7 23"/>
          <body pos="1 .2 .4" euler="11 19 -17">
            <geom type="box" size=".1 .2 .3"/>
          </body>
          <body pos="0 0 1">
            <freejoint/>
            <geom size=".15"/>
          </body>
          <body mocap="true" pos="-1 0 .2" euler="2 7 11">
            <geom type="box" size=".1 .2 .3"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=4,
      njmax=16,
    )
    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      position = qpos[1].astype(float)
      mujoco.mj_integratePos(mjm, position, np.linspace(-0.3, 0.4, m.nv), 0.1)
      qpos[1] = position
    d.qpos.assign(qpos)
    smooth.kinematics(m, d)
    original_pos, original_quat = d.geom_xpos.numpy().copy(), d.geom_xquat.numpy().copy()
    d.qpos.requires_grad = True
    grad = d.qpos.grad
    grad.fill_(0.25)

    def allocate():
      bc = forward_bwd._create_backward_context(m, d)
      return bc, forward_bwd._replay_kinematics(m, solver_bwd.solver_data(d, bc))

    bc, replay = allocate()
    if d.qpos.device.is_cuda:
      with wp.ScopedCapture() as capture:
        bc, replay = allocate()
      wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(bc.adj_qvel.numpy(), 0.0)
    self.assertIs(replay.M, d.M)
    self.assertIs(replay.efc.J, d.efc.J)
    self.assertIsNot(replay.efc.force, d.efc.force)
    self.assertIsNot(replay.efc.state, d.efc.state)
    self.assertIsNot(replay.geom_xpos, d.geom_xpos)
    self.assertIs(d.qpos.grad, grad)
    np.testing.assert_array_equal(d.qpos.numpy(), qpos)
    np.testing.assert_array_equal(grad.numpy(), 0.25)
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
