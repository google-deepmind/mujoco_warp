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
from mujoco_warp._src import adjoint
from mujoco_warp._src import diff


class ForwardAdjointTest(parameterized.TestCase):
  """Damped integration preserves local control authority and saturation."""

  def setUp(self):
    super().setUp()
    self.addCleanup(diff.RULES.update, diff.RULES.copy())
    self.addCleanup(setattr, wp, "sqrt", wp.sqrt)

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
    bc = mjw.create_backward_context(m, d)
    with wp.Tape() as tape:
      for source, target in zip(states, states[1:]):
        mjw.step(m, source, target, bc=bc)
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
    replay = adjoint.step_backward_scratch(m, d, states[1], bc)
    self.assertFalse(np.allclose(states[1].act.numpy(), activation))
    np.testing.assert_array_equal(replay.act.numpy(), activation)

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
    bc = mjw.create_backward_context(m, d)
    with wp.Tape() as tape:
      mjw.step(m, d, out, bc=bc)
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
