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


class ForwardAdjointTest(parameterized.TestCase):
  """Damped integration preserves local control authority and saturation."""

  def setUp(self):
    super().setUp()
    self.addCleanup(diff.RULES.update, diff.RULES.copy())
    self.addCleanup(setattr, wp, "sqrt", wp.sqrt)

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
