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

"""Tests for smooth dynamics adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import diff
from mujoco_warp._src import smooth_adjoint


class SmoothAdjointTest(parameterized.TestCase):
  """Position and velocity VJPs include gravity and Coriolis forces."""

  def setUp(self):
    super().setUp()
    saved_rules = diff.RULES.copy()
    self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))
    self.addCleanup(setattr, wp, "sqrt", wp.sqrt)

  @parameterized.parameters(1, 2)
  def test_rne(self, nworld):
    """Check derivatives of the RNE force residual at fixed acceleration."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body pos="0 0 1">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 .3 0 0" size=".04" mass="1" contype="0" conaffinity="0"/>
            <body pos=".3 0 0">
              <joint axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 .2 0 .1" size=".03" mass=".7" contype="0" conaffinity="0"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    qpos = np.array([[0.3, -0.4], [-0.2, 0.5]], np.float32)[:nworld]
    qvel = np.array([[0.7, -0.5], [-0.4, 0.6]], np.float32)[:nworld]
    qacc = np.array([[0.4, -0.8], [-0.6, 0.3]], np.float32)[:nworld]
    seed = np.array([[0.7, -0.3], [-0.2, 0.8]], np.float32)[:nworld]
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    mjw.forward(m, d)
    d.qacc.assign(qacc)
    bc = mjw.create_backward_context(m, d)
    position_bar = wp.full_like(d.qpos, 0.25)
    velocity_bar = wp.full_like(d.qvel, -0.125)
    smooth_adjoint.rne_backward(m, d, wp.array(seed), None, None, position_bar, velocity_bar, bc)
    for field, actual in (("qpos", position_bar.numpy() - 0.25), ("qvel", velocity_bar.numpy() + 0.125)):
      expected = np.zeros_like(actual)
      for world in range(nworld):
        native = mujoco.MjData(mjm)
        for column in range(m.nv):
          values = []
          for sign in (-1, 1):
            native.qpos[:], native.qvel[:], native.qacc[:] = qpos[world], qvel[world], qacc[world]
            getattr(native, field)[column] += sign * 1e-6
            mujoco.mj_kinematics(mjm, native)
            mujoco.mj_comPos(mjm, native)
            mujoco.mj_comVel(mjm, native)
            force = np.zeros(m.nv)
            mujoco.mj_rne(mjm, native, 1, force)
            values.append(seed[world] @ force)
          expected[world, column] = (values[1] - values[0]) / 2e-6
      self.assertGreater(np.linalg.norm(expected), 1e-4)
      np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
      if nworld == 2:
        self.assertFalse(np.allclose(*actual))


if __name__ == "__main__":
  wp.init()
  absltest.main()
