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
"""Tests for tendon adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data


class TendonTest(parameterized.TestCase):
  @parameterized.parameters(1, 2)
  def test_inside_cylinder(self, nworld):
    """An inside wrap of zero arc length has finite derivatives through the tangent points."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="cylinder" type="cylinder" size=".4 .6"/>
          <site name="inside" pos=".1 0 0"/>
          <body pos="1.2 -.36 .2"><joint type="slide" axis="1 0 0"/><geom size=".05"/><site name="start"/></body>
          <body pos=".92 .52 -.2"><joint type="slide" axis="0 1 0"/><geom size=".05"/><site name="end"/></body>
        </worldbody>
        <tendon>
          <spatial><site site="start"/><geom geom="cylinder" sidesite="inside"/><site site="end"/></spatial>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    qpos = np.array([[0.03, -0.04], [-0.11, 0.17]], np.float32)[:nworld]
    d.qpos.assign(qpos)
    d.ten_length.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.fwd_kinematics(m, d)
    tape.backward(grads={d.ten_length: wp.ones_like(d.ten_length)})
    actual = d.qpos.grad.numpy()
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_forward(mjm, mjd)
      self.assertGreater(mjd.ten_wrapnum[0], 2)
      np.testing.assert_allclose(d.ten_length.numpy()[w], mjd.ten_length, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(actual[w], mjd.ten_J.ravel(), rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))


if __name__ == "__main__":
  wp.init()
  absltest.main()
