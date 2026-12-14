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
"""Tests for flex contact adjoints."""

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data


class FlexContactTest(parameterized.TestCase):
  @parameterized.product(
    nworld=(1, 2),
    triangle=(
      ".16 .12 .04  -.115 .01 -.03  .19 .01 .11",  # Clipped box face.
      ".05 .04 .20  -.18 -.16 .05  .12 .07 -.09",  # Triangle normal.
      ".02 -.16 -.01  .04 .08 .11  -.04 .16 -.04",  # Intersecting edges.
      ".06 .15 -.16  -.17 .12 -.22  .12 .17 -.07",  # Separated edges.
    ),
  )
  def test_box_triangle(self, nworld, triangle):
    """Differentiate a step with a rounded triangle clipped against a box."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".001" iterations="80" tolerance="1e-10" gravity="0 0 0"/>
        <worldbody>
          <geom type="box" size=".1 .13 .12"/>
          <flexcomp name="sheet" type="direct" dim="2" point="{triangle}" element="0 1 2" radius=".025" mass=".9">
            <contact selfcollide="none"/>
            <elasticity young="100" damping=".001"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=16,
      njmax=64,
    )
    m.opt.tolerance.fill_(1e-10)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=16, njmax=64)
    rng = np.random.default_rng(105)
    qpos = rng.normal(0, 0.0003, size=d.qpos.shape).astype(np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(rng.normal(0, 0.02, size=d.qvel.shape).astype(np.float32))
    seed = rng.normal(size=d.qvel.shape).astype(np.float32)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    rows = out.nefc.numpy().copy()
    self.assertTrue(np.all(rows > 0))
    tape.backward(grads={out.qvel: wp.array(seed)})
    gradient = d.qpos.grad.numpy()
    if nworld == 2:
      self.assertFalse(np.allclose(*gradient))

    # The Warp and CPU collision routines can select different manifolds.
    # Perturb the vertices on the same branch of the Warp forward pass.
    reference = np.empty_like(gradient)
    for i, delta in enumerate(np.eye(m.nq, dtype=np.float32) * 2e-4):
      values = []
      for position in (qpos - delta, qpos + delta):
        d.qpos.assign(position)
        mjw.step(m, d, out)
        np.testing.assert_array_equal(out.nefc.numpy(), rows)
        values.append(np.sum(seed * out.qvel.numpy().astype(float), axis=1))
      reference[:, i] = (values[1] - values[0]) / (2 * delta[i])
    for actual, expected in zip(gradient, reference):
      self.assertLess(np.linalg.norm(actual - expected), 2e-3 * np.linalg.norm(expected) + 1e-4)


if __name__ == "__main__":
  wp.init()
  absltest.main()
