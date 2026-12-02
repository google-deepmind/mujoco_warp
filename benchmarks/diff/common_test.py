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

"""Tests for rollout checks and adjoint timings."""

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data

from . import common


def _slider(nworld):
  mjm, _, m, d = test_data.fixture(
    xml="""
    <mujoco>
      <option timestep=".01" gravity="0 0 0"/>
      <worldbody>
        <body mocap="true" pos=".2 .3 .4"/>
        <body>
          <joint name="slide" type="slide" stiffness="3" damping=".2"/>
          <geom size=".1" mass="1" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
      <actuator>
        <general joint="slide" dyntype="filterexact" dynprm=".05" actearly="true" gainprm="2"/>
      </actuator>
    </mujoco>
    """,
    nworld=nworld,
    nconmax=0,
    njmax=0,
  )
  d.qpos.assign(np.array([[0.1], [-0.2]], np.float32)[:nworld])
  d.qvel.assign(np.array([[0.3], [-0.4]], np.float32)[:nworld])
  d.act.assign(np.array([[-0.2], [0.1]], np.float32)[:nworld])
  d.qfrc_applied.assign(np.array([[0.8], [0.5]], np.float32)[:nworld])
  return mjm, m, d


class DiffBenchmarkTest(parameterized.TestCase):
  """Check the gradient diagnostics and timing windows against a stateful slider."""

  @parameterized.product(nworld=(1, 2), backend=("warp", "mujoco"))
  def test_rollout(self, nworld, backend):
    """Check stateful dynamics and independent controls in the selected reference worlds."""
    mjm, m, d = _slider(nworld)
    initial = common.integration_state(mjm, m, d)
    controls = np.array([[[0.3], [-0.1]], [[-0.4], [0.7]], [[0.5], [0.2]]], np.float32)[:, :nworld]
    for ctrl in controls:
      d.ctrl.assign(ctrl)
      mjw.step(m, d)
    terminal = d.qvel.numpy().copy()
    if nworld == 2:
      self.assertFalse(np.allclose(*terminal))

    world = nworld - 1
    metrics = common.check_gradients(mjm, m, d, initial, controls, backend, world_id=world)
    np.testing.assert_array_equal(d.qvel.numpy(), terminal)
    self.assertEqual(metrics["diff.replay.passed"], 1)
    self.assertEqual(metrics["diff.rollout_steps"], len(controls))
    if backend == "mujoco":
      self.assertLess(metrics["diff.forward_error"], 1e-5)
    for field in ("qpos", "qvel", "act", "ctrl"):
      self.assertEqual(metrics[f"diff.{field}.checks"], 2 * (nworld if backend == "warp" else 1))
      self.assertEqual(metrics[f"diff.{field}.failed"], 0)
      self.assertEqual(metrics[f"diff.world{world}.{field}.checks"], 2)
      self.assertEqual(metrics[f"diff.world{world}.{field}.worst_world"], world)
      self.assertNotEqual(metrics[f"diff.world{world}.{field}.worst_adjoint"], 0.0)

  def test_replay_mismatch(self):
    """A changed terminal state fails replay even when local gradients agree."""
    mjm, m, d = _slider(1)
    initial = common.integration_state(mjm, m, d)
    controls = np.zeros((1, 1, 1), np.float32)
    d.qvel.fill_(10.0)
    metrics = common.check_gradients(mjm, m, d, initial, controls, "warp")
    self.assertEqual(metrics["diff.replay.passed"], 0)
    self.assertGreater(metrics["diff.replay.max_error"], 1.0)

  def test_timings(self):
    """Time repeated windows without requesting gradients for fixed mocap poses."""
    mjm, m, d = _slider(2)
    initial = d.qpos.numpy().copy()
    metrics = common.benchmark_adjoints(mjm, m, d, steps=2, samples=2)
    np.testing.assert_array_equal(d.qpos.numpy(), initial)
    self.assertIsNone(d.mocap_pos.grad)
    self.assertEqual(metrics["diff.passed"], 1)
    self.assertEqual(metrics["diff.converged_worlds"], d.nworld)
    self.assertEqual(metrics["diff.overflow"], 0)
    for name in ("step", "step.forward", "step.backward", "backward_forward_ratio"):
      self.assertGreater(metrics[f"diff.{name}"], 0.0)
    self.assertAlmostEqual(metrics["diff.steps_per_second"] * metrics["diff.run_time"], 2 * d.nworld)


if __name__ == "__main__":
  wp.init()
  absltest.main()
