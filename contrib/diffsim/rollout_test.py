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
"""Tests for checkpointed demo rollouts."""

import _rollout
import bounce
import cloth
import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw


class RolloutTest(parameterized.TestCase):
  """Retained and checkpointed demo rollouts reuse the recorded operations."""

  def test_cloth_replay(self):
    """Repeated updates use the latest velocity in both eager and captured execution."""
    eager = cloth.optimize(size=3, steps=8, iterations=3, graph=False)
    self.assertLess(eager[-1], eager[0])
    if wp.get_device().is_cuda:
      captured = cloth.optimize(size=3, steps=8, iterations=3, graph=True)
      np.testing.assert_allclose(captured, eager, rtol=1e-5, atol=1e-6)

  @parameterized.product(nworld=(1, 2), capture=(False, True), warmstart=(False, True))
  def test_checkpoint_gradients(self, nworld, capture, warmstart):
    """Restore state across rollouts and truncate only at the requested boundaries."""
    if capture and not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture")
    args = bounce.BounceArgs(num_envs=nworld, horizon=4, viz="none", graph=capture)
    demo = bounce.Bounce(args)
    if not warmstart:
      demo.m.opt.disableflags |= mjw.DisableBit.WARMSTART
    demo.rollout = _rollout.Rollout(demo, demo.horizon)
    demo.rollout.prepare(capture)
    self.assertIsNone(demo.rollout.qpos.grad)
    self.assertIsNone(demo.rollout.qvel.grad)
    target = demo.mjm.geom_pos[demo.target_geom]

    for seed, window in ((1.0, None), (-0.5, 2), (0.25, None)):
      demo.args.tbptt = window
      velocities = demo.init_vel.numpy().reshape(nworld, 3).copy()
      velocities[:, 0] += 0.1
      demo.init_vel.assign(velocities.ravel())
      tape = wp.Tape()
      demo.forward(tape)
      out = demo.datas[1]
      out.solver_niter.fill_(-1)
      tape.backward(grads={demo.loss: wp.array([seed], dtype=float)})
      if warmstart:
        np.testing.assert_array_equal(out.solver_niter.numpy(), -1)
        np.testing.assert_array_equal(out.qacc.numpy(), demo.rollout.qacc_warmstart[1].numpy())
        self.assertIsNone(demo.rollout.efc_Ma.grad)
      else:
        self.assertTrue(np.all(out.solver_niter.numpy() >= 0))
      expected_loss = 0.0
      expected_grad = np.zeros_like(velocities)
      for world, velocity in enumerate(velocities):
        data = mujoco.MjData(demo.mjm)
        data.qvel[:3] = velocity
        mujoco.mj_step(demo.mjm, data, args.horizon)
        self.assertEqual(data.ncon, 0)
        delta = data.qpos[:3] - target
        expected_loss += np.dot(delta, delta) / nworld
        if window is None:
          expected_grad[world] = 2.0 * seed * data.time * delta / nworld
      np.testing.assert_allclose(demo.loss.numpy()[0], expected_loss, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(demo.init_vel.grad.numpy(), expected_grad.ravel(), rtol=1e-5, atol=1e-5)
      if nworld == 2 and window is None:
        self.assertFalse(np.allclose(*demo.init_vel.grad.numpy().reshape(nworld, 3)))
      tape.zero()


if __name__ == "__main__":
  wp.init()
  absltest.main()
