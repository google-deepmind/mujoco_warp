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

import _demo
import _rollout
import bounce
import cloth
import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw


@wp.kernel
def _site_cost(
  # In:
  before: wp.array2d[wp.vec3],
  after: wp.array2d[wp.vec3],
  # Out:
  loss_out: wp.array2d[float],
):
  w = wp.tid()
  loss_out[w, 0] += before[w, 0][0] + 0.5 * after[w, 0][0]


class _Rotor(_demo.Demo):
  """A rotating site observed on both sides of each step, as in the Go1 foot cost."""

  def prepare_step(self, d):
    mjw.fwd_kinematics(self.m, d)

  def step_loss(self, d, d_out):
    mjw.fwd_kinematics(self.m, d_out)
    wp.launch(_site_cost, d.nworld, inputs=[d.site_xpos, d_out.site_xpos], outputs=[self.loss_terms])


class RolloutTest(parameterized.TestCase):
  """Retained and checkpointed demo rollouts reuse the recorded operations."""

  @parameterized.product(nworld=(1, 2), capture=(False, True))
  def test_checkpoint_site_gradients(self, nworld, capture):
    """Every restored input pose contributes its own Jacobian to the rollout gradient."""
    if capture and not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture")
    args = _demo.Args(num_envs=nworld, sim_dt=0.02, viz="none", graph=capture)
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option gravity="0 0 0"/>
      <worldbody><body><joint axis="0 0 1"/><geom size=".1" mass="1"/><site pos="1 0 0"/></body></worldbody>
    </mujoco>
    """)
    demo = _Rotor(args, model, horizon=5)
    demo.init_qpos = np.array([[0.2], [-0.4]], np.float32)[:nworld]
    demo.qvel0 = np.array([[2.0], [-3.0]], np.float32)[:nworld]
    demo.rollout = _rollout.Rollout(demo, demo.horizon)
    demo.rollout.prepare(capture)
    for offset in (0.0, 0.3):
      demo.init_qpos += offset
      tape = wp.Tape()
      demo.forward(tape)
      tape.backward(grads={demo.loss: wp.ones_like(demo.loss)})
      time = args.sim_dt * np.arange(demo.horizon + 1)
      angles = demo.init_qpos + demo.qvel0 * time
      for name, weight in (("qpos", 1.0), ("qvel", time)):
        derivative = -np.sin(angles) * weight
        expected = np.sum(derivative[:, :-1] + 0.5 * derivative[:, 1:], axis=1)
        np.testing.assert_allclose(demo.rollout.state_grads[name].numpy()[:, 0], expected, rtol=1e-5, atol=1e-6)
      tape.zero()

  @parameterized.product(nworld=(1, 2), capture=(False, True))
  def test_checkpoint_activation(self, nworld, capture):
    """Activation gradients cross checkpoint boundaries until the requested truncation."""
    if capture and not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture")
    args = _demo.Args(num_envs=nworld, sim_dt=0.02, viz="none", graph=capture)
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option gravity="0 0 0"/>
      <worldbody>
        <body><joint name="j"/><geom size=".1" mass="1"/><site pos="1 0 0"/></body>
      </worldbody>
      <actuator><general joint="j" dyntype="filter" dynprm=".05"/></actuator>
    </mujoco>
    """)
    demo = _Rotor(args, model, horizon=4)
    demo.init_qpos = np.array([[0.2], [-0.4]], np.float32)[:nworld]
    demo.qvel0 = np.array([[2.0], [-3.0]], np.float32)[:nworld]
    demo.rollout = _rollout.Rollout(demo, demo.horizon)
    demo.rollout.prepare(capture)

    def loss(world, activation, steps):
      data = mujoco.MjData(model)
      data.qpos[:] = demo.init_qpos[world]
      data.qvel[:] = demo.qvel0[world]
      data.act[0] = activation
      value = 0.0
      for _ in range(steps):
        value += np.cos(data.qpos[0])
        mujoco.mj_step(model, data)
        value += 0.5 * np.cos(data.qpos[0])
      return value

    for window in (None, 2):
      demo.args.tbptt = window
      tape = wp.Tape()
      demo.forward(tape)
      tape.backward(loss=demo.loss)
      steps = window or demo.horizon
      expected = [(loss(w, 1e-6, steps) - loss(w, -1e-6, steps)) / 2e-6 for w in range(nworld)]
      actual = demo.datas[0].act.grad.numpy()[:, 0]
      np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
      if nworld == 2:
        self.assertNotAlmostEqual(*actual)
      tape.zero()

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
