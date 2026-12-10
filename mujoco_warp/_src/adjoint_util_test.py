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

"""Tests for numerical gradient rules used by analytic adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import adjoint_util
from mujoco_warp._src import diff
from mujoco_warp._src import math


@wp.kernel(enable_backward=False)
def _native_sqrt_half(
  # In:
  x: wp.array[wp.float16],
  # Out:
  y_out: wp.array[wp.float16],
):
  i = wp.tid()
  y_out[i] = wp.sqrt(x[i])


@wp.kernel(enable_backward=True)
def _integrate_quat(
  # In:
  rotation: wp.array[wp.quat],
  velocity: wp.array[wp.vec3],
  timestep: float,
  # Out:
  rotation_out: wp.array[wp.quat],
):
  i = wp.tid()
  rotation_out[i] = math.quat_integrate(rotation[i], velocity[i], timestep)


@wp.kernel(enable_backward=True)
def _quat_to_vel(
  # In:
  rotation: wp.array[wp.quat],
  # Out:
  velocity_out: wp.array[wp.vec3],
):
  i = wp.tid()
  velocity_out[i] = math.quat_to_vel(rotation[i])


class AdjointUtilTest(parameterized.TestCase):
  """Singular forward values retain finite, useful adjoints."""

  def setUp(self):
    super().setUp()
    saved_rules = diff.RULES.copy()
    self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

  @parameterized.parameters(1, 2)
  def test_clone_nograd(self, nworld):
    """Cloned arrays, including nested fields, own storage without gradient buffers."""
    _, _, _, d = test_data.fixture(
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
      nworld=nworld,
      nconmax=2,
      njmax=4,
    )
    fields = ("qpos", "efc.pos", "contact.pos")
    originals = {}
    for name in fields:
      source = diff.get(d, name)
      values = np.arange(source.numpy().size, dtype=np.float32).reshape(source.numpy().shape) + 1.0
      source.assign(values)
      source.requires_grad = True
      source.grad.fill_(0.25)
      originals[name] = values

    cloned = adjoint_util.clone_nograd(d)
    self.assertEqual(cloned.nworld, nworld)
    self.assertIsNot(cloned.efc, d.efc)
    self.assertIsNot(cloned.contact, d.contact)
    self.assertEqual(cloned.act.shape, d.act.shape)
    self.assertFalse(cloned.act.requires_grad)
    for name in fields:
      source, target = diff.get(d, name), diff.get(cloned, name)
      self.assertNotEqual(target.ptr, source.ptr)
      self.assertFalse(target.requires_grad)
      self.assertIsNone(target.grad)
      np.testing.assert_array_equal(target.numpy(), originals[name])
      target.fill_(wp.inf)
      np.testing.assert_array_equal(source.numpy(), originals[name])
      np.testing.assert_array_equal(source.grad.numpy(), 0.25)

  def test_context_preserves_warp_sqrt(self):
    """Initializing adjoints preserves Warp's native square-root overloads."""
    native_sqrt = wp.sqrt
    _, _, m, d = test_data.fixture(xml="<mujoco/>", nconmax=0, njmax=0)
    mjw.create_backward_context(m, d)
    self.assertIs(wp.sqrt, native_sqrt)
    x = wp.array([0.0, 1.0, 4.0], dtype=wp.float16)
    out = wp.full(3, wp.inf, dtype=wp.float16)
    wp.launch(_native_sqrt_half, dim=3, inputs=[x], outputs=[out])
    np.testing.assert_array_equal(out.numpy(), [0.0, 1.0, 2.0])

  def test_quaternion_gradient_at_rest(self):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco/>
      """,
      nconmax=0,
      njmax=0,
    )
    mjw.create_backward_context(m, d)
    rotation = wp.array([[1.0, 0.0, 0.0, 0.0]], dtype=wp.quat, requires_grad=True)
    velocity = wp.zeros(1, dtype=wp.vec3, requires_grad=True)
    out = wp.full(1, wp.quat(wp.inf), dtype=wp.quat, requires_grad=True)
    seed = np.array([[0.0, 0.3, -0.2, 0.4]], np.float32)
    with wp.Tape() as tape:
      wp.launch(_integrate_quat, dim=1, inputs=[rotation, velocity, 0.1], outputs=[out])
    tape.backward(grads={out: wp.array(seed, dtype=wp.quat)})
    np.testing.assert_allclose(out.numpy(), rotation.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rotation.grad.numpy(), seed, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(velocity.grad.numpy(), 0.05 * seed[:, 1:], rtol=1e-5, atol=1e-5)

  @parameterized.parameters((0.0, 1), (1e-4, 1), (0.8, -1), (3.5, 1))
  def test_quaternion_to_velocity(self, angle, sign):
    _, _, m, d = test_data.fixture(xml="<mujoco/>", nconmax=0, njmax=0)
    mjw.create_backward_context(m, d)
    axis = np.array([0.3, -0.4, 0.5])
    q = sign * np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis / np.linalg.norm(axis)].astype(np.float32)
    rotation = wp.array([q], dtype=wp.quat, requires_grad=True)
    out = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3, requires_grad=True)
    seed = np.array([[0.3, -0.2, 0.4]], np.float32)
    with wp.Tape() as tape:
      wp.launch(_quat_to_vel, dim=1, inputs=[rotation], outputs=[out])
    tape.backward(grads={out: wp.array(seed, dtype=wp.vec3)})
    native = np.zeros(3)
    mujoco.mju_quat2Vel(native, q.astype(float), 1.0)
    np.testing.assert_allclose(out.numpy()[0], native, rtol=1e-5, atol=1e-5)
    expected = np.zeros(4)
    for column in range(4):
      values = []
      for direction in (-1, 1):
        perturbed = q.astype(float)
        perturbed[column] += direction * 1e-6
        mujoco.mju_quat2Vel(native, perturbed, 1.0)
        values.append(seed[0] @ native)
      expected[column] = (values[1] - values[0]) / 2e-6
    np.testing.assert_allclose(rotation.grad.numpy()[0], expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
  wp.init()
  absltest.main()
