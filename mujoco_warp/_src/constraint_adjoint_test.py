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

"""Tests for contact and joint-constraint adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import diff


class ConstraintAdjointTest(parameterized.TestCase):
  """Converged constraint derivatives agree with native finite differences."""

  def setUp(self):
    super().setUp()
    saved_rules = diff.RULES.copy()
    self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))
    self.addCleanup(setattr, wp, "sqrt", wp.sqrt)

  def _check_gradient(self, mjm, m, d, field):
    out = mjw.make_data(mjm, nworld=d.nworld, naconmax=d.naconmax, njmax=d.njmax)
    out.qvel.fill_(wp.inf)
    seed = np.linspace(0.2, 0.8, m.nv, dtype=np.float32)[None] * np.arange(1, d.nworld + 1, dtype=np.float32)[:, None]
    bc = mjw.create_backward_context(m, d)
    with wp.Tape() as tape:
      mjw.step(m, d, out, bc=bc)
    forces, states = out.efc.force.numpy().copy(), out.efc.state.numpy().copy()
    grads = {out.qvel: wp.array(seed)}

    def backward():
      tape.zero()
      tape.backward(grads=grads)

    backward()
    if wp.get_device().is_cuda:
      with wp.ScopedCapture() as capture:
        backward()
      wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(out.efc.force.numpy(), forces)
    np.testing.assert_array_equal(out.efc.state.numpy(), states)
    actual = getattr(d, field).grad.numpy()
    qpos, qvel = d.qpos.numpy(), d.qvel.numpy()
    expected = np.zeros_like(actual)
    for world in range(d.nworld):
      native = mujoco.MjData(mjm)
      native.qpos[:], native.qvel[:] = qpos[world], qvel[world]
      mujoco.mj_step(mjm, native)
      np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
      for column in range(actual.shape[1]):
        values = []
        for sign in (-1, 1):
          mujoco.mj_resetData(mjm, native)
          native.qpos[:], native.qvel[:] = qpos[world], qvel[world]
          getattr(native, field)[column] += sign * 1e-6
          mujoco.mj_step(mjm, native)
          values.append(seed[world] @ native.qvel)
        expected[world, column] = (values[1] - values[0]) / 2e-6
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    if d.nworld == 2:
      self.assertFalse(np.allclose(*actual))
      self.assertFalse(np.allclose(*out.qvel.numpy()))

  @parameterized.product(
    nworld=(1, 2), integrator=("Euler", "implicitfast"), cone=("pyramidal", "elliptic"), jacobian=("dense", "sparse")
  )
  def test_contact_velocity(self, nworld, integrator, cone, jacobian):
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".005" solver="Newton" integrator="{integrator}" cone="{cone}" jacobian="{jacobian}"
                iterations="100" tolerance="1e-12"/>
        <worldbody>
          <geom type="plane" size="1 1 .1" friction=".6"/>
          <body pos="0 0 .19">
            <freejoint/>
            <geom type="sphere" size=".2" mass="1" friction=".6"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=2,
      njmax=8,
    )
    d.qvel.assign(np.array([[0.6, 0.2, -0.3, 0.1, 0.2, 0.3], [-0.4, 0.3, -0.2, -0.2, 0.1, -0.1]], np.float32)[:nworld])
    self._check_gradient(mjm, m, d, "qvel")

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), unsupported_collision=(False, True))
  def test_joint_equality(self, nworld, integrator, unsupported_collision):
    collision = 'contype="1" conaffinity="1"' if unsupported_collision else 'contype="0" conaffinity="0"'
    first_geom, second_geom = ("capsule", "cylinder") if unsupported_collision else ("sphere", "sphere")
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".005" solver="Newton" integrator="{integrator}" gravity="0 0 0"
                iterations="100" tolerance="1e-12"/>
        <worldbody>
          <body>
            <joint name="j0" type="slide"/>
            <geom type="{first_geom}" size=".1 .2" mass="1" {collision}/>
          </body>
          <body pos="1 0 0">
            <joint name="j1" type="slide"/>
            <geom type="{second_geom}" size=".1 .2" mass="1.4" {collision}/>
          </body>
        </worldbody>
        <equality>
          <joint joint1="j0" joint2="j1" polycoef="0 .8 .2 0 0"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=2,
    )
    d.qpos.assign(np.array([[0.2, -0.1], [-0.1, 0.3]], np.float32)[:nworld])
    d.qvel.assign(np.array([[0.3, -0.2], [-0.4, 0.2]], np.float32)[:nworld])
    # Unsupported contact pairs cannot participate when contact capacity is zero.
    self.assertEqual(d.naconmax, 0)
    self.assertGreater(d.njmax, 0)
    self._check_gradient(mjm, m, d, "qpos")


if __name__ == "__main__":
  wp.init()
  absltest.main()
