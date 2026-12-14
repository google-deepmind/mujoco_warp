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
"""Tests for backward workspace allocation and reuse."""

import dataclasses
import weakref

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import diff
from mujoco_warp._src.backward.types import BackwardContext
from mujoco_warp._src.backward.types import ModelInfo
from mujoco_warp._src.backward.types import SavedIntegration
from mujoco_warp._src.backward.types import SavedKinematics
from mujoco_warp._src.backward.types import SavedStep


class ContextTest(parameterized.TestCase):
  @parameterized.parameters(ModelInfo, BackwardContext, SavedIntegration, SavedStep, SavedKinematics)
  def test_docstring_order(self, mjw_class):
    """Tests that docstring attribute order matches class attribute order."""
    attributes = mjw_class.__doc__.split("Attributes:")[1].splitlines()
    names = [line.strip().split(":")[0] for line in attributes if ":" in line]
    self.assertListEqual(names, [field.name for field in dataclasses.fields(mjw_class)])

  @parameterized.parameters(1, 2)
  def test_saved_step_arrays(self, nworld):
    """The backward view shares the input and output arrays without copying."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .2"><joint name="s" type="slide"/><geom size=".05" mass="1"/></body>
        </worldbody>
        <actuator><general joint="s" dyntype="filterexact" dynprm=".1"/></actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=4,
      njmax=16,
    )
    d.qvel.assign(np.array([[0.1], [-0.2]], dtype=np.float32)[:nworld])
    d.ctrl.assign(np.array([[0.3], [-0.4]], dtype=np.float32)[:nworld])
    out = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=16)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    _, step = next(diff.recorded_states(tape))

    inputs = ("qpos", "qvel", "act", "ctrl")
    for name in diff._FIELDS[mjw.Data]:
      src, dst = diff.get(d, name), diff.get(out, name)
      self.assertIs(diff.get(step.d_in, name), src, name)
      self.assertIs(diff.get(step.d_out, name), dst, name)
      self.assertIs(diff.get(step.d_bwd, name), src if name in inputs else dst, name)

  @parameterized.parameters(0, 1)
  def test_replay_lifetime(self, reset):
    """Replaying into shared buffers updates each live recording of those bindings."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".05" gravity="0 0 0"/>
        <worldbody><body><joint type="slide" damping="4 2 0"/><geom size=".1" mass="1"/></body></worldbody>
      </mujoco>
      """,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nconmax=0, njmax=0)
    tapes = (wp.Tape(), wp.Tape())
    for tape in tapes:
      with tape:
        mjw.step(m, d, out)
    records = [weakref.ref(state) for tape in tapes for _, state in diff.recorded_states(tape)]
    matrices = [record().integration.Q for record in records]
    other = dataclasses.replace(d, qvel=wp.full_like(d.qvel, 2.0))
    mjw.step(m, other, out)
    for record, matrix in zip(records, matrices):
      self.assertIs(record().integration.Q, matrix)

    d.qvel.fill_(3.0)
    mjw.step(m, d, out)
    for tape in tapes:
      # v' = v (1 + 2 h |v|) / (1 + h (4 + 4 |v|))
      tape.zero()
      tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
      np.testing.assert_allclose(d.qvel.grad.numpy(), 35.0 / 54.0, atol=1e-6)
    tapes[reset].reset()
    self.assertIsNone(records[reset]())
    d.qvel.zero_()
    mjw.step(m, d, out)
    remaining = tapes[1 - reset]
    remaining.zero()
    remaining.backward(grads={out.qvel: wp.ones_like(out.qvel)})
    np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0 / 1.2, atol=1e-6)
    remaining.reset()
    self.assertIsNone(records[1 - reset]())


if __name__ == "__main__":
  wp.init()
  absltest.main()
