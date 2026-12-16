# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Tests for mjwarp-viewer host-to-device state synchronization."""

from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

from mujoco_warp import test_data
from mujoco_warp import viewer

_STATE_SYNC_XML = """
<mujoco>
  <option timestep="0.01"/>
  <size nuserdata="2"/>
  <worldbody>
    <body name="pendulum" pos="0 0 1">
      <joint name="swing" axis="0 1 0"/>
      <geom size="0.1" pos="0.5 0 0"/>
    </body>
    <body name="target" mocap="true" pos="0 0 2">
      <geom size="0.05"/>
    </body>
  </worldbody>
  <equality>
    <joint name="lock" joint1="swing" active="false"/>
  </equality>
  <actuator>
    <general joint="swing" dyntype="filter" dynprm="0.1"/>
  </actuator>
</mujoco>
"""


class ViewerTest(parameterized.TestCase):
  """Tests for Warp stepping state sync and option edits in mjwarp-viewer."""

  def test_warp_step_fn_skips_unchanged_copies_and_syncs_edits(self):
    """Tests that unchanged viewer state skips copies while edits sync to Warp."""
    mjm, mjd, m, d = test_data.fixture(xml=_STATE_SYNC_XML)
    ref_mjm, ref_mjd, ref_m, ref_d = test_data.fixture(xml=_STATE_SYNC_XML)
    graph = viewer._compile_step(m, d)
    step_fn = viewer._make_warp_step_fn(mjm, m, d, graph=graph)
    orig_set_state = viewer.mjw.set_state

    with mock.patch.object(viewer.mjw, "set_state", wraps=orig_set_state) as set_state_mock:
      # Initial step syncs full integration state to Warp.
      step_fn(mjm, mjd)
      self.assertEqual(set_state_mock.call_count, 1)

      # Uninterrupted steps skip H2D copies completely and match full-copy physics.
      set_state_mock.reset_mock()
      for _ in range(4):
        step_fn(mjm, mjd)
      self.assertEqual(set_state_mock.call_count, 0)

      # Compare against unconditional copies on a fresh fixture.
      sig = int(mujoco.mjtState.mjSTATE_INTEGRATION) & ~int(mujoco.mjtState.mjSTATE_PLUGIN)
      ref_state = np.empty(mujoco.mj_stateSize(ref_mjm, sig), dtype=np.float64)
      with wp.ScopedDevice(ref_d.time.device):
        ref_state_wp = wp.empty((1, ref_state.size), dtype=float)
      for _ in range(5):
        mujoco.mj_getState(ref_mjm, ref_mjd, ref_state, sig)
        with wp.ScopedDevice(ref_d.time.device):
          ref_state_wp.assign(ref_state[None, :])
          orig_set_state(ref_m, ref_d, ref_state_wp, sig)
          viewer.mjw.step(ref_m, ref_d)
        viewer.mjw.get_data_into(ref_mjd, ref_mjm, ref_d)
      np.testing.assert_allclose(mjd.qpos, ref_mjd.qpos, atol=0.0, rtol=0.0)
      np.testing.assert_allclose(mjd.qvel, ref_mjd.qvel, atol=0.0, rtol=0.0)
      np.testing.assert_allclose(mjd.act, ref_mjd.act, atol=0.0, rtol=0.0)

      # Editing control triggers one state sync.
      set_state_mock.reset_mock()
      mjd.ctrl[0] = 2.5
      step_fn(mjm, mjd)
      self.assertEqual(set_state_mock.call_count, 1)
      self.assertAlmostEqual(float(mjd.ctrl[0]), 2.5, places=5)

      # Holding the same control on the next step copies nothing.
      set_state_mock.reset_mock()
      step_fn(mjm, mjd)
      self.assertEqual(set_state_mock.call_count, 0)
      self.assertAlmostEqual(float(mjd.ctrl[0]), 2.5, places=5)

      # Editing external force, mocap pose/orientation, equality activation, or
      # userdata propagates to Warp.
      set_state_mock.reset_mock()
      mjd.xfrc_applied[1, 2] = 5.0
      step_fn(mjm, mjd)
      self.assertEqual(set_state_mock.call_count, 1)
      self.assertAlmostEqual(float(mjd.xfrc_applied[1, 2]), 5.0, places=5)

      set_state_mock.reset_mock()
      mjd.mocap_pos[0] = [0.5, 0.25, 1.5]
      step_fn(mjm, mjd)
      self.assertEqual(set_state_mock.call_count, 1)
      np.testing.assert_allclose(mjd.mocap_pos[0], [0.5, 0.25, 1.5], atol=1e-5)

      set_state_mock.reset_mock()
      quat = np.array([0.0, 1.0, 0.0, 0.0])
      mjd.mocap_quat[0] = quat
      step_fn(mjm, mjd)
      self.assertEqual(set_state_mock.call_count, 1)
      np.testing.assert_allclose(mjd.mocap_quat[0], quat, atol=1e-5)

      set_state_mock.reset_mock()
      mjd.eq_active[0] = 1
      step_fn(mjm, mjd)
      self.assertEqual(set_state_mock.call_count, 1)
      self.assertEqual(int(mjd.eq_active[0]), 1)

      set_state_mock.reset_mock()
      mjd.userdata[:] = [1.25, -3.5]
      step_fn(mjm, mjd)
      self.assertEqual(set_state_mock.call_count, 1)
      np.testing.assert_allclose(mjd.userdata, [1.25, -3.5], atol=1e-5)

  @parameterized.parameters(1, 2)
  def test_warp_step_fn_handles_nworld_and_state_reload(self, nworld):
    """Tests that viewer stepping handles batched worlds and full state reloads."""
    mjm, mjd, m, d = test_data.fixture(xml=_STATE_SYNC_XML, nworld=nworld)
    graph = viewer._compile_step(m, d)
    step_fn = viewer._make_warp_step_fn(mjm, m, d, graph=graph)

    mjd.mocap_pos[0] = [0.25, -0.5, 1.75]
    mjd.ctrl[0] = 1.0
    step_fn(mjm, mjd)
    if nworld == 2:
      np.testing.assert_allclose(d.ctrl.numpy()[1], [0.0], atol=1e-5)
      np.testing.assert_allclose(d.mocap_pos.numpy()[1, 0], [0.0, 0.0, 2.0], atol=1e-5)

    # Snapshot step 1 integration state (as history scrubbing does).
    sig = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    saved = np.empty(mujoco.mj_stateSize(mjm, sig), dtype=np.float64)
    mujoco.mj_getState(mjm, mjd, saved, sig)

    step_fn(mjm, mjd)
    expected_qpos_step2 = float(mjd.qpos[0])
    step_fn(mjm, mjd)
    self.assertAlmostEqual(float(mjd.time), 0.03, places=5)

    # Reload step 1 state and step forward: Warp should reproduce step 2.
    mujoco.mj_setState(mjm, mjd, saved, sig)
    step_fn(mjm, mjd)
    self.assertAlmostEqual(float(mjd.time), 0.02, places=5)
    self.assertAlmostEqual(float(mjd.qpos[0]), expected_qpos_step2, places=5)
    np.testing.assert_allclose(mjd.mocap_pos[0], [0.25, -0.5, 1.75], atol=1e-5)
    if nworld == 2:
      np.testing.assert_allclose(d.ctrl.numpy()[1], [0.0], atol=1e-5)
      np.testing.assert_allclose(d.mocap_pos.numpy()[1, 0], [0.0, 0.0, 2.0], atol=1e-5)

  def test_warp_step_fn_recompiles_on_opt_array_edit(self):
    """Tests that in-place edits to model option arrays trigger graph recompilation."""
    mjm, mjd, m, d = test_data.fixture(xml=_STATE_SYNC_XML)
    graph = viewer._compile_step(m, d)
    step_fn = viewer._make_warp_step_fn(mjm, m, d, graph=graph)

    # Edit an array field in place; deepcopy prevents aliasing opt.gravity.
    mjm.opt.gravity[2] = 0.0
    step_fn(mjm, mjd)
    self.assertAlmostEqual(float(mjd.qvel[0]), 0.0, places=5)


if __name__ == "__main__":
  absltest.main()
