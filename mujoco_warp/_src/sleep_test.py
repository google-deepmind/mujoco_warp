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

"""Tests for sleep and wake features."""

import copy
from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjwarp
from mujoco_warp import test_data
from mujoco_warp._src import collision_driver
from mujoco_warp._src import forward
from mujoco_warp._src import sleep
from mujoco_warp._src import smooth
from mujoco_warp._src import types
from mujoco_warp._src import util_pkg
from mujoco_warp._src.types import SleepState

wp.set_module_options({"enable_backward": False})


class SleepTest(parameterized.TestCase):
  @parameterized.parameters("pyramidal", "elliptic")
  def test_unconstrained_solve_zeros_qfrc_constraint(self, cone):
    """An unconstrained sleeping solve zeroes the constraint force."""
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option jacobian="sparse" cone="{cone}">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body pos="0 0 .1">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
          <body pos="1 0 .1">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    self.assertEqual(mjd.nefc, 0)
    # the world solver on the loaded state, then the island solver on make_constraint's rows
    for islands in (False, True):
      if islands:
        mjwarp.make_constraint(m, d)
      self.assertEqual(d.island_order, islands)
      d.qacc.fill_(wp.inf)
      d.qfrc_constraint.fill_(wp.inf)
      mjwarp.solve(m, d)
      np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(d.qfrc_constraint.numpy()[0], 0.0, atol=1e-5)

  def test_solve_initial_state(self):
    """The sleeping solve reads only workspace put_data initializes (fresh memory is NaN)."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"><flag sleep="enable"/></option>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body pos="0 0 .1"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
          <body pos="1 0 .1"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
        </worldbody>
      </mujoco>
      """
    )
    empty = wp.empty

    def nan_empty(*args, **kwargs):
      arr = empty(*args, **kwargs)
      if arr.size and arr.dtype == wp.float32:
        arr.fill_(float("nan"))
      return arr

    with mock.patch.object(wp, "empty", nan_empty):
      d = mjwarp.put_data(mjm, mjd, nconmax=16, njmax=64)
    mjwarp.step(m, d)
    self.assertTrue(np.isfinite(d.qacc.numpy()).all())

  @parameterized.parameters(1, 2)
  def test_sleep_initiation(self, nworld):
    """Verify that a stationary body on a flat plane goes to sleep."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option sleep_tolerance="0.01">
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="10 10 .1"/>
          <body name="box" pos="0 0 0.1">
            <joint type="free"/>
            <geom type="box" size=".1 .1 .1" mass="1.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Set initial state: close to the ground, with zero velocity
    qpos = d.qpos.numpy()
    for w in range(nworld):
      qpos[w, 2] = 0.1  # sit on floor
    d.qpos.assign(qpos)

    with wp.ScopedCapture() as capture:
      mjwarp.step(m, d)

    # Run a few steps to let it come to rest and count down
    for _ in range(15):
      wp.capture_launch(capture.graph)

    # After 15 steps under sleep tolerance, it should have gone to sleep
    tree_asleep = d.tree_asleep.numpy()
    tree_awake = d.tree_awake.numpy()
    body_awake = d.body_awake.numpy()

    for w in range(nworld):
      # The box tree ID is 0. Since it's asleep, it should be in a cycle (value >= 0)
      # Since there's only 1 tree, it should cycle to itself: tree_asleep[w, 0] == 0
      self.assertEqual(tree_asleep[w, 0], 0, f"Expected self-cycle (0) for tree 0 in world {w}, got {tree_asleep[w, 0]}")
      self.assertEqual(tree_awake[w, 0], 0, f"Tree in world {w} should be asleep")
      self.assertEqual(
        body_awake[w, 1], SleepState.ASLEEP, f"Body in world {w} should be asleep"
      )  # body 1 is the box, 0 is world

      # Dof velocity and acceleration should be zeroed
      qvel = d.qvel.numpy()[w]
      qacc = d.qacc.numpy()[w]
      self.assertTrue((qvel == 0.0).all(), f"World {w} qvel not zeroed")
      self.assertTrue((qacc == 0.0).all(), f"World {w} qacc not zeroed")

  @parameterized.parameters(1, 2)
  def test_collision_waking(self, nworld):
    """Verify that a moving body colliding with a sleeping body wakes it up."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="10 10 .1"/>
          <body name="target" pos="0 0 0.1">
            <joint type="free"/>
            <geom type="sphere" size=".1" mass="1.0"/>
          </body>
          <body name="bullet" pos="-0.3 0 0.1">
            <joint type="free"/>
            <geom type="sphere" size=".1" mass="1.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Set initial state: target is sitting, bullet is moving towards target
    qvel = d.qvel.numpy()
    for w in range(nworld):
      qvel[w, 6] = 20.0  # high bullet velocity along x to ensure collision within few steps
    d.qvel.assign(qvel)

    # Put target (tree 0) to sleep manually
    tree_asleep = d.tree_asleep.numpy()
    for w in range(nworld):
      tree_asleep[w, 0] = 0  # self-cycle for target
    d.tree_asleep.assign(tree_asleep)

    # Update sleep arrays to reflect the target is asleep
    sleep.update_sleep(m, d)
    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 0, f"Target tree in world {w} should start asleep")

    with wp.ScopedCapture() as capture:
      mjwarp.step(m, d)

    # Run physics until contact occurs
    for _ in range(5):
      wp.capture_launch(capture.graph)

    # Target should be wake up because of contact!
    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 1, f"Target tree in world {w} should have woken up upon contact")
      self.assertLess(d.tree_asleep.numpy()[w, 0], 0, f"Target tree_asleep in world {w} should be negative (awake)")

  @parameterized.parameters(1, 2)
  def test_tendon_waking(self, nworld):
    """Verify that pulling an awake body wakes up a connected sleeping body through a tendon."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="5 5 .1"/>
          <body name="b1" pos="0 0 0.5">
            <joint name="j1" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1"/>
          </body>
          <body name="b2" pos="1 0 0.08">
            <joint name="j2" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="ten" limited="true" range="0 0.9">
            <joint joint="j1" coef="1.0"/>
            <joint joint="j2" coef="-1.0"/>
          </fixed>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Put b2 (tree 1) to sleep manually
    tree_asleep = d.tree_asleep.numpy()
    for w in range(nworld):
      tree_asleep[w, 1] = 1  # self-cycle for b2
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)

    # Force b1 (tree 0) to move down, which will pull on b2 via tendon limit
    qvel = d.qvel.numpy()
    for w in range(nworld):
      qvel[w, 0] = -5.0  # b1 moving down
    d.qvel.assign(qvel)

    # Capture and launch steps so graph-conditional tendon waking is exercised
    with wp.ScopedCapture() as capture:
      mjwarp.step(m, d)

    wp.capture_launch(capture.graph)
    wp.capture_launch(capture.graph)

    # b2 (tree 1, body 2) should be woken up by tendon pull, refreshing body state,
    # awake counts, and collision participation with the floor on the waking step
    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 1], 1, f"b2 in world {w} should have woken up due to tendon constraint")
      self.assertEqual(d.body_awake.numpy()[w, 2], SleepState.AWAKE, f"b2 body_awake in world {w} should be AWAKE")
      self.assertEqual(d.nbody_awake.numpy()[w], 3, f"nbody_awake in world {w} should include world, b1, and b2")
      self.assertEqual(d.nv_awake.numpy()[w], 2, f"nv_awake in world {w} should include both DOFs")
    self.assertEqual(d.nacon.numpy()[0], nworld, "Tendon-woken b2 should participate in floor collision")

  @parameterized.parameters(1, 2)
  def test_tendon_frictionloss_waking(self, nworld):
    """Verify moving an awake body wakes a connected sleeping body through tendon frictionloss."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <body name="b1" pos="0 0 0.5">
            <joint name="j1" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1"/>
          </body>
          <body name="b2" pos="1 0 0.5">
            <joint name="j2" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="ten" frictionloss="2.0">
            <joint joint="j1" coef="1.0"/>
            <joint joint="j2" coef="-1.0"/>
          </fixed>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )

    tree_asleep = d.tree_asleep.numpy()
    for w in range(nworld):
      tree_asleep[w, 1] = 1
    d.tree_asleep = wp.array(tree_asleep, dtype=int)
    sleep.update_sleep(m, d)

    qvel = d.qvel.numpy()
    for w in range(nworld):
      qvel[w, 0] = -5.0
    d.qvel = wp.array(qvel, dtype=float)

    mjwarp.step(m, d)

    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 1], 1, f"b2 in world {w} should have woken up due to tendon frictionloss")

  @parameterized.parameters(1, 2)
  def test_equality_waking(self, nworld):
    """Verify that moving an awake body wakes up a connected sleeping body (weld equality)."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <body name="b1" pos="0 0 0.5">
            <joint type="free"/>
            <geom type="sphere" size=".1"/>
          </body>
          <body name="b2" pos="1 0 0.5">
            <joint type="free"/>
            <geom type="sphere" size=".1"/>
          </body>
        </worldbody>
        <equality>
          <weld body1="b1" body2="b2"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Put b2 (tree 1) to sleep manually
    tree_asleep = d.tree_asleep.numpy()
    for w in range(nworld):
      tree_asleep[w, 1] = 1  # self-cycle for b2
    d.tree_asleep = wp.array(tree_asleep, dtype=int)
    sleep.update_sleep(m, d)

    # Force b1 (tree 0) to move
    qvel = d.qvel.numpy()
    for w in range(nworld):
      qvel[w, 0] = 2.0  # b1 moving
    d.qvel = wp.array(qvel, dtype=float)

    # Run step
    mjwarp.step(m, d)

    # b2 (tree 1) should be woken up by equality weld!
    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 1], 1, f"b2 in world {w} should have woken up due to weld constraint")

  @parameterized.parameters(1, 2)
  def test_waking_unaffected_by_sleeping(self, nworld):
    """Verify that sleeping trees do not affect the physical rollout trajectories of awake trees."""
    xml = """
    <mujoco>
      <option sleep_tolerance="0.01">
        <flag sleep="enable" island="enable"/>
      </option>
      <worldbody>
        <geom type="plane" size="10 10 .1"/>
        <body name="b1" pos="0 0 0.1">
          <joint type="free"/>
          <geom type="box" size=".1 .1 .1" mass="1.0"/>
        </body>
        <body name="b2" pos="1 0 0.5">
          <joint type="free"/>
          <geom type="box" size=".1 .1 .1" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    # Run with sleep enabled
    _, _, m_sleep, d_sleep = test_data.fixture(
      xml=xml,
      nworld=nworld,
    )

    # Place b1 exactly on the ground so it sleeps
    qpos_sleep = d_sleep.qpos.numpy()
    for w in range(nworld):
      qpos_sleep[w, 2] = 0.1  # b1 sitting
    d_sleep.qpos.assign(qpos_sleep)

    # Run with sleep disabled
    _, _, m_nosleep, d_nosleep = test_data.fixture(
      xml=xml,
      nworld=nworld,
    )

    qpos_nosleep = d_nosleep.qpos.numpy()
    for w in range(nworld):
      qpos_nosleep[w, 2] = 0.1  # b1 sitting
    d_nosleep.qpos.assign(qpos_nosleep)

    with wp.ScopedCapture() as capture_sleep:
      mjwarp.step(m_sleep, d_sleep)
    with wp.ScopedCapture() as capture_nosleep:
      mjwarp.step(m_nosleep, d_nosleep)

    # Step both simulators in parallel
    for step_idx in range(25):
      wp.capture_launch(capture_sleep.graph)
      wp.capture_launch(capture_nosleep.graph)

      # b2 (tree 1) must remain awake in both simulations and have identical states
      qpos_s = d_sleep.qpos.numpy()
      qpos_ns = d_nosleep.qpos.numpy()
      qvel_s = d_sleep.qvel.numpy()
      qvel_ns = d_nosleep.qvel.numpy()

      for w in range(nworld):
        # Verify that b2's position and velocity matches exactly (to 6 decimal places)
        np.testing.assert_allclose(qpos_s[w, 7:14], qpos_ns[w, 7:14], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(qvel_s[w, 6:12], qvel_ns[w, 6:12], rtol=1e-6, atol=1e-6)

    # Verify that b1 indeed went to sleep in d_sleep
    for w in range(nworld):
      self.assertEqual(d_sleep.tree_awake.numpy()[w, 0], 0, f"b1 in world {w} should have gone to sleep")

  @parameterized.parameters(1, 2)
  def test_settle_zero_velocity(self, nworld):
    """Verify that a moving body in zero-gravity with damping goes to sleep.

    It must settle and have exactly zero velocity.
    """
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" sleep_tolerance="0.01">
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <body name="box" pos="0 0 0">
            <joint type="slide" axis="1 0 0" damping="400.0"/>
            <geom type="box" size=".1 .1 .1" mass="1.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Give initial velocity
    qvel = d.qvel.numpy()
    for w in range(nworld):
      qvel[w, 0] = 5.0
    d.qvel.assign(qvel)

    with wp.ScopedCapture() as capture:
      mjwarp.step(m, d)

    # Run steps to let it settle
    for _ in range(25):
      wp.capture_launch(capture.graph)

    # It must be asleep
    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 0, f"Tree in world {w} should have gone to sleep")
      self.assertEqual(d.body_awake.numpy()[w, 1], SleepState.ASLEEP, f"Body in world {w} should have gone to sleep")

      # Velocity and acceleration must be exactly zero (bitwise)
      qvel_final = d.qvel.numpy()[w]
      qacc_final = d.qacc.numpy()[w]
      self.assertEqual(qvel_final[0], 0.0, f"World {w} velocity should be exactly zeroed")
      self.assertEqual(qacc_final[0], 0.0, f"World {w} acceleration should be exactly zeroed")

  @parameterized.parameters(1, 2)
  def test_slack_tendon_sleeping(self, nworld):
    """Verify slack tendon with armature preserves sleeping M and wakes cleanly."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <body name="b1" pos="0 0 0.5">
            <joint name="j1" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1" mass="1"/>
          </body>
          <body name="b2" pos="1 0 0.5">
            <joint name="j2" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1" mass="1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="ten" limited="true" range="0 1.5" armature="2.0">
            <joint joint="j1" coef="1.0"/>
            <joint joint="j2" coef="-1.0"/>
          </fixed>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )

    m_expected = d.M.numpy().copy()

    # Put b2 (tree 1) to sleep manually
    tree_asleep = d.tree_asleep.numpy()
    for w in range(nworld):
      tree_asleep[w, 1] = 1  # self-cycle for b2
    d.tree_asleep = wp.array(tree_asleep, dtype=int)
    sleep.update_sleep(m, d)

    # Force b1 (tree 0) to move slowly; tendon is within range 0-1.5, so it is slack
    qvel = d.qvel.numpy()
    for w in range(nworld):
      qvel[w, 0] = 0.1  # moving b1 slightly
    d.qvel = wp.array(qvel, dtype=float)

    # Repeated steps while b2 is asleep must not accumulate tendon_armature into M
    for _ in range(4):
      mjwarp.step(m, d)
      for w in range(nworld):
        self.assertEqual(d.tree_awake.numpy()[w, 1], 0, f"b2 in world {w} should remain asleep since tendon is slack")
      np.testing.assert_allclose(d.M.numpy(), m_expected, rtol=1e-6, atol=1e-6)

    # Pull b1 fast enough to hit the tendon limit and wake b2; M must still match expected
    qvel = d.qvel.numpy()
    for w in range(nworld):
      qvel[w, 0] = -10.0
    d.qvel = wp.array(qvel, dtype=float)
    mjwarp.step(m, d)
    mjwarp.step(m, d)
    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 1], 1, f"b2 in world {w} should wake when tendon limit is reached")
    np.testing.assert_allclose(d.M.numpy(), m_expected, rtol=1e-6, atol=1e-6)

  @parameterized.parameters(1, 2)
  def test_equality_sleep_stability(self, nworld):
    """Verify that weld-connected bodies stay asleep together without self-waking loop."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <body name="b1" pos="0 0 0.5">
            <joint type="free"/>
            <geom type="sphere" size=".1"/>
          </body>
          <body name="b2" pos="1 0 0.5">
            <joint type="free"/>
            <geom type="sphere" size=".1"/>
          </body>
        </worldbody>
        <equality>
          <weld body1="b1" body2="b2"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Put both b1 and b2 to sleep manually in a cycle: tree_asleep[w, 0] = 1, tree_asleep[w, 1] = 0
    tree_asleep = d.tree_asleep.numpy()
    for w in range(nworld):
      tree_asleep[w, 0] = 1
      tree_asleep[w, 1] = 0
    d.tree_asleep = wp.array(tree_asleep, dtype=int)
    sleep.update_sleep(m, d)

    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 0, f"b1 in world {w} should start asleep")
      self.assertEqual(d.tree_awake.numpy()[w, 1], 0, f"b2 in world {w} should start asleep")

    # Run step
    mjwarp.step(m, d)

    # Both must remain asleep!
    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 0, f"b1 in world {w} should remain asleep after a step")
      self.assertEqual(d.tree_awake.numpy()[w, 1], 0, f"b2 in world {w} should remain asleep after a step")

  def test_mj_wake_tree(self):
    """Direct unit test of cycle-traversal wake_tree function."""

    @wp.kernel(module="unique", enable_backward=False)
    def _test_wake_tree_kernel(
      # Model:
      ntree: int,
      # In:
      worldid: int,
      target_tree: int,
      wakeval: int,
      # Data out:
      tree_asleep_out: wp.array2d[int],
      # Out:
      woke_count_out: wp.array[int],
    ):
      woke_count_out[0] = sleep._wake_tree(ntree, worldid, target_tree, wakeval, tree_asleep_out)

    k_awake = sleep.K_AWAKE_VAL

    # Setup array: shape (1, 4)
    asleep_init = np.array([[k_awake, 2, 1, 3]], dtype=np.int32)
    tree_asleep = wp.array(asleep_init, dtype=int)
    woke_count = wp.zeros((1,), dtype=int)

    # Launch kernel to execute the wp.func on device
    wp.launch(
      _test_wake_tree_kernel,
      dim=1,
      inputs=[4, 0, 0, k_awake],
      outputs=[tree_asleep, woke_count],
    )
    self.assertEqual(woke_count.numpy()[0], 0)
    np.testing.assert_array_equal(tree_asleep.numpy(), asleep_init)

    # Wake tree 1 (part of cycle 1-2) -> woke count should be 2
    wp.launch(
      _test_wake_tree_kernel,
      dim=1,
      inputs=[4, 0, 1, k_awake],
      outputs=[tree_asleep, woke_count],
    )
    self.assertEqual(woke_count.numpy()[0], 2)
    np.testing.assert_array_equal(tree_asleep.numpy()[0], [k_awake, k_awake, k_awake, 3])

    # Wake tree 3 (self-cycle 3) -> woke count should be 1
    wp.launch(
      _test_wake_tree_kernel,
      dim=1,
      inputs=[4, 0, 3, k_awake],
      outputs=[tree_asleep, woke_count],
    )
    self.assertEqual(woke_count.numpy()[0], 1)
    np.testing.assert_array_equal(tree_asleep.numpy()[0], [k_awake, k_awake, k_awake, k_awake])

  def test_wake_tree_invalid_tree_id(self):
    """Verify that calling _wake_tree with an invalid tree ID returns 0."""

    @wp.kernel(module="unique", enable_backward=False)
    def _test_wake_tree_kernel(
      ntree: int,
      worldid: int,
      target_tree: int,
      wakeval: int,
      tree_asleep_out: wp.array2d[int],
      woke_count_out: wp.array[int],
    ):
      woke_count_out[0] = sleep._wake_tree(ntree, worldid, target_tree, wakeval, tree_asleep_out)

    k_awake = sleep.K_AWAKE_VAL
    asleep_init = np.array([[0, 1]], dtype=np.int32)
    tree_asleep = wp.array(asleep_init, dtype=int)
    woke_count = wp.zeros((1,), dtype=int)

    wp.launch(
      _test_wake_tree_kernel,
      dim=1,
      inputs=[2, 0, -1, k_awake],
      outputs=[tree_asleep, woke_count],
    )
    self.assertEqual(woke_count.numpy()[0], 0)
    np.testing.assert_array_equal(tree_asleep.numpy(), asleep_init)

  @parameterized.parameters(1, 2)
  def test_multitree_tendon_waking(self, nworld):
    """Verify pulling wakes up multiple connected sleeping bodies through a single tendon."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <body name="b1" pos="0 0 0.5">
            <joint name="j1" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1"/>
          </body>
          <body name="b2" pos="1 0 0.5">
            <joint name="j2" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1"/>
          </body>
          <body name="b3" pos="2 0 0.5">
            <joint name="j3" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="ten" limited="true" range="0 0.9">
            <joint joint="j1" coef="1.0"/>
            <joint joint="j2" coef="-1.0"/>
            <joint joint="j3" coef="0.5"/>
          </fixed>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Put both b2 (tree 1) and b3 (tree 2) to sleep manually
    tree_asleep = d.tree_asleep.numpy()
    for w in range(nworld):
      tree_asleep[w, 1] = 1  # self-cycle for b2
      tree_asleep[w, 2] = 2  # self-cycle for b3
    d.tree_asleep = wp.array(tree_asleep, dtype=int)
    sleep.update_sleep(m, d)

    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 1, "b1 should start awake")
      self.assertEqual(d.tree_awake.numpy()[w, 1], 0, "b2 should start asleep")
      self.assertEqual(d.tree_awake.numpy()[w, 2], 0, "b3 should start asleep")

    # Force b1 (tree 0) to move down, which will pull on b2 and b3 via tendon limit
    qvel = d.qvel.numpy()
    for w in range(nworld):
      qvel[w, 0] = -5.0  # b1 moving down
    d.qvel = wp.array(qvel, dtype=float)

    # Run two steps to trigger position-phase tendon limit waking
    mjwarp.step(m, d)
    mjwarp.step(m, d)

    # BOTH b2 and b3 should be woken up!
    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 1], 1, "b2 should have woken up due to tendon constraint")
      self.assertEqual(d.tree_awake.numpy()[w, 2], 1, "b3 should have woken up due to tendon constraint")

  @parameterized.parameters(1, 2)
  def test_tendon_equality_waking(self, nworld):
    """Verify that tendon equality constraint wakes up connected sleeping bodies."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="b1" pos="0 0 0.5">
            <joint name="j1" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1"/>
          </body>
          <body name="b2" pos="0.5 0 0.5">
            <joint name="j2" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1"/>
          </body>
          <body name="b3" pos="1.0 0 0.5">
            <joint name="j3" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1"/>
          </body>
          <body name="b4" pos="1.5 0 0.5">
            <joint name="j4" type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="ten1">
            <joint joint="j1" coef="1.0"/>
            <joint joint="j2" coef="-1.0"/>
          </fixed>
          <fixed name="ten2">
            <joint joint="j3" coef="1.0"/>
            <joint joint="j4" coef="-1.0"/>
          </fixed>
        </tendon>
        <equality>
          <tendon tendon1="ten1" tendon2="ten2" polycoef="0 1 0 0 0"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Enable sleep programmatically
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    m.opt.enableflags |= types.EnableBit.SLEEP

    # Put b3 (tree 2) and b4 (tree 3) to sleep manually
    tree_asleep = d.tree_asleep.numpy()
    for w in range(nworld):
      tree_asleep[w, 2] = 2  # self-cycle for b3
      tree_asleep[w, 3] = 3  # self-cycle for b4
    d.tree_asleep = wp.array(tree_asleep, dtype=int)
    sleep.update_sleep(m, d)

    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 1, "b1 should start awake")
      self.assertEqual(d.tree_awake.numpy()[w, 1], 1, "b2 should start awake")
      self.assertEqual(d.tree_awake.numpy()[w, 2], 0, "b3 should start asleep")
      self.assertEqual(d.tree_awake.numpy()[w, 3], 0, "b4 should start asleep")

    # Force b1 (tree 0) to move down, which will affect ten1 and couple to ten2
    qvel = d.qvel.numpy()
    for w in range(nworld):
      qvel[w, 0] = -5.0  # b1 moving down
    d.qvel = wp.array(qvel, dtype=float)

    # Run step
    mjwarp.step(m, d)

    # Both b3 and b4 should have woken up!
    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 2], 1, "b3 should have woken up due to tendon equality constraint")
      self.assertEqual(d.tree_awake.numpy()[w, 3], 1, "b4 should have woken up due to tendon equality constraint")

  @parameterized.parameters(1, 2)
  def test_manual_velocity_wake(self, nworld):
    """Verify that manually setting a velocity on a sleeping body wakes it up."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option sleep_tolerance="0.01">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="10 10 .1"/>
          <body pos="0 0 0.1">
            <joint type="free"/>
            <geom type="box" size=".1 .1 .1" mass="1.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Put tree 0 to sleep manually
    tree_asleep = d.tree_asleep.numpy()
    for w in range(nworld):
      tree_asleep[w, 0] = 0  # self-cycle for tree 0
    d.tree_asleep = wp.array(tree_asleep, dtype=int)
    sleep.update_sleep(m, d)

    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 0, f"Tree 0 in world {w} should start asleep")

    # Manually set the velocity of the box
    qvel = d.qvel.numpy()
    for w in range(nworld):
      qvel[w, 0] = 0.5  # set velocity along x
    d.qvel = wp.array(qvel, dtype=float)

    # Run a step
    mjwarp.step(m, d)

    # The tree should be awake
    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 1, f"Tree 0 in world {w} should have woken up because of non-zero velocity")

  @parameterized.product(
    nworld=(1, 2),
    deterministic=(False, True),
    broadphase=(types.BroadphaseType.NXN, types.BroadphaseType.SAP_TILE, types.BroadphaseType.SAP_SEGMENTED),
    graph_conditional=(False, True),
  )
  def test_sleep_rerun_collision(self, nworld, deterministic, broadphase, graph_conditional):
    """Verify that newly awakened bodies detect collisions in the same step."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="10 10 .1"/>
          <body name="box" pos="0 0 0.09">
            <joint type="free"/>
            <geom name="box_geom" type="box" size=".1 .1 .1" mass="1.0"/>
          </body>
          <body name="sphere" pos="0 0 0.23">
            <joint type="free"/>
            <geom name="sphere_geom" type="sphere" size=".05" mass="1.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      overrides={
        "opt.deterministic": types.DeterminismType.ALL if deterministic else types.DeterminismType.NONE,
        "opt.broadphase": broadphase,
        "opt.graph_conditional": graph_conditional,
      },
    )

    # Put box (tree 0) to sleep manually
    tree_asleep = d.tree_asleep.numpy()
    for w in range(nworld):
      tree_asleep[w, 0] = 0  # self-cycle for box
    d.tree_asleep = wp.array(tree_asleep, dtype=int)
    sleep.update_sleep(m, d)

    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 0, f"Box tree in world {w} should start asleep")
      self.assertEqual(d.tree_awake.numpy()[w, 1], 1, f"Sphere tree in world {w} should start awake")

    # Set sphere velocity downwards so it hits the box
    qvel = d.qvel.numpy()
    for w in range(nworld):
      qvel[w, 8] = -5.0  # Z velocity of the sphere
    d.qvel = wp.array(qvel, dtype=float)

    # Run a single simulation step
    with wp.ScopedCapture() as capture:
      mjwarp.step(m, d)
    wp.capture_launch(capture.graph)

    # Box should be awake
    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 1, f"Box in world {w} should be awake after collision")

    # We expect exactly 5 active contacts per world (4 box-plane corner contacts
    # + 1 sphere-box contact)
    nacon = d.nacon.numpy()[0]
    self.assertEqual(nacon, 5 * nworld, f"Expected {5 * nworld} active contacts across all worlds, but got {nacon}")

    if deterministic:
      expected = np.tile([[0, 1]] * 4 + [[2, 1]], (nworld, 1))
      np.testing.assert_array_equal(d.contact.geom.numpy()[:nacon], expected)

  @parameterized.parameters(types.BroadphaseType.SAP_TILE, types.BroadphaseType.SAP_SEGMENTED)
  def test_sleep_sap_captured_replay_wakes_one_world(self, broadphase):
    """Repeated graph launches refresh SAP and wake only the world with a collision."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0">
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <body>
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body pos="2 0 0">
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body pos="-.15 0 0">
            <freejoint/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
      overrides={"opt.broadphase": broadphase, "opt.graph_conditional": True},
    )
    initial_qpos = d.qpos.numpy()
    d.tree_asleep.assign(np.array([[0, sleep.K_AWAKE_VAL, 2]] * 2, dtype=np.int32))
    sleep.update_sleep(m, d)

    with wp.ScopedCapture() as capture:
      mjwarp.step(m, d)

    for active_world in (None, 0, 1):
      qpos = initial_qpos.copy()
      if active_world == 1:
        qpos[0, 0] = 4.0  # Move the previously awakened body clear of its sleeping neighbor.
      if active_world is not None:
        qpos[active_world, 7] = 0.15  # Position of the awake striker's free joint.
      d.qpos.assign(qpos)
      d.qvel.zero_()
      d.qacc_warmstart.zero_()
      wp.capture_launch(capture.graph)

      expected_awake = np.array([[0, 1, 0], [0, 1, 0]])
      if active_world is not None:
        expected_awake[: active_world + 1, 0] = 1
      np.testing.assert_array_equal(d.tree_awake.numpy(), expected_awake)
      nacon = int(d.nacon.numpy()[0])
      if active_world is None:
        self.assertEqual(nacon, 0)
      else:
        self.assertEqual(nacon, 2)
        np.testing.assert_array_equal(d.contact.worldid.numpy()[:nacon], [active_world, active_world])
        pairs = {tuple(sorted(pair)) for pair in d.contact.geom.numpy()[:nacon]}
        self.assertEqual(pairs, {(0, 1), (0, 2)})

  @parameterized.parameters(types.BroadphaseType.SAP_TILE, types.BroadphaseType.SAP_SEGMENTED)
  def test_incremental_sap_reprojects_with_contactfilter(self, broadphase):
    """A callback can move geometry between the full and incremental SAP passes."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body>
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body pos=".15 0 0">
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body pos="5 0 0">
            <freejoint/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.broadphase": broadphase, "opt.graph_conditional": True},
    )
    d.tree_asleep.assign(np.array([[0, sleep.K_AWAKE_VAL, 2]], dtype=np.int32))
    sleep.update_sleep(m, d)

    moved = d.geom_xpos.numpy()
    moved[0, 2] = [-0.15, 0, 0]
    moved_xpos = wp.array(moved, dtype=wp.vec3)
    m.callback.contactfilter = lambda model, data: wp.copy(data.geom_xpos, moved_xpos)

    with wp.ScopedCapture() as capture:
      forward.fwd_position(m, d)
    wp.capture_launch(capture.graph)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 2)
    pairs = {tuple(sorted(pair)) for pair in d.contact.geom.numpy()[:nacon]}
    self.assertEqual(pairs, {(0, 1), (0, 2)})
    np.testing.assert_array_equal(d.tree_awake.numpy(), [[1, 1, 0]])

  @parameterized.product(
    broadphase=(types.BroadphaseType.SAP_TILE, types.BroadphaseType.SAP_SEGMENTED),
    nonreuse_full=("none", "sap", "nxn"),
  )
  def test_incremental_sap_reprojects_after_external_pose_change(self, broadphase, nonreuse_full):
    """Independent passes and a non-reuse full pass must not use stale projections."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body pos="-2 0 0">
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body pos="2 0 0">
            <freejoint/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.broadphase": broadphase},
    )
    d.tree_asleep.assign(np.array([[0, 1]], dtype=np.int32))
    sleep.update_sleep(m, d)
    awake_prev = wp.clone(d.body_awake)
    ctx = collision_driver.prepare_collision_context(m, d)
    collision_driver.collision(m, d, ctx=ctx, sap_reuse=True)
    self.assertEqual(int(d.nacon.numpy()[0]), 0)

    positions = d.geom_xpos.numpy()
    positions[0, 1] = positions[0, 0] + np.array([0.15, 0, 0])
    d.geom_xpos.assign(positions)
    if nonreuse_full != "none":
      if nonreuse_full == "nxn":
        m.opt.broadphase = types.BroadphaseType.NXN
      collision_driver.collision(m, d, ctx=ctx)
      self.assertEqual(int(d.nacon.numpy()[0]), 0)
      m.opt.broadphase = broadphase
    d.tree_asleep.assign(np.array([[sleep.K_AWAKE_VAL, 1]], dtype=np.int32))
    sleep.update_sleep(m, d)
    collision_driver.collision(m, d, ctx=ctx, awake_prev=awake_prev, sap_reuse=nonreuse_full != "none")
    self.assertEqual(int(d.nacon.numpy()[0]), 1)

  @parameterized.parameters(1, 2)
  def test_sleep_policy_auto_never(self, nworld):
    """Verify that a tree with SleepPolicy.AUTO_NEVER never sleeps."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option sleep_tolerance="0.01">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="10 10 .1"/>
          <body pos="0 0 0.1">
            <joint name="hinge" type="hinge" axis="0 0 1"/>
            <geom type="box" size=".1 .1 .1" mass="1.0"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="hinge"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Policy should be AUTO_NEVER (1)
    self.assertEqual(m.tree_sleep_policy.numpy()[0, 0], int(types.SleepPolicy.AUTO_NEVER))

    with wp.ScopedCapture() as capture:
      mjwarp.step(m, d)

    # tree should never sleep
    for _ in range(15):
      wp.capture_launch(capture.graph)

    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 1, f"Tree in world {w} with AUTO_NEVER policy should remain awake")

  def test_sleep_multi_world_decoupled(self):
    """Verify that sleeping states and cycles are decoupled and independent.

    They must be independent across different worlds.
    """
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option sleep_tolerance="0.01">
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="10 10 .1"/>
          <body name="box" pos="0 0 0.1">
            <joint type="free"/>
            <geom type="box" size=".1 .1 .1" mass="1.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
    )

    # World 0: awake, World 1: asleep
    # 1. Put tree 0 to sleep in World 1
    tree_asleep = d.tree_asleep.numpy()
    tree_asleep[1, 0] = 0  # self-cycle for tree 0 in world 1
    d.tree_asleep = wp.array(tree_asleep, dtype=int)
    sleep.update_sleep(m, d)

    # 2. Give World 0 a non-zero velocity
    qvel = d.qvel.numpy()
    qvel[0, 0] = 0.5  # velocity along x for world 0
    d.qvel = wp.array(qvel, dtype=float)

    # Verify initial states
    self.assertEqual(d.tree_awake.numpy()[0, 0], 1, "World 0 should start awake")
    self.assertEqual(d.tree_awake.numpy()[1, 0], 0, "World 1 should start asleep")

    # Step simulation
    mjwarp.step(m, d)

    # Verify that World 0 remained awake and World 1 remained asleep
    self.assertEqual(d.tree_awake.numpy()[0, 0], 1, "World 0 should remain awake")
    self.assertEqual(d.tree_awake.numpy()[1, 0], 0, "World 1 should remain asleep")

  def test_wake_collision_cross_world(self):
    """Verify that collisions in one world do not wake up islands in another world."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="10 10 .1"/>
          <body name="box1" pos="0 0 0.1">
            <joint type="free"/>
            <geom name="box1_geom" type="box" size=".1 .1 .1" mass="1.0"/>
          </body>
          <body name="box2" pos="1.5 0 0.1">
            <joint type="free"/>
            <geom name="box2_geom" type="box" size=".1 .1 .1" mass="1.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
    )

    # World 0: box1 is awake, box2 is asleep. They are far apart (no collision).
    # World 1: box1 is awake, box2 is asleep. But they are close to each other (colliding!).
    qpos = d.qpos.numpy()

    # World 0 positions: box1 at (0, 0, 0.1), box2 at (1.5, 0, 0.1) -> no collision
    qpos[0, 0:3] = [0.0, 0.0, 0.1]
    qpos[0, 7:10] = [1.5, 0.0, 0.1]

    # World 1 positions: box1 at (0, 0, 0.1), box2 at (0.15, 0, 0.1) -> colliding!
    qpos[1, 0:3] = [0.0, 0.0, 0.1]
    qpos[1, 7:10] = [0.15, 0.0, 0.1]

    d.qpos = wp.array(qpos, dtype=float)
    smooth.kinematics(m, d)

    # Manually put box2 (tree 1) to sleep in both worlds.
    # box1 (tree 0) is awake.
    tree_asleep = d.tree_asleep.numpy()
    tree_asleep[0, 0] = -1  # awake
    tree_asleep[0, 1] = 1  # asleep (self-cycle 1)

    tree_asleep[1, 0] = -1  # awake
    tree_asleep[1, 1] = 1  # asleep (self-cycle 1)

    d.tree_asleep = wp.array(tree_asleep, dtype=int)
    sleep.update_sleep(m, d)

    # Verify starting states:
    self.assertEqual(d.tree_awake.numpy()[0, 0], 1, "World 0 box1 should start awake")
    self.assertEqual(d.tree_awake.numpy()[0, 1], 0, "World 0 box2 should start asleep")
    self.assertEqual(d.tree_awake.numpy()[1, 0], 1, "World 1 box1 should start awake")
    self.assertEqual(d.tree_awake.numpy()[1, 1], 0, "World 1 box2 should start asleep")

    # Step position-dependent phase (kinematics, collision, wake_collision, etc.)
    forward.fwd_position(m, d)

    # Verification:
    # World 1: box1 (awake) and box2 (asleep) collide. So box2 MUST wake up!
    self.assertEqual(d.tree_awake.numpy()[1, 1], 1, "World 1 box2 should wake up due to collision with box1")

    # World 0: box1 (awake) and box2 (asleep) do NOT collide. So box2 MUST remain asleep!
    self.assertEqual(d.tree_awake.numpy()[0, 1], 0, "World 0 box2 should remain asleep (no collision with box1)")

  @parameterized.parameters(1, 2)
  def test_split_step_sparse_block_wake(self, nworld):
    """Verify split-step (step1/step2) factors a sparse-block tree woken during step1."""
    n = 65
    chain = (
      "".join(
        f'<body name="c{i}" pos="0 0 .05"><joint name="jc{i}" type="hinge" axis="0 1 0"/><geom type="capsule" size=".02 .025"/>'
        for i in range(n)
      )
      + "</body>" * n
    )
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <body name="driver" pos="0 0 1">
            <joint name="jd" type="hinge" axis="0 1 0"/>
            <geom type="sphere" size=".05"/>
          </body>
          <body pos="1 0 2">
            {chain}
          </body>
        </worldbody>
        <equality>
          <joint joint1="jd" joint2="jc0"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertGreater(d.qLD.shape[1], m.qLD_block_total)

    qvel = d.qvel.numpy()
    qvel[:, 0] = 2.0
    if nworld == 2:
      qvel[1, 0] = 3.5
    d.qvel = wp.array(qvel, dtype=float)

    # Reference without sleeping
    _, _, m_ref, d_ref = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body name="driver" pos="0 0 1">
            <joint name="jd" type="hinge" axis="0 1 0"/>
            <geom type="sphere" size=".05"/>
          </body>
          <body pos="1 0 2">
            {chain}
          </body>
        </worldbody>
        <equality>
          <joint joint1="jd" joint2="jc0"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
    )
    d_ref.qvel = wp.array(qvel, dtype=float)

    # Populate float32 kinematics/com_pos while awake before putting tree 1 to sleep.
    smooth.kinematics(m, d)
    smooth.com_pos(m, d)

    # Put the 65-DOF chain (tree 1) to sleep; step1 wakes the sparse-block tree via wake_equality.
    tree_asleep = d.tree_asleep.numpy()
    tree_asleep[:, 1] = 1
    d.tree_asleep = wp.array(tree_asleep, dtype=int)
    sleep.update_sleep(m, d)
    d.qLD.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mjwarp.step1(m, d)
    mjwarp.step2(m, d)

    mjwarp.step1(m_ref, d_ref)
    mjwarp.step2(m_ref, d_ref)

    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 1], 1)
    np.testing.assert_allclose(d.qacc_smooth.numpy(), d_ref.qacc_smooth.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(d.qacc.numpy(), d_ref.qacc.numpy(), rtol=1e-3, atol=1e-4)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.product(
    nworld=(1, 2),
    integrator=(types.IntegratorType.EULER, types.IntegratorType.IMPLICITFAST, types.IntegratorType.IMPLICIT),
  )
  def test_sleep_deterministic_atomics_sparse(self, nworld, integrator):
    """Verify sparse sleeping trees under DeterminismType.ATOMICS zero qacc and wake cleanly."""
    n = 65
    chain = (
      "\n".join(
        f'          <body name="c{i}" pos="0 0 .05">\n'
        f'            <joint name="jc{i}" type="hinge" axis="0 1 0" damping=".2"/>\n'
        f'            <geom type="capsule" size=".02 .025"/>'
        for i in range(n)
      )
      + "\n          "
      + "</body>" * n
    )
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body name="driver" pos="0 0 1">
            <joint name="jd" type="hinge" axis="0 1 0" damping=".5"/>
            <geom size=".05"/>
          </body>
          <body pos="1 0 2">
{chain}
          </body>
        </worldbody>
        <equality>
          <joint joint1="jd" joint2="jc0" active="false"/>
        </equality>
      </mujoco>
      """,
      overrides={
        "opt.integrator": integrator,
        "opt.deterministic": types.DeterminismType.ATOMICS,
      },
      nworld=nworld,
    )
    self.assertGreater(d.qLD.shape[1], m.qLD_block_total)

    # Set distinct driver velocities per world while keeping the 65-DOF chain asleep
    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qvel[0, 0] = 2.0
    if nworld == 2:
      qvel[1, 0] = 3.5
    d.qvel.assign(qvel)

    # Populate float32 kinematics/com_pos while awake before putting tree 1 to sleep.
    smooth.kinematics(m, d)
    smooth.com_pos(m, d)

    tree_asleep = d.tree_asleep.numpy()
    tree_asleep[:, 1] = 1
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)

    # Corrupt factor/output buffers to ensure ATOMICS sparse solves skip and zero sleeping DOFs
    d.qLD.fill_(wp.inf)
    d.qLDiagInv.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mjwarp.step(m, d)

    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()
    self.assertTrue(np.isfinite(qacc_smooth).all())
    self.assertTrue(np.isfinite(qacc).all())
    np.testing.assert_array_equal(qacc_smooth[:, 1:], 0.0)
    np.testing.assert_array_equal(qacc[:, 1:], 0.0)
    self.assertTrue(np.isfinite(d.qvel.numpy()).all())
    self.assertTrue(np.isfinite(d.qpos.numpy()).all())

    # Verify direct smooth.solve_m also zeroes sleeping sparse-block DOFs under ATOMICS
    x = wp.full((nworld, mjm.nv), wp.inf, dtype=float)
    y = wp.ones((nworld, mjm.nv), dtype=float)
    smooth.solve_m(m, d, x, y)
    x_np = x.numpy()
    self.assertTrue(np.isfinite(x_np).all())
    np.testing.assert_array_equal(x_np[:, 1:], 0.0)

    # Enable joint equality to wake the 65-DOF chain and verify parity against MuJoCo C
    _, _, m_ref, d_ref = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0">
          <flag sleep="disable"/>
        </option>
        <worldbody>
          <body name="driver" pos="0 0 1">
            <joint name="jd" type="hinge" axis="0 1 0" damping=".5"/>
            <geom size=".05"/>
          </body>
          <body pos="1 0 2">
{chain}
          </body>
        </worldbody>
        <equality>
          <joint joint1="jd" joint2="jc0" active="true"/>
        </equality>
      </mujoco>
      """,
      overrides={
        "opt.integrator": integrator,
        "opt.deterministic": types.DeterminismType.ATOMICS,
      },
      nworld=nworld,
    )
    wp.copy(d_ref.qpos, d.qpos)
    wp.copy(d_ref.qvel, d.qvel)
    wp.copy(d_ref.qacc_warmstart, d.qacc_warmstart)
    mjwarp.step(m_ref, d_ref)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = d.qpos.numpy()[w]
      mjd_w.qvel[:] = d.qvel.numpy()[w]
      mjd_w.qacc_warmstart[:] = d.qacc_warmstart.numpy()[w]
      mjd_w.eq_active[:] = 1
      mujoco.mj_step(mjm, mjd_w)
      mjds.append(mjd_w)

    d.eq_active.fill_(True)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    mjwarp.step(m, d)

    np.testing.assert_array_equal(d.qacc_smooth.numpy(), d_ref.qacc_smooth.numpy())
    np.testing.assert_array_equal(d.qacc.numpy(), d_ref.qacc.numpy())
    np.testing.assert_array_equal(d.qvel.numpy(), d_ref.qvel.numpy())
    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 1], 1)
      np.testing.assert_allclose(d.qacc_smooth.numpy()[w], mjds[w].qacc_smooth, rtol=1e-4, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.product(
    nworld=(1, 2),
    integrator=(types.IntegratorType.EULER, types.IntegratorType.IMPLICITFAST, types.IntegratorType.IMPLICIT),
  )
  def test_sleep_unconstrained_and_implicit_zero_m(self, nworld, integrator):
    """Verify njmax == 0 models and zero-initialized d.M on sleeping trees step cleanly."""
    mjm, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0">
          <flag sleep="enable" contact="disable"/>
        </option>
        <worldbody>
          <body name="asleep" pos="0 0 1">
            <joint type="hinge" damping=".5"/>
            <geom size=".1" mass="100"/>
          </body>
          <body name="awake" pos="1 0 1">
            <joint type="hinge" damping=".5"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.integrator": integrator},
      njmax=0,
      nworld=nworld,
    )

    # Fresh make_data + reset_data leaves d.M == 0 before any awake crb pass runs
    d = mjwarp.make_data(mjm, nworld=nworld, njmax=0)
    mjwarp.reset_data(m, d)
    self.assertEqual(d.njmax, 0)
    np.testing.assert_array_equal(d.M.numpy(), 0.0)

    # Put tree 0 to sleep before d.M is ever populated on tree 0
    tree_asleep = d.tree_asleep.numpy()
    tree_asleep[:, 0] = 0
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)

    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qvel[0, 1] = 1.5
    if nworld == 2:
      qvel[1, 1] = 2.5
    d.qvel.assign(qvel)

    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.Ma.fill_(wp.inf)
    d.solver_niter.fill_(-1)

    mjwarp.step(m, d)

    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qvel[1] = qvel[w, 1]
      mujoco.mj_step(mjm, mjd_w)
      self.assertEqual(d.tree_awake.numpy()[w, 0], 0)
      self.assertEqual(d.solver_niter.numpy()[w], 0)
      np.testing.assert_array_equal(d.qfrc_constraint.numpy()[w], 0.0)
      np.testing.assert_allclose(d.efc.Ma.numpy()[w], d.qfrc_smooth.numpy()[w], rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(d.qacc.numpy()[w], mjd_w.qacc, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(d.qvel.numpy()[w], mjd_w.qvel, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(d.qpos.numpy()[w], mjd_w.qpos, rtol=1e-5, atol=1e-6)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qvel.numpy()[0], d.qvel.numpy()[1]))

    # Wake tree 0 via qfrc_applied and verify crb populates d.M and matches MuJoCo C
    qfrc = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qfrc[0, 0] = 3.0
    if nworld == 2:
      qfrc[1, 0] = 5.0
    d.qfrc_applied.assign(qfrc)

    qpos_before = d.qpos.numpy().copy()
    qvel_before = d.qvel.numpy().copy()
    mjwarp.step(m, d)

    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos_before[w]
      mjd_w.qvel[:] = qvel_before[w]
      mjd_w.qfrc_applied[:] = qfrc[w]
      mujoco.mj_step(mjm, mjd_w)
      self.assertEqual(d.tree_awake.numpy()[w, 0], 1)
      np.testing.assert_allclose(d.qacc.numpy()[w], mjd_w.qacc, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(d.qvel.numpy()[w], mjd_w.qvel, rtol=1e-5, atol=1e-6)

  @parameterized.product(
    nworld=(1, 2),
    cone=(types.ConeType.PYRAMIDAL, types.ConeType.ELLIPTIC),
  )
  def test_sleep_active_inertia_scale(self, nworld, cone):
    """Verify a heavy sleeping body does not distort solver inertia_scale on awake bodies."""
    _, _, m_heavy, d_heavy = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="2">
          <flag sleep="enable" warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body name="heavy" pos="2 0 .1">
            <freejoint/>
            <geom size=".1" mass="1000"/>
          </body>
          <body name="light" pos="0 0 .095">
            <freejoint/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.cone": cone},
      nworld=nworld,
    )
    _, _, m_light, d_light = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="2">
          <flag sleep="enable" warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body name="light" pos="0 0 .095">
            <freejoint/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.cone": cone},
      nworld=nworld,
    )

    # Put the 1000-kg body (tree 0) to sleep while giving the 1-kg body tangential sliding velocity
    tree_asleep = d_heavy.tree_asleep.numpy()
    tree_asleep[:, 0] = 0
    d_heavy.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m_heavy, d_heavy)

    qvel_heavy = d_heavy.qvel.numpy()
    qvel_light = d_light.qvel.numpy()
    qvel_heavy[0, 6] = 1.0
    qvel_light[0, 0] = 1.0
    if nworld == 2:
      qvel_heavy[1, 6] = 2.0
      qvel_light[1, 0] = 2.0
    d_heavy.qvel.assign(qvel_heavy)
    d_light.qvel.assign(qvel_light)

    d_heavy.solver_niter.fill_(-1)
    d_light.solver_niter.fill_(-1)
    mjwarp.step(m_heavy, d_heavy)
    mjwarp.step(m_light, d_light)

    np.testing.assert_array_equal(d_heavy.solver_niter.numpy(), d_light.solver_niter.numpy())
    np.testing.assert_allclose(d_heavy.qacc.numpy()[:, 6:], d_light.qacc.numpy(), rtol=1e-5, atol=1e-6)
    if nworld == 2:
      self.assertFalse(np.allclose(d_heavy.qacc.numpy()[0, 6:], d_heavy.qacc.numpy()[1, 6:]))

  @parameterized.product(
    nworld=(1, 2),
    cone=(types.ConeType.PYRAMIDAL, types.ConeType.ELLIPTIC),
  )
  def test_sleep_with_disable_island(self, nworld, cone):
    """Verify EnableBit.SLEEP + DisableBit.ISLAND for constrained and unconstrained scenes."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option sleep_tolerance="0.05">
          <flag sleep="enable" island="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body pos="0 0 .1">
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body pos="0 0 .25">
            <freejoint/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.cone": cone},
      nworld=nworld,
    )

    # Put lower sphere (tree 0) to sleep and launch upper sphere (tree 1) downward
    tree_asleep = d.tree_asleep.numpy()
    tree_asleep[:, 0] = 0
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)

    qvel = d.qvel.numpy()
    qvel[0, 8] = -3.0
    if nworld == 2:
      qvel[1, 8] = -4.0
    d.qvel.assign(qvel)

    with wp.ScopedCapture() as capture:
      mjwarp.step(m, d)

    # Step past MJ_MINAWAKE: constrained trees must stay awake when island discovery is disabled
    for _ in range(15):
      wp.capture_launch(capture.graph)

    np.testing.assert_array_equal(d.tree_awake.numpy(), 1)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

    # Unconstrained scene (nefc == 0) with DisableBit.ISLAND must still transition to sleep
    _, _, m_unc, d_unc = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" sleep_tolerance="0.01">
          <flag sleep="enable" island="disable" contact="disable"/>
        </option>
        <worldbody>
          <body>
            <joint type="slide" damping="400"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.cone": cone},
      nworld=nworld,
    )
    qvel_unc = d_unc.qvel.numpy()
    qvel_unc[0, 0] = 1.0
    if nworld == 2:
      qvel_unc[1, 0] = 2.0
    d_unc.qvel.assign(qvel_unc)

    with wp.ScopedCapture() as capture_unc:
      mjwarp.step(m_unc, d_unc)

    for _ in range(20):
      wp.capture_launch(capture_unc.graph)

    np.testing.assert_array_equal(d_unc.tree_awake.numpy(), 0)
    np.testing.assert_array_equal(d_unc.qvel.numpy(), 0.0)

  @parameterized.product(
    nworld=(1, 2),
    mode=("qfrc_applied", "xfrc_applied", "qvel", "ctrl"),
  )
  def test_split_step_user_perturbation_wake(self, nworld, mode):
    """Verify step1/step2 wakes sleeping trees on user force, velocity, and ctrl inputs."""
    mjm, mjd_base, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body name="target" pos="0 0 .2">
            <freejoint/>
            <geom size=".1" mass="1"/>
          </body>
          <body name="pusher" pos="-.201 0 .2">
            <joint name="jp" type="slide" axis="1 0 0"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="jp"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Settle target (tree 0) to sleep naturally in MuJoCo C so mjd and d share identical sleep state
    for _ in range(mujoco.mjMINAWAKE + 1):
      mujoco.mj_step(mjm, mjd_base)
    self.assertEqual(mjd_base.tree_awake[0], 0)
    self.assertEqual(mjd_base.tree_awake[1], 1)

    d = mjwarp.put_data(mjm, mjd_base, nworld=nworld)
    mjds = [copy.copy(mjd_base) for _ in range(nworld)]

    # Run step1 first, then inject user perturbation before step2 (and subsequent step1/step2 pairs)
    mjwarp.step1(m, d)
    for w in range(nworld):
      mujoco.mj_step1(mjm, mjds[w])

    scales = [1.0, 1.5] if nworld == 2 else [1.0]
    if mode == "qfrc_applied":
      qfrc = d.qfrc_applied.numpy()
      for w, s in enumerate(scales):
        qfrc[w, 0] = 5.0 * s
        mjds[w].qfrc_applied[0] = 5.0 * s
      d.qfrc_applied.assign(qfrc)
    elif mode == "xfrc_applied":
      xfrc = d.xfrc_applied.numpy()
      for w, s in enumerate(scales):
        xfrc[w, 1, 0] = 5.0 * s
        mjds[w].xfrc_applied[1, 0] = 5.0 * s
      d.xfrc_applied.assign(xfrc)
    elif mode == "qvel":
      qvel = d.qvel.numpy()
      for w, s in enumerate(scales):
        qvel[w, 0] = 1.0 * s
        mjds[w].qvel[0] = 1.0 * s
      d.qvel.assign(qvel)
    else:
      ctrl = d.ctrl.numpy()
      for w, s in enumerate(scales):
        ctrl[w, 0] = 20.0 * s
        mjds[w].ctrl[0] = 20.0 * s
      d.ctrl.assign(ctrl)

    mjwarp.step2(m, d)
    for w in range(nworld):
      mujoco.mj_step2(mjm, mjds[w])

    for _ in range(5):
      mjwarp.step1(m, d)
      mjwarp.step2(m, d)
      for w in range(nworld):
        mujoco.mj_step1(mjm, mjds[w])
        mujoco.mj_step2(mjm, mjds[w])

    for w in range(nworld):
      self.assertEqual(d.tree_awake.numpy()[w, 0], 1)
      np.testing.assert_array_equal(d.tree_awake.numpy()[w], mjds[w].tree_awake)
      np.testing.assert_allclose(d.qpos.numpy()[w], mjds[w].qpos, rtol=1e-4, atol=1e-5)
      np.testing.assert_allclose(d.qvel.numpy()[w], mjds[w].qvel, rtol=1e-4, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.product(
    broadphase=(types.BroadphaseType.NXN, types.BroadphaseType.SAP_TILE, types.BroadphaseType.SAP_SEGMENTED),
    graph_conditional=(True, False),
  )
  def test_sleep_pass2_preserves_broadphase_overflow_and_ncollision(self, broadphase, graph_conditional):
    """Verify Pass-2 collision accumulates d.ncollision and preserves broadphase overflow."""
    mjm, _, m, d_full = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body name="asleep_box" pos="0 0 .09">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
          <body name="striker" pos="0 0 .23">
            <freejoint/>
            <geom size=".05"/>
          </body>
          <body name="extra_a" pos="2 0 .08">
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body name="extra_b" pos="2 0 .22">
            <freejoint/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={
        "opt.broadphase": broadphase,
        "opt.graph_conditional": graph_conditional,
      },
      nworld=1,
    )

    # Put asleep_box (tree 0) to sleep and move striker downward so Pass 1 wakes tree 0
    tree_asleep = d_full.tree_asleep.numpy()
    tree_asleep[0, 0] = 0
    d_full.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d_full)

    qvel = d_full.qvel.numpy()
    qvel[0, 8] = -5.0
    d_full.qvel.assign(qvel)

    # Accumulated d.ncollision must include both Pass-1 (>= 4) and Pass-2 (1) candidates
    d_full.ncollision.fill_(-1)
    forward.fwd_position(m, d_full)
    total_candidates = int(d_full.ncollision.numpy()[0])
    self.assertGreaterEqual(total_candidates, 4)

    # Steady-state step when no tree wakes (woke == 0) preserves sleeping trees and contacts
    _, _, m_steady, d_steady = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body name="sleeping" pos="-2 0 .1">
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body name="awake" pos="2 0 .08">
            <freejoint/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={
        "opt.broadphase": broadphase,
        "opt.graph_conditional": graph_conditional,
      },
      nworld=1,
    )
    steady_asleep = d_steady.tree_asleep.numpy()
    steady_asleep[0, 0] = 0
    d_steady.tree_asleep.assign(steady_asleep)
    sleep.update_sleep(m_steady, d_steady)
    with wp.ScopedCapture() as capture_steady:
      mjwarp.step(m_steady, d_steady)
    wp.capture_launch(capture_steady.graph)
    self.assertEqual(d_steady.tree_awake.numpy()[0, 0], 0)
    self.assertEqual(d_steady.nacon.numpy()[0], 1)

    # With naconmax=1, Pass 1 overflows broadphase and Pass 2 must preserve the overflow bit
    d_tight = mjwarp.make_data(mjm, nworld=1, naconmax=1)
    wp.copy(d_tight.qpos, d_full.qpos)
    d_tight.qvel.assign(qvel)
    d_tight.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d_tight)
    m.opt.warn_overflow = 0
    d_tight.overflow.zero_()
    mjwarp.step(m, d_tight)
    self.assertNotEqual(int(d_tight.overflow.numpy()[0]) & int(types.OverflowType.BROADPHASE), 0)

  @parameterized.parameters(1, 2)
  def test_wake_tendon_discrete_metric(self, nworld):
    """Verify damped/stiff tendon wakes coupled tree under discrete integrator."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body name="b1" pos="0 0 0.5">
            <joint name="j1" type="slide"/>
            <geom size=".1"/>
          </body>
          <body name="b2" pos="1 0 0.5">
            <joint name="j2" type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="ten" damping="2.0">
            <joint joint="j1" coef="1"/>
            <joint joint="j2" coef="-1"/>
          </fixed>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )
    tree_asleep = d.tree_asleep.numpy()
    tree_asleep[0, 0] = sleep.K_AWAKE_VAL
    tree_asleep[0, 1] = 1
    if nworld == 2:
      tree_asleep[1, 0] = 0
      tree_asleep[1, 1] = 1
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)

    sleep.wake_tendon(m, d)
    d.tree_awake.fill_(-1)
    sleep.update_sleep(m, d)

    tree_awake = d.tree_awake.numpy()
    self.assertEqual(int(tree_awake[0, 1]), 1)
    if nworld == 2:
      self.assertEqual(int(tree_awake[1, 1]), 0)

  @parameterized.parameters(1, 2)
  def test_wake_tendon_frictionloss_and_disable_flags(self, nworld):
    """Verify tendon frictionloss wakes coupled sleeping trees unless disabled."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body name="b1" pos="0 0 0.5">
            <joint name="j1" type="slide"/>
            <geom size=".1"/>
          </body>
          <body name="b2" pos="1 0 0.5">
            <joint name="j2" type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="ten" frictionloss="0.5" range="-0.1 0.1">
            <joint joint="j1" coef="1"/>
            <joint joint="j2" coef="-1"/>
          </fixed>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )
    tree_asleep = np.full((nworld, m.ntree), -1, dtype=np.int32)
    tree_asleep[0] = [sleep.K_AWAKE_VAL, 1]
    if nworld == 2:
      tree_asleep[1] = [0, 1]
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)

    # Length 0.0 is inside [-0.1, 0.1], so only tendon_frictionloss wakes tree 1
    d.ten_length.fill_(0.0)
    sleep.wake_tendon(m, d)
    d.tree_awake.fill_(-1)
    sleep.update_sleep(m, d)
    tree_awake = d.tree_awake.numpy()
    self.assertEqual(int(tree_awake[0, 1]), 1)
    if nworld == 2:
      self.assertEqual(int(tree_awake[1, 1]), 0)
      self.assertFalse(np.array_equal(tree_awake[0], tree_awake[1]))

    # Disabling FRICTIONLOSS prevents friction-only waking
    m.opt.disableflags |= int(types.DisableBit.FRICTIONLOSS)
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)
    sleep.wake_tendon(m, d)
    d.tree_awake.fill_(-1)
    sleep.update_sleep(m, d)
    self.assertEqual(int(d.tree_awake.numpy()[0, 1]), 0)

    # Active tendon limit wakes tree 1 unless CONSTRAINT or LIMIT is disabled
    d.ten_length.fill_(0.2)
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)
    sleep.wake_tendon(m, d)
    d.tree_awake.fill_(-1)
    sleep.update_sleep(m, d)
    self.assertEqual(int(d.tree_awake.numpy()[0, 1]), 1)

    m.opt.disableflags |= int(types.DisableBit.CONSTRAINT)
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)
    sleep.wake_tendon(m, d)
    d.tree_awake.fill_(-1)
    sleep.update_sleep(m, d)
    self.assertEqual(int(d.tree_awake.numpy()[0, 1]), 0)

  @parameterized.parameters(1, 2)
  def test_plastic_sleep_joints_and_tendons(self, nworld):
    """Verify sleep filtering parity for plastic joints and 0/1/2/3-tree tendons."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" timestep="0.005">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <site name="sw"/>
          <body name="m0" mocap="true">
            <site name="sm"/>
          </body>
          <body name="b0">
            <joint name="j0" type="slide" axis="1 0 0" stiffness="20" springyield="0.05"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
          <body name="b1" pos="0 1 0">
            <joint name="j1" type="slide" axis="1 0 0" stiffness="20" springyield="0.05"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
          <body name="b2" pos="0 2 0">
            <joint name="j2" type="slide" axis="1 0 0" stiffness="20" springyield="0.05"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="t0" stiffness="20" springlength="0 0.05" springyield="0.02">
            <site site="sw"/>
            <site site="sm"/>
          </spatial>
          <fixed name="t1" stiffness="20" springlength="0 0.05" springyield="0.02">
            <joint joint="j0" coef="1"/>
          </fixed>
          <fixed name="t2" stiffness="20" springlength="0 0.05" springyield="0.02">
            <joint joint="j0" coef="1"/>
            <joint joint="j1" coef="1"/>
          </fixed>
          <fixed name="t3" stiffness="20" springlength="0 0.05" springyield="0.02">
            <joint joint="j0" coef="1"/>
            <joint joint="j1" coef="1"/>
            <joint joint="j2" coef="1"/>
          </fixed>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )

    np.testing.assert_array_equal(m.tendon_treenum.numpy(), [0, 1, 2, 3])
    np.testing.assert_array_equal(m.tendon_treeid.numpy(), mjm.tendon_treeid)

    # Displace joints and mocap site past yield.
    mjd.qpos[:] = [0.3, 0.3, 0.3]
    mjd.mocap_pos[0] = [0.3, 0.0, 0.0]
    mujoco.mj_forward(mjm, mjd)
    d = mjwarp.put_data(mjm, mjd, nworld=nworld)
    mjwarp.forward(m, d)

    # World 0: all 3 trees asleep -> j0..j2 and t0..t2 frozen, 3-tree tendon t3 still yields.
    # World 1: tree 0 awake, trees 1 & 2 asleep -> j0, t1, t2, t3 yield; j1, j2, t0 frozen.
    mjds = [copy.deepcopy(mjd) for _ in range(nworld)]
    tree_asleep = np.zeros((nworld, mjm.ntree), dtype=np.int32)
    tree_asleep[0] = [0, 1, 2]
    if nworld == 2:
      tree_asleep[1] = [sleep.K_AWAKE_VAL, 1, 2]
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)
    tree_awake = d.tree_awake.numpy()
    body_awake = d.body_awake.numpy()
    ntree_awake = d.ntree_awake.numpy()
    nbody_awake = d.nbody_awake.numpy()
    nv_awake = d.nv_awake.numpy()
    body_awake_ind = d.body_awake_ind.numpy()
    dof_awake_ind = d.dof_awake_ind.numpy()
    for w in range(nworld):
      mjds[w].tree_asleep[:] = tree_asleep[w]
      mjds[w].tree_awake[:] = tree_awake[w]
      mjds[w].body_awake[:] = body_awake[w]
      mjds[w].ntree_awake = int(ntree_awake[w])
      mjds[w].nbody_awake = int(nbody_awake[w])
      mjds[w].nv_awake = int(nv_awake[w])
      mjds[w].body_awake_ind[:] = body_awake_ind[w]
      mjds[w].dof_awake_ind[:] = dof_awake_ind[w]
      mujoco.mj_Euler(mjm, mjds[w])
    forward.euler(m, d)

    plastic_before = mjd.plastic.copy()
    p_out = d.plastic.numpy()
    p0 = p_out[0]
    np.testing.assert_allclose(p0, mjds[0].plastic, atol=5e-4, rtol=5e-4)
    # Joints (0..2) and 0/1/2-tree tendons (3..8) stay frozen; 3-tree tendon (9..10) yields.
    np.testing.assert_allclose(p0[:9], plastic_before[:9], atol=1e-6)
    self.assertGreater(p0[10], plastic_before[10] + 0.1)
    if nworld == 2:
      p1 = p_out[1]
      np.testing.assert_allclose(p1, mjds[1].plastic, atol=5e-4, rtol=5e-4)
      self.assertGreater(p1[0], plastic_before[0] + 0.1)
      np.testing.assert_allclose(p1[1:5], plastic_before[1:5], atol=1e-6)
      self.assertGreater(p1[6], plastic_before[6] + 0.1)
      self.assertGreater(p1[8], plastic_before[8] + 0.1)
      self.assertGreater(p1[10], plastic_before[10] + 0.1)
      self.assertFalse(np.allclose(p0, p1))

    # All trees awake (ntree_awake == ntree): sleep filter bypassed, so 0-tree tendon t0 yields.
    mjd_all = copy.deepcopy(mjd)
    d_all = mjwarp.put_data(mjm, mjd_all, nworld=nworld)
    mjwarp.forward(m, d_all)
    mujoco.mj_Euler(mjm, mjd_all)
    forward.euler(m, d_all)
    p_all = d_all.plastic.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(p_all[w], mjd_all.plastic, atol=5e-4, rtol=5e-4)
      self.assertGreater(p_all[w, 4], plastic_before[4] + 0.1)

    # Natural multi-step rollout with sleeping body vs awake yielding body.
    mjm_nat, mjd_nat, m_nat, d_nat = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" timestep="0.005" sleep_tolerance="0.05">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body name="b_sleep">
            <joint name="j_sleep" type="slide" axis="1 0 0" stiffness="10" springyield="0.05" damping="1"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
          <body name="b_awake" pos="0 1 0">
            <joint name="j_awake" type="slide" axis="1 0 0" stiffness="10" springyield="0.05" damping="0.1"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0.0 0.25" qvel="0.0 0.5"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
    )
    mjds_nat = [copy.deepcopy(mjd_nat) for _ in range(nworld)]
    asleep_nat = np.tile(np.array([[0, sleep.K_AWAKE_VAL]], dtype=np.int32), (nworld, 1))
    if nworld == 2:
      qvel_nat = d_nat.qvel.numpy().copy()
      mjds_nat[1].qvel[1] = -0.7
      qvel_nat[1] = mjds_nat[1].qvel
      d_nat.qvel.assign(qvel_nat)
      mjwarp.forward(m_nat, d_nat)
    d_nat.tree_asleep.assign(asleep_nat)
    sleep.update_sleep(m_nat, d_nat)
    for w in range(nworld):
      mjds_nat[w].tree_asleep[:] = asleep_nat[w]
      mujoco.mj_forward(mjm_nat, mjds_nat[w])
    with wp.ScopedCapture() as capture:
      mjwarp.step(m_nat, d_nat)
    for _ in range(10):
      wp.capture_launch(capture.graph)
    p_nat = d_nat.plastic.numpy()
    ta_nat = d_nat.tree_awake.numpy()
    for w in range(nworld):
      mujoco.mj_step(mjm_nat, mjds_nat[w], 10)
      np.testing.assert_allclose(p_nat[w], mjds_nat[w].plastic, atol=5e-4, rtol=5e-4)
      self.assertEqual(ta_nat[w, 0], 0)
      self.assertEqual(ta_nat[w, 1], 1)
    if nworld == 2:
      self.assertFalse(np.allclose(p_nat[0], p_nat[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_plastic_sleep_flex(self, nworld):
    """Verify whole-flex sleep parity for 2D/3D stretch+bend, interp, mocap, and 1D rod twist."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" timestep="0.005">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <flexcomp name="shell" type="direct" dim="2" mass="1"
                    point="0 0 0  1 0 0  0.5 0.5 0  0.5 -0.5 0  1.5 -0.5 0"
                    element="0 1 2  0 3 1  1 3 4">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="500" poisson="0.3" thickness="0.02" elastic2d="both" damping="0.05" yield="0.002"/>
            <pin id="0"/>
          </flexcomp>
          <flexcomp name="tet" type="direct" dim="3" mass="1"
                    point="3 0 0  4 0 0  3 1 0  3 0 1" element="0 1 2 3">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="500" poisson="0.25" damping="0.05" yield="0.04"/>
            <pin id="0 1 2"/>
          </flexcomp>
          <flexcomp name="box" type="grid" dim="3" pos="6 0 0" dof="trilinear"
                    count="2 2 2" cellcount="1 1 1" spacing="0.5 0.5 0.5" mass="1">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="500" poisson="0.25" damping="0.05" yield="0.02"/>
            <pin id="0 1 2 3"/>
          </flexcomp>
          <flexcomp name="rod" type="grid" count="4 1 1" spacing="0.1 0.1 0.1" pos="0 2 0"
                    radius="0.008" dim="1" mass="0.08">
            <pin id="0 1"/>
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="5e5" damping="0.05"/>
          </flexcomp>
          <flexcomp name="elastic_tet" type="direct" dim="3" mass="1"
                    point="9 0 0  10 0 0  9 1 0  9 0 1" element="0 1 2 3">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="500" poisson="0.25" damping="0.05"/>
            <pin id="0 1 2"/>
          </flexcomp>
          <body name="mocap_root" mocap="true" pos="0 4 0">
            <flexcomp name="mocap_rod" type="grid" count="4 1 1" spacing="0.1 0.1 0.1"
                      radius="0.008" dim="1" mass="0.08">
              <pin id="0"/>
              <contact contype="0" conaffinity="0" selfcollide="none"/>
              <elasticity young="1e5"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    shell_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "shell")
    tet_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "tet")
    box_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "box")
    rod_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "rod")
    elastic_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "elastic_tet")
    mocap_rod_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "mocap_rod")
    self.assertEqual(mjm.flex_plasticadr[elastic_id], -1)
    self.assertGreaterEqual(mjm.flex_plasticadr[mocap_rod_id], 0)

    # Deform every flex past yield and rotate the 1D rod vertices so rod twist updates when awake.
    for v_local, disp in ((1, [0.1, 0.05, 0.0]), (2, [0.0, 0.15, 0.0]), (3, [0.05, -0.15, 0.25])):
      b = mjm.flex_vertbodyid[mjm.flex_vertadr[shell_id] + v_local]
      mjd.qpos[mjm.body_dofadr[b] : mjm.body_dofadr[b] + 3] = disp
    tet_b = mjm.flex_vertbodyid[mjm.flex_vertadr[tet_id] + 3]
    mjd.qpos[mjm.body_dofadr[tet_b] : mjm.body_dofadr[tet_b] + 3] = [0.15, -0.15, 0.25]
    for i in range(4, 8):
      nb = mjm.flex_nodebodyid[mjm.flex_nodeadr[box_id] + i]
      mjd.qpos[mjm.body_dofadr[nb] : mjm.body_dofadr[nb] + 3] = [0.2, 0.1, 0.15]
    rod_b = mjm.flex_vertbodyid[mjm.flex_vertadr[rod_id] + 3]
    mjd.qpos[mjm.body_dofadr[rod_b] : mjm.body_dofadr[rod_b] + 3] = [0.0, 0.05, 0.06]
    mjd.qvel[mjm.body_dofadr[rod_b] : mjm.body_dofadr[rod_b] + 3] = [0.0, 1.0, 1.5]
    # Also move mocap_root so mocap_rod would transport if mocap body erroneously woke the flex.
    mjd.mocap_pos[0] = [0.0, 4.03, 0.04]
    mujoco.mj_forward(mjm, mjd)
    d = mjwarp.put_data(mjm, mjd, nworld=nworld)
    mjwarp.forward(m, d)

    # Identify trees: shell vertex 4, tet vertex 3, box node 7, and rod twist joint.
    shell_v4_tree = int(mjm.body_treeid[mjm.flex_vertbodyid[mjm.flex_vertadr[shell_id] + 4]])
    tet_v3_tree = int(mjm.body_treeid[mjm.flex_vertbodyid[mjm.flex_vertadr[tet_id] + 3]])
    box_n7_tree = int(mjm.body_treeid[mjm.flex_nodebodyid[mjm.flex_nodeadr[box_id] + 7]])
    rod_eadr = int(m.flex_rod_edgeadr.numpy()[rod_id])
    rod_nedge = int(m.flex_rod_edgenum.numpy()[rod_id])
    rod_jnts = m.flex_rodedge_jnt.numpy()[rod_eadr : rod_eadr + rod_nedge]
    rod_twist_jnt = int(rod_jnts[rod_jnts >= 0][0])
    rod_twist_tree = int(mjm.body_treeid[mjm.jnt_bodyid[rod_twist_jnt]])

    # World 0: all dynamic trees asleep (mocap_root has body_treeid == -1 and body_awake == AWAKE).
    # World 1: only one vertex/node/twist tree awake per flex -> whole flex wakes (mjOBJ_FLEX).
    mjds = [copy.deepcopy(mjd) for _ in range(nworld)]
    tree_asleep = np.tile(np.arange(mjm.ntree, dtype=np.int32), (nworld, 1))
    if nworld == 2:
      for t in (shell_v4_tree, tet_v3_tree, box_n7_tree, rod_twist_tree):
        tree_asleep[1, t] = sleep.K_AWAKE_VAL
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)
    tree_awake = d.tree_awake.numpy()
    body_awake = d.body_awake.numpy()
    ntree_awake = d.ntree_awake.numpy()
    nbody_awake = d.nbody_awake.numpy()
    nv_awake = d.nv_awake.numpy()
    body_awake_ind = d.body_awake_ind.numpy()
    dof_awake_ind = d.dof_awake_ind.numpy()
    for w in range(nworld):
      mjds[w].tree_asleep[:] = tree_asleep[w]
      mjds[w].tree_awake[:] = tree_awake[w]
      mjds[w].body_awake[:] = body_awake[w]
      mjds[w].ntree_awake = int(ntree_awake[w])
      mjds[w].nbody_awake = int(nbody_awake[w])
      mjds[w].nv_awake = int(nv_awake[w])
      mjds[w].body_awake_ind[:] = body_awake_ind[w]
      mjds[w].dof_awake_ind[:] = dof_awake_ind[w]
      mujoco.mj_Euler(mjm, mjds[w])
    forward.euler(m, d)

    # World 0: all flexes stay completely frozen (including mocap-attached rod).
    plastic_before = mjd.plastic.copy()
    p_out = d.plastic.numpy()
    np.testing.assert_allclose(p_out[0], mjds[0].plastic, atol=5e-4, rtol=5e-4)
    np.testing.assert_allclose(p_out[0], plastic_before, atol=1e-6)
    mocap_body = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "mocap_root")
    self.assertEqual(mjm.body_treeid[mocap_body], -1)
    self.assertEqual(body_awake[0, mocap_body], SleepState.AWAKE)
    madr = int(mjm.flex_plasticadr[mocap_rod_id])
    np.testing.assert_allclose(p_out[0, madr:], plastic_before[madr:], atol=1e-6)

    if nworld == 2:
      p1 = p_out[1]
      np.testing.assert_allclose(p1, mjds[1].plastic, atol=5e-4, rtol=5e-4)
      # Shell element 0 (vertices 0, 1, 2 all asleep) still yields because vertex 4 is awake.
      shell_adr = int(mjm.flex_plasticadr[shell_id])
      self.assertGreater(np.linalg.norm(p1[shell_adr : shell_adr + 3]), 1e-3)
      # Tet, box, and rod (woken solely by its twist joint) all update.
      tet_adr = int(mjm.flex_plasticadr[tet_id])
      box_adr = int(mjm.flex_plasticadr[box_id])
      rod_adr = int(mjm.flex_plasticadr[rod_id])
      self.assertGreater(np.linalg.norm(p1[tet_adr : tet_adr + 6]), 1e-3)
      self.assertGreater(np.linalg.norm(p1[box_adr : box_adr + 6]), 1e-3)
      self.assertGreater(madr, rod_adr)
      self.assertFalse(np.allclose(p1[rod_adr:madr], plastic_before[rod_adr:madr]))
      self.assertFalse(np.allclose(p_out[0], p1))

    # All trees awake (ntree_awake == ntree): fast-skip path updates all flexes matching C.
    mjd_all = copy.deepcopy(mjd)
    d_all = mjwarp.put_data(mjm, mjd_all, nworld=nworld)
    mjwarp.forward(m, d_all)
    mujoco.mj_Euler(mjm, mjd_all)
    forward.euler(m, d_all)
    p_all = d_all.plastic.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(p_all[w], mjd_all.plastic, atol=5e-4, rtol=5e-4)

  @parameterized.parameters(1, 2)
  def test_batched_dof_length_sleep(self, nworld):
    """Tests batched dof_length scaling of sleep velocity thresholds."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" sleep_tolerance="0.1">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body>
            <joint axis="0 1 0"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      batch_sizes={"dof_length": nworld},
    )

    # World 0 has small dof_length (below sleep threshold); world 1 stays awake.
    dof_length = np.full((nworld, mjm.nv), 0.5, dtype=np.float32)
    if nworld == 2:
      dof_length[1, 0] = 4.0
    m.dof_length.assign(dof_length)
    d.qvel.fill_(0.05)

    for _ in range(15):
      mjwarp.step(m, d)

    tree_asleep = d.tree_asleep.numpy()
    for w in range(nworld):
      mjm.dof_length[:] = dof_length[w]
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qvel[0] = 0.05
      for _ in range(15):
        mujoco.mj_step(mjm, mjd_w)
      np.testing.assert_array_equal(tree_asleep[w], mjd_w.tree_asleep)

    if nworld == 2:
      self.assertFalse(np.array_equal(tree_asleep[0], tree_asleep[1]))

  @parameterized.parameters(1, 2)
  def test_sleep_zeroes_qacc_smooth(self, nworld):
    """Tests that sleeping island and unconstrained trees zeroes only their qacc_smooth."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option sleep_tolerance="0.05">
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.01"/>
          <body pos="0 0 0.1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
          </body>
          <body pos="2 0 1.0">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
          </body>
          <body pos="4 0 1.0">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    d.nefc.fill_(1)
    d.nisland.fill_(1)
    d.tree_island.assign(np.tile([0, -1, -1], (nworld, 1)))
    tree_asleep_init = np.tile([-1, -1, -3], (nworld, 1))
    if nworld == 2:
      tree_asleep_init[1] = [-3, -3, -3]
    d.tree_asleep.assign(tree_asleep_init)
    d.qvel.zero_()
    d.qacc.fill_(-1.0)
    d.qacc_smooth.fill_(-9.81)

    sleep.sleep(m, d)

    tree_asleep = d.tree_asleep.numpy()
    qacc = d.qacc.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    np.testing.assert_array_equal(tree_asleep[0], [0, 1, -2])
    np.testing.assert_array_equal(qacc[0, :12], 0.0)
    np.testing.assert_array_equal(qacc_smooth[0, :12], 0.0)
    np.testing.assert_allclose(qacc[0, 12:], -1.0, rtol=1e-5)
    np.testing.assert_allclose(qacc_smooth[0, 12:], -9.81, rtol=1e-5)
    if nworld == 2:
      np.testing.assert_array_equal(tree_asleep[1], [-2, -2, -2])
      np.testing.assert_allclose(qacc[1], -1.0, rtol=1e-5)
      np.testing.assert_allclose(qacc_smooth[1], -9.81, rtol=1e-5)
      self.assertFalse(np.array_equal(tree_asleep[0], tree_asleep[1]))

  @staticmethod
  def _capstan_straight_site_xml(island_enable=True, extra_body=""):
    isl = "" if island_enable else ' island="disable"'
    return f"""
    <mujoco>
      <option gravity="0 0 0" sleep_tolerance="0.01" iterations="1" ls_iterations="1">
        <flag sleep="enable" contact="disable"{isl}/>
      </option>
      <worldbody>
        <body>
          <joint type="slide" axis="1 0 0"/>
          <geom size=".05" mass=".2"/>
          <site name="s0"/>
        </body>
        <site name="s1" pos=".5 0 0"/>
        <body pos="1 0 0">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 0 1"/>
          <geom size=".05" mass=".2"/>
          <site name="s2"/>
        </body>
        {extra_body}
      </worldbody>
      <tendon>
        <spatial name="cap" tensionref="first" stiffness="50" springlength="0 2">
          <site site="s0"/>
          <site site="s1" capstan="0.4"/>
          <site site="s2"/>
        </spatial>
      </tendon>
    </mujoco>
    """

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.parameters(("site", "Euler"), ("site", "implicitfast"), ("geom", "Euler"))
  def test_wake_tendon_capstan(self, kind, integrator):
    """Two-tree site or geom capstan tendon wakes sleeping tree when active.

    Matches C and guard conditions.
    """
    if kind == "site":
      xml = f"""
      <mujoco>
        <option integrator="{integrator}">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body>
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0.1 0 0" size="0.02" mass="0.2"/>
            <site name="s0"/>
            <site name="s1" pos="0.1 0 0"/>
          </body>
          <body pos="0.2 0 0">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0.1 0 0" size="0.02" mass="0.2"/>
            <site name="s2"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="cap" tensionref="mean">
            <site site="s0"/>
            <site site="s1" capstan="0.4"/>
            <site site="s2"/>
          </spatial>
        </tendon>
        <actuator><motor tendon="cap" gear="-1"/></actuator>
      </mujoco>
      """
      q_active, q_inactive = [0.4, 0.0], [0.0, 0.0]
    else:
      xml = f"""
      <mujoco>
        <option integrator="{integrator}">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom name="cyl" type="cylinder" size="0.2 0.3" euler="90 0 0"/>
          <body pos="-0.5 0 0"><joint type="slide" axis="0 0 1"/><geom size="0.05" mass="1"/><site name="s0"/></body>
          <body pos="0.5 0 0"><joint type="slide" axis="0 0 1"/><geom size="0.05" mass="1"/><site name="s1"/></body>
        </worldbody>
        <tendon>
          <spatial stiffness="100" springlength="0 10">
            <site site="s0"/>
            <geom geom="cyl" capstan="0.3"/>
            <site site="s1"/>
          </spatial>
        </tendon>
      </mujoco>
      """
      q_active, q_inactive = [0.0, 0.0], [0.5, 0.5]

    mjm, _, m, d = test_data.fixture(xml=xml, nworld=2)
    mjm.tree_sleep_policy[:] = int(types.SleepPolicy.AUTO_ALLOWED)
    m.tree_sleep_policy.fill_(int(types.SleepPolicy.AUTO_ALLOWED))
    d.qacc_warmstart.zero_()
    qpos = np.array([q_active, q_active], dtype=np.float32)
    qvel = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    tree_asleep = np.array([[sleep.K_AWAKE_VAL, 1], [0, 1]], dtype=np.int32)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    if m.nu:
      d.ctrl.assign(np.full((2, 1), 10.0, dtype=np.float32))

    def wake_check():
      d.tree_asleep.assign(tree_asleep)
      sleep.update_sleep(m, d)
      sleep.wake_tendon(m, d)
      d.tree_awake.fill_(-1)
      sleep.update_sleep(m, d)
      return d.tree_awake.numpy()

    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)
    mjwarp.kinematics(m, d)
    mjwarp.com_pos(m, d)
    mjwarp.tendon(m, d)
    self.assertGreater(float(d.cap_beta.numpy()[0].max()), 0.0)
    self.assertTrue(np.any(d.ten_Jslip.numpy()[0] != 0.0))

    # World 0 wakes tree 1; world 1 (both asleep) stays asleep.
    np.testing.assert_array_equal(wake_check(), [[1, 1], [0, 0]])
    mjd_c = mujoco.MjData(mjm)
    mjd_c.qpos[:], mjd_c.qvel[:] = qpos[0], qvel[0]
    if m.nu:
      mjd_c.ctrl[:] = 10.0
    mjd_c.tree_asleep[:], mjd_c.tree_awake[:] = tree_asleep[0], [1, 0]
    mujoco.mj_forward(mjm, mjd_c)
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)
    mjwarp.forward(m, d)
    np.testing.assert_array_equal(d.tree_awake.numpy()[0], mjd_c.tree_awake)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd_c.qacc, atol=5e-3, rtol=5e-3)

    # Disabled frictionloss/constraint, zero ten_Jslip, or inactive cap_beta == 0
    # keep tree 1 asleep.
    for bit in (int(types.DisableBit.FRICTIONLOSS), int(types.DisableBit.CONSTRAINT)):
      m.opt.disableflags |= bit
      self.assertEqual(int(wake_check()[0, 1]), 0)
      m.opt.disableflags &= ~bit
    jslip_saved = d.ten_Jslip.numpy().copy()
    d.ten_Jslip.zero_()
    self.assertEqual(int(wake_check()[0, 1]), 0)
    d.ten_Jslip.assign(jslip_saved)
    d.qpos.assign(np.array([q_inactive, q_inactive], dtype=np.float32))
    mjwarp.kinematics(m, d)
    mjwarp.com_pos(m, d)
    mjwarp.tendon(m, d)
    self.assertEqual(float(d.cap_beta.numpy()[0].max()), 0.0)
    self.assertEqual(int(wake_check()[0, 1]), 0)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_cone_hessian_sleeping_dense(self):
    """Dense Newton assembles the capstan cone Hessian when a lower tree sleeps."""
    arm = """
      <body pos="-1 0 0">
        <joint axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
        <body pos="0.2 0 0">
          <joint axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
          <body pos="0.2 0 0">
            <joint axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
          </body>
        </body>
      </body>
    """
    nworld = 32
    rng = np.random.default_rng(0)
    qpos = rng.uniform(-0.6, 0.6, (nworld, 2))
    qvel = rng.uniform(-3.0, 3.0, (nworld, 2))
    qfrc = rng.uniform(-30.0, 30.0, (nworld, 2))
    tree_asleep = np.array([0, sleep.K_AWAKE_VAL], dtype=np.int32)

    def run(with_arm, iterations):
      mjm, _, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <option solver="Newton" jacobian="dense" iterations="{iterations}" tolerance="1e-10">
            <flag contact="disable" sleep="{"enable" if with_arm else "disable"}"/>
          </option>
          <worldbody>
            {arm if with_arm else ""}
            <site name="s0" pos="0.9 0 0.2"/>
            <body pos="1 0 0">
              <joint axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
              <site name="s1" pos="0.1 0 0.05"/>
              <body pos="0.2 0 0">
                <joint axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
                <site name="s2" pos="0.1 0 -0.05"/>
                <site name="s3" pos="0.2 0 0.05"/>
              </body>
            </body>
          </worldbody>
          <tendon>
            <spatial stiffness="1e3">
              <site site="s0"/><site site="s1" capstan="0.5"/><site site="s2" capstan="0.5"/><site site="s3"/>
            </spatial>
          </tendon>
        </mujoco>
        """,
        nworld=nworld,
      )
      d.qacc_warmstart.zero_()
      na = mjm.nv - 2
      for field, val in ((d.qpos, qpos), (d.qvel, qvel), (d.qfrc_applied, qfrc)):
        full = np.zeros((nworld, mjm.nv))
        full[:, na:] = val
        field.assign(full)
      if with_arm:
        d.tree_asleep.assign(np.tile(tree_asleep, (nworld, 1)))
        sleep.update_sleep(m, d)
      mjwarp.forward(m, d)
      return mjm, d

    _, d = run(True, 1)
    _, d_ref = run(False, 1)
    np.testing.assert_allclose(d.qacc.numpy()[:, 3:], d_ref.qacc.numpy(), rtol=1e-3, atol=1e-3)

    mjm, d = run(True, 100)
    efc_type, efc_state, nefc = d.efc.type.numpy(), d.efc.state.numpy(), d.nefc.numpy()
    self.assertTrue(
      any(
        (
          efc_state[w, : nefc[w]][efc_type[w, : nefc[w]] == types.ConstraintType.FRICTION_CAPSTAN] == types.ConstraintState.CONE
        ).any()
        for w in range(nworld)
      )
    )
    qacc = d.qacc.numpy()
    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qpos[3:], mjd.qvel[3:], mjd.qfrc_applied[3:] = qpos[w], qvel[w], qfrc[w]
      mjd.tree_asleep[:], mjd.tree_awake[:] = tree_asleep, [0, 1]
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(qacc[w, 3:], mjd.qacc[3:], rtol=1e-3, atol=1e-3, err_msg=f"world {w}")

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)
  def test_capstan_inactive_independent_sleep(self, jacobian):
    """Inactive capstan tendons let trees sleep as self-cycles.

    Verifies they stay asleep on poke and wake on bend.
    """
    mjm, _, m, d = test_data.fixture(xml=self._capstan_straight_site_xml(), nworld=2, overrides={"opt.jacobian": jacobian})
    mjm.tree_sleep_policy[:] = int(types.SleepPolicy.AUTO_ALLOWED)
    m.tree_sleep_policy.fill_(int(types.SleepPolicy.AUTO_ALLOWED))
    d.qacc_warmstart.zero_()
    # World 0: tree 0 stationary, tree 1 moving -> tree 0 sleeps as self-cycle 0,
    # then bending wakes it.
    # World 1: both stationary -> both sleep as independent self-cycles [0, 1];
    # poking tree 1 leaves tree 0 asleep.
    qvel = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    d.qvel.assign(qvel)
    mjds = [mujoco.MjData(mjm) for _ in range(2)]
    mjds[0].qvel[:] = qvel[0]
    for _ in range(12):
      for mjd in mjds:
        mujoco.mj_step(mjm, mjd)
      mjwarp.step(m, d)
    self.assertEqual((float(d.cap_beta.numpy()[0, 0]), int(d.nisland.numpy()[0])), (0.0, 0))
    np.testing.assert_array_equal(d.tree_awake.numpy(), [[0, 1], [0, 0]])
    np.testing.assert_array_equal(d.tree_asleep.numpy()[1], [0, 1])
    np.testing.assert_array_equal(d.tree_asleep.numpy()[1], mjds[1].tree_asleep)

    # Deflect world 0 off-line (wakes tree 0); poke world 1 along-line (tree 0 stays asleep).
    qpos_next = d.qpos.numpy().copy()
    qpos_next[0, 2] = 0.2
    d.qpos.assign(qpos_next)
    d.qfrc_applied.assign(np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32))
    mjds[0].qpos[2] = 0.2
    mjds[1].qfrc_applied[1] = 2.0
    for mjd in mjds:
      mujoco.mj_step(mjm, mjd)
    mjwarp.step(m, d)
    np.testing.assert_array_equal(d.tree_awake.numpy(), [[1, 1], [0, 1]])
    for w, mjd in enumerate(mjds):
      np.testing.assert_array_equal(d.tree_awake.numpy()[w], mjd.tree_awake)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)
  def test_capstan_sleep_guard_without_island(self, jacobian):
    """Direct sleep.sleep() without island() blocks non-capstan rows.

    Allows sleep past asleep tendons.
    """
    extra = '<body pos="0 1 0"><joint type="slide" axis="1 0 0"/><geom size=".05" mass=".2"/></body>'
    mjm, _, m, d = test_data.fixture(
      xml=self._capstan_straight_site_xml(extra_body=extra), nworld=1, overrides={"opt.jacobian": jacobian}
    )
    mjm.tree_sleep_policy[:] = int(types.SleepPolicy.AUTO_ALLOWED)
    m.tree_sleep_policy.fill_(int(types.SleepPolicy.AUTO_ALLOWED))

    # Non-capstan EQUALITY row with nefc <= ncap and nisland == 0 blocks sleep.
    d.nefc.fill_(1)
    d.nisland.fill_(0)
    d.efc.type.fill_(int(types.ConstraintType.EQUALITY))
    d.tree_asleep.fill_(-1)
    d.tree_awake.fill_(1)
    sleep.sleep(m, d)
    np.testing.assert_array_equal(d.tree_asleep.numpy()[0], [-1, -1, -1])

    # Active bent capstan row on already-asleep trees [0, 1] lets awake tree 2 sleep.
    d2 = mjwarp.make_data(mjm, nworld=1)
    d2.qpos.assign(np.array([[0.0, 0.0, 0.2, 0.0]], dtype=np.float32))
    mjwarp.fwd_position(m, d2)
    self.assertGreater(float(d2.cap_beta.numpy()[0, 0]), 0.0)
    d2.tree_asleep.assign(np.array([[1, 0, -1]], dtype=np.int32))
    sleep.update_sleep(m, d2)
    mjwarp.fwd_position(m, d2)
    self.assertEqual(int(d2.nefc.numpy()[0]), 0)
    d2.nisland.fill_(0)
    d2.tree_island.fill_(-1)
    sleep.sleep(m, d2)
    np.testing.assert_array_equal(d2.tree_asleep.numpy()[0], [1, 0, 2])

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_disable_island_sleep(self):
    """With island='disable', an inactive capstan tendon sleeps like C.

    An active bend stays awake.
    """
    mjm, _, m, d = test_data.fixture(xml=self._capstan_straight_site_xml(island_enable=False), nworld=2)
    mjm.tree_sleep_policy[:] = int(types.SleepPolicy.AUTO_ALLOWED)
    m.tree_sleep_policy.fill_(int(types.SleepPolicy.AUTO_ALLOWED))
    d.qpos.assign(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]], dtype=np.float32))
    mjwarp.fwd_position(m, d)
    self.assertEqual(int(d.nefc.numpy()[0]), 0)
    np.testing.assert_array_equal(d.nisland.numpy(), [0, 0])
    d.tree_asleep.fill_(-1)
    sleep.sleep(m, d)
    sleep.update_sleep(m, d)
    np.testing.assert_array_equal(d.tree_asleep.numpy()[0], [0, 1])

    for w, qz in enumerate((0.0, 0.2)):
      mjd = mujoco.MjData(mjm)
      mjd.qpos[2] = qz
      for _ in range(12):
        mujoco.mj_step(mjm, mjd)
      np.testing.assert_array_equal(d.tree_awake.numpy()[w], mjd.tree_awake)
    np.testing.assert_array_equal(d.tree_awake.numpy(), [[0, 0], [1, 1]])

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.parameters("Euler", "discrete")
  def test_wake_tendon_capstan_three_tree(self, integrator):
    """3-tree capstan tendon matches C mj_wakeTendon.

    Gated off under Euler, wakes via discrete metric.
    """
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="{integrator}" gravity="0 0 0">
          <flag sleep="enable" contact="disable"/>
        </option>
        <worldbody>
          <body><joint type="slide" axis="1 0 0"/><geom size=".05" mass=".2"/><site name="s0"/></body>
          <body pos=".5 0 .3"><joint type="slide" axis="0 0 1"/><geom size=".05" mass=".2"/><site name="s1"/></body>
          <body pos="1 0 0"><joint type="slide" axis="1 0 0"/><geom size=".05" mass=".2"/><site name="s2"/></body>
        </worldbody>
        <tendon>
          <spatial stiffness="50" springlength="0 2">
            <site site="s0"/><site site="s1" capstan="0.4"/><site site="s2"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=3,
    )
    self.assertEqual(int(mjm.tendon_treenum[0]), 3)
    np.testing.assert_array_equal(mjm.tree_sleep_policy, int(types.SleepPolicy.AUTO_NEVER))
    mjm.tree_sleep_policy[:] = int(types.SleepPolicy.AUTO_ALLOWED)
    m.tree_sleep_policy.fill_(int(types.SleepPolicy.AUTO_ALLOWED))
    asleep = np.array([[sleep.K_AWAKE_VAL, 1, 2], [0, 1, sleep.K_AWAKE_VAL], [0, 1, 2]], dtype=np.int32)
    d.tree_asleep.assign(asleep)
    sleep.update_sleep(m, d)
    mjwarp.kinematics(m, d)
    mjwarp.com_pos(m, d)
    mjwarp.tendon(m, d)
    self.assertTrue(np.all(d.cap_beta.numpy()[:2, 0] > 0.0))
    sleep.wake_tendon(m, d)
    d.tree_awake.fill_(-1)
    sleep.update_sleep(m, d)
    awake = d.tree_awake.numpy()
    for w, init_awake, exp in (
      (0, [1, 0, 0], [1, 1, 1] if integrator == "discrete" else [1, 0, 0]),
      (1, [0, 0, 1], [1, 1, 1] if integrator == "discrete" else [0, 0, 1]),
    ):
      mjd = mujoco.MjData(mjm)
      mjd.tree_asleep[:], mjd.tree_awake[:] = asleep[w], init_awake
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_array_equal(awake[w], exp)
      np.testing.assert_array_equal(awake[w], mjd.tree_awake)
    np.testing.assert_array_equal(awake[2], [0, 0, 0])

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_sleep_zeroes_qacc_smooth(self):
    """sleep.sleep zeroes qacc and qacc_smooth for newly sleeping trees only."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option sleep_tolerance="0.05"><flag sleep="enable" island="enable"/></option>
        <worldbody>
          <site name="sw" pos="-.5 0 0"/><site name="peg" pos="0 0 .4"/>
          <body pos=".5 0 0"><joint type="slide" axis="1 0 0"/><geom size=".1"/><site name="s0"/></body>
          <body pos="1.5 0 0"><joint type="slide" axis="1 0 0"/><geom size=".1"/></body>
          <body pos="2.5 0 0"><joint type="slide" axis="1 0 0"/><geom size=".1"/></body>
        </worldbody>
        <tendon><spatial stiffness="10"><site site="sw"/><site site="peg" capstan="0.4"/><site site="s0"/></spatial></tendon>
      </mujoco>
      """,
      nworld=2,
    )
    self.assertEqual(m.ncap, 1)
    d.nefc.fill_(1)
    d.nisland.fill_(1)
    d.tree_island.assign(np.tile([0, -1, -1], (2, 1)))
    d.tree_asleep.assign(np.array([[-1, -1, -3], [-3, -3, -3]], dtype=np.int32))
    d.qvel.zero_()
    d.qacc.fill_(-1.0)
    d.qacc_smooth.fill_(-9.81)
    sleep.sleep(m, d)
    np.testing.assert_array_equal(d.tree_asleep.numpy(), [[0, 1, -2], [-2, -2, -2]])
    np.testing.assert_allclose(d.qacc.numpy(), [[0.0, 0.0, -1.0], [-1.0, -1.0, -1.0]], rtol=1e-5)
    np.testing.assert_allclose(d.qacc_smooth.numpy(), [[0.0, 0.0, -9.81], [-9.81, -9.81, -9.81]], rtol=1e-5)


# An actuated 2-hinge arm (tree 0, dofs 0-1) plus two free bodies
# (tree 1, dofs 2-7 and tree 2, dofs 8-13).
_ARM_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body>
      <joint name="j0" type="hinge"/>
      <geom type="capsule" fromto="0 0 0 0 0 .3" size=".05"/>
      <body pos="0 0 .3">
        <joint name="j1" type="hinge"/>
        <geom type="capsule" fromto="0 0 0 0 0 .3" size=".05"/>
      </body>
    </body>
    <body pos="1 0 1"><freejoint/><geom name="ball0" type="sphere" size=".1"/></body>
    <body pos="2 0 1"><freejoint/><geom name="ball1" type="sphere" size=".1"/></body>
  </worldbody>
  <actuator>
    <motor joint="j0"/>
    <motor joint="j1"/>
  </actuator>
</mujoco>
"""


def _awake_dofs(m, d):
  """The DOFs of awake trees: a mask per world and their count."""
  awake = d.tree_awake.numpy()[:, m.dof_treeid.numpy()] == 1
  return awake, awake.sum(axis=1)


def _step_captured(m: types.Model, d: types.Data, nstep: int):
  with wp.ScopedCapture() as capture:
    mjwarp.step(m, d)
  for _ in range(nstep):
    wp.capture_launch(capture.graph)


class WakeTest(parameterized.TestCase):
  """Forces and contacts wake the trees they involve."""

  def test_applied_force_wakes_tree_per_world(self):
    """qfrc_applied on a free-body DOF wakes its whole tree, independently per world."""
    _, _, m, d = test_data.fixture(xml=_ARM_XML, nworld=2)

    # 1. Set all trees asleep initially
    d.tree_awake.fill_(0)
    d.tree_asleep.fill_(0)

    # 2. Apply force to dof 2 (belongs to tree 1) in world 0
    qfrc = d.qfrc_applied.numpy()
    qfrc[0, 2] = 1.0
    d.qfrc_applied = wp.array(qfrc, dtype=float)

    # 3. Run sleep.wake to wake up trees with forces
    sleep.wake(m, d)
    sleep.update_sleep(m, d)

    # world 0: arm (2) + free body 1 (6) = 8; world 1: arm only = 2
    awake, nawake = _awake_dofs(m, d)
    np.testing.assert_array_equal(nawake, [8, 2])
    self.assertTrue(awake[0, :8].all())
    self.assertFalse(awake[1, 2:].any())

  def _fake_contact(self, d, g0, g1, contact_type=int(types.ContactType.CONSTRAINT)):
    d.nacon = wp.array([1], dtype=int)
    geom = d.contact.geom.numpy()
    geom[0] = (g0, g1)
    d.contact.geom = wp.array(geom, dtype=wp.vec2i)
    d.contact.worldid = wp.array(np.zeros(d.naconmax, dtype=int), dtype=int)
    ctype = d.contact.type.numpy()
    ctype[0] = contact_type
    d.contact.type = wp.array(ctype, dtype=int)

  def _set_body_moving(self, m, d, geomid, speed=1.0):
    bodyid = m.geom_bodyid.numpy()[geomid]
    cvel = d.cvel.numpy()
    cvel[0, bodyid, 3] = speed  # linear-x component of spatial velocity
    d.cvel = wp.array(cvel, dtype=wp.spatial_vector)

  def test_moving_contact_wakes_both_trees(self):
    """A contact with a moving body activates the trees of both involved geoms."""
    mjm, _, m, d = test_data.fixture(xml=_ARM_XML)
    ball0 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ball0")
    ball1 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ball1")

    # 1. Set tree 1 (ball0) awake initially, tree 0 and 2 asleep (pointing to themselves)
    asleep = np.array([[0, sleep.K_AWAKE_VAL, 2]], dtype=np.int32)
    d.tree_asleep = wp.array(asleep, dtype=int)
    sleep.update_sleep(m, d)

    self._fake_contact(d, ball0, ball1)

    sleep.wake_collision(m, d)
    sleep.update_sleep(m, d)

    # both free bodies awake = 6 + 6 = 12 DOFs
    self.assertEqual(_awake_dofs(m, d)[1][0], 12)

  def test_cleared_contact_does_not_wake(self):
    """A contact with cleared type bits does not wake sleeping trees."""
    mjm, _, m, d = test_data.fixture(xml=_ARM_XML)
    ball0 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ball0")
    ball1 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ball1")

    d.tree_asleep = wp.array(np.array([[0, sleep.K_AWAKE_VAL, 2]], dtype=np.int32), dtype=int)
    sleep.update_sleep(m, d)

    self._fake_contact(d, ball0, ball1, contact_type=0)

    sleep.wake_collision(m, d)
    sleep.update_sleep(m, d)

    # only ball0 (tree 1) stays awake
    self.assertEqual(_awake_dofs(m, d)[1][0], 6)

  def test_resting_contact_does_not_wake(self):
    """A contact where both bodies are at rest does not wake them."""
    mjm, _, m, d = test_data.fixture(xml=_ARM_XML)
    ball0 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ball0")
    ball1 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ball1")

    # 1. Set all trees asleep initially
    asleep = np.array([[0, 1, 2]], dtype=np.int32)
    d.tree_asleep = wp.array(asleep, dtype=int)
    sleep.update_sleep(m, d)

    self._fake_contact(d, ball0, ball1)

    sleep.wake_collision(m, d)
    sleep.update_sleep(m, d)

    # both stay asleep
    self.assertEqual(_awake_dofs(m, d)[1][0], 0)

  def test_static_geom_does_not_wake(self):
    """A contact with a static (world) geom only wakes the dynamic side."""
    mjm, _, m, d = test_data.fixture(xml=_ARM_XML)
    floor = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    ball0 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ball0")

    # 1. Set ball0 (tree 1) awake, tree 0 and 2 asleep
    asleep = np.array([[0, sleep.K_AWAKE_VAL, 2]], dtype=np.int32)
    d.tree_asleep = wp.array(asleep, dtype=int)
    sleep.update_sleep(m, d)

    self._fake_contact(d, floor, ball0)

    sleep.wake_collision(m, d)
    sleep.update_sleep(m, d)

    # only tree 1 (ball0) wakes -> 6 DOFs
    self.assertEqual(_awake_dofs(m, d)[1][0], 6)

  @parameterized.parameters(1, 2)
  def test_wake_equality_before_make_constraint(self, nworld):
    """Verify waking sleeping AUTO trees via equalities creates their constraints immediately."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" sleep_tolerance="100">
          <flag sleep="enable" warmstart="disable"/>
        </option>
        <worldbody>
          <body name="mocap_anchor" mocap="true" pos="0 0 1"/>
          <body name="b0" pos="0 0 1">
            <joint name="j0" type="slide" range="-0.05 0.05" frictionloss="1.0"/>
            <geom size="0.1" mass="1.0"/>
          </body>
          <body name="b1" pos="0.5 0 1">
            <joint name="j1" type="slide" frictionloss="1.5"/>
            <geom size="0.1" mass="1.0"/>
          </body>
        </worldbody>
        <equality>
          <weld body1="mocap_anchor" body2="b0" active="false"/>
          <joint joint1="j0" joint2="j1" polycoef="0.1 1 0 0 0" active="false"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
    )
    # Let both independent trees settle to sleep before activating any equality.
    _step_captured(m, d, 1 + types.MJ_MINAWAKE)
    np.testing.assert_array_equal(d.tree_awake.numpy(), 0)

    eq_active = np.zeros((nworld, 2), dtype=bool)
    mocap_pos = d.mocap_pos.numpy().copy()

    # World 0 wakes sleeping b0 through a mocap weld.
    eq_active[0, 0] = True
    mocap_pos[0, 0] = [0.0, 0.0, 1.2]
    if nworld == 2:
      # World 1 wakes both sleeping b0 and b1 (in distinct sleep cycles) through a joint equality.
      eq_active[1, 1] = True

    d.eq_active.assign(eq_active)
    d.mocap_pos.assign(mocap_pos)

    d.ne.fill_(-1)
    d.nf.fill_(-1)
    d.nl.fill_(-1)
    d.nefc.fill_(-1)
    d.qacc.fill_(wp.inf)
    mjwarp.forward(m, d)

    ne = d.ne.numpy()
    nf = d.nf.numpy()
    nl = d.nl.numpy()
    nefc = d.nefc.numpy()
    tree_awake = d.tree_awake.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      mjd_ref = mujoco.MjData(mjm)
      for _ in range(1 + types.MJ_MINAWAKE):
        mujoco.mj_step(mjm, mjd_ref)
      mjd_ref.eq_active[:] = eq_active[w]
      mjd_ref.mocap_pos[:] = mocap_pos[w]
      mujoco.mj_forward(mjm, mjd_ref)

      self.assertGreater(mjd_ref.ne, 0)
      self.assertGreater(mjd_ref.nf, 0)
      self.assertEqual(ne[w], mjd_ref.ne)
      self.assertEqual(nf[w], mjd_ref.nf)
      self.assertEqual(nl[w], mjd_ref.nl)
      self.assertEqual(nefc[w], mjd_ref.nefc)
      np.testing.assert_array_equal(tree_awake[w], mjd_ref.tree_awake)
      np.testing.assert_allclose(qacc[w], mjd_ref.qacc, atol=1e-4, rtol=1e-4)

    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters(1, 2)
  def test_batched_tree_sleep_policy(self, nworld):
    """Verify batched tree_sleep_policy applies AUTO vs AUTO_NEVER per world."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" sleep_tolerance="100">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body pos="-1 0 1">
            <joint type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body pos="1 0 1">
            <joint type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      batch_sizes={"tree_sleep_policy": nworld},
    )
    policy = np.array(
      [
        [int(types.SleepPolicy.AUTO), int(types.SleepPolicy.AUTO_NEVER)],
        [int(types.SleepPolicy.AUTO_NEVER), int(types.SleepPolicy.AUTO)],
      ][:nworld],
      dtype=np.int32,
    )
    m.tree_sleep_policy.assign(policy)
    self.assertEqual(m.tree_sleep_policy.shape, (nworld, 2))

    _step_captured(m, d, 1 + types.MJ_MINAWAKE)
    tree_awake = d.tree_awake.numpy()
    np.testing.assert_array_equal(tree_awake[0], [0, 1])
    if nworld == 2:
      np.testing.assert_array_equal(tree_awake[1], [1, 0])

  @parameterized.parameters(1, 2)
  def test_sleeping_constraint_culling(self, nworld):
    """Verify sleeping AUTO trees emit zero equality, friction, and limit constraint rows."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" sleep_tolerance="100">
          <flag sleep="enable" warmstart="disable"/>
        </option>
        <worldbody>
          <body pos="0 0 1">
            <joint name="j0" type="slide" limited="true" range="-0.05 0.05" frictionloss="1.0"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body pos="1 0 1">
            <joint name="j1" type="slide" limited="true" range="-0.05 0.05" frictionloss="1.0"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t0" limited="true" range="-0.02 0.02" frictionloss="0.5">
            <joint joint="j0" coef="1"/>
          </fixed>
          <fixed name="t1" limited="true" range="-0.02 0.02" frictionloss="0.5">
            <joint joint="j1" coef="1"/>
          </fixed>
        </tendon>
        <equality>
          <joint joint1="j0" polycoef="0.1 0 0 0 0"/>
          <joint joint1="j1" polycoef="0.1 0 0 0 0"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
      batch_sizes={"tree_sleep_policy": nworld},
    )
    # Keep tree 1 awake in world 0 and both trees asleep in world 1.
    policy = np.array(
      [
        [int(types.SleepPolicy.AUTO), int(types.SleepPolicy.AUTO_NEVER)],
        [int(types.SleepPolicy.AUTO), int(types.SleepPolicy.AUTO)],
      ][:nworld],
      dtype=np.int32,
    )
    m.tree_sleep_policy.assign(policy)
    _step_captured(m, d, 1 + types.MJ_MINAWAKE)

    # Displace joints past limits so awake trees emit equality, friction, and limit rows.
    qpos = d.qpos.numpy().copy()
    qpos[:, :] = 0.08
    d.qpos.assign(qpos)
    d.ne.fill_(-1)
    d.nf.fill_(-1)
    d.nl.fill_(-1)
    d.nefc.fill_(-1)
    mjwarp.forward(m, d)

    ne = d.ne.numpy()
    nf = d.nf.numpy()
    nl = d.nl.numpy()
    nefc = d.nefc.numpy()
    # World 0: only awake tree 1 emits rows (1 eq + 2 friction + 2 limit = 5).
    self.assertEqual(ne[0], 1)
    self.assertEqual(nf[0], 2)
    self.assertEqual(nl[0], 2)
    self.assertEqual(nefc[0], 5)
    if nworld == 2:
      # World 1: both trees are asleep -> zero constraint rows.
      self.assertEqual(ne[1], 0)
      self.assertEqual(nf[1], 0)
      self.assertEqual(nl[1], 0)
      self.assertEqual(nefc[1], 0)

  @parameterized.product(
    nworld=(1, 2),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_discrete_sleep_solver(self, nworld, jacobian):
    """Verify DISCRETE + SLEEP solves without NaN when some trees are asleep."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" sleep_tolerance="100">
          <flag sleep="enable" warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          <body pos="0 0 0.08">
            <joint name="j0" type="slide" axis="0 0 1"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body pos="1 0 0.5">
            <joint name="j1" type="slide" axis="0 0 1"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.jacobian": jacobian},
    )
    # Put tree 1 asleep after initializing kinematics while keeping tree 0 awake in floor contact.
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    mjd.tree_asleep[1] = 1
    d = mjwarp.put_data(mjm, mjd, nworld=nworld)
    if nworld == 2:
      qpos = d.qpos.numpy().copy()
      qpos[1, 0] = -0.02
      d.qpos.assign(qpos)

    d.qacc.fill_(wp.inf)
    mjwarp.forward(m, d)
    qacc = d.qacc.numpy()
    self.assertTrue(np.all(np.isfinite(qacc)))
    for w in range(nworld):
      mjd_ref = mujoco.MjData(mjm)
      mjd_ref.qpos[:] = d.qpos.numpy()[w]
      mujoco.mj_forward(mjm, mjd_ref)
      np.testing.assert_allclose(qacc[w, 0], mjd_ref.qacc[0], atol=1e-3, rtol=1e-3)
      self.assertEqual(qacc[w, 1], 0.0)
    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters(1, 2)
  def test_static_base_smooth_sleep_skip(self, nworld):
    """Static-base sleeping chains are skipped by branch and subtree smooth kernels."""
    mjm, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body name="base0" pos="0 0 0">
            <geom size="0.05"/>
            <body name="link0" pos="0 0 0.2">
              <joint name="j0" type="hinge" axis="0 1 0"/>
              <geom pos="0.1 0 0" size="0.05" mass="1"/>
            </body>
          </body>
          <body name="base1" pos="1 0 0">
            <geom size="0.05"/>
            <body name="link1" pos="0 0 0.2">
              <joint name="j1" type="hinge" axis="0 1 0"/>
              <geom pos="0.1 0 0" size="0.05" mass="1"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    # Static bases map to their unique child tree in body_subtree_treeid.
    base0 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "base0")
    base1 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "base1")
    link1 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "link1")
    subtree_treeid = m.body_subtree_treeid.numpy()
    self.assertEqual(subtree_treeid[base0], 0)
    self.assertEqual(subtree_treeid[base1], 1)

    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    mjd.tree_asleep[1] = 1
    d = mjwarp.put_data(mjm, mjd, nworld=nworld)

    qpos = d.qpos.numpy().copy()
    qvel = d.qvel.numpy().copy()
    qpos[0, 0] = 0.3
    qvel[0, 0] = 1.5
    if nworld == 2:
      qpos[1, 0] = -0.6
      qvel[1, 0] = -2.0
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    # Sentinel values on sleeping static base and dynamic link should remain untouched.
    crb_init = d.crb.numpy().copy()
    cvel_init = d.cvel.numpy().copy()
    crb_sentinel = crb_init.copy()
    crb_sentinel[:, base1, 0] = 123.0
    crb_sentinel[:, link1, 0] = 456.0
    cvel_sentinel = cvel_init.copy()
    cvel_sentinel[:, link1, 0] = 789.0
    d.crb.assign(crb_sentinel)
    d.cvel.assign(cvel_sentinel)

    mjwarp.kinematics(m, d)
    mjwarp.com_pos(m, d)
    mjwarp.crb(m, d)
    mjwarp.com_vel(m, d)
    mjwarp.rne(m, d)

    np.testing.assert_array_equal(d.crb.numpy()[:, base1, 0], 123.0)
    np.testing.assert_array_equal(d.crb.numpy()[:, link1, 0], 456.0)
    np.testing.assert_array_equal(d.cvel.numpy()[:, link1, 0], 789.0)

    # Awake branch matches MuJoCo CPU.
    qfrc_bias = d.qfrc_bias.numpy()
    for w in range(nworld):
      mjd_ref = mujoco.MjData(mjm)
      mjd_ref.qpos[0] = qpos[w, 0]
      mjd_ref.qvel[0] = qvel[w, 0]
      mujoco.mj_forward(mjm, mjd_ref)
      np.testing.assert_allclose(qfrc_bias[w, 0], mjd_ref.qfrc_bias[0], rtol=1e-4, atol=1e-4)
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_bias[0, 0], qfrc_bias[1, 0]))

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters(1, 2)
  def test_camlight_sensor_sleep_state(self, nworld):
    """Sensors on trackcom/targetbody/targetbodycom cameras follow target and subtree sleep."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <site name="ref" pos="0 0 1"/>
          <camera name="world_trackcom" pos="0 -3 2" mode="trackcom"/>
          <camera name="world_tgt_mover" pos="0 -3 2" mode="targetbody" target="mover"/>
          <body name="base" pos="1 0 0">
            <geom size=".1"/>
            <camera name="base_trackcom" pos="0 -2 1" mode="trackcom"/>
            <body name="mover">
              <joint type="slide" axis="1 0 0"/>
              <geom size=".1" mass="1"/>
            </body>
          </body>
          <body name="idle_base" pos="-3 0 0">
            <geom size=".1"/>
            <camera name="idle_trackcom" pos="0 -2 1" mode="trackcom"/>
            <body>
              <joint type="slide" axis="1 0 0"/>
              <geom size=".1" mass="1"/>
            </body>
          </body>
          <body pos="0 3 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size=".1" mass="1"/>
            <camera name="sleep_tgt_base" pos="0 -1 2" mode="targetbodycom" target="base"/>
          </body>
        </worldbody>
        <sensor>
          <framepos name="cam_world_pos" objtype="camera" objname="world_trackcom" reftype="site" refname="ref"/>
          <framepos name="cam_base_pos" objtype="camera" objname="base_trackcom" reftype="site" refname="ref"/>
          <framezaxis name="cam_sleep_z" objtype="camera" objname="sleep_tgt_base" reftype="site" refname="ref"/>
          <framezaxis name="cam_world_tgt_z" objtype="camera" objname="world_tgt_mover" reftype="site" refname="ref"/>
          <framepos name="cam_idle_pos" objtype="camera" objname="idle_trackcom" reftype="site" refname="ref"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )
    mjd.tree_asleep[1] = 1
    mjd.tree_asleep[2] = 2
    d = mjwarp.put_data(mjm, mjd, nworld=nworld)

    qpos = d.qpos.numpy().copy()
    qpos[0, 0] = 1.5
    if nworld == 2:
      qpos[1, 0] = -2.0
    d.qpos.assign(qpos)

    mjwarp.kinematics(m, d)
    mjwarp.com_pos(m, d)
    mjwarp.camlight(m, d)
    d.sensordata.fill_(wp.inf)
    mjwarp.sensor_pos(m, d)

    sensordata = d.sensordata.numpy()
    nbody_awake = d.nbody_awake.numpy()
    for w in range(nworld):
      self.assertLess(nbody_awake[w], mjm.nbody)
      mjd_ref = mujoco.MjData(mjm)
      mjd_ref.qpos[:] = qpos[w]
      mujoco.mj_forward(mjm, mjd_ref)
      np.testing.assert_allclose(sensordata[w, :12], mjd_ref.sensordata[:12], rtol=1e-5, atol=1e-5)
      self.assertTrue(np.all(np.isinf(sensordata[w, 12:15])))
    if nworld == 2:
      self.assertFalse(np.allclose(sensordata[0, :12], sensordata[1, :12]))

  @parameterized.parameters(1, 2)
  def test_metric_flex_partial_sleep_discrete(self, nworld):
    """Verify partially-awake metric-coupled flexes wake as a unit under DISCRETE."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" sleep_tolerance="0.05">
          <flag sleep="enable" gravity="disable" contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="cloth" count="2 2 1" spacing=".05 .05 .05"
                    radius=".01" dim="2" mass=".2">
            <elasticity young="1e3" poisson="0.2" damping="0.2" elastic2d="both" thickness="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertEqual(m.neq, 0)
    self.assertTrue(m.has_flex_stiff)
    self.assertTrue(bool(m.flex_eff_possible.numpy()[0]))

    # All-awake and all-asleep fast paths leave woke == 0.
    woke = wp.zeros(1, dtype=int)
    sleep.wake(m, d, woke=woke)
    self.assertEqual(int(woke.numpy()[0]), 0)
    sleep.wake_equality(m, d, woke=woke)
    self.assertEqual(int(woke.numpy()[0]), 0)

    all_asleep = np.tile(np.arange(mjm.ntree, dtype=np.int32), (nworld, 1))
    d.tree_asleep.assign(all_asleep)
    sleep.update_sleep(m, d)
    woke.zero_()
    sleep.wake(m, d, woke=woke)
    self.assertEqual(int(woke.numpy()[0]), 0)
    sleep.wake_equality(m, d, woke=woke)
    self.assertEqual(int(woke.numpy()[0]), 0)

    # Part 1: sleep.wake wakes all sleeping trees of a partially-awake metric flex.
    # World 0: tree 0 awake, trees 1..3 in separate sleeping self-cycles.
    # World 1 (when nworld == 2): all 4 trees asleep (must remain asleep).
    tree_asleep = all_asleep.copy()
    tree_asleep[0, 0] = -10
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)
    expected_before = [1, 0] if nworld == 2 else [1]
    np.testing.assert_array_equal(d.ntree_awake.numpy(), expected_before)

    woke.zero_()
    sleep.wake(m, d, woke=woke)
    sleep.update_sleep(m, d)
    self.assertEqual(int(woke.numpy()[0]), 1)
    tree_awake = d.tree_awake.numpy()
    np.testing.assert_array_equal(tree_awake[0], 1)
    np.testing.assert_array_equal(d.tree_asleep.numpy()[0], -10)
    if nworld == 2:
      np.testing.assert_array_equal(tree_awake[1], 0)
      self.assertFalse(np.array_equal(tree_awake[0], tree_awake[1]))

    # Part 2: sleep.wake_equality with m.neq == 0 wakes remaining trees of a
    # partially-awake metric flex even when tree_awake[0, 0] is still stale (0).
    d.tree_asleep.assign(all_asleep)
    sleep.update_sleep(m, d)
    np.testing.assert_array_equal(d.tree_awake.numpy()[0], 0)
    tree_asleep_stale = all_asleep.copy()
    tree_asleep_stale[0, 0] = -12
    d.tree_asleep.assign(tree_asleep_stale)

    woke.zero_()
    sleep.wake_equality(m, d, woke=woke)
    sleep.update_sleep(m, d)
    self.assertEqual(int(woke.numpy()[0]), 1)
    tree_awake_eq = d.tree_awake.numpy()
    np.testing.assert_array_equal(tree_awake_eq[0], 1)
    np.testing.assert_array_equal(d.tree_asleep.numpy()[0], -12)
    if nworld == 2:
      np.testing.assert_array_equal(tree_awake_eq[1], 0)
      self.assertFalse(np.array_equal(tree_awake_eq[0], tree_awake_eq[1]))

    # Part 3: multi-flex (nflex == 2) collision-triggered wake through fwd_position with m.neq == 0.
    # f0 spans (b0, b1, b2) and f1 spans (b1, b3, b4) with non-zero flex_vertadr[1] == 3.
    # Striker hits b3 in f1 (world 0 only), so pass 1 wakes f1 (including shared b1) and pass 2 wakes f0.
    mjm2, _, m2, d2 = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" sleep_tolerance="0.05">
          <flag sleep="enable" gravity="disable"/>
        </option>
        <worldbody>
          <body name="b0" pos="-.05 .05 0">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="b1">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="b2" pos="-.05 -.05 0">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="b3" pos=".05 .05 0">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="b4" pos=".05 -.05 0">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="striker" pos=".05 .05 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size=".02" mass=".05"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="f0" dim="2" radius=".01" body="b0 b1 b2"
                vertex="0 0 0  0 0 0  0 0 0" element="0 1 2">
            <elasticity young="1e3" poisson="0.2" damping="0.2" elastic2d="both" thickness="0.01"/>
          </flex>
          <flex name="f1" dim="2" radius=".01" body="b1 b3 b4"
                vertex="0 0 0  0 0 0  0 0 0" element="0 1 2">
            <elasticity young="1e3" poisson="0.2" damping="0.2" elastic2d="both" thickness="0.01"/>
          </flex>
        </deformable>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertEqual(m2.neq, 0)
    self.assertEqual(m2.nflex, 2)
    self.assertGreater(int(m2.flex_vertadr.numpy()[1]), 0)
    np.testing.assert_array_equal(m2.flex_eff_possible.numpy(), [True, True])

    qpos2 = d2.qpos.numpy().copy()
    if nworld == 2:
      qpos2[1, -1] = 0.5  # move striker away from f1 in world 1 so no collision occurs
    d2.qpos.assign(qpos2)

    # Put all 5 flex vertex trees (0..4) into separate sleeping self-cycles; striker (tree 5) stays awake.
    tree_asleep2 = d2.tree_asleep.numpy().copy()
    for t in range(5):
      tree_asleep2[:, t] = t
    d2.tree_asleep.assign(tree_asleep2)
    sleep.update_sleep(m2, d2)
    np.testing.assert_array_equal(d2.ntree_awake.numpy(), 1)

    mjwarp.fwd_position(m2, d2)
    tree_awake2 = d2.tree_awake.numpy()
    np.testing.assert_array_equal(tree_awake2[0], 1)
    self.assertEqual(int(d2.ntree_awake.numpy()[0]), mjm2.ntree)
    if nworld == 2:
      np.testing.assert_array_equal(tree_awake2[1, :5], 0)
      self.assertEqual(int(d2.ntree_awake.numpy()[1]), 1)
      self.assertFalse(np.array_equal(tree_awake2[0], tree_awake2[1]))

    # TODO(team): remove once mujoco >= 4.2.1 is required.
    if util_pkg.check_version("mujoco>=4.2.1"):
      for w in range(nworld):
        mjd_ref = mujoco.MjData(mjm2)
        mjd_ref.qpos[:] = qpos2[w]
        mujoco.mj_forward(mjm2, mjd_ref)
        mjd_ref.tree_asleep[:5] = np.arange(5)
        mjd_ref.tree_awake[:5] = 0
        # Trigger mj_updateSleep via mj_kinematics by waking only the striker (tree 5).
        mjd_ref.tree_asleep[5] = 5
        mujoco.mj_kinematics(mjm2, mjd_ref)
        self.assertEqual(mjd_ref.ntree_awake, 1)
        mujoco.mj_fwdPosition(mjm2, mjd_ref)
        np.testing.assert_array_equal(tree_awake2[w], mjd_ref.tree_awake)

    # Part 4: non-metric flex (flex_eff_possible == False) stays partially asleep under DISCRETE
    # even when a metric flex is also present (so _wake_metric_flex launches on device).
    mjm3, _, m3, d3 = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete">
          <flag sleep="enable" gravity="disable" contact="disable"/>
        </option>
        <worldbody>
          <body name="a0" pos="-.05 .05 0">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="a1">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="a2" pos="-.05 -.05 0">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="p0" pos=".5 0 0">
            <joint type="slide" axis="1 0 0"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="p1" pos=".55 0 0">
            <joint type="slide" axis="1 0 0"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="f_met" dim="2" radius=".01" body="a0 a1 a2"
                vertex="0 0 0  0 0 0  0 0 0" element="0 1 2">
            <elasticity young="1e3" poisson="0.2" damping="0.2" elastic2d="both" thickness="0.01"/>
          </flex>
          <flex name="f_nonmet" dim="0" radius=".01" body="p0 p1"
                vertex="0 0 0  0 0 0" element="0 1"/>
        </deformable>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertTrue(m3.has_flex_stiff)
    np.testing.assert_array_equal(m3.flex_eff_possible.numpy(), [True, False])
    m3.tree_sleep_policy.fill_(int(types.SleepPolicy.AUTO_ALLOWED))
    tree_asleep3 = np.tile(np.arange(mjm3.ntree, dtype=np.int32), (nworld, 1))
    tree_asleep3[0, 3] = -10  # p0 awake, p1 asleep; f_met (0..2) all asleep
    d3.tree_asleep.assign(tree_asleep3)
    sleep.update_sleep(m3, d3)
    woke.zero_()
    sleep.wake(m3, d3, woke=woke)
    sleep.wake_equality(m3, d3, woke=woke)
    sleep.update_sleep(m3, d3)
    self.assertEqual(int(woke.numpy()[0]), 0)
    np.testing.assert_array_equal(d3.tree_awake.numpy()[0], [0, 0, 0, 1, 0])

    # Part 5: coexisting equality (m.neq > 0) and tendon wakes complete the metric flex as a unit.
    mjm4, _, m4, d4 = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete">
          <flag sleep="enable" gravity="disable" contact="disable"/>
        </option>
        <worldbody>
          <body name="b0" pos="-.05 .05 0">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
            <site name="s0"/>
          </body>
          <body name="b1">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="b2" pos="-.05 -.05 0">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="driver" pos="-.05 .05 0">
            <joint type="slide" axis="1 0 0"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
            <site name="sd"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="f0" dim="2" radius=".01" body="b0 b1 b2"
                vertex="0 0 0  0 0 0  0 0 0" element="0 1 2">
            <elasticity young="1e3" poisson="0.2" damping="0.2" elastic2d="both" thickness="0.01"/>
          </flex>
        </deformable>
        <equality>
          <connect body1="driver" body2="b0" anchor="0 0 0"/>
        </equality>
        <tendon>
          <spatial name="ten" frictionloss="1">
            <site site="s0"/><site site="sd"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertEqual(m4.neq, 1)
    self.assertTrue(m4.has_flex_stiff)

    # World 0: flex trees 0..2 in separate self-cycles, driver (tree 3) awake.
    # World 1: all 4 trees asleep in one unified sleep cycle [1, 2, 3, 0] (must stay asleep).
    tree_asleep4 = np.tile(np.arange(mjm4.ntree, dtype=np.int32), (nworld, 1))
    tree_asleep4[0, 3] = -10
    if nworld == 2:
      tree_asleep4[1] = [1, 2, 3, 0]
    d4.tree_asleep.assign(tree_asleep4)
    sleep.update_sleep(m4, d4)
    woke.zero_()
    sleep.wake_equality(m4, d4, woke=woke)
    sleep.update_sleep(m4, d4)
    self.assertEqual(int(woke.numpy()[0]), 1)
    np.testing.assert_array_equal(d4.tree_awake.numpy()[0], 1)
    if nworld == 2:
      np.testing.assert_array_equal(d4.tree_awake.numpy()[1], 0)

    # Same setup via sleep.wake_tendon directly (without calling wake_equality).
    d4.tree_asleep.assign(tree_asleep4)
    sleep.update_sleep(m4, d4)
    woke.zero_()
    sleep.wake_tendon(m4, d4, woke=woke)
    sleep.update_sleep(m4, d4)
    self.assertEqual(int(woke.numpy()[0]), 1)
    np.testing.assert_array_equal(d4.tree_awake.numpy()[0], 1)
    if nworld == 2:
      np.testing.assert_array_equal(d4.tree_awake.numpy()[1], 0)

    # Part 6: active EqType.FLEXSTRAIN equality on a non-elastic flex (m.has_flex_stiff == False)
    # woken transitively by CONNECT under DISCRETE, exercising the eq_active_in loop in _wake_metric_flex.
    mjm5, _, m5, d5 = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete">
          <flag sleep="enable" gravity="disable" contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="f_strain" type="box" count="2 2 2" cellcount="1 1 1"
                    spacing=".05 .05 .05" dim="3" dof="trilinear" radius=".005">
            <contact selfcollide="none"/>
          </flexcomp>
          <body name="driver" pos="-.025 -.025 -.025">
            <joint type="slide" axis="1 0 0"/>
            <inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
        </worldbody>
        <equality>
          <flexstrain flex="f_strain" cell="0 0 0"/>
          <connect body1="driver" body2="f_strain_0_0_0" anchor="0 0 0"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertFalse(m5.has_flex_stiff)
    self.assertEqual(m5.neq, 2)
    self.assertEqual(mjm5.ntree, 9)
    # World 0: all 8 flex node trees in separate sleeping self-cycles, driver (tree 8) awake.
    # World 1: all 9 trees asleep in one unified sleep cycle (must stay asleep).
    tree_asleep5 = np.tile(np.arange(mjm5.ntree, dtype=np.int32), (nworld, 1))
    tree_asleep5[0, 8] = -10
    if nworld == 2:
      tree_asleep5[1] = np.roll(np.arange(mjm5.ntree, dtype=np.int32), -1)
    d5.tree_asleep.assign(tree_asleep5)
    sleep.update_sleep(m5, d5)
    woke.zero_()
    sleep.wake_equality(m5, d5, woke=woke)
    sleep.update_sleep(m5, d5)
    self.assertEqual(int(woke.numpy()[0]), 1)
    np.testing.assert_array_equal(d5.tree_awake.numpy()[0], 1)
    if nworld == 2:
      np.testing.assert_array_equal(d5.tree_awake.numpy()[1], 0)

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters(1, 2)
  def test_efficiency_sleep_wake_and_island_solver(self, nworld):
    """Tests 2-tree tendon waking, eff_tendon_possible, and island-order solves with efficiency."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse" iterations="200" tolerance="1e-12">
          <flag sleep="enable" gravity="disable" contact="disable" warmstart="disable"/>
        </option>
        <worldbody>
          <body name="b0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j0"/>
          </body>
          <body name="b1" pos="1 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j1"/>
          </body>
          <body name="b2" pos="2 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j2"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t01">
            <joint joint="j0" coef="0.6"/>
            <joint joint="j1" coef="-0.8"/>
          </fixed>
        </tendon>
        <actuator>
          <motor tendon="t01" efficiency="0.7 0.5"/>
          <motor joint="j2" efficiency="0.6 0.4"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )
    m.opt.tolerance.fill_(1e-10)

    # World 0: tree 0 awake, trees 1 and 2 asleep -> wake_tendon wakes tree 1 only.
    # World 1: all three trees asleep -> stays asleep.
    tree_asleep = np.array([[-10, 1, 2], [0, 1, 2]], dtype=np.int32)[:nworld]
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)
    woke = wp.zeros(1, dtype=int)
    sleep.wake_tendon(m, d, woke=woke)
    sleep.update_sleep(m, d)
    self.assertEqual(int(woke.numpy()[0]), 1)
    awake = d.tree_awake.numpy()
    np.testing.assert_array_equal(awake[0], [1, 1, 0])
    if nworld == 2:
      np.testing.assert_array_equal(awake[1], [0, 0, 0])

    # With FRICTIONLOSS disabled under DISCRETE, an efficiency-only tendon is not a damper.
    m.opt.integrator = int(types.IntegratorType.DISCRETE)
    m.opt.disableflags |= int(types.DisableBit.FRICTIONLOSS)
    d.tree_asleep.assign(tree_asleep)
    sleep.update_sleep(m, d)
    woke.zero_()
    sleep.wake_tendon(m, d, woke=woke)
    sleep.update_sleep(m, d)
    self.assertEqual(int(woke.numpy()[0]), 0)
    np.testing.assert_array_equal(d.tree_awake.numpy()[0], [1, 0, 0])

    # Restore Euler + FRICTIONLOSS and verify island-order solve parity against C.
    m.opt.integrator = int(types.IntegratorType.EULER)
    m.opt.disableflags &= ~int(types.DisableBit.FRICTIONLOSS)
    qvel_w = np.array([[1.5, -0.5, -2.0], [-1.0, 1.0, 2.0]], dtype=np.float32)[:nworld]
    ctrl_w = np.array([[4.0, 3.0], [-3.0, -5.0]], dtype=np.float32)[:nworld]
    d.tree_asleep.fill_(-10)
    d.qvel.assign(qvel_w)
    d.ctrl.assign(ctrl_w)
    sleep.update_sleep(m, d)
    for arr in (d.qacc, d.qfrc_constraint, d.qfrc_smooth, d.qacc_smooth, d.efc.aref, d.efc.force):
      arr.fill_(wp.inf)
    mjwarp.forward(m, d)
    self.assertTrue(d.island_order)

    qacc = d.qacc.numpy()
    qfrc_con = d.qfrc_constraint.numpy()
    qfrc_smooth = d.qfrc_smooth.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qvel[:] = qvel_w[w]
      mjd.ctrl[:] = ctrl_w[w]
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(qacc[w], mjd.qacc, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qfrc_con[w], mjd.qfrc_constraint, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qfrc_smooth[w], mjd.qfrc_smooth, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(qacc_smooth[w], mjd.qacc_smooth, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

    # Armature-only tendon actuator is also not treated as a damper under DISCRETE.
    _, _, m_arm, d_arm = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete">
          <flag sleep="enable" gravity="disable" contact="disable"/>
        </option>
        <worldbody>
          <body>
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j0"/>
          </body>
          <body pos="1 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t01">
            <joint joint="j0" coef="1"/>
            <joint joint="j1" coef="-1"/>
          </fixed>
        </tendon>
        <actuator>
          <motor tendon="t01" armature="0.2"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )
    d_arm.tree_asleep.assign(np.array([[-10, 1], [0, 1]], dtype=np.int32)[:nworld])
    sleep.update_sleep(m_arm, d_arm)
    woke.zero_()
    sleep.wake_tendon(m_arm, d_arm, woke=woke)
    self.assertEqual(int(woke.numpy()[0]), 0)


if __name__ == "__main__":
  absltest.main()
