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

"""Tests for actuator and sensor delay."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

from mujoco_warp import BroadphaseType
from mujoco_warp import CtrlChart
from mujoco_warp import DisableBit
from mujoco_warp import GainType
from mujoco_warp import State
from mujoco_warp import collision
from mujoco_warp import forward
from mujoco_warp import get_data_into
from mujoco_warp import get_state
from mujoco_warp import init_ctrl_history
from mujoco_warp import init_sensor_history
from mujoco_warp import inverse
from mujoco_warp import put_model
from mujoco_warp import read_ctrl
from mujoco_warp import read_sensor
from mujoco_warp import reset_data
from mujoco_warp import reset_history
from mujoco_warp import set_state
from mujoco_warp import step
from mujoco_warp import step1
from mujoco_warp import step2
from mujoco_warp import test_data
from mujoco_warp._src.history import _reset_actuator_history_kernel
from mujoco_warp._src.history import read_ctrl_delayed
from mujoco_warp._src.types import ContactType
from mujoco_warp._src.types import SensorType
from mujoco_warp._src.types import SleepState
from mujoco_warp._src.types import Stage

_TOLERANCE = 1e-8


class PublicAPITest(absltest.TestCase):
  """Test public delay API functions against MuJoCo C reference."""

  def test_read_ctrl(self):
    """Test read_ctrl matches mj_readCtrl."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="0.02" nsample="3" interp="linear"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    with wp.ScopedCapture() as capture:
      step(m, d)

    # step both with ctrl=10, then ctrl=20
    for ctrl_val in [10.0, 20.0, 30.0]:
      mjd.ctrl[0] = ctrl_val
      wp.copy(d.ctrl, wp.array(np.full((1, 1), ctrl_val), dtype=float))
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    # compare read_ctrl at current time
    time_arr = d.time
    warp_result = wp.empty(d.nworld, dtype=float)
    read_ctrl(m, d, 0, time_arr, interp=-1, result=warp_result)
    mj_result = np.zeros(1)
    mujoco.mj_readCtrl(mjm, mjd, 0, mjd.time, mj_result, -1)
    mj_result = mj_result[0]
    np.testing.assert_allclose(
      warp_result.numpy()[0],
      mj_result,
      atol=_TOLERANCE,
      err_msg="read_ctrl mismatch",
    )

    # compare with explicit interp=0 (ZOH)
    warp_result_zoh = wp.empty(d.nworld, dtype=float)
    read_ctrl(m, d, 0, time_arr, interp=0, result=warp_result_zoh)
    mj_result_zoh = np.zeros(1)
    mujoco.mj_readCtrl(mjm, mjd, 0, mjd.time, mj_result_zoh, 0)
    mj_result_zoh = mj_result_zoh[0]
    np.testing.assert_allclose(
      warp_result_zoh.numpy()[0],
      mj_result_zoh,
      atol=_TOLERANCE,
      err_msg="read_ctrl ZOH mismatch",
    )

  def test_read_sensor(self):
    """Test read_sensor matches mj_readSensor."""
    xml = """
    <mujoco>
      <option timestep="0.01" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <sensor>
        <jointpos joint="slide" delay="0.02" nsample="3" interp="linear"/>
      </sensor>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    with wp.ScopedCapture() as capture:
      step(m, d)

    for i in range(4):
      qpos_val = float((i + 1) * 10)
      mjd.qpos[0] = qpos_val
      wp.copy(d.qpos, wp.array(np.full((1, 1), qpos_val), dtype=float))
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    # compare read_sensor at current time
    dim = mjm.sensor_dim[0]
    time_arr = d.time
    result = wp.empty((d.nworld, dim), dtype=float)
    read_sensor(m, d, 0, time_arr, interp=-1, result=result)

    mj_result_buf = np.zeros(dim)
    ptr = mujoco.mj_readSensor(mjm, mjd, 0, mjd.time, mj_result_buf, -1)
    mj_val = ptr if ptr is not None else mj_result_buf

    np.testing.assert_allclose(
      result.numpy()[0],
      mj_val,
      atol=_TOLERANCE,
      err_msg="read_sensor mismatch",
    )

  def test_read_sensor_arbitrary_times(self):
    """Read sensor at arbitrary query times, compare against C."""
    xml = """
    <mujoco>
      <option timestep="0.01" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <sensor>
        <jointpos joint="slide" nsample="5"/>
      </sensor>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    with wp.ScopedCapture() as capture:
      step(m, d)

    for i, qval in enumerate([1.0, 2.0, 3.0]):
      mjd.qpos[0] = qval
      wp.copy(d.qpos, wp.array(np.full((1, 1), qval), dtype=float))
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    dim = mjm.sensor_dim[0]
    for query_time, expected in [(0.0, 1.0), (0.01, 2.0), (0.02, 3.0)]:
      time_arr = wp.array([query_time], dtype=float)
      result = wp.empty((1, dim), dtype=float)
      read_sensor(m, d, 0, time_arr, interp=0, result=result)

      mj_result_buf = np.zeros(dim)
      ptr = mujoco.mj_readSensor(mjm, mjd, 0, query_time, mj_result_buf, 0)
      mj_val = ptr if ptr is not None else mj_result_buf

      np.testing.assert_allclose(result.numpy()[0], mj_val, atol=_TOLERANCE, err_msg=f"read_sensor mismatch at t={query_time}")

  def test_read_sensor_second_index(self):
    """Test read_sensor for sensor index > 0 (OOB bug regression test)."""
    xml = """
    <mujoco>
      <option timestep="0.01" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide1" type="slide" axis="1 0 0"/>
          <joint name="slide2" type="slide" axis="0 1 0"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <sensor>
        <jointpos joint="slide1" delay="0.02" nsample="3"/>
        <jointpos joint="slide2" delay="0.02" nsample="3"/>
      </sensor>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    with wp.ScopedCapture() as capture:
      step(m, d)

    for i in range(4):
      qpos_val = float((i + 1) * 10)
      mjd.qpos[0] = qpos_val
      mjd.qpos[1] = qpos_val * 2
      wp.copy(d.qpos, wp.array(np.array([[qpos_val, qpos_val * 2]]), dtype=float))
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    # read sensor 1 (index > 0) at current time
    dim = mjm.sensor_dim[1]
    time_arr = d.time
    result = wp.empty((1, dim), dtype=float)
    read_sensor(m, d, 1, time_arr, interp=-1, result=result)

    mj_result_buf = np.zeros(dim)
    ptr = mujoco.mj_readSensor(mjm, mjd, 1, mjd.time, mj_result_buf, -1)
    mj_val = ptr if ptr is not None else mj_result_buf

    np.testing.assert_allclose(
      result.numpy()[0], mj_val, atol=_TOLERANCE, err_msg="read_sensor mismatch for sensor index 1 (OOB regression)"
    )

  def test_init_ctrl_history(self):
    """Test init_ctrl_history sets buffer correctly."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="0.02" nsample="3"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    # initialize with custom values
    custom_times = np.array([0.1, 0.2, 0.3])
    custom_values = np.array([100.0, 200.0, 300.0])
    times_wp = wp.array(custom_times, dtype=float)
    values_wp = wp.array(custom_values.reshape(1, -1), dtype=float)
    init_ctrl_history(m, d, 0, times_wp, values_wp)

    # also init MuJoCo C side
    mujoco.mj_initCtrlHistory(mjm, mjd, 0, custom_times, custom_values)

    # read at a time in the buffer
    query_time = 0.23  # between samples → ZOH should return value at t=0.2
    time_arr = wp.array([query_time], dtype=float)
    warp_result = wp.empty(d.nworld, dtype=float)
    read_ctrl(m, d, 0, time_arr, interp=0, result=warp_result)
    mj_result = np.zeros(1)
    mujoco.mj_readCtrl(mjm, mjd, 0, query_time, mj_result, 0)
    mj_result = mj_result[0]
    np.testing.assert_allclose(
      warp_result.numpy()[0],
      mj_result,
      atol=_TOLERANCE,
      err_msg="init_ctrl_history read mismatch",
    )

  def test_init_ctrl_history_mimo(self):
    """Test init_ctrl_history and read_ctrl with multi-input actuator."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="hinge" type="hinge"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <dcmotor joint="hinge" motorconst="1.0" resistance="1.0" input="pos vel ff"
                   delay="0.02" nsample="3"/>
        </actuator>
      </mujoco>
      """
    )
    self.assertEqual(int(m.actuator_ctrlnum.numpy()[0]), 3)

    nhistory = 2 + 3 + 3 * 3
    if m.nhistory < nhistory:
      m.nhistory = nhistory
      d.history = wp.zeros((d.nworld, nhistory), dtype=float)

    times = np.array([0.0, 0.01, 0.02])
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    times_wp = wp.array(times, dtype=float)
    values_wp = wp.array(values.reshape(1, 9), dtype=float)
    init_ctrl_history(m, d, 0, times_wp, values_wp)

    # ZOH read at 0.03 (lookup at 0.01 -> [4.0, 5.0, 6.0])
    res = wp.empty((d.nworld, 3), dtype=float)
    res.fill_(wp.inf)
    read_ctrl(m, d, 0, wp.array([0.03], dtype=float), 0, res)
    np.testing.assert_allclose(res.numpy()[0], [4.0, 5.0, 6.0])

    # Linear interpolation at 0.035 (lookup at 0.015 -> [5.5, 6.5, 7.5])
    res.fill_(wp.inf)
    read_ctrl(m, d, 0, wp.array([0.035], dtype=float), 1, res)
    np.testing.assert_allclose(res.numpy()[0], [5.5, 6.5, 7.5])

  def test_init_sensor_history(self):
    """Test init_sensor_history sets buffer correctly."""
    xml = """
    <mujoco>
      <option timestep="0.01" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <sensor>
        <jointpos joint="slide" delay="0.02" nsample="3"/>
      </sensor>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    dim = mjm.sensor_dim[0]

    # initialize with custom values
    custom_times = np.array([0.1, 0.2, 0.3])
    custom_values = np.array([100.0, 200.0, 300.0])
    phase = 0.05

    times_wp = wp.array(custom_times, dtype=float)
    values_wp = wp.array(custom_values.reshape(1, -1), dtype=float)
    phase_wp = wp.array([phase], dtype=float)
    init_sensor_history(m, d, 0, times_wp, values_wp, phase=phase_wp)

    # also init MuJoCo C side
    mujoco.mj_initSensorHistory(mjm, mjd, 0, custom_times, custom_values, phase)

    # read at a time in the buffer
    query_time = 0.23
    time_arr = wp.array([query_time], dtype=float)
    result = wp.empty((1, dim), dtype=float)
    read_sensor(m, d, 0, time_arr, interp=0, result=result)

    mj_result_buf = np.zeros(dim)
    ptr = mujoco.mj_readSensor(mjm, mjd, 0, query_time, mj_result_buf, 0)
    mj_val = ptr if ptr is not None else mj_result_buf

    np.testing.assert_allclose(
      result.numpy()[0],
      mj_val,
      atol=_TOLERANCE,
      err_msg="init_sensor_history read mismatch",
    )

  def test_actuator_history_only(self):
    """Actuator with delay=0 records history but applies ctrl immediately."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="0.0" nsample="3"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    self.assertGreater(m.nhistory, 0)

    with wp.ScopedCapture() as capture:
      step(m, d)

    # ctrl applied immediately when delay=0
    for ctrl_val in [10.0, 20.0, 30.0]:
      wp.copy(d.ctrl, wp.array(np.full((1, 1), ctrl_val), dtype=float))
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(d.actuator_force.numpy()[0, 0], ctrl_val, atol=_TOLERANCE)

    # history buffer still readable
    result = wp.empty(d.nworld, dtype=float)
    time_arr = wp.array([0.015], dtype=float)
    read_ctrl(m, d, 0, time_arr, interp=0, result=result)
    np.testing.assert_allclose(result.numpy()[0], 20.0, atol=_TOLERANCE)

  def test_sensor_history_only(self):
    """Sensor with delay=0 records history but reports current value."""
    xml = """
    <mujoco>
      <option timestep="0.01" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <sensor>
        <jointpos joint="slide" delay="0.0" nsample="5"/>
      </sensor>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    self.assertGreater(m.nhistory, 0)

    wp.copy(d.qpos, wp.array(np.full((1, 1), 10.0), dtype=float))
    step(m, d)
    np.testing.assert_allclose(d.sensordata.numpy()[0, 0], 10.0, atol=_TOLERANCE)

    # history buffer still readable
    time_arr = wp.array([d.time.numpy()[0] - 0.005], dtype=float)
    result = wp.empty((d.nworld, 1), dtype=float)
    read_sensor(m, d, 0, time_arr, interp=0, result=result)
    np.testing.assert_allclose(result.numpy()[0, 0], 10.0, atol=_TOLERANCE)


class MultiWorldDelayTest(parameterized.TestCase):
  """Test delay with nworld > 1 and varying delay values."""

  @parameterized.parameters(1, 2)
  def test_actuator_delay(self, nworld):
    for delay, nsample, nzero in ((0.02, 2, 2), (0.04, 5, 4)):
      xml = f"""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" delay="{delay}" nsample="{nsample}"/>
        </actuator>
      </mujoco>
      """
      mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

      wp.copy(d.ctrl, wp.array(np.full((nworld, 1), 10.0), dtype=float))

      with wp.ScopedCapture() as capture:
        step(m, d)

      for i in range(nzero):
        wp.capture_launch(capture.graph)
        for w in range(nworld):
          act_force = d.actuator_force.numpy()[w, 0]
          np.testing.assert_allclose(
            act_force,
            0.0,
            atol=_TOLERANCE,
            err_msg=f"nworld={nworld} delay={delay} world={w} step {i}",
          )

      wp.capture_launch(capture.graph)
      for w in range(nworld):
        act_force = d.actuator_force.numpy()[w, 0]
        np.testing.assert_allclose(
          act_force,
          10.0,
          atol=_TOLERANCE,
          err_msg=f"nworld={nworld} delay={delay} world={w} step {nzero}",
        )

  @parameterized.parameters(1, 2)
  def test_actuator_delay_mimo(self, nworld):
    """Test delayed actuation with multi-input actuator delays all controls."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint name="hinge" type="hinge"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <dcmotor joint="hinge" motorconst="1.0" resistance="1.0" input="pos vel ff"
                   delay="0.02" nsample="2"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertEqual(int(m.actuator_ctrlnum.numpy()[0]), 3)

    nhistory = 2 + 2 + 2 * 3
    if m.nhistory < nhistory:
      m.nhistory = nhistory
      d.history = wp.zeros((nworld, nhistory), dtype=float)
      reset_history(m, d)

    ctrl_in = np.zeros((nworld, m.nu), dtype=float)
    ctrl_in[0] = [1.0, 2.0, 5.0]
    if nworld == 2:
      ctrl_in[1] = [2.0, 4.0, 10.0]
    d.ctrl = wp.array(ctrl_in, dtype=float)

    delayed_ctrl = wp.empty((d.nworld, m.nu), dtype=float)

    # Before step 1 (t=0.0):
    delayed_ctrl.fill_(wp.inf)
    read_ctrl_delayed(m, d, delayed_ctrl)
    for w in range(nworld):
      np.testing.assert_allclose(delayed_ctrl.numpy()[w], [0.0, 0.0, 0.0])

    # Step 1: advances t from 0.0 to 0.01
    step(m, d)
    delayed_ctrl.fill_(wp.inf)
    read_ctrl_delayed(m, d, delayed_ctrl)
    for w in range(nworld):
      np.testing.assert_allclose(delayed_ctrl.numpy()[w], [0.0, 0.0, 0.0])

    # Step 2: advances t from 0.01 to 0.02 (delayed inputs arrive at t=0.02)
    step(m, d)
    delayed_ctrl.fill_(wp.inf)
    read_ctrl_delayed(m, d, delayed_ctrl)
    np.testing.assert_allclose(delayed_ctrl.numpy()[0], [1.0, 2.0, 5.0])
    if nworld == 2:
      np.testing.assert_allclose(delayed_ctrl.numpy()[1], [2.0, 4.0, 10.0])
      self.assertFalse(np.allclose(delayed_ctrl.numpy()[0], delayed_ctrl.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_sensor_delay(self, nworld):
    for delay, nsample, expected in (
      (0.02, 3, [0.0, 0.0, 10.0, 20.0]),
      (0.04, 5, [0.0, 0.0, 0.0, 0.0, 10.0]),
    ):
      xml = f"""
      <mujoco>
        <option timestep="0.01" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
        <sensor>
          <jointpos joint="slide" delay="{delay}" nsample="{nsample}"/>
        </sensor>
      </mujoco>
      """
      mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

      with wp.ScopedCapture() as capture:
        step(m, d)

      for i in range(len(expected)):
        qpos_val = float((i + 1) * 10)
        wp.copy(d.qpos, wp.array(np.full((nworld, 1), qpos_val), dtype=float))
        wp.capture_launch(capture.graph)
        for w in range(nworld):
          sdata = d.sensordata.numpy()[w, 0]
          np.testing.assert_allclose(
            sdata,
            expected[i],
            atol=_TOLERANCE,
            err_msg=f"nworld={nworld} delay={delay} world={w} step {i}",
          )

  @parameterized.parameters(1, 2)
  def test_delayed_joint_limit_force(self, nworld):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" range="0 1"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <sensor>
          <jointlimitfrc joint="slide" delay="0.02" nsample="5"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    qpos = d.qpos.numpy()
    qpos[0, 0] = 1.05
    mjd.qpos[0] = 1.05

    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos[1, 0] = 1.15
      mjd1.qpos[0] = 1.15
      mjds.append(mjd1)

    d.qpos.assign(qpos)

    all_warp_outputs = [[] for _ in range(nworld)]

    with wp.ScopedCapture() as capture:
      step(m, d)

    for _ in range(6):
      d.sensordata.fill_(wp.inf)
      wp.capture_launch(capture.graph)
      sensordata = d.sensordata.numpy()
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
        all_warp_outputs[w].append(sensordata[w, 0])
        np.testing.assert_allclose(
          sensordata[w],
          mjds[w].sensordata,
          rtol=1e-5,
          atol=1e-5,
        )

    if nworld == 2:
      self.assertFalse(np.allclose(all_warp_outputs[0], all_warp_outputs[1]))

  @parameterized.parameters(1, 2)
  def test_delayed_tendon_limit_force(self, nworld):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1" mass="1"/>
            <site name="s1"/>
          </body>
          <site name="s2" pos="0 0 1"/>
        </worldbody>
        <tendon>
          <spatial name="ten" range="0 0.5">
            <site site="s1"/>
            <site site="s2"/>
          </spatial>
        </tendon>
        <sensor>
          <tendonlimitfrc tendon="ten" delay="0.02" nsample="5"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    qpos = d.qpos.numpy()
    qpos[0, 0] = -0.7
    mjd.qpos[0] = -0.7

    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos[1, 0] = -0.9
      mjd1.qpos[0] = -0.9
      mjds.append(mjd1)

    d.qpos.assign(qpos)

    all_warp_outputs = [[] for _ in range(nworld)]

    with wp.ScopedCapture() as capture:
      step(m, d)

    for _ in range(6):
      d.sensordata.fill_(wp.inf)
      wp.capture_launch(capture.graph)
      sensordata = d.sensordata.numpy()
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
        all_warp_outputs[w].append(sensordata[w, 0])
        np.testing.assert_allclose(
          sensordata[w],
          mjds[w].sensordata,
          rtol=1e-5,
          atol=1e-5,
        )

    if nworld == 2:
      self.assertFalse(np.allclose(all_warp_outputs[0], all_warp_outputs[1]))


class MultiActuatorSensorDelayTest(absltest.TestCase):
  """Test delay with multiple actuators/sensors with different delays."""

  def test_multi_actuator_delay(self):
    """2 actuators with different delays."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide1" type="slide" axis="1 0 0"/>
          <joint name="slide2" type="slide" axis="0 1 0"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide1" delay="0.02" nsample="2"/>
        <motor joint="slide2" delay="0.03" nsample="3"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    # set both ctrl to 10
    mjd.ctrl[:] = 10.0
    wp.copy(d.ctrl, wp.array(np.full((1, 2), 10.0), dtype=float))

    with wp.ScopedCapture() as capture:
      step(m, d)

    for i in range(5):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

      mj_force = mjd.actuator_force.copy()
      warp_force = d.actuator_force.numpy()[0]
      np.testing.assert_allclose(warp_force, mj_force, atol=_TOLERANCE, err_msg=f"actuator_force mismatch at step {i}")

  def test_multi_sensor_delay(self):
    """2 sensors with different delays."""
    xml = """
    <mujoco>
      <option timestep="0.01" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide1" type="slide" axis="1 0 0"/>
          <joint name="slide2" type="slide" axis="0 1 0"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <sensor>
        <jointpos joint="slide1" delay="0.02" nsample="3"/>
        <jointpos joint="slide2" delay="0.03" nsample="4"/>
      </sensor>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    with wp.ScopedCapture() as capture:
      step(m, d)

    for i in range(5):
      qpos_val = float((i + 1) * 10)
      mjd.qpos[:] = qpos_val
      wp.copy(d.qpos, wp.array(np.full((1, mjm.nq), qpos_val), dtype=float))

      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

      mj_sdata = mjd.sensordata.copy()
      warp_sdata = d.sensordata.numpy()[0, : mjm.nsensordata]
      np.testing.assert_allclose(warp_sdata, mj_sdata, atol=_TOLERANCE, err_msg=f"sensordata mismatch at step {i}")


class InterpolationTest(parameterized.TestCase):
  """Test linear and cubic interpolation against MuJoCo C reference."""

  @parameterized.parameters(
    ("linear", 1, 0.015, 3),
    ("cubic", 2, 0.015, 5),
  )
  def test_actuator_interp(self, interp_name, interp_val, delay, nsample):
    xml = f"""
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="{delay}" nsample="{nsample}"
               interp="{interp_name}"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    self.assertEqual(mjm.actuator_history[0, 1], interp_val)

    with wp.ScopedCapture() as capture:
      step(m, d)

    for i in range(6):
      ctrl_val = float((i + 1) * 10)
      mjd.ctrl[0] = ctrl_val
      wp.copy(d.ctrl, wp.array(np.full((1, 1), ctrl_val), dtype=float))
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

      mj_force = mjd.actuator_force[0]
      warp_force = d.actuator_force.numpy()[0, 0]
      np.testing.assert_allclose(warp_force, mj_force, atol=_TOLERANCE, err_msg=f"{interp_name} interp mismatch at step {i}")

  @parameterized.parameters(
    ("linear", 1, 0.015, 3),
    ("cubic", 2, 0.015, 5),
  )
  def test_sensor_interp(self, interp_name, interp_val, delay, nsample):
    xml = f"""
    <mujoco>
      <option timestep="0.01" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <sensor>
        <jointpos joint="slide" delay="{delay}" nsample="{nsample}"
                  interp="{interp_name}"/>
      </sensor>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    self.assertEqual(mjm.sensor_history[0, 1], interp_val)

    with wp.ScopedCapture() as capture:
      step(m, d)

    for i in range(6):
      qpos_val = float((i + 1) * 10)
      mjd.qpos[0] = qpos_val
      wp.copy(d.qpos, wp.array(np.full((1, 1), qpos_val), dtype=float))
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

      mj_sdata = mjd.sensordata[0]
      warp_sdata = d.sensordata.numpy()[0, 0]
      np.testing.assert_allclose(warp_sdata, mj_sdata, atol=_TOLERANCE, err_msg=f"{interp_name} interp mismatch at step {i}")

  def test_read_ctrl_cubic(self):
    """read_ctrl with cubic interpolation, compared to MuJoCo C."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="0.015" nsample="5" interp="cubic"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    with wp.ScopedCapture() as capture:
      step(m, d)

    for ctrl_val in [10.0, 20.0, 30.0, 40.0, 50.0]:
      mjd.ctrl[0] = ctrl_val
      wp.copy(d.ctrl, wp.array(np.full((1, 1), ctrl_val), dtype=float))
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    # compare read_ctrl with cubic interp at current time
    time_arr = d.time
    warp_result = wp.empty(d.nworld, dtype=float)
    read_ctrl(m, d, 0, time_arr, interp=2, result=warp_result)
    mj_result = np.zeros(1)
    mujoco.mj_readCtrl(mjm, mjd, 0, mjd.time, mj_result, 2)
    mj_result = mj_result[0]
    np.testing.assert_allclose(warp_result.numpy()[0], mj_result, atol=_TOLERANCE, err_msg="read_ctrl cubic interp mismatch")


class SensorFeatureTest(absltest.TestCase):
  """Test sensor-specific features: interval and multi-dimensional sensors."""

  def test_sensor_delay_interval(self):
    """Combined delay + interval, matching SensorDelayInterval C test."""
    xml = """
    <mujoco>
      <option timestep="0.01" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <sensor>
        <jointpos joint="slide" delay="0.02" interval="0.03 0" nsample="5"/>
      </sensor>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    self.assertEqual(mjm.sensor_history[0, 0], 5)
    np.testing.assert_allclose(mjm.sensor_delay[0], 0.02, atol=1e-10)

    # set position
    mjd.qpos[0] = 5.0
    wp.copy(d.qpos, wp.array(np.full((1, 1), 5.0), dtype=float))

    with wp.ScopedCapture() as capture:
      step(m, d)

    for i in range(3):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(d.sensordata.numpy()[0, 0], mjd.sensordata[0], atol=_TOLERANCE, err_msg=f"step {i}")

  def test_sensor_delay_multi_dim(self):
    """3D ballangvel with delay, matching SensorDelayMultiDim C test."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="ball" type="ball"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <sensor>
        <ballangvel joint="ball" delay="0.02" nsample="2"/>
      </sensor>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    self.assertEqual(mjm.sensor_dim[0], 3)

    # set angular velocity
    mjd.qvel[:] = [1.0, 2.0, 3.0]
    wp.copy(d.qvel, wp.array(np.array([[1.0, 2.0, 3.0]]), dtype=float))

    with wp.ScopedCapture() as capture:
      step(m, d)

    for _ in range(4):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)
      warp_sdata = d.sensordata.numpy()[0, :3]
      np.testing.assert_allclose(warp_sdata, mjd.sensordata[:3], atol=_TOLERANCE)


class MonotonicityCheckTest(absltest.TestCase):
  """Test strict monotonicity check in init functions."""

  def test_init_ctrl_history_monotonicity(self):
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="0.02" nsample="3"/>
      </actuator>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml)

    values = wp.array(np.full((1, 3), 1.0), dtype=float)

    # non-monotonic and equal times should raise
    for bad in ([0.1, 0.05, 0.2], [0.1, 0.1, 0.2]):
      with self.assertRaises(ValueError):
        init_ctrl_history(m, d, 0, wp.array(bad, dtype=float), values)

    # good times should succeed
    init_ctrl_history(m, d, 0, wp.array([0.1, 0.2, 0.3], dtype=float), values)

  def test_init_sensor_history_monotonicity(self):
    xml = """
    <mujoco>
      <option timestep="0.01" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <sensor>
        <jointpos joint="slide" delay="0.02" nsample="3"/>
      </sensor>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml)

    values = wp.array(np.full((1, 3), 1.0), dtype=float)
    phase = wp.array([0.0], dtype=float)

    with self.assertRaises(ValueError):
      init_sensor_history(m, d, 0, wp.array([0.3, 0.2, 0.1], dtype=float), values, phase=phase)


class BufferMechanicsTest(parameterized.TestCase):
  """Test buffer mechanics: save/restore, out-of-order insertion."""

  @parameterized.parameters(1, 2)
  def test_state_save_restore_actuator(self, nworld):
    """Save/restore history state gives identical actuator delay results."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="0.02" nsample="3"/>
      </actuator>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    with wp.ScopedCapture() as capture:
      step(m, d)

    # step 3 times with ctrl=10
    wp.copy(d.ctrl, wp.array(np.full((nworld, 1), 10.0), dtype=float))
    for _ in range(3):
      wp.capture_launch(capture.graph)

    # save state
    saved_history = wp.empty_like(d.history)
    wp.copy(saved_history, d.history)
    saved_time = d.time.numpy().copy()
    saved_qpos = d.qpos.numpy().copy()
    saved_qvel = d.qvel.numpy().copy()
    saved_qacc_warmstart = d.qacc_warmstart.numpy().copy()

    # step 3 more times with ctrl=20, record final force
    wp.copy(d.ctrl, wp.array(np.full((nworld, 1), 20.0), dtype=float))
    for _ in range(3):
      wp.capture_launch(capture.graph)
    force_after = d.actuator_force.numpy().copy()

    # restore saved state
    wp.copy(d.history, saved_history)
    wp.copy(d.time, wp.array(saved_time, dtype=float))
    wp.copy(d.qpos, wp.array(saved_qpos, dtype=float))
    wp.copy(d.qvel, wp.array(saved_qvel, dtype=float))
    wp.copy(d.qacc_warmstart, wp.array(saved_qacc_warmstart, dtype=float))

    # step 3 more times with same ctrl=20
    wp.copy(d.ctrl, wp.array(np.full((nworld, 1), 20.0), dtype=float))
    for _ in range(3):
      wp.capture_launch(capture.graph)
    force_restored = d.actuator_force.numpy().copy()

    np.testing.assert_allclose(
      force_after,
      force_restored,
      atol=_TOLERANCE,
      err_msg=f"nworld={nworld}: force mismatch after state restore",
    )

  @parameterized.parameters(1, 2)
  def test_state_save_restore_sensor(self, nworld):
    """Save/restore history state gives identical sensor delay results."""
    xml = """
    <mujoco>
      <option timestep="0.01" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide"/>
      </actuator>
      <sensor>
        <jointpos joint="slide" delay="0.02" nsample="3"/>
      </sensor>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    with wp.ScopedCapture() as capture:
      step(m, d)

    # step 3 times with ctrl=5
    wp.copy(d.ctrl, wp.array(np.full((nworld, 1), 5.0), dtype=float))
    for _ in range(3):
      wp.capture_launch(capture.graph)

    # save state
    saved_history = wp.empty_like(d.history)
    wp.copy(saved_history, d.history)
    saved_time = d.time.numpy().copy()
    saved_qpos = d.qpos.numpy().copy()
    saved_qvel = d.qvel.numpy().copy()
    saved_qacc_warmstart = d.qacc_warmstart.numpy().copy()

    # step 3 more times with ctrl=10
    wp.copy(d.ctrl, wp.array(np.full((nworld, 1), 10.0), dtype=float))
    for _ in range(3):
      wp.capture_launch(capture.graph)
    sensor_after = d.sensordata.numpy().copy()

    # restore saved state
    wp.copy(d.history, saved_history)
    wp.copy(d.time, wp.array(saved_time, dtype=float))
    wp.copy(d.qpos, wp.array(saved_qpos, dtype=float))
    wp.copy(d.qvel, wp.array(saved_qvel, dtype=float))
    wp.copy(d.qacc_warmstart, wp.array(saved_qacc_warmstart, dtype=float))

    # step 3 more times with same ctrl=10
    wp.copy(d.ctrl, wp.array(np.full((nworld, 1), 10.0), dtype=float))
    for _ in range(3):
      wp.capture_launch(capture.graph)
    sensor_restored = d.sensordata.numpy().copy()

    np.testing.assert_allclose(
      sensor_after,
      sensor_restored,
      atol=_TOLERANCE,
      err_msg=f"nworld={nworld}: sensor mismatch after state restore",
    )

  @parameterized.parameters(1, 2)
  def test_insert_and_read_at_middle_time(self, nworld):
    """Insert values at specific times, then read at a time between them."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="0.02" nsample="5" interp="linear"/>
      </actuator>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    times = wp.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=float)
    values = wp.array(np.tile([1.0, 2.0, 3.0, 4.0, 5.0], (nworld, 1)), dtype=float)
    init_ctrl_history(m, d, 0, times, values)

    # read_ctrl reads at (query_time - delay). delay=0.02.
    delay = 0.02
    for read_t, expected in [(0.25, 2.5), (0.35, 3.5)]:
      query_time = wp.array(np.full(nworld, read_t + delay), dtype=float)
      result = wp.empty((nworld,), dtype=float)
      read_ctrl(m, d, 0, query_time, 1, result)
      for w in range(nworld):
        np.testing.assert_allclose(
          result.numpy()[w],
          expected,
          atol=_TOLERANCE,
          err_msg=f"nworld={nworld}, world={w}: read at t={read_t}",
        )

  def test_init_replace_on_collision(self):
    """Initializing with same times replaces values (exact match path)."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="0.02" nsample="3"/>
      </actuator>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml)

    times = wp.array([0.1, 0.2, 0.3], dtype=float)
    delay = 0.02
    query = wp.array([0.2 + delay], dtype=float)
    result = wp.empty((1,), dtype=float)

    # init with values [1, 2, 3], read at t=0.2
    init_ctrl_history(m, d, 0, times, wp.array(np.array([[1.0, 2.0, 3.0]]), dtype=float))
    read_ctrl(m, d, 0, query, 0, result)
    np.testing.assert_allclose(result.numpy()[0], 2.0, atol=_TOLERANCE)

    # re-init with same times but different values [10, 20, 30]
    init_ctrl_history(m, d, 0, times, wp.array(np.array([[10.0, 20.0, 30.0]]), dtype=float))
    read_ctrl(m, d, 0, query, 0, result)
    np.testing.assert_allclose(result.numpy()[0], 20.0, atol=_TOLERANCE)


class StressWrapTest(parameterized.TestCase):
  """Stress test: many steps to exercise circular buffer wrapping."""

  @parameterized.parameters(1, 2)
  def test_long_actuator_delay_wrapping(self, nworld):
    """25 steps with nsample=5 to exercise full circular buffer wrapping.

    Compare each step's actuator_force against MuJoCo C reference.
    Uses nsample=5 (more than minimum) to exercise wrapping with excess slots.
    """
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="0.02" nsample="5"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    with wp.ScopedCapture() as capture:
      step(m, d)

    nsteps = 25
    for step_i in range(nsteps):
      ctrl_val = float((step_i + 1) * 3.0)  # varying ctrl

      # C reference
      mjd.ctrl[0] = ctrl_val
      mujoco.mj_step(mjm, mjd)

      # Warp
      wp.copy(d.ctrl, wp.array(np.full((nworld, 1), ctrl_val), dtype=float))
      wp.capture_launch(capture.graph)

      mj_force = mjd.actuator_force[0]
      warp_force = d.actuator_force.numpy()[0, 0]
      np.testing.assert_allclose(
        warp_force,
        mj_force,
        atol=_TOLERANCE,
        err_msg=f"nworld={nworld}, step {step_i}: force {warp_force} vs C {mj_force}",
      )

  @parameterized.parameters(1, 2)
  def test_long_sensor_delay_wrapping(self, nworld):
    """25 steps with nsample=5 to exercise full sensor circular buffer wrapping."""
    xml = """
    <mujoco>
      <option timestep="0.01" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide"/>
      </actuator>
      <sensor>
        <jointpos joint="slide" delay="0.02" nsample="5"/>
      </sensor>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    with wp.ScopedCapture() as capture:
      step(m, d)

    nsteps = 25
    for step_i in range(nsteps):
      ctrl_val = float((step_i + 1) * 2.0)

      mjd.ctrl[0] = ctrl_val
      mujoco.mj_step(mjm, mjd)

      wp.copy(d.ctrl, wp.array(np.full((nworld, 1), ctrl_val), dtype=float))
      wp.capture_launch(capture.graph)

      mj_sensor = mjd.sensordata[0]
      warp_sensor = d.sensordata.numpy()[0, 0]
      np.testing.assert_allclose(
        warp_sensor,
        mj_sensor,
        atol=_TOLERANCE,
        err_msg=f"nworld={nworld}, step {step_i}: sensor {warp_sensor} vs C {mj_sensor}",
      )


class ActivationDelayTest(parameterized.TestCase):
  """Test combining activation dynamics with actuator delay."""

  @parameterized.parameters(1, 2)
  def test_filter_with_delay(self, nworld):
    """Actuator with dyntype=filter and delay should match C reference.

    The activation dynamics da/dt = (u-a)/tau are independent of delay,
    but the ctrl signal fed to dynamics is the delayed ctrl.
    """
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <general joint="slide" dyntype="filter" dynprm="0.05"
                 gainprm="1" biastype="none"
                 delay="0.02" nsample="3"/>
      </actuator>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    with wp.ScopedCapture() as capture:
      step(m, d)

    nsteps = 15
    for step_i in range(nsteps):
      ctrl_val = 1.0

      mjd.ctrl[0] = ctrl_val
      mujoco.mj_step(mjm, mjd)

      wp.copy(d.ctrl, wp.array(np.full((nworld, 1), ctrl_val), dtype=float))
      wp.capture_launch(capture.graph)

      # compare activation
      mj_act = mjd.act[0]
      warp_act = d.act.numpy()[0, 0]
      np.testing.assert_allclose(
        warp_act,
        mj_act,
        atol=_TOLERANCE,
        err_msg=f"nworld={nworld}, step {step_i}: act {warp_act} vs C {mj_act}",
      )

      # compare force
      mj_force = mjd.actuator_force[0]
      warp_force = d.actuator_force.numpy()[0, 0]
      np.testing.assert_allclose(
        warp_force,
        mj_force,
        atol=_TOLERANCE,
        err_msg=f"nworld={nworld}, step {step_i}: force {warp_force} vs C {mj_force}",
      )

  @parameterized.parameters(1, 2)
  def test_integrator_with_delay(self, nworld):
    """Actuator with dyntype=integrator and delay should match C reference."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <general joint="slide" dyntype="integrator"
                 gainprm="1" biastype="none"
                 delay="0.02" nsample="3"/>
      </actuator>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    with wp.ScopedCapture() as capture:
      step(m, d)

    nsteps = 10
    for step_i in range(nsteps):
      ctrl_val = 5.0

      mjd.ctrl[0] = ctrl_val
      mujoco.mj_step(mjm, mjd)

      wp.copy(d.ctrl, wp.array(np.full((nworld, 1), ctrl_val), dtype=float))
      wp.capture_launch(capture.graph)

      mj_act = mjd.act[0]
      warp_act = d.act.numpy()[0, 0]
      np.testing.assert_allclose(
        warp_act,
        mj_act,
        atol=_TOLERANCE,
        err_msg=f"nworld={nworld}, step {step_i}: act {warp_act} vs C {mj_act}",
      )


class StateParityTest(absltest.TestCase):
  """Test state parity features for get_state, set_state, and get_data_into."""

  def test_get_data_into_history(self):
    """Test get_data_into copies history from device back to host."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="0.02" nsample="3"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    # step both with ctrl
    wp.copy(d.ctrl, wp.array(np.full((1, 1), 100.0), dtype=float))
    step(m, d)

    # check history on device is non-empty
    dev_history = d.history.numpy()[0]
    self.assertTrue((dev_history != 0.0).any())

    # pull data into host
    get_data_into(mjd, mjm, d, world_id=0)

    # assert parity
    np.testing.assert_allclose(mjd.history, dev_history, atol=_TOLERANCE)

  def test_state_history_get_set(self):
    """Test get_state and set_state correctly serialize/deserialize HISTORY."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="0.02" nsample="3"/>
      </actuator>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml)

    # Populate history on device
    wp.copy(d.ctrl, wp.array(np.full((1, 1), 50.0), dtype=float))
    step(m, d)

    # Get size of State.PHYSICS
    state_size = mujoco.mj_stateSize(mjm, State.PHYSICS.value)
    state_wp = wp.empty((1, state_size), dtype=float)
    get_state(m, d, state_wp, State.PHYSICS.value)

    # Check non-zero state contents
    state_np = state_wp.numpy()[0]
    self.assertTrue((state_np != 0.0).any())

    # Create new clean data, set_state onto it, and verify history matches
    _, _, _, d2 = test_data.fixture(xml=xml)
    set_state(m, d2, state_wp, State.PHYSICS.value)

    np.testing.assert_allclose(d2.history.numpy(), d.history.numpy(), atol=_TOLERANCE)


class ResetHistoryTest(parameterized.TestCase):
  """Tests for full history and delay reset matching MuJoCo C."""

  @parameterized.parameters(1, 2)
  def test_reset_history_parity_and_reproducibility(self, nworld):
    """Test initial make_data parity, reset_data parity, and trajectory reproducibility."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" delay="0.02" nsample="3"/>
        </actuator>
        <sensor>
          <jointpos joint="slide" delay="0.02" nsample="3"/>
          <jointvel joint="slide" interval="0.05 0" nsample="4"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Initial make_data parity with MuJoCo C
    self.assertGreater(mjm.nhistory, 0)
    for w in range(nworld):
      np.testing.assert_allclose(d.history.numpy()[w], mjd.history, atol=1e-6)

    with wp.ScopedCapture() as capture:
      step(m, d)

    # Step pass 1 and verify history changes
    d.ctrl.fill_(10.0)
    for _ in range(15):
      wp.capture_launch(capture.graph)
    qpos_pass1 = d.qpos.numpy().copy()
    sensordata_pass1 = d.sensordata.numpy().copy()
    self.assertFalse(np.allclose(d.history.numpy()[0], mjd.history))

    # reset_data parity with mj_resetData
    reset_data(m, d)
    mujoco.mj_resetData(mjm, mjd)
    for w in range(nworld):
      np.testing.assert_allclose(d.history.numpy()[w], mjd.history, atol=1e-6)

    # Step pass 2 and verify trajectory reproducibility
    d.ctrl.fill_(10.0)
    for _ in range(15):
      wp.capture_launch(capture.graph)
    np.testing.assert_allclose(d.qpos.numpy(), qpos_pass1, atol=1e-6)
    np.testing.assert_allclose(d.sensordata.numpy(), sensordata_pass1, atol=1e-6)

  @parameterized.parameters(1, 2)
  def test_selective_reset_data(self, nworld):
    """Test selective reset mask resets targeted worlds while preserving others."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" delay="0.02" nsample="3"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    with wp.ScopedCapture() as capture:
      step(m, d)

    d.ctrl.fill_(5.0)
    for _ in range(10):
      wp.capture_launch(capture.graph)
    hist_before = d.history.numpy().copy()

    # World 0 is reset, world 1 (if present) is not reset
    mask_list = [True] if nworld == 1 else [True, False]
    mask = wp.array(mask_list, dtype=bool)
    reset_data(m, d, reset=mask)

    hist_after = d.history.numpy()
    mujoco.mj_resetData(mjm, mjd)

    # World 0 should be reset to initial state
    np.testing.assert_allclose(hist_after[0], mjd.history, atol=1e-6)
    # Unreset worlds should be preserved
    for w in range(1, nworld):
      np.testing.assert_allclose(hist_after[w], hist_before[w], atol=1e-6)

    # Selective reset with reverse mask
    if nworld == 2:
      for _ in range(10):
        wp.capture_launch(capture.graph)
      hist_dirty = d.history.numpy().copy()
      mask_alt = wp.array([False, True], dtype=bool)
      reset_data(m, d, reset=mask_alt)
      hist_after_alt = d.history.numpy()
      # World 0 preserved dirty, World 1 reset
      np.testing.assert_allclose(hist_after_alt[0], hist_dirty[0], atol=1e-6)
      np.testing.assert_allclose(hist_after_alt[1], mjd.history, atol=1e-6)

  @parameterized.parameters(1, 2)
  def test_interval_sensor_at_t0(self, nworld):
    """Test interval sensor with phase=0 computes at t=0 matching MuJoCo C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <sensor>
          <jointpos joint="slide" interval="0.05 0" nsample="3"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Move joint position before first step
    d.qpos.fill_(0.42)
    mjd.qpos[:] = 0.42

    # Step at t=0
    step(m, d)
    mujoco.mj_step(mjm, mjd)

    for w in range(nworld):
      np.testing.assert_allclose(d.sensordata.numpy()[w], mjd.sensordata, atol=1e-6)

  @parameterized.product(nworld=(1, 2), nsample=(5, 7, 10, 16))
  def test_subtimestep_interval_sensor_reset(self, nworld, nsample):
    """Test sub-timestep and equal-timestep sensor intervals initialize monotonic timestamps."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.01" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <sensor>
          <jointpos joint="slide" delay="0.02" interval="0.002 0" nsample="{nsample}"/>
          <jointpos joint="slide" delay="0.02" interval="0.002 -0.001" nsample="{nsample}"/>
          <jointpos joint="slide" delay="0.02" interval="0.01 0" nsample="{nsample}"/>
          <jointpos joint="slide" delay="0.02" interval="0.01 -0.005" nsample="{nsample}"/>
          <jointpos joint="slide" delay="0.02" interval="0.015 0" nsample="{nsample}"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos_vals = np.array([[5.0]]) + 3.0 * np.arange(nworld)[:, None]
    d.qpos = wp.array2d(qpos_vals, dtype=float)
    d.history.fill_(wp.inf)
    reset_history(m, d)
    hist = d.history.numpy()

    for sid in range(mjm.nsensor):
      adr = int(m.sensor_historyadr.numpy()[0, sid])
      for w in range(nworld):
        times = hist[w, adr + 2 : adr + 2 + nsample]
        self.assertTrue(np.all(np.diff(times) > 0.0))

    mjd = mujoco.MjData(mjm)
    for w in range(nworld):
      np.testing.assert_allclose(hist[w], mjd.history, atol=_TOLERANCE)

    # Verify t=0 sample is recorded and read back after delay=0.02 (3 steps)
    for _ in range(3):
      step(m, d)
    sens = d.sensordata.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(sens[w, 0], qpos_vals[w, 0], atol=1e-6)
    if nworld == 2:
      self.assertFalse(np.allclose(sens[0], sens[1]))

  @parameterized.parameters(1, 2)
  def test_init_history_none_times_preserves_buffer(self, nworld):
    """Test init_ctrl_history and init_sensor_history with times=None preserve timestamps."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" delay="0.02" nsample="3"/>
        </actuator>
        <sensor>
          <jointpos joint="slide" delay="0.02" nsample="3"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )
    orig_history = d.history.numpy().copy()

    # Actuator buffer
    ctrl_vals = wp.array2d(np.tile([10.0, 20.0, 30.0], (nworld, 1)), dtype=float)
    init_ctrl_history(m, d, ctrlid=0, times=None, values=ctrl_vals)

    # Sensor buffer
    sensor_vals = wp.array2d(np.tile([1.0, 2.0, 3.0], (nworld, 1)), dtype=float)
    init_sensor_history(m, d, sensorid=0, times=None, values=sensor_vals)

    act_adr = m.actuator_historyadr.numpy()[0, 0]
    act_n = m.actuator_history.numpy()[0, 0][0]
    act_t = act_adr + 2
    act_v = act_t + act_n

    sens_adr = m.sensor_historyadr.numpy()[0, 0]
    sens_n = m.sensor_history.numpy()[0, 0][0]
    sens_dim = m.sensor_dim.numpy()[0]
    sens_t = sens_adr + 2
    sens_v = sens_t + sens_n

    updated_history = d.history.numpy()
    for w in range(nworld):
      # Timestamps preserved
      np.testing.assert_allclose(updated_history[w, act_t : act_t + act_n], orig_history[w, act_t : act_t + act_n], atol=1e-6)
      np.testing.assert_allclose(
        updated_history[w, sens_t : sens_t + sens_n], orig_history[w, sens_t : sens_t + sens_n], atol=1e-6
      )
      # Values updated
      np.testing.assert_allclose(updated_history[w, act_v : act_v + act_n], [10.0, 20.0, 30.0], atol=1e-6)
      np.testing.assert_allclose(updated_history[w, sens_v : sens_v + sens_n * sens_dim], [1.0, 2.0, 3.0], atol=1e-6)

  @parameterized.parameters(1, 2)
  def test_init_history_none_times_preserves_wrapped_cursor(self, nworld):
    """Test init_ctrl_history and init_sensor_history with times=None after buffer wraps."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" delay="0.02" nsample="3"/>
        </actuator>
        <sensor>
          <jointpos joint="slide" delay="0.02" nsample="3"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )

    # advance the circular cursors away from nsample - 1
    for _ in range(2):
      step(m, d)
    orig_history = d.history.numpy().copy()

    ctrl_vals = np.array([[10.0, 20.0, 30.0]]) + 100.0 * np.arange(nworld)[:, None]
    sensor_vals = np.array([[1.0, 2.0, 3.0]]) + 100.0 * np.arange(nworld)[:, None]
    init_ctrl_history(m, d, ctrlid=0, times=None, values=wp.array2d(ctrl_vals, dtype=float))
    init_sensor_history(m, d, sensorid=0, times=None, values=wp.array2d(sensor_vals, dtype=float))
    history = d.history.numpy()

    act_adr = m.actuator_historyadr.numpy()[0, 0]
    sens_adr = m.sensor_historyadr.numpy()[0, 0]
    nsample = 3

    for w in range(nworld):
      for adr, vals in ((act_adr, ctrl_vals), (sens_adr, sensor_vals)):
        cursor = int(orig_history[w, adr + 1])
        self.assertNotEqual(cursor, nsample - 1)
        times = slice(adr + 2, adr + 2 + nsample)

        # cursor and timestamps preserved
        self.assertEqual(history[w, adr + 1], cursor)
        np.testing.assert_allclose(history[w, times], orig_history[w, times], atol=_TOLERANCE)

        # values written in logical order relative to the cursor
        for i in range(nsample):
          phys = (cursor + 1 + i) % nsample
          np.testing.assert_allclose(history[w, adr + 2 + nsample + phys], vals[w, i], atol=_TOLERANCE)

      mjd_w = mujoco.MjData(mjm)
      mjd_w.history[:] = orig_history[w]
      mujoco.mj_initCtrlHistory(mjm, mjd_w, 0, None, ctrl_vals[w])
      mujoco.mj_initSensorHistory(mjm, mjd_w, 0, None, sensor_vals[w], mjd_w.history[sens_adr])
      np.testing.assert_allclose(history[w], mjd_w.history, atol=_TOLERANCE)

    if nworld == 2:
      self.assertFalse(np.allclose(history[0], history[1]))

  def test_init_sensor_history_phase_none_preserves_user_slot(self):
    """Test init_sensor_history with phase=None preserves interval user slot (time_prev)."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <sensor>
          <jointpos joint="slide" interval="0.05 0" nsample="3"/>
        </sensor>
      </mujoco>
      """,
      nworld=1,
    )
    sens_adr = m.sensor_historyadr.numpy()[0, 0]
    user_slot_orig = d.history.numpy()[0, sens_adr]  # -0.05
    self.assertAlmostEqual(user_slot_orig, -0.05)

    vals = wp.array2d(np.array([[1.0, 2.0, 3.0]]), dtype=float)
    init_sensor_history(m, d, sensorid=0, times=None, values=vals, phase=None)

    # User slot should remain -0.05, NOT be overwritten by 0.0
    self.assertAlmostEqual(d.history.numpy()[0, sens_adr], user_slot_orig)

  def test_init_history_shape_and_range_validation(self):
    """Test host-side shape, range, and type validation for init functions."""
    xml = """
    <mujoco>
      <option timestep="0.01"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="slide" delay="0.02" nsample="3"/>
        <motor joint="slide"/>
      </actuator>
      <sensor>
        <jointpos joint="slide" delay="0.02" nsample="3"/>
        <jointvel joint="slide"/>
      </sensor>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=2)

    good_times = wp.array([0.01, 0.02, 0.03], dtype=float)
    bad_times = wp.array([0.01, 0.02], dtype=float)
    good_ctrl_vals = wp.zeros((2, 3), dtype=float)
    bad_ctrl_vals = wp.zeros((2, 4), dtype=float)
    good_sensor_vals = wp.zeros((2, 3), dtype=float)
    bad_sensor_vals = wp.zeros((2, 4), dtype=float)

    # ctrlid out of range
    with self.assertRaises(ValueError):
      init_ctrl_history(m, d, ctrlid=-1, times=good_times, values=good_ctrl_vals)
    with self.assertRaises(ValueError):
      init_ctrl_history(m, d, ctrlid=2, times=good_times, values=good_ctrl_vals)

    # ctrlid has no history buffer allocated (nsample == 0)
    with self.assertRaises(ValueError):
      init_ctrl_history(m, d, ctrlid=1, times=good_times, values=good_ctrl_vals)

    # ctrl times shape mismatch
    with self.assertRaises(ValueError):
      init_ctrl_history(m, d, ctrlid=0, times=bad_times, values=good_ctrl_vals)

    # ctrl values shape mismatch
    with self.assertRaises(ValueError):
      init_ctrl_history(m, d, ctrlid=0, times=good_times, values=bad_ctrl_vals)

    # sensorid out of range
    with self.assertRaises(ValueError):
      init_sensor_history(m, d, sensorid=-1, times=good_times, values=good_sensor_vals)
    with self.assertRaises(ValueError):
      init_sensor_history(m, d, sensorid=2, times=good_times, values=good_sensor_vals)

    # sensorid has no history buffer allocated (nsample == 0)
    with self.assertRaises(ValueError):
      init_sensor_history(m, d, sensorid=1, times=good_times, values=good_sensor_vals)

    # sensor times shape mismatch
    with self.assertRaises(ValueError):
      init_sensor_history(m, d, sensorid=0, times=bad_times, values=good_sensor_vals)

    # sensor values shape mismatch
    with self.assertRaises(ValueError):
      init_sensor_history(m, d, sensorid=0, times=good_times, values=bad_sensor_vals)

    # sensor phase array shape mismatch
    bad_phase = wp.array([0.0], dtype=float)
    with self.assertRaises(ValueError):
      init_sensor_history(m, d, sensorid=0, times=good_times, values=good_sensor_vals, phase=bad_phase)

    # sensor scalar float phase succeeds
    init_sensor_history(m, d, sensorid=0, times=good_times, values=good_sensor_vals, phase=0.05)
    sens_adr = m.sensor_historyadr.numpy()[0, 0]
    np.testing.assert_allclose(d.history.numpy()[:, sens_adr], [0.05, 0.05])


class BatchedDelayTest(parameterized.TestCase):
  """Tests for batched delay and history fields across worlds."""

  @parameterized.parameters(1, 2)
  def test_batched_delay(self, nworld):
    """Test actuators and sensors with batched delays per world."""
    batch_sizes = {
      "actuator_delay": nworld,
      "actuator_history": nworld,
      "actuator_historyadr": nworld,
      "sensor_delay": nworld,
      "sensor_interval": nworld,
      "sensor_history": nworld,
      "sensor_historyadr": nworld,
    }
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" delay="0.01" nsample="4"/>
        </actuator>
        <sensor>
          <jointpos joint="slide" delay="0.01" interval="0.02 0" nsample="4"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      batch_sizes=batch_sizes,
    )

    for field in batch_sizes:
      self.assertEqual(getattr(m, field).shape[0], nworld)

    if nworld == 1:
      wp.copy(m.actuator_delay, wp.array2d([[0.02]], dtype=float))
      wp.copy(m.sensor_delay, wp.array2d([[0.02]], dtype=float))
      d.ctrl.fill_(10.0)
      step(m, d)
      self.assertEqual(d.actuator_force.numpy()[0, 0], 0.0)
    else:
      delays = np.array([[0.0], [0.02]], dtype=np.float32)
      wp.copy(m.actuator_delay, wp.array2d(delays, dtype=float))
      wp.copy(m.sensor_delay, wp.array2d(delays, dtype=float))

      with wp.ScopedCapture() as capture:
        step(m, d)

      for t in range(5):
        ctrl_val = float(t + 1) * 10.0
        d.ctrl.fill_(ctrl_val)
        wp.capture_launch(capture.graph)

      qpos = d.qpos.numpy()[:, 0]
      sdata = d.sensordata.numpy()[:, 0]
      self.assertGreater(qpos[0], qpos[1])
      self.assertGreater(sdata[0], sdata[1])

  @parameterized.parameters(1, 2)
  def test_batched_delay_reset(self, nworld):
    """Test reset_data parity and selective mask reset with per-world batched delay arrays."""
    batch_sizes = {
      "actuator_delay": nworld,
      "actuator_history": nworld,
      "actuator_historyadr": nworld,
      "sensor_delay": nworld,
      "sensor_interval": nworld,
      "sensor_history": nworld,
      "sensor_historyadr": nworld,
    }
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" delay="0.02" nsample="3"/>
        </actuator>
        <sensor>
          <jointpos joint="slide" delay="0.02" nsample="3"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      batch_sizes=batch_sizes,
    )

    with wp.ScopedCapture() as capture:
      step(m, d)

    d.ctrl.fill_(10.0)
    for _ in range(10):
      wp.capture_launch(capture.graph)

    # Full reset
    reset_data(m, d)
    mujoco.mj_resetData(mjm, mjd)
    for w in range(nworld):
      np.testing.assert_allclose(d.history.numpy()[w], mjd.history, atol=1e-6)

    # Selective reset with reverse mask
    if nworld == 2:
      for _ in range(10):
        wp.capture_launch(capture.graph)
      hist_dirty = d.history.numpy().copy()
      mask = wp.array([False, True], dtype=bool)
      reset_data(m, d, reset=mask)
      hist_after = d.history.numpy()
      # World 0 preserved dirty, World 1 reset
      np.testing.assert_allclose(hist_after[0], hist_dirty[0], atol=1e-6)
      np.testing.assert_allclose(hist_after[1], mjd.history, atol=1e-6)

  def test_reset_history_standalone(self):
    """Test reset_history public function directly."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" delay="0.02" nsample="3"/>
        </actuator>
        <sensor>
          <jointpos joint="slide" delay="0.02" nsample="3"/>
        </sensor>
      </mujoco>
      """,
      nworld=1,
    )
    with wp.ScopedCapture() as capture:
      step(m, d)

    d.ctrl.fill_(10.0)
    for _ in range(5):
      wp.capture_launch(capture.graph)
    self.assertFalse(np.allclose(d.history.numpy()[0], mjd.history))

    reset_history(m, d)
    mujoco.mj_resetData(mjm, mjd)
    np.testing.assert_allclose(d.history.numpy()[0], mjd.history, atol=1e-6)

  def test_reset_actuator_history_so3_quat(self):
    """Test SO(3) quaternion actuator history initializes to identity quat."""
    nworld = 2
    nactuator = 1
    nsample = 3
    dim = 4

    opt_timestep = wp.array([0.01], dtype=float)
    actuator_ctrlnum = wp.array([dim], dtype=int)
    actuator_gaintype = wp.array([GainType.SO3], dtype=int)
    actuator_ctrlspec = wp.array([CtrlChart.QUAT], dtype=int)
    actuator_history = wp.array([[(nsample, 0)]], dtype=wp.vec2i)
    actuator_historyadr = wp.array([[0]], dtype=int)
    reset_in = wp.empty(0, dtype=bool)

    nhistory = 2 + nsample + nsample * dim
    history = wp.empty((nworld, nhistory), dtype=float)
    history.fill_(wp.inf)

    wp.launch(
      _reset_actuator_history_kernel,
      dim=(nworld, nactuator),
      inputs=[
        opt_timestep,
        actuator_gaintype,
        actuator_ctrlnum,
        actuator_ctrlspec,
        actuator_history,
        actuator_historyadr,
        reset_in,
      ],
      outputs=[history],
    )

    hist_np = history.numpy()
    values_offset = 2 + nsample
    for w in range(nworld):
      for j in range(nsample):
        w_val = hist_np[w, values_offset + 4 * j]
        xyz = hist_np[w, values_offset + 4 * j + 1 : values_offset + 4 * j + 4]
        np.testing.assert_equal(w_val, 1.0)
        np.testing.assert_allclose(xyz, [0.0, 0.0, 0.0])

  @parameterized.parameters(1, 2)
  def test_pid_delay(self, nworld):
    """Tests multi-input control delay on <pid> with slew and integral states."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.004"/>
        <worldbody>
          <body>
            <joint name="j0" type="slide" axis="1 0 0"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
        <actuator>
          <pid joint="j0" input="pos vel ff" kp="20" kv="3" ki="10" slewmax="4"
               delay="0.006" nsample="5" interp="linear"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertEqual(int(m.actuator_ctrlnum.numpy()[0]), 3)

    mjds = [mjd]
    if nworld == 2:
      mjds.append(mujoco.MjData(mjm))

    with wp.ScopedCapture() as capture:
      step(m, d)

    for k in range(15):
      t = k * mjm.opt.timestep
      ctrl = np.zeros((nworld, m.nu), dtype=np.float32)
      ctrl[0] = [np.sin(5.0 * t), np.cos(3.0 * t), 0.2 * t]
      if nworld == 2:
        ctrl[1] = [-np.sin(4.0 * t), 0.5 * np.cos(2.0 * t), -0.3 * t]
      d.ctrl.assign(ctrl)
      for w in range(nworld):
        mjds[w].ctrl[:] = ctrl[w]
        mujoco.mj_step(mjm, mjds[w])
      wp.capture_launch(capture.graph)

    qpos = d.qpos.numpy()
    act = d.act.numpy()
    hist = d.history.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(qpos[w], mjds[w].qpos, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(act[w], mjds[w].act, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(hist[w], mjds[w].history, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(qpos[0], qpos[1]))


class SensorDelayRefactorTest(parameterized.TestCase):
  """Tests for MuJoCo C parity of sensor history/delay lifecycle and skipping."""

  def _assert_step_parity(
    self,
    mjms,
    m,
    d,
    mjds,
    nsteps=10,
    rtol=1e-4,
    atol=1e-4,
    ctrl_fn=None,
    check_history=True,
    fill_inf=True,
    assert_distinct=True,
    on_step=None,
  ):
    """Capture step(m, d) and verify sensordata/history parity with MuJoCo C across worlds."""
    nworld = len(mjds)
    if not isinstance(mjms, list):
      mjms = [mjms] * nworld

    with wp.ScopedCapture() as capture:
      step(m, d)

    for k in range(nsteps):
      if on_step is not None:
        on_step(k)
      if fill_inf:
        d.sensordata.fill_(wp.inf)
      if ctrl_fn is not None:
        ctrl = ctrl_fn(k)
        d.ctrl.assign(ctrl)
        for w in range(nworld):
          mjds[w].ctrl[:] = ctrl[w]
      wp.capture_launch(capture.graph)
      sensordata = d.sensordata.numpy()
      history = d.history.numpy() if check_history else None
      for w in range(nworld):
        mujoco.mj_step(mjms[w], mjds[w])
        np.testing.assert_allclose(sensordata[w], mjds[w].sensordata, rtol=rtol, atol=atol)
        if check_history:
          np.testing.assert_allclose(history[w], mjds[w].history, rtol=rtol, atol=atol)

    if assert_distinct and nworld == 2:
      sensordata = d.sensordata.numpy()
      self.assertFalse(np.allclose(sensordata[0], sensordata[1]))

  @parameterized.parameters(1, 2)
  def test_forward_idempotent_and_step1_step2_parity(self, nworld):
    """forward() is read-only on d.history, and step1/step2 match MuJoCo C across all regimes."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="j0" axis="0 1 0"/>
            <geom type="capsule" size="0.05 0.2" mass="1"/>
            <site name="s0" pos="0 0 -0.2"/>
          </body>
        </worldbody>
        <actuator><motor joint="j0"/></actuator>
        <sensor>
          <jointpos joint="j0"/>
          <jointpos joint="j0" nsample="4"/>
          <jointpos joint="j0" interval="0.03 0" nsample="4"/>
          <jointpos joint="j0" delay="0.02" nsample="5" interp="linear"/>
          <jointpos joint="j0" delay="0.02" interval="0.03 0" nsample="5" interp="linear"/>
          <jointvel joint="j0" delay="0.02" interval="0.03 0" nsample="5"/>
          <accelerometer site="s0" delay="0.02" interval="0.03 0" nsample="5"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    qpos_init = np.array([[0.3 + 0.4 * w] for w in range(nworld)], dtype=np.float32)
    qvel_init = np.array([[0.2 - 0.5 * w] for w in range(nworld)], dtype=np.float32)
    d.qpos.assign(qpos_init)
    d.qvel.assign(qvel_init)
    for w in range(nworld):
      mjds[w].qpos[:] = qpos_init[w]
      mjds[w].qvel[:] = qvel_init[w]

    # Repeated forward() calls must not mutate d.history
    hist_before = d.history.numpy().copy()
    for _ in range(2):
      d.sensordata.fill_(wp.inf)
      forward(m, d)
      sensordata = d.sensordata.numpy()
      for w in range(nworld):
        mujoco.mj_forward(mjm, mjds[w])
        np.testing.assert_allclose(sensordata[w], mjds[w].sensordata, rtol=1e-5, atol=1e-5)
      np.testing.assert_array_equal(d.history.numpy(), hist_before)

    with wp.ScopedCapture() as cap_step1:
      step1(m, d)
    with wp.ScopedCapture() as cap_step2:
      step2(m, d)

    for k in range(10):
      d.sensordata.fill_(wp.inf)
      wp.capture_launch(cap_step1.graph)
      ctrl = np.array([[0.5 * (k + 1) * (1.0 if w == 0 else -1.0)] for w in range(nworld)], dtype=np.float32)
      d.ctrl.assign(ctrl)
      history = d.history.numpy()
      for w in range(nworld):
        mujoco.mj_step1(mjm, mjds[w])
        mjds[w].ctrl[:] = ctrl[w]
        np.testing.assert_allclose(history[w], mjds[w].history, rtol=1e-5, atol=1e-5)
      wp.capture_launch(cap_step2.graph)
      sensordata = d.sensordata.numpy()
      history = d.history.numpy()
      for w in range(nworld):
        mujoco.mj_step2(mjm, mjds[w])
        np.testing.assert_allclose(sensordata[w], mjds[w].sensordata, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(history[w], mjds[w].history, rtol=1e-4, atol=1e-4)

    if nworld == 2:
      sensordata = d.sensordata.numpy()
      self.assertFalse(np.allclose(sensordata[0], sensordata[1]))

  @parameterized.parameters(1, 2)
  def test_rk4_delayed_and_interval_sensors(self, nworld):
    """RK4 pre-evaluates due delayed sensors at stage 0 matching MuJoCo C."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" integrator="RK4"/>
        <worldbody>
          <geom type="plane" size="5 5 0.01"/>
          <body pos="0 0 0.5">
            <joint name="j0" axis="0 1 0"/>
            <geom type="capsule" size="0.05 0.2" mass="1"/>
            <site name="s0" pos="0 0 -0.2"/>
            <camera name="depth_cam" pos="0 0 0.5" resolution="8 8" fovy="60"/>
          </body>
        </worldbody>
        <actuator><motor joint="j0"/></actuator>
        <sensor>
          <rangefinder camera="depth_cam" data="dist" delay="0.02" interval="0.03 0" nsample="5" interp="linear"/>
          <jointpos joint="j0" delay="0.02" nsample="5" interp="linear"/>
          <jointvel joint="j0" delay="0.02" interval="0.03 0" nsample="5"/>
          <accelerometer site="s0" delay="0.02" interval="0.03 0" nsample="5"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )
    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    qpos_init = np.array([[0.4 + 0.5 * w] for w in range(nworld)], dtype=np.float32)
    d.qpos.assign(qpos_init)
    for w in range(nworld):
      mjds[w].qpos[:] = qpos_init[w]

    self._assert_step_parity(
      mjm,
      m,
      d,
      mjds,
      ctrl_fn=lambda k: np.array([[0.3 * np.sin(k + 1.0 + w)] for w in range(nworld)], dtype=np.float32),
    )

  @parameterized.product(nworld=(1, 2), graph_conditional=(True, False), interp=("zoh", "linear", "cubic"))
  def test_expensive_sensors_interval_delay_capture(self, nworld, graph_conditional, interp):
    """Expensive sensors with interval and delay match C inside captured CUDA graphs."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.01"/>
        <asset>
          <mesh name="pad_mesh" builtin="plate" params="4 4"/>
        </asset>
        <worldbody>
          <geom name="floor" type="plane" size="5 5 0.01"/>
          <body name="box1" pos="0 0 0.12">
            <freejoint/>
            <geom name="g1" type="box" size="0.1 0.1 0.1" mass="1"/>
            <geom name="pad" type="mesh" mesh="pad_mesh" pos="0 0 -0.1" size="0.08 0.08 0.01" mass="0.01" contype="0" conaffinity="0"/>
            <site name="s1" size="0.15"/>
            <camera name="depth_cam" pos="0 0 0.5" resolution="8 8" fovy="60"/>
          </body>
          <body name="pend" pos="1 0 0.5">
            <joint name="p_jnt" axis="0 1 0" limited="true" range="-0.1 0.1"/>
            <geom name="g2" size="0.1" pos="0 0 -0.2" mass="1"/>
            <site name="s_pend" pos="0 0 -0.2"/>
          </body>
          <body name="link2" pos="1 0 0.3">
            <freejoint/>
            <geom name="g3" size="0.05" mass="0.5"/>
          </body>
        </worldbody>
        <equality><connect body1="pend" body2="link2" anchor="0 0 -0.2"/></equality>
        <tendon>
          <spatial name="ten0" stiffness="5">
            <site site="s1"/>
            <site site="s_pend"/>
          </spatial>
        </tendon>
        <actuator><motor tendon="ten0"/></actuator>
        <sensor>
          <rangefinder camera="depth_cam" data="dist" interval="0.04 0" nsample="4" interp="{interp}"/>
          <rangefinder camera="depth_cam" data="dist" delay="0.02" interval="0.04 0" nsample="4" interp="{interp}"/>
          <tactile mesh="pad_mesh" geom="pad" delay="0.02" interval="0.04 0" nsample="4" interp="{interp}"/>
          <contact geom1="g1" geom2="floor" data="found dist" num="2" delay="0.02" interval="0.04 0" nsample="4"/>
          <contact geom1="g1" geom2="floor" data="found linvel" num="2" delay="0.02" interval="0.04 0" nsample="4"/>
          <contact geom1="g1" geom2="floor" data="found force dist" num="2" delay="0.02" interval="0.04 0" nsample="4"/>
          <distance geom1="g1" geom2="floor" cutoff="1.0" delay="0.02" interval="0.04 0" nsample="4"/>
          <e_potential delay="0.02" interval="0.04 0" nsample="4"/>
          <e_kinetic delay="0.02" interval="0.04 0" nsample="4"/>
          <jointlimitpos joint="p_jnt" delay="0.02" interval="0.04 0" nsample="4"/>
          <jointlimitvel joint="p_jnt" delay="0.02" interval="0.04 0" nsample="4"/>
          <jointlimitfrc joint="p_jnt" delay="0.02" interval="0.04 0" nsample="4"/>
          <subtreelinvel body="pend" delay="0.02" interval="0.04 0" nsample="4"/>
          <accelerometer site="s_pend" delay="0.02" interval="0.04 0" nsample="4"/>
          <force site="s_pend" delay="0.02" interval="0.04 0" nsample="4"/>
          <torque site="s_pend" delay="0.02" interval="0.04 0" nsample="4"/>
          <touch site="s1" cutoff="1.0" delay="0.02" interval="0.04 0" nsample="4"/>
          <tendonactuatorfrc tendon="ten0" cutoff="2.0" delay="0.02" interval="0.04 0" nsample="4"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.graph_conditional": graph_conditional},
    )
    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    ctrl = np.array([[0.8 + 0.5 * w] for w in range(nworld)], dtype=np.float32)
    d.ctrl.assign(ctrl)
    for w in range(nworld):
      mjds[w].ctrl[:] = ctrl[w]
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] = 0.095  # penetrate floor earlier in world 1
      qpos[1, 7] = 0.15  # beyond joint limit in world 1
      d.qpos.assign(qpos)
      mjds[1].qpos[:] = qpos[1]

    self._assert_step_parity(mjm, m, d, mjds, nsteps=12, rtol=1e-3, atol=2e-3)

  @parameterized.parameters(1, 2)
  def test_mixed_plain_and_delayed_same_stage(self, nworld):
    """Plain camera + delayed jointpos in the same stage matches MuJoCo C."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <geom type="plane" size="5 5 0.01"/>
          <body pos="0 0 0.5">
            <joint name="j0" type="slide" axis="0 0 1"/>
            <geom size="0.1" mass="1"/>
            <camera name="cam" pos="0 0 0.2" resolution="8 8" fovy="60"/>
          </body>
        </worldbody>
        <sensor>
          <rangefinder camera="cam" data="dist"/>
          <jointpos joint="j0" delay="0.02" interval="0.03 0" nsample="4"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )
    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 0] = 0.25
      d.qpos.assign(qpos)
      mjds[1].qpos[:] = qpos[1]

    self._assert_step_parity(mjm, m, d, mjds, nsteps=8)

  @parameterized.product(nworld=(1, 2), enable_energy=(False, True))
  def test_disable_sensor_and_energy_parity(self, nworld, enable_energy):
    """DisableBit.SENSOR preserves sensordata and advances history; ENERGY runs on skip."""
    energy_flag = "enable" if enable_energy else "disable"
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.01"><flag energy="{energy_flag}"/></option>
        <worldbody>
          <body pos="0 0 1">
            <joint name="j0" type="slide" axis="0 0 1"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <sensor>
          <e_potential delay="0.02" interval="0.05 0" nsample="4"/>
          <e_kinetic delay="0.02" interval="0.05 0" nsample="4"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )
    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    if nworld == 2:
      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      qpos[1, 0] = 0.5
      qvel[1, 0] = -1.2
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjds[1].qpos[:] = qpos[1]
      mjds[1].qvel[:] = qvel[1]

    # Verify forward & inverse energy when sensors are skipped (delay > 0)
    checks = [(forward, mujoco.mj_forward)]
    if enable_energy:
      checks.append((inverse, mujoco.mj_inverse))
    for fn, mj_fn in checks:
      d.energy.fill_(wp.inf)
      fn(m, d)
      energy = d.energy.numpy()
      for w in range(nworld):
        mj_fn(mjm, mjds[w])
        np.testing.assert_allclose(energy[w], mjds[w].energy, rtol=1e-5, atol=1e-5)

    # Verify DisableBit.SENSOR preserves sensordata in forward() and advances history in step()
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SENSOR
    m.opt.disableflags |= DisableBit.SENSOR
    sentinel = np.full((nworld, m.nsensordata), 123.45, dtype=np.float32)
    d.sensordata.assign(sentinel)
    for w in range(nworld):
      mjds[w].sensordata[:] = sentinel[w]

    self._assert_step_parity(mjm, m, d, mjds, nsteps=6, fill_inf=False, assert_distinct=False)

  def test_heterogeneous_worlds_batched_delay_and_selective_reset(self):
    """Per-world batched delay (0 vs >0) and desynchronized clocks after selective reset match C."""
    xml_template = """
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="j0" type="slide" axis="0 0 1"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <sensor>
          <jointpos joint="j0" delay="{delay}" interval="0.03 0" nsample="5" interp="linear"/>
        </sensor>
      </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml_template.format(delay=0.02), nworld=2, batch_sizes={"sensor_delay": 2})
    mjm0 = mujoco.MjModel.from_xml_string(xml_template.format(delay=0.0))
    mjds = [mujoco.MjData(mjm0), mujoco.MjData(mjm)]
    m.sensor_delay.assign(np.array([[0.0], [0.02]], dtype=np.float32))

    def on_step(k):
      if k == 5:
        reset_data(m, d, reset=wp.array([False, True], dtype=bool))
        mujoco.mj_resetData(mjm, mjds[1])

    self._assert_step_parity([mjm0, mjm], m, d, mjds, nsteps=12, on_step=on_step)

  @parameterized.product(broadphase=(BroadphaseType.NXN, BroadphaseType.SAP_TILE), nworld=(1, 2))
  def test_sensor_collision_only_skip(self, broadphase, nworld):
    """Non-due sensor-only collision pairs are skipped per world while matching C."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <geom name="g0" size="0.1" contype="0" conaffinity="0"/>
          <body pos="0 0 0.5">
            <joint name="j0" type="slide" axis="0 0 1"/>
            <geom name="g1" size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <sensor>
          <distance geom1="g0" geom2="g1" cutoff="2.0" interval="0.04 0" nsample="4"/>
          <distance geom1="g0" geom2="g1" cutoff="2.0" delay="0.02" interval="0.04 0" nsample="4"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.broadphase": broadphase},
    )
    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    if nworld == 2:
      # Stagger world 1 phase by +0.02 so world 0 is due on k % 4 == 0 and world 1 on k % 4 == 2
      hist = d.history.numpy()
      for sid in range(mjm.nsensor):
        hadr = mjm.sensor_historyadr[sid]
        hist[1, hadr] = -0.02
        mjds[1].history[hadr] = -0.02
      d.history.assign(hist)
      qpos = d.qpos.numpy()
      qpos[1, 0] = 0.25
      d.qpos.assign(qpos)
      mjds[1].qpos[:] = qpos[1]

    with wp.ScopedCapture() as capture:
      step(m, d)

    for k in range(9):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
      wp.capture_launch(capture.graph)
      due_w0 = int(k % 4 == 0)
      due_w1 = int(nworld == 2 and k % 4 == 2)
      self.assertEqual(int(d.nacon.numpy()[0]), due_w0 + due_w1, msg=f"step {k}")
      sdata = d.sensordata.numpy()
      for w in range(nworld):
        np.testing.assert_allclose(sdata[w], mjds[w].sensordata, rtol=1e-4, atol=1e-4, err_msg=f"step {k} world {w}")

  def test_user_sensor_callback_and_cutoff(self):
    """USER sensors are zeroed before callbacks, stage-gate prerequisites, and clamp cutoffs."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body pos="0 0 1">
            <freejoint/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <sensor>
          <user datatype="real" needstage="vel" dim="2" cutoff="2.5"/>
          <user datatype="positive" needstage="acc" dim="2" cutoff="3.0"/>
        </sensor>
      </mujoco>
      """
    )
    seen = {}

    def cb(model, data, stage):
      sdata = data.sensordata.numpy()
      if stage == Stage.VEL:
        seen["vel_zero"] = sdata[0, :2].copy()
        seen["subtree_vel"] = bool(data.subtree_linvel.numpy().any())
        sdata[0, :2] = [-10.0, 10.0]
        data.sensordata.assign(sdata)
      elif stage == Stage.ACC:
        seen["acc_zero"] = sdata[0, 2:4].copy()
        seen["cacc"] = bool(data.cacc.numpy().any())
        sdata[0, 2:4] = [-5.0, 10.0]
        data.sensordata.assign(sdata)

    m.callback.sensor = cb
    d.qvel.assign(np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    d.sensordata.fill_(99.0)
    d.subtree_linvel.zero_()
    d.cacc.zero_()
    forward(m, d)
    np.testing.assert_array_equal(seen["vel_zero"], [0.0, 0.0])
    self.assertTrue(seen["subtree_vel"])
    np.testing.assert_array_equal(seen["acc_zero"], [0.0, 0.0])
    self.assertTrue(seen["cacc"])
    np.testing.assert_allclose(d.sensordata.numpy()[0], [-2.5, 2.5, -5.0, 3.0], atol=1e-6)

    # POS-only USER callback does not force subtree_vel or rne_postconstraint
    _, _, m_pos, d_pos = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body pos="0 0 1">
            <freejoint/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <sensor>
          <user datatype="real" needstage="pos" dim="1"/>
        </sensor>
      </mujoco>
      """
    )
    self.assertEqual(m_pos.sensor_user_stages, 1 << int(Stage.POS))
    self.assertFalse(m_pos.has_sensor_history)

    def cb_pos_only(model, data, stage):
      if stage == Stage.VEL:
        data.cacc.zero_()  # clear rne bias cacc before sensor_acc

    m_pos.callback.sensor = cb_pos_only
    d_pos.qvel.assign(np.array([[2.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    d_pos.subtree_linvel.zero_()
    forward(m_pos, d_pos)
    self.assertFalse(bool(d_pos.subtree_linvel.numpy().any()))
    self.assertFalse(bool(d_pos.cacc.numpy().any()))

  @parameterized.parameters(True, False)
  def test_disabled_energy_clearing(self, graph_conditional):
    """With EnableBit.ENERGY off, d.energy is cleared per world unless e_potential ran."""
    # Delayed e_potential paired with plain e_kinetic clears d.energy to zero
    mjm_d, mjd_d, m_d, d_d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body pos="0 0 1">
            <freejoint/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <sensor>
          <e_potential delay="0.02" nsample="4"/>
          <e_kinetic/>
        </sensor>
      </mujoco>
      """,
      overrides={"opt.graph_conditional": graph_conditional},
    )
    d_d.qvel.assign(np.array([[2.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    mjd_d.qvel[0] = 2.0
    forward(m_d, d_d)
    mujoco.mj_forward(mjm_d, mjd_d)
    np.testing.assert_allclose(d_d.energy.numpy()[0], mjd_d.energy, atol=1e-6)
    np.testing.assert_allclose(d_d.sensordata.numpy()[0, 1], mjd_d.sensordata[1], atol=1e-5)

    # Staggered interval e_potential keeps world 0 energy and clears world 1 energy
    mjm_i, _, m_i, d_i = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body pos="0 0 1">
            <freejoint/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <sensor>
          <e_potential interval="0.04 0" nsample="4"/>
        </sensor>
      </mujoco>
      """,
      nworld=2,
      overrides={"opt.graph_conditional": graph_conditional},
    )
    mjds_i = [mujoco.MjData(mjm_i), mujoco.MjData(mjm_i)]
    hist = d_i.history.numpy()
    hist[1, mjm_i.sensor_historyadr[0]] = -0.02  # world 1 not due at t = 0
    d_i.history.assign(hist)
    mjds_i[1].history[mjm_i.sensor_historyadr[0]] = -0.02
    d_i.energy.fill_(wp.vec2(7.0, 3.0))
    for w in range(2):
      mjds_i[w].energy[:] = [7.0, 3.0]
      mujoco.mj_forward(mjm_i, mjds_i[w])
    forward(m_i, d_i)
    for w in range(2):
      np.testing.assert_allclose(d_i.energy.numpy()[w], mjds_i[w].energy, rtol=1e-5, atol=1e-5, err_msg=f"world {w}")

  def test_sleep_sensor_transition_and_history_parity(self):
    """Sleep refresh updates only transitioning sensors without clobbering siblings or worlds."""
    mjm_s, _, m_s, d_s = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.0078125" sleep_tolerance="0.01"><flag sleep="enable" island="enable"/></option>
        <worldbody>
          <geom type="plane" size="5 5 0.01"/>
          <body name="b_sleep" pos="0 0 0.1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
            <site name="s_sleep"/>
          </body>
          <body name="b_awake" pos="2 0 1.5">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
            <site name="s_awake"/>
          </body>
        </worldbody>
        <sensor>
          <framepos objtype="body" objname="b_sleep"/>
          <framepos objtype="body" objname="b_awake"/>
          <framepos objtype="body" objname="b_sleep" delay="0.015625" interval="0.0234375 0" nsample="4"/>
          <framelinvel objtype="body" objname="b_sleep"/>
          <accelerometer site="s_sleep"/>
          <framelinvel objtype="body" objname="b_awake"/>
          <accelerometer site="s_awake"/>
        </sensor>
      </mujoco>
      """,
      nworld=2,
    )
    mjds_s = [mujoco.MjData(mjm_s) for _ in range(2)]
    qvel = d_s.qvel.numpy()
    qvel[1, 0] = 1.0  # keep world 1 b_sleep sliding so world 0 transitions while world 1 is awake
    d_s.qvel.assign(qvel)
    mjds_s[1].qvel[0] = 1.0

    with wp.ScopedCapture() as capture:
      step(m_s, d_s)
    saw_staggered_transition = False
    for k in range(20):
      wp.capture_launch(capture.graph)
      for w in range(2):
        mujoco.mj_step(mjm_s, mjds_s[w])
      body_awake = d_s.body_awake.numpy()
      sdata = d_s.sensordata.numpy()
      if body_awake[0, 1] == SleepState.ASLEEP and body_awake[1, 1] == SleepState.AWAKE and not saw_staggered_transition:
        saw_staggered_transition = True
        # Still-awake sibling in world 0 keeps step-t vel/acc sensors without t+h/t overwrite
        np.testing.assert_allclose(sdata[0, 15:21], mjds_s[0].sensordata[15:21], rtol=1e-4, atol=1e-4, err_msg=f"step {k}")
        # Non-sleeping world 1 keeps its step-t derived external contact wrench buffer
        np.testing.assert_allclose(d_s.cfrc_ext.numpy()[1], mjds_s[1].cfrc_ext, rtol=1e-4, atol=1e-4, err_msg=f"step {k}")

    self.assertTrue(saw_staggered_transition)
    body_awake = d_s.body_awake.numpy()
    sdata_slept = d_s.sensordata.numpy()
    self.assertEqual(body_awake[0, 1], SleepState.ASLEEP)
    self.assertEqual(body_awake[0, 2], SleepState.AWAKE)
    # Newly-slept vel/acc sensors refreshed against zeroed qvel/qacc before update_sleep
    # (unlike C's mj_forwardSkip, _on_slept does not re-run the constraint solver, so
    # accelerometer reflects pure zeroed qacc: -gravity = [0, 0, 9.81]).
    np.testing.assert_allclose(sdata_slept[0, 9:12], 0.0, atol=1e-6)
    np.testing.assert_allclose(sdata_slept[0, :12], mjds_s[0].sensordata[:12], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sdata_slept[0, 12:15], [0.0, 0.0, 9.81], atol=1e-5)

    # Sleeping plain sensors keep sentinel; awake plain and sleeping history sensors match C
    sentinel = np.full((2, m_s.nsensordata), 42.0, dtype=np.float32)
    d_s.sensordata.assign(sentinel)
    for w in range(2):
      mjds_s[w].sensordata[:] = sentinel[w]
      mujoco.mj_forward(mjm_s, mjds_s[w])
    forward(m_s, d_s)
    sdata = d_s.sensordata.numpy()
    np.testing.assert_allclose(sdata[0, :3], 42.0, atol=1e-6)
    np.testing.assert_allclose(sdata[0, 9:15], 42.0, atol=1e-6)
    for w in range(2):
      np.testing.assert_allclose(sdata[w], mjds_s[w].sensordata, rtol=1e-4, atol=1e-4)

    self._assert_step_parity(mjm_s, m_s, d_s, mjds_s, nsteps=6, fill_inf=False, assert_distinct=False)

  def test_sleep_batched_history_accelerometer(self):
    """Batched sensor_history refreshes plain world's vel/acc/force sensors on sleep."""
    xml = """
      <mujoco>
        <option timestep="0.0078125" sleep_tolerance="0.01"><flag sleep="enable" island="enable"/></option>
        <worldbody>
          <geom type="plane" size="5 5 0.01"/>
          <body pos="0 0 0.1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
            <site name="s0"/>
          </body>
        </worldbody>
        <sensor>
          <framelinvel objtype="site" objname="s0"/>
          <accelerometer site="s0" {hist}/>
          <force site="s0" {hist}/>
        </sensor>
      </mujoco>
    """
    _, _, m_plain, d_plain = test_data.fixture(xml=xml.format(hist=""), nworld=1)
    _, _, m_hist, d_hist = test_data.fixture(xml=xml.format(hist='interval="0.0234375 0" nsample="4"'), nworld=1)
    _, _, m, d = test_data.fixture(
      xml=xml.format(hist='interval="0.0234375 0" nsample="4"'),
      nworld=2,
      batch_sizes={"sensor_history": 2},
    )
    self.assertEqual(
      m.sensor_maybe_plain_types,
      (1 << int(SensorType.FRAMELINVEL)) | (1 << int(SensorType.ACCELEROMETER)) | (1 << int(SensorType.FORCE)),
    )
    # World 0 uses plain accelerometer/force (nsample=0); world 1 retains history buffers.
    hist_cfg = m.sensor_history.numpy()
    hist_cfg[0, 1] = [0, 0]
    hist_cfg[0, 2] = [0, 0]
    m.sensor_history.assign(hist_cfg)

    for _ in range(20):
      step(m_plain, d_plain)
      step(m_hist, d_hist)
      step(m, d)

    body_awake = d.body_awake.numpy()
    sdata = d.sensordata.numpy()
    self.assertEqual(body_awake[0, 1], SleepState.ASLEEP)
    self.assertEqual(body_awake[1, 1], SleepState.ASLEEP)
    np.testing.assert_allclose(sdata[0, :3], 0.0, atol=1e-6)
    np.testing.assert_allclose(sdata[0, 3:6], [0.0, 0.0, 9.81], atol=1e-5)
    np.testing.assert_allclose(sdata[0], d_plain.sensordata.numpy()[0], atol=1e-6)
    # TODO(team): Compare world 1 directly against MuJoCo C once the sleeping-DOF
    # acceleration zeroing fix ships in a release `mujoco`, `deepmind` is synced with
    # `main`, and `smooth.rne_postconstraint` updates sleeping bodies' `cacc`/`cfrc`.
    np.testing.assert_allclose(sdata[1], d_hist.sensordata.numpy()[0], atol=1e-6)

    # Confirm world 0 plain sensors stay frozen while world 1 history sensors still read history.
    d.sensordata.fill_(42.0)
    d_hist.sensordata.fill_(42.0)
    forward(m, d)
    forward(m_hist, d_hist)
    sdata_after = d.sensordata.numpy()
    np.testing.assert_allclose(sdata_after[0], 42.0, atol=1e-6)
    np.testing.assert_allclose(sdata_after[1, :3], 42.0, atol=1e-6)
    np.testing.assert_allclose(sdata_after[1, 3:], d_hist.sensordata.numpy()[0, 3:], atol=1e-6)

  def test_sensor_collision_sleep_dual_and_incremental(self):
    """Awake NXN skips non-due pairs, dual pairs keep physics, and incremental collision works."""
    # EnableBit.SLEEP + NXN uses _nxn_broadphase_awake
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"><flag sleep="enable" island="enable"/></option>
        <worldbody>
          <geom name="g0" size="0.1" contype="0" conaffinity="0"/>
          <body pos="0 0 0.5">
            <joint type="slide" axis="0 0 1"/>
            <geom name="g1" size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <sensor>
          <distance geom1="g0" geom2="g1" cutoff="2.0" interval="0.04 0" nsample="4"/>
        </sensor>
      </mujoco>
      """,
      overrides={"opt.broadphase": BroadphaseType.NXN},
    )
    for k in range(5):
      mujoco.mj_step(mjm, mjd)
      step(m, d)
      self.assertEqual(int(d.nacon.numpy()[0]), int(k % 4 == 0), msg=f"step {k}")
      np.testing.assert_allclose(d.sensordata.numpy()[0], mjd.sensordata, rtol=1e-4, atol=1e-4, err_msg=f"step {k}")

    # Direct incremental collision with ctx=None computes sensor_collision_due before reading it
    d.nacon.zero_()
    collision(m, d, awake_prev=wp.zeros_like(d.body_awake))
    self.assertEqual(int(d.nacon.numpy()[0]), 0)

    # Dual constraint + sensor pair strips SENSOR while keeping CONSTRAINT when not due
    _, _, m_dual, d_dual = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <geom name="g0" size="0.1"/>
          <body pos="0 0 0.15">
            <joint type="slide" axis="0 0 1"/>
            <geom name="g1" size="0.1" mass="1"/>
          </body>
        </worldbody>
        <sensor>
          <distance geom1="g0" geom2="g1" cutoff="2.0" interval="0.04 0" nsample="4"/>
        </sensor>
      </mujoco>
      """,
      overrides={"opt.broadphase": BroadphaseType.NXN},
    )
    hist = d_dual.history.numpy()
    hist[0, 0] = -0.02  # not due at t = 0
    d_dual.history.assign(hist)
    forward(m_dual, d_dual)
    self.assertEqual(int(d_dual.nacon.numpy()[0]), 1)
    ctype = int(d_dual.contact.type.numpy()[0])
    self.assertTrue(ctype & int(ContactType.CONSTRAINT))
    self.assertFalse(ctype & int(ContactType.SENSOR))

    # Batching sensor_history without batching sensor_delay still enables has_sensor_delay
    mjm_batch = mujoco.MjModel.from_xml_string(
      """
      <mujoco>
        <worldbody>
          <body>
            <joint name="j0" type="slide" axis="0 0 1"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <sensor>
          <jointpos joint="j0" delay="0.02" nsample="2"/>
        </sensor>
      </mujoco>
      """
    )
    mjm_batch.sensor_history[0, 0] = 0
    self.assertTrue(put_model(mjm_batch, batch_sizes={"sensor_history": 2}).has_sensor_delay)


if __name__ == "__main__":
  absltest.main()
