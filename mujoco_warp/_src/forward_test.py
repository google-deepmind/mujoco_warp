# Copyright 2025 The Newton Developers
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

"""Tests for forward dynamics functions."""

from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import BiasType
from mujoco_warp import ConeType
from mujoco_warp import DisableBit
from mujoco_warp import DynType
from mujoco_warp import EnableBit
from mujoco_warp import GainType
from mujoco_warp import IntegratorType
from mujoco_warp import OverflowType
from mujoco_warp import SolverType
from mujoco_warp import test_data
from mujoco_warp._src import derivative
from mujoco_warp._src import util_pkg
from mujoco_warp._src.types import MJ_MAXVAL
from mujoco_warp._src.types import mat66

# tolerance for difference between MuJoCo and mjwarp smooth calculations - mostly
# due to float precision
_TOLERANCE = 5e-5


def _assert_eq(a, b, name):
  tol = _TOLERANCE * 10  # avoid test noise
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


@wp.kernel(enable_backward=False)
def _set_ctrl(ctrl_out: wp.array2d[float]):
  worldid = wp.tid()
  ctrl_out[worldid, 0] = 2.0


@wp.kernel(enable_backward=False)
def _oscillator_act_dot(
  # Data in:
  act_in: wp.array2d[float],
  ctrl_in: wp.array2d[float],
  # In:
  actadr: int,
  ctrladr: int,
  # Data out:
  act_dot_out: wp.array2d[float],
):
  worldid = wp.tid()
  frequency = wp.static(2.0 * wp.pi) * ctrl_in[worldid, ctrladr]
  act_dot_out[worldid, actadr] = -act_in[worldid, actadr + 1] * frequency
  act_dot_out[worldid, actadr + 1] = act_in[worldid, actadr] * frequency


class ForwardTest(parameterized.TestCase):
  @parameterized.product(xml=["humanoid/humanoid.xml", "pendula.xml"])
  def test_fwd_velocity(self, xml):
    _, mjd, m, d = test_data.fixture(xml, qvel_noise=0.01, ctrl_noise=0.1)

    for arr in (d.actuator_velocity, d.qfrc_bias):
      arr.fill_(wp.inf)

    mjw.fwd_velocity(m, d)

    _assert_eq(d.actuator_velocity.numpy()[0], mjd.actuator_velocity, "actuator_velocity")
    _assert_eq(d.qfrc_bias.numpy()[0], mjd.qfrc_bias, "qfrc_bias")

  @parameterized.product(
    nworld=(1, 2),
    stale_velocity=(float("nan"), 37.0),
    disableflags=(0, DisableBit.CONSTRAINT, DisableBit.EQUALITY),
    equality=('<weld body1="body"/>', '<connect body1="body" anchor="0.2 0.1 0.3"/>'),
  )
  def test_forward_refreshes_equality_velocity(self, nworld, stale_velocity, equality, disableflags):
    """Equality acceleration targets must use current velocity kinematics after reset."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton" integrator="implicitfast" gravity="0 0 0"/>
        <worldbody>
          <body name="body" pos="0.2 0.1 0.3" quat="0.9 0.1 0.2 0.3">
            <freejoint/>
            <geom type="box" size="0.1 0.08 0.05" mass="0.3"/>
          </body>
        </worldbody>
        <equality>{equality}</equality>
      </mujoco>
      """,
      nworld=nworld,
      qvel_noise=0.1,
      overrides={"opt.disableflags": disableflags},
    )
    velocities = np.stack([mjd.qvel * (world + 1) + world * 0.1 for world in range(nworld)])
    references = []
    for velocity in velocities:
      reference = mujoco.MjData(mjm)
      reference.qpos[:] = mjd.qpos
      reference.qvel[:] = velocity
      mujoco.mj_forward(mjm, reference)
      references.append(reference.qacc.copy())
    d.qvel.assign(velocities)
    d.cvel.fill_(stale_velocity)
    d.cdof_dot.fill_(stale_velocity)
    d.qacc.fill_(wp.inf)

    mjw.forward(m, d)

    _assert_eq(d.qacc.numpy(), np.stack(references), "qacc after velocity reset")
    if nworld == 2:
      self.assertFalse(np.allclose(references[0], references[1]))

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  def test_fwd_velocity_tendon(self, jacobian):
    _, mjd, m, d = test_data.fixture("tendon/fixed.xml", overrides={"opt.jacobian": jacobian})

    d.ten_velocity.fill_(wp.inf)
    mjw.fwd_velocity(m, d)

    _assert_eq(d.ten_velocity.numpy()[0], mjd.ten_velocity, "ten_velocity")

  @parameterized.product(
    xml=("actuation/actuation.xml", "actuation/actuators.xml", "actuation/muscle.xml"),
    disableflags=(0, DisableBit.ACTUATION),
  )
  def test_fwd_velocity_actuator(self, xml, disableflags):
    mjm, mjd, m, d = test_data.fixture(xml, keyframe=0, qvel_noise=1.0, overrides={"opt.disableflags": disableflags})

    d.actuator_velocity.fill_(wp.inf)
    mjw.fwd_velocity(m, d)

    _assert_eq(d.actuator_velocity.numpy()[0], mjd.actuator_velocity, "actuator_velocity")
    if disableflags & DisableBit.ACTUATION:
      np.testing.assert_array_equal(d.actuator_velocity.numpy()[0], np.zeros(mjm.nu))
    else:
      self.assertTrue(np.any(mjd.actuator_velocity != 0.0))

  @parameterized.product(
    xml=("actuation/actuation.xml", "actuation/actuators.xml", "actuation/muscle.xml"),
    disableflags=(0, DisableBit.ACTUATION),
  )
  def test_actuation(self, xml, disableflags):
    mjm, mjd, m, d = test_data.fixture(xml, keyframe=0, overrides={"opt.disableflags": disableflags})

    for arr in (d.qfrc_actuator, d.actuator_force, d.act_dot):
      arr.fill_(wp.inf)

    mjw.fwd_actuation(m, d)

    _assert_eq(d.qfrc_actuator.numpy()[0], mjd.qfrc_actuator, "qfrc_actuator")
    _assert_eq(d.actuator_force.numpy()[0], mjd.actuator_force, "actuator_force")

    if mjm.na:
      _assert_eq(d.act_dot.numpy()[0], mjd.act_dot, "act_dot")

      # next activations
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)

      _assert_eq(d.act.numpy()[0], mjd.act, "act")

    # TODO(team): test actearly

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(0, DisableBit.ACTUATION)
  def test_actuator_gravcomp_no_actuators(self, disableflags):
    _, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body gravcomp="1">
          <joint type="hinge" axis="0 1 0" actuatorfrcrange="-0.5 0.5" actuatorgravcomp="true"/>
          <geom type="capsule" fromto="0 0 0 .3 0 0" size=".05"/>
        </body>
      </worldbody>
    </mujoco>
    """,
      overrides={"opt.disableflags": disableflags},
    )

    for arr in (d.qfrc_actuator, d.qacc):
      arr.fill_(wp.inf)

    mjw.forward(m, d)

    self.assertNotEqual(mjd.qfrc_gravcomp[0], 0.0)
    _assert_eq(d.qfrc_actuator.numpy()[0], mjd.qfrc_actuator, "qfrc_actuator")
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    if not disableflags:
      self.assertEqual(abs(mjd.qfrc_actuator[0]), 0.5)

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.product(
    nworld=(1, 2),
    mode=("active", "disable_actuation", "disable_group", "disable_gravity", "zero_gravity"),
  )
  def test_actuator_gravcomp(self, nworld, mode):
    """Tests actuator/gravcomp across transmissions, gears, limits, and disable modes."""
    overrides = {"opt.disableflags": DisableBit.CONTACT}
    if mode == "disable_actuation":
      overrides["opt.disableflags"] |= DisableBit.ACTUATION
    elif mode == "disable_group":
      overrides["opt.disableactuator"] = 1 << 1
    elif mode == "disable_gravity":
      overrides["opt.disableflags"] |= DisableBit.GRAVITY
    elif mode == "zero_gravity":
      overrides["opt.gravity"] = "0 0 0"

    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 -10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body gravcomp="1">
            <joint name="j0" axis="0 1 0"/>
            <geom pos="0.5 0 0" size=".05" mass="1"/>
          </body>
          <body pos="0 1 0" gravcomp="1">
            <joint name="j1" axis="0 1 0"/>
            <geom pos="0.5 0 0" size=".05" mass="2"/>
          </body>
          <body pos="0 2 0" gravcomp="1">
            <joint name="j2" axis="0 1 0"/>
            <geom pos="0.5 0 0" size=".05" mass="2"/>
          </body>
          <body pos="0 3 0" gravcomp="1">
            <joint name="j3" type="slide" axis="0 0 1" actuatorfrcrange="-6 6"/>
            <geom size=".05" mass="1"/>
          </body>
          <body pos="0 4 0" gravcomp="1">
            <joint name="j4" type="slide" axis="0 0 1"/>
            <geom size=".05" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <motor name="a0" joint="j0"/>
          <motor name="a1" joint="j1" gear="2" group="1" gravcomp="true"/>
          <position name="a2" jointinparent="j2" gear="-2.5" kp="4" kv="0.5"
                    forcerange="-2 2" group="1" gravcomp="true"/>
          <motor name="a3" joint="j3" gear="2" forcerange="-4 4" gravcomp="true"/>
          <motor name="a3_aux" joint="j3" damping="0.3"/>
          <pid name="a4" joint="j4" gear="2" kp="5" kv="1" input="pos vel" gravcomp="true"/>
        </actuator>
        <sensor>
          <actuatorfrc actuator="a1"/>
          <actuatorfrc actuator="a2"/>
          <jointactuatorfrc joint="j3"/>
        </sensor>
      </mujoco>
      """,
      overrides=overrides,
      nworld=nworld,
      batch_sizes={"actuator_gear": nworld},
    )

    qpos_np = np.array(
      [[0.1, 0.2, 0.0, 0.0, 0.1], [0.5, -0.4, 0.6, 0.1, -0.2]][:nworld],
      dtype=np.float32,
    )
    qvel_np = np.array(
      [[0.0, 0.0, 0.1, 0.0, -0.2], [0.1, -0.2, -0.3, 0.4, 0.3]][:nworld],
      dtype=np.float32,
    )
    ctrl_np = np.array(
      [[0.5, 0.0, 0.0, 0.0, 0.0, 0.2, 0.1], [-0.4, 0.3, 0.5, -0.5, 0.2, -0.1, 0.4]][:nworld],
      dtype=np.float32,
    )
    gear_np = m.actuator_gear.numpy()
    if nworld == 2:
      gear_np[1, 1, 0] = -4.0
      gear_np[1, 3, 0] = 0.0
      m.actuator_gear.assign(gear_np)
    d.qpos.assign(qpos_np)
    d.qvel.assign(qvel_np)
    d.ctrl.assign(ctrl_np)

    for arr in (d.qfrc_passive, d.qfrc_gravcomp, d.actuator_force, d.qfrc_actuator, d.sensordata, d.qacc):
      arr.fill_(wp.inf)
    mjw.forward(m, d)

    qfrc_passive = d.qfrc_passive.numpy()
    actuator_force = d.actuator_force.numpy()
    qfrc_actuator = d.qfrc_actuator.numpy()
    sensordata = d.sensordata.numpy()
    qacc = d.qacc.numpy()
    orig_gear = mjm.actuator_gear.copy()
    for w in range(nworld):
      mjm.actuator_gear[:] = gear_np[w]
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos_np[w]
      mjd_w.qvel[:] = qvel_np[w]
      mjd_w.ctrl[:] = ctrl_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      _assert_eq(qfrc_passive[w], mjd_w.qfrc_passive, f"qfrc_passive_w{w}")
      _assert_eq(actuator_force[w], mjd_w.actuator_force, f"actuator_force_w{w}")
      _assert_eq(qfrc_actuator[w], mjd_w.qfrc_actuator, f"qfrc_actuator_w{w}")
      _assert_eq(sensordata[w], mjd_w.sensordata, f"sensordata_w{w}")
      _assert_eq(qacc[w], mjd_w.qacc, f"qacc_w{w}")
    mjm.actuator_gear[:] = orig_gear

    if mode == "active":
      self.assertEqual(actuator_force[0, 2], 2.0)
      self.assertEqual(actuator_force[0, 3], 4.0)
      self.assertEqual(qfrc_actuator[0, 3], 6.0)
      self.assertEqual(qfrc_passive[0, 1], 0.0)
      if nworld == 2:
        self.assertEqual(actuator_force[1, 3], ctrl_np[1, 3])
    elif mode == "disable_group":
      self.assertEqual(actuator_force[0, 1], 0.0)
      self.assertEqual(actuator_force[0, 2], 0.0)
      self.assertEqual(qfrc_passive[0, 1], 0.0)
      self.assertEqual(qfrc_passive[0, 2], 0.0)
      self.assertEqual(actuator_force[0, 3], 4.0)
    elif mode == "disable_actuation":
      np.testing.assert_array_equal(actuator_force, 0.0)
      np.testing.assert_array_equal(qfrc_actuator, 0.0)
      self.assertEqual(qfrc_passive[0, 1], 0.0)
    elif mode in ("disable_gravity", "zero_gravity"):
      # Stale qfrc_gravcomp must be ignored when gravity is disabled or zero.
      d.qfrc_gravcomp.fill_(99.0)
      d.actuator_force.fill_(wp.inf)
      d.qfrc_actuator.fill_(wp.inf)
      mjw.fwd_actuation(m, d)
      _assert_eq(d.actuator_force.numpy(), actuator_force, "stale_actuator_force")
      _assert_eq(d.qfrc_actuator.numpy(), qfrc_actuator, "stale_qfrc_actuator")

    if nworld == 2:
      if mode != "disable_actuation":
        self.assertFalse(np.allclose(actuator_force[0], actuator_force[1]))
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters(1, 2)
  def test_actuator_gravcomp_dcmotor(self, nworld):
    """Tests actuator/gravcomp on dcmotor (thermal, Vmax, stateful current, pure voltage)."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 -10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body>
            <joint name="j0" type="slide" axis="0 0 1"/>
            <geom size=".05" mass="1"/>
          </body>
          <body pos="1 0 0" gravcomp="1">
            <joint name="j_therm" type="slide" axis="0 0 1"/>
            <geom size=".05" mass="1"/>
          </body>
          <body pos="2 0 0" gravcomp="1">
            <joint name="j_vmax" type="slide" axis="0 0 1"/>
            <geom size=".05" mass="1"/>
          </body>
          <body pos="3 0 0" gravcomp="1">
            <joint name="j_ind" type="slide" axis="0 0 1"/>
            <geom size=".05" mass="1"/>
          </body>
          <body pos="4 0 0" gravcomp="1">
            <joint name="j_volt" type="slide" axis="0 0 1"/>
            <geom size=".05" mass="1"/>
          </body>
          <body pos="5 0 0" gravcomp="1">
            <joint name="j_volt_ind" type="slide" axis="0 0 1"/>
            <geom size=".05" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="j0" dyntype="filter" dynprm="0.1"/>
          <dcmotor name="a_therm" joint="j_therm" gear="2" motorconst="2"
                   resistance="4" thermal="10 5" input="pos vel" controller="1 0 0"
                   gravcomp="true"/>
          <dcmotor name="a_vmax" joint="j_vmax" gear="2" motorconst="2"
                   resistance="4" input="pos vel" controller="1 0 0 0 0 6"
                   gravcomp="true"/>
          <dcmotor name="a_ind" joint="j_ind" gear="2" motorconst="2"
                   resistance="4" inductance="0 0.01" input="pos" controller="1"
                   group="1" gravcomp="true"/>
          <dcmotor name="a_volt" joint="j_volt" gear="2" motorconst="2"
                   resistance="4" ctrlrange="-1 1" saturation="6" gravcomp="true"/>
          <dcmotor name="a_volt_ind" joint="j_volt_ind" gear="-2" motorconst="2"
                   resistance="4" inductance="0 0.01" gravcomp="true"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    ctrl_np = np.zeros((nworld, mjm.nu), dtype=np.float32)
    qvel_np = np.zeros((nworld, mjm.nv), dtype=np.float32)
    if nworld == 2:
      ctrl_np[1, mjm.actuator_ctrladr[1]] = 2.0
      ctrl_np[1, mjm.actuator_ctrladr[2]] = -4.0
      ctrl_np[1, mjm.actuator_ctrladr[3]] = -1.0
      ctrl_np[1, mjm.actuator_ctrladr[4]] = 5.0  # clamped to 1 before adding V_gc
      ctrl_np[1, mjm.actuator_ctrladr[5]] = 2.0
      qvel_np[1, 4] = 0.5  # back-EMF is not compensated in pure voltage mode
      qvel_np[1, 5] = -0.3
    d.ctrl.assign(ctrl_np)
    d.qvel.assign(qvel_np)

    for arr in (d.act_dot, d.actuator_force, d.qfrc_actuator, d.qfrc_passive):
      arr.fill_(wp.inf)
    mjw.forward(m, d)

    act_dot = d.act_dot.numpy()
    actuator_force = d.actuator_force.numpy()
    qfrc_actuator = d.qfrc_actuator.numpy()
    qfrc_passive = d.qfrc_passive.numpy()
    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.ctrl[:] = ctrl_np[w]
      mjd_w.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)
      _assert_eq(act_dot[w], mjd_w.act_dot, f"act_dot_w{w}")
      _assert_eq(actuator_force[w], mjd_w.actuator_force, f"actuator_force_w{w}")
      _assert_eq(qfrc_actuator[w], mjd_w.qfrc_actuator, f"qfrc_actuator_w{w}")
      _assert_eq(qfrc_passive[w], mjd_w.qfrc_passive, f"qfrc_passive_w{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(actuator_force[0], actuator_force[1]))
      self.assertFalse(np.allclose(act_dot[0], act_dot[1]))

    # Pure voltage: negative velocity pushes electrical force past saturation 6.
    ctrl_np[:, mjm.actuator_ctrladr[4]] = 5.0
    qvel_np[:, 4] = -2.0
    d.ctrl.assign(ctrl_np)
    d.qvel.assign(qvel_np)
    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)
    actuator_force = d.actuator_force.numpy()
    for w in range(nworld):
      mjds[w].ctrl[mjm.actuator_ctrladr[4]] = 5.0
      mjds[w].qvel[4] = -2.0
      mujoco.mj_forward(mjm, mjds[w])
      _assert_eq(actuator_force[w], mjds[w].actuator_force, f"sat_actuator_force_w{w}")
      self.assertEqual(actuator_force[w, 4], 6.0)

    # Disabling group 1 drops stateful dcmotor force and freezes its current state.
    mjm.opt.disableactuator = 1 << 1
    m.opt.disableactuator = 1 << 1
    ind_adr = mjm.actuator_actadr[3]
    d.actuator_force.fill_(wp.inf)
    d.qfrc_passive.fill_(wp.inf)
    mjw.step(m, d)
    actuator_force = d.actuator_force.numpy()
    qfrc_passive = d.qfrc_passive.numpy()
    act = d.act.numpy()
    for w in range(nworld):
      mujoco.mj_step(mjm, mjds[w])
      _assert_eq(actuator_force[w], mjds[w].actuator_force, f"disabled_force_w{w}")
      _assert_eq(qfrc_passive[w], mjds[w].qfrc_passive, f"disabled_passive_w{w}")
      _assert_eq(act[w], mjds[w].act, f"disabled_act_w{w}")
      self.assertEqual(actuator_force[w, 3], 0.0)
      self.assertEqual(qfrc_passive[w, 3], 0.0)
      self.assertEqual(act[w, ind_adr], 0.0)

  @parameterized.parameters(IntegratorType.EULER, IntegratorType.RK4)
  def test_rotational_setpoint_wrapping(self, integrator):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <joint name="ball" type="ball"/>
          <geom type="sphere" size=".1"/>
          <site name="s1"/>
        </body>
        <site name="s0"/>
      </worldbody>
      <actuator>
        <position joint="ball" kp="100" gear="1.5 0 0"/>
        <general site="s1" refsite="s0" gaintype="fixed" biastype="affine" gainprm="50" biasprm="0 -50 0" gear="0 0 0 1.2 0 0"/>
        <general joint="ball" dyntype="integrator" gaintype="fixed" biastype="affine" gainprm="40" biasprm="0 -40 0" gear="2 0 0"/>
      </actuator>
      <keyframe>
        <key qpos="1 0 0 0" ctrl="10 -15 8" act="12"/>
      </keyframe>
    </mujoco>
    """,
      overrides={"opt.integrator": integrator},
      keyframe=0,
    )

    for arr in (d.actuator_force, d.qfrc_actuator):
      arr.fill_(wp.inf)

    mjw.fwd_actuation(m, d)

    _assert_eq(d.actuator_force.numpy()[0], mjd.actuator_force, "actuator_force")
    _assert_eq(d.qfrc_actuator.numpy()[0], mjd.qfrc_actuator, "qfrc_actuator")

    # next activations and step
    mujoco.mj_step(mjm, mjd)
    mjw.step(m, d)

    _assert_eq(d.act.numpy()[0], mjd.act, "act")

  @parameterized.parameters("filter", "filterexact")
  def test_filtered_rotational_setpoint_wrapping(self, dyntype):
    """Filtered servos on a ball joint filter toward the setpoint representative nearest act."""
    _, _, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <worldbody>
        <body>
          <joint name="ball" type="ball"/>
          <geom size=".1"/>
        </body>
      </worldbody>
      <actuator>
        <general joint="ball" gear="0 0 1" dyntype="{dyntype}" dynprm="0.1"
                 gaintype="fixed" gainprm="1" biastype="affine" biasprm="0 -1 0"/>
      </actuator>
      <keyframe>
        <key qpos="{np.cos(1.5)} 0 0 {np.sin(1.5)}" act="3" ctrl="-3"/>
      </keyframe>
    </mujoco>
    """,
      keyframe=0,
    )

    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)

    # ctrl -3 is equivalent to 2*pi - 3, which is nearest act 3
    np.testing.assert_allclose(d.actuator_length.numpy()[0, 0], 3.0, atol=1e-5)
    np.testing.assert_allclose(d.act_dot.numpy()[0, 0], (2.0 * np.pi - 6.0) / 0.1, atol=1e-3)

    # the next filter state is kept as the representative nearest the length
    mjw.step(m, d)
    self.assertLessEqual(abs(d.act.numpy()[0, 0] - d.actuator_length.numpy()[0, 0]), np.pi)

  @parameterized.parameters(0, DisableBit.CLAMPCTRL)
  def test_clampctrl(self, disableflags):
    _, mjd, _, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <joint name="joint" type="slide"/>
          <geom type="sphere" size=".1"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="joint" ctrlrange="-1 1"/>
      </actuator>
      <keyframe>
        <key ctrl="2"/>
      </keyframe>
    </mujoco>
    """,
      keyframe=0,
      overrides={"opt.disableflags": disableflags},
    )

    _assert_eq(d.ctrl.numpy()[0], mjd.ctrl, "ctrl")

  @parameterized.parameters(
    IntegratorType.EULER,
    IntegratorType.RK4,
    IntegratorType.IMPLICITFAST,
    IntegratorType.DISCRETE,
  )
  def test_actuator_group_disable(self, integrator):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="arm" damping="0.2"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body pos="1 0 0">
            <joint name="arm2" damping="0.1"/>
            <geom size="0.2" mass="1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t" actuatorfrclimited="true" actuatorfrcrange="-3 3">
            <joint joint="arm2" coef="1"/>
          </fixed>
        </tendon>
        <actuator>
          <motor joint="arm" gear="3"/>
          <general joint="arm" dyntype="filter" dynprm="0.08" gainprm="4" group="1"/>
          <position joint="arm" kp="20" kv="2" group="2"/>
          <intvelocity joint="arm" kp="15" kv="1" actrange="-2 2" group="31"/>
          <motor joint="arm" gear="2" group="-1"/>
          <dcmotor joint="arm" motorconst="3" resistance="2" group="3"/>
          <position tendon="t" kp="5" kv="4"/>
          <dcmotor tendon="t" motorconst="2" resistance="1" cogging="2.5 6 0" group="3"/>
        </actuator>
        <keyframe>
          <key qpos="0.08 0.26" qvel="-0.12 0.15" act="0.1 -0.15" ctrl="0.6 -0.5 0.4 0.3 -0.2 0.7 0 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.integrator": integrator},
    )

    for mask in [0, (1 << 0) | (1 << 2), (1 << 1) | (1 << 3) | (1 << 30), ~0]:
      mjm.opt.disableactuator = mask
      m.opt.disableactuator = mask

      mujoco.mj_step(mjm, mjd)
      d.actuator_force.fill_(wp.inf)
      mjw.step(m, d)

      _assert_eq(d.actuator_force.numpy()[0], mjd.actuator_force, "actuator_force")
      _assert_eq(d.act.numpy()[0], mjd.act, "act")
      _assert_eq(d.qvel.numpy()[0], mjd.qvel, "qvel")
      _assert_eq(d.qpos.numpy()[0], mjd.qpos, "qpos")

  def test_fwd_acceleration(self):
    _, mjd, m, d = test_data.fixture("humanoid/humanoid.xml", qvel_noise=0.01, ctrl_noise=0.1)

    for arr in (d.qfrc_smooth, d.qacc_smooth):
      arr.fill_(wp.inf)

    mjw.fwd_acceleration(m, d)

    _assert_eq(d.qfrc_smooth.numpy()[0], mjd.qfrc_smooth, "qfrc_smooth")
    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")

  @parameterized.parameters(
    (SolverType.NEWTON, 0),
    (SolverType.NEWTON, 1),
    (SolverType.CG, 0),
  )
  def test_forward_qld_store_factor(self, solver, noslip_iterations):
    """Forward stores the dense-block factor of M only for CG or noslip, which read it."""
    _, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 0.1"/>
          <body pos="0 0 0.08">
            <freejoint/>
            <geom size="0.1"/>
            <body pos="0.2 0 0">
              <joint/>
              <geom size="0.05"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver, "opt.noslip_iterations": noslip_iterations},
    )
    self.assertTrue(any(tile.elemid.size for tile in m.M_tiles))
    self.assertGreater(mjd.nefc, 0)

    d.qLD.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)

    dense = d.qLD.numpy()[0, : m.qLD_block_total]
    self.assertEqual(np.isinf(dense).all(), (solver != SolverType.CG) and (noslip_iterations == 0))
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_AUTO, mujoco.mjtJacobian.mjJAC_DENSE), disableflags=(0, DisableBit.EULERDAMP)
  )
  def test_euler(self, jacobian, disableflags):
    mjm, mjd, _, _ = test_data.fixture(
      "pendula.xml",
      qvel_noise=0.01,
      ctrl_noise=0.1,
      overrides={"opt.jacobian": jacobian, "opt.disableflags": DisableBit.CONTACT | disableflags},
    )
    self.assertTrue((mjm.dof_damping > 0).any())

    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd)
    mujoco.mj_forward(mjm, mjd)
    mujoco.mj_Euler(mjm, mjd)
    mjw.solve(m, d)  # compute efc.Ma
    mjw.euler(m, d)

    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "qpos")
    _assert_eq(d.qvel.numpy()[0], mjd.qvel, "qvel")
    _assert_eq(d.act.numpy()[0], mjd.act, "act")

  def test_euler_zero_damping(self):
    """Euler skips the implicit damping solve when every damping coefficient is zero."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="Euler">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body>
            <joint type="hinge" axis="0 1 0"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .5 0 0"/>
            <body pos=".5 0 0">
              <joint type="hinge" axis="0 1 0"/>
              <geom type="capsule" size=".05" fromto="0 0 0 .5 0 0"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=0.4,
    )

    mujoco.mj_forward(mjm, mjd)
    mujoco.mj_Euler(mjm, mjd)
    mjw.solve(m, d)
    # the fast path must ignore Ma; the old path would integrate this garbage
    d.efc.Ma.fill_(wp.inf)
    mjw.euler(m, d)

    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "qpos")
    _assert_eq(d.qvel.numpy()[0], mjd.qvel, "qvel")

  def _check_captured_euler_steps(self, mjm, d, capture, qpos0, qvel0, steps, label, damping=None):
    """Replays captured steps and verifies qpos/qvel parity against mj_step."""
    d.qpos.assign(qpos0)
    d.qvel.assign(qvel0)
    for _ in range(steps):
      wp.capture_launch(capture.graph)
    qpos = d.qpos.numpy().copy()
    qvel = d.qvel.numpy().copy()
    for w in range(d.nworld):
      ref = mujoco.MjData(mjm)
      ref.qpos[:] = qpos0[w]
      ref.qvel[:] = qvel0[w]
      if damping is not None:
        mjm.dof_damping[:] = damping[0][w]
        mjm.dof_dampingpoly[:] = damping[1][w]
        mjm.actuator_damping[:] = damping[2][w]
        mjm.actuator_dampingpoly[:] = damping[3][w]
      for _ in range(steps):
        mujoco.mj_step(mjm, ref)
      _assert_eq(qpos[w], ref.qpos, f"{label}_{w}_qpos")
      _assert_eq(qvel[w], ref.qvel, f"{label}_{w}_qvel")
    if d.nworld == 2:
      self.assertFalse(np.allclose(qvel[0], qvel[1]))
    return qpos, qvel

  @parameterized.product(kind=("contacts", "equality"), nworld=(1, 2))
  def test_euler_zero_damping_capture(self, kind, nworld):
    """Captured zero-damping Euler matches mj_step with contacts or equality."""
    if kind == "contacts":
      mjm, _, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="Euler"/>
          <worldbody>
            <geom type="plane" size="5 5 .1"/>
            <body pos="0 0 .105">
              <freejoint/>
              <geom type="box" size=".1 .1 .1" mass="1"/>
            </body>
          </worldbody>
        </mujoco>
        """,
        qvel_noise=0.1,
        nworld=nworld,
        nconmax=32,
        njmax=128,
      )
    else:
      mjm, _, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="Euler">
            <flag contact="disable"/>
          </option>
          <worldbody>
            <body name="a" pos="0 0 1">
              <freejoint/>
              <geom type="box" size=".1 .1 .1"/>
            </body>
            <body name="b" pos=".2 0 1">
              <freejoint/>
              <geom type="box" size=".1 .1 .1"/>
            </body>
          </worldbody>
          <equality>
            <weld body1="a" body2="b"/>
          </equality>
        </mujoco>
        """,
        qvel_noise=0.1,
        nworld=nworld,
        nconmax=32,
        njmax=128,
      )

    qpos0 = d.qpos.numpy().copy()
    qvel0 = d.qvel.numpy().copy()
    if nworld == 2:
      qpos0[1, :2] += np.array([0.1, -0.05], dtype=np.float32)
      qvel0[1] *= 1.3

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    self._check_captured_euler_steps(mjm, d, capture, qpos0, qvel0, 20, kind)
    self.assertGreater(int(d.nefc.numpy().max()), 0)

  @parameterized.parameters(1, 2)
  def test_euler_damping_runtime_mutation(self, nworld):
    """Captured Euler reacts to 0 -> nonzero -> 0 damping mutations."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="Euler">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body>
            <joint name="j0" axis="0 1 0"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .5 0 0"/>
            <body pos=".5 0 0">
              <joint name="j1" axis="0 1 0"/>
              <geom type="capsule" size=".05" fromto="0 0 0 .5 0 0"/>
            </body>
          </body>
        </worldbody>
        <actuator>
          <motor joint="j1" armature=".1"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      batch_sizes={
        "dof_damping": nworld,
        "dof_dampingpoly": nworld,
        "actuator_damping": nworld,
        "actuator_dampingpoly": nworld,
      },
    )
    qpos0 = np.array([[0.2, -0.3], [-0.4, 0.5]][:nworld], dtype=np.float32)
    qvel0 = np.array([[0.8, -0.5], [-0.6, 0.9]][:nworld], dtype=np.float32)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    zeros = tuple(
      np.zeros_like(arr.numpy()) for arr in (m.dof_damping, m.dof_dampingpoly, m.actuator_damping, m.actuator_dampingpoly)
    )
    nonzero = tuple(a.copy() for a in zeros)
    nonzero[0][:, 0] = 5.0
    nonzero[1][:, 1, 0] = 0.2
    nonzero[2][:, 0] = 0.4
    nonzero[3][:, 0, 0] = 0.1
    if nworld == 2:
      nonzero[0][1] *= 0.5
      nonzero[2][1] *= 1.5

    def run_and_check(vals, label):
      m.dof_damping.assign(vals[0])
      m.dof_dampingpoly.assign(vals[1])
      m.actuator_damping.assign(vals[2])
      m.actuator_dampingpoly.assign(vals[3])
      return self._check_captured_euler_steps(mjm, d, capture, qpos0, qvel0, 10, label, damping=vals)

    _, qvel_zero = run_and_check(zeros, "zero")
    _, qvel_nonzero = run_and_check(nonzero, "nonzero")
    _, qvel_zero_again = run_and_check(zeros, "zero_again")
    self.assertFalse(np.allclose(qvel_zero, qvel_nonzero))
    _assert_eq(qvel_zero_again, qvel_zero, "zero_again_qvel")

  def test_rungekutta4_sensors(self):
    """Sensors after an rk4 step are from the start of the step, energy from the last stage."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="RK4">
          <flag constraint="disable" energy="enable"/>
        </option>
        <worldbody>
          <body>
            <joint name="j0" stiffness="3"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
            <body pos=".3 0 0">
              <joint name="j1"/>
              <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
              <site name="tip" pos=".3 0 0"/>
            </body>
          </body>
        </worldbody>
        <sensor>
          <jointpos joint="j0"/>
          <jointvel joint="j1"/>
          <framepos objtype="site" objname="tip"/>
          <accelerometer site="tip"/>
          <e_potential/>
          <e_kinetic/>
        </sensor>
        <keyframe>
          <key qpos=".1 .2" qvel="2 -3"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    d.sensordata.fill_(wp.inf)
    d.energy.fill_(wp.inf)

    mujoco.mj_step(mjm, mjd)
    mjw.step(m, d)

    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "qpos")
    _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, "sensordata")
    _assert_eq(d.energy.numpy()[0], mjd.energy, "energy")

  @parameterized.parameters("RK4", "Euler")
  def test_energy_sensor_disabled(self, integrator):
    """Energy is computed when sensors are disabled, even with energy sensors present."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="{integrator}">
          <flag constraint="disable" sensor="disable" energy="enable"/>
        </option>
        <worldbody>
          <body>
            <joint stiffness="3"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
          </body>
        </worldbody>
        <sensor>
          <e_potential/>
          <e_kinetic/>
        </sensor>
        <keyframe>
          <key qpos=".1" qvel="2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    d.energy.fill_(wp.inf)

    mujoco.mj_step(mjm, mjd)
    mjw.step(m, d)

    _assert_eq(d.energy.numpy()[0], mjd.energy, "energy")

  @parameterized.product(
    integrator=("RK4", "Euler"),
    sensors=("<e_potential/>", "<e_potential/><e_kinetic/>", "<e_kinetic/>"),
  )
  def test_energy_sensor_energy_disabled(self, integrator, sensors):
    """With the energy flag disabled, d.energy keeps what the potential energy sensor computed."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="{integrator}">
          <flag constraint="disable"/>
        </option>
        <worldbody>
          <body>
            <joint stiffness="3"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
          </body>
        </worldbody>
        <sensor>
          {sensors}
        </sensor>
        <keyframe>
          <key qpos=".1" qvel="2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    # without a kinetic energy sensor, the potential energy sensor leaves energy[1] untouched,
    # except in rk4 where step runs with skip_sensor and zeroes both entries
    d.energy.fill_(wp.inf)
    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)

    energy = d.energy.numpy()[0]
    if "e_potential" in sensors:
      self.assertNotEqual(mjd.energy[0], 0.0)
      if "e_kinetic" in sensors:
        self.assertNotEqual(mjd.energy[1], 0.0)
    if sensors == "<e_potential/>":
      _assert_eq(energy[:1], mjd.energy[:1], "energy after forward")
      self.assertTrue(np.isinf(energy[1]))
    else:
      _assert_eq(energy, mjd.energy, "energy after forward")

    d.energy.fill_(wp.inf)
    mujoco.mj_step(mjm, mjd)
    mjw.step(m, d)

    energy = d.energy.numpy()[0]
    if sensors == "<e_potential/>" and integrator != "RK4":
      _assert_eq(energy[:1], mjd.energy[:1], "energy after step")
      self.assertTrue(np.isinf(energy[1]))
    else:
      _assert_eq(energy, mjd.energy, "energy after step")

  def test_rungekutta4_stage_time(self):
    """Intermediate rk4 stages read delayed controls at t0 + a_i * h."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="RK4" timestep=".01">
          <flag constraint="disable"/>
        </option>
        <worldbody>
          <body>
            <joint name="slide" type="slide" axis="1 0 0"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" delay=".015" nsample="4" interp="linear"/>
        </actuator>
      </mujoco>
      """
    )

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for i in range(6):
      mjd.ctrl[0] = np.sin(i)
      d.ctrl.fill_(float(mjd.ctrl[0]))
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "qpos")
    _assert_eq(d.qvel.numpy()[0], mjd.qvel, "qvel")
    _assert_eq(d.time.numpy()[0], mjd.time, "time")

  def test_rungekutta4_dcmotor(self):
    """Rk4 stages integrate dc motor states with the stage timestep and keep the stage-3 act_dot."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="RK4" timestep=".0002">
          <flag constraint="disable"/>
        </option>
        <worldbody>
          <body>
            <joint name="slide1" type="slide"/>
            <geom size=".03"/>
          </body>
          <body pos="0 .1 0">
            <joint name="slide2" type="slide"/>
            <geom size=".03"/>
          </body>
          <body pos="0 .2 0">
            <joint name="hinge" armature=".1"/>
            <geom size=".03"/>
          </body>
          <body pos="0 .3 0">
            <joint name="slide3" type="slide"/>
            <geom size=".03"/>
          </body>
        </worldbody>
        <actuator>
          <dcmotor joint="slide1" motorconst="2" resistance=".5" inductance=".001" input="voltage"/>
          <dcmotor joint="slide2" motorconst="1" resistance="1" inductance=".001" input="pos vel" controller="10 0 5"/>
          <dcmotor joint="hinge" motorconst=".05" resistance="2" input="none" lugre="1e4 100 .005 .008 .1"/>
          <general joint="slide3" dyntype="filter" dynprm=".05"/>
        </actuator>
        <keyframe>
          <key qpos=".1 -.2 .3 .05" qvel=".5 -1 .02 .7" ctrl="1 .5 0 -1"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(3):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "qpos")
    _assert_eq(d.qvel.numpy()[0], mjd.qvel, "qvel")
    _assert_eq(d.act.numpy()[0], mjd.act, "act")
    _assert_eq(d.act_dot.numpy()[0], mjd.act_dot, "act_dot")
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    self.assertEqual(mjd.warning[mujoco.mjtWarning.mjWARN_BADQPOS].number, 0)

  def test_rungekutta4_filterexact(self):
    """Rk4 stages integrate filterexact activations with explicit euler, as in mj_RungeKutta."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="RK4" timestep=".005"/>
        <worldbody>
          <body>
            <joint name="hinge" axis="0 1 0"/>
            <geom type="capsule" size=".05" fromto="0 0 0 0 0 -.5"/>
          </body>
          <body pos=".2 0 0">
            <joint name="slide" type="slide"/>
            <geom size=".03"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="hinge" kp="20" timeconst=".05"/>
          <general joint="slide" dyntype="filterexact" dynprm=".02" actearly="true"/>
        </actuator>
        <keyframe>
          <key qpos=".3 .1" qvel="-1 .5" act=".2 -.4" ctrl="1 .5"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(3):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "qpos")
    _assert_eq(d.qvel.numpy()[0], mjd.qvel, "qvel")
    _assert_eq(d.act.numpy()[0], mjd.act, "act")
    _assert_eq(d.act_dot.numpy()[0], mjd.act_dot, "act_dot")
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")

  def test_rungekutta4(self):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
        <mujoco>
          <option integrator="RK4" iterations="1" ls_iterations="1">
            <flag constraint="disable"/>
          </option>
          <worldbody>
            <body>
              <joint type="hinge"/>
              <geom type="sphere" size=".1"/>
              <body pos="0.1 0 0">
                <joint type="hinge"/>
                <geom type="sphere" size=".1"/>
              </body>
            </body>
          </worldbody>
          <keyframe>
            <key qpos=".1 .2" qvel=".025 .05"/>
          </keyframe>
        </mujoco>
        """,
      keyframe=0,
    )

    mjw.rungekutta4(m, d)
    mujoco.mj_RungeKutta(mjm, mjd, 4)

    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "qpos")
    _assert_eq(d.qvel.numpy()[0], mjd.qvel, "qvel")
    _assert_eq(d.time.numpy()[0], mjd.time, "time")
    _assert_eq(d.xpos.numpy()[0], mjd.xpos, "xpos")

    # test rungekutta determinism
    def rk_step() -> wp.array2d[wp.float32]:
      d.qpos = wp.ones_like(d.qpos)
      d.qvel = wp.ones_like(d.qvel)
      d.act = wp.ones_like(d.act)
      mjw.rungekutta4(m, d)
      return d.qpos

    _assert_eq(rk_step().numpy()[0], rk_step().numpy()[0], "qpos")

  def test_rungekutta4_rotation(self):
    """RK4 applies the Runge-Kutta-Munthe-Kaas correction to ball and free joint orientations."""
    # fast rotation (timestep * |omega| ~ 0.5) so that the correction changes orientation
    # by ~2e-3 per step, well above the float32 error of the comparison
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="RK4" timestep="0.01">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body>
            <freejoint/>
            <inertial pos="0 0 0" mass="1" diaginertia=".1 .2 .3"/>
          </body>
          <body pos="1 0 0">
            <joint type="ball"/>
            <inertial pos=".02 .01 .1" mass="1" diaginertia=".01 .01 .02"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0 0 0 1 0 0 0 1 0 0 0" qvel="0 0 0 20 -35 25 5 -10 40"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    mjw.rungekutta4(m, d)
    mujoco.mj_RungeKutta(mjm, mjd, 4)

    np.testing.assert_allclose(d.qpos.numpy()[0], mjd.qpos, atol=2e-5, rtol=0, err_msg="mismatch: qpos")
    _assert_eq(d.qvel.numpy()[0], mjd.qvel, "qvel")

  def test_rungekutta4_qacc_effective(self):
    """After RK4, qacc is the effective acceleration and qacc_warmstart the last stage's."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="RK4" timestep="0.1" gravity="0 0 0">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body>
            <joint type="slide" axis="1 0 0" stiffness="4" damping="0.5"/>
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="1"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    mjw.forward(m, d)
    h = 0.1
    x0, v0 = d.qpos.numpy()[0, 0], d.qvel.numpy()[0, 0]

    # reference RK4 on the linear spring-damper: a(x, v) = -4 x - 0.5 v
    def acc(x, v):
      return -4.0 * x - 0.5 * v

    a0 = acc(x0, v0)
    v1 = v0 + h / 2 * a0
    a1 = acc(x0 + h / 2 * v0, v1)
    v2 = v0 + h / 2 * a1
    a2 = acc(x0 + h / 2 * v1, v2)
    a3 = acc(x0 + h * v2, v0 + h * a2)
    qacc_rk = (a0 + 2 * a1 + 2 * a2 + a3) / 6

    mjw.rungekutta4(m, d)
    qacc_eff = (d.qvel.numpy()[0, 0] - v0) / h

    np.testing.assert_allclose(qacc_eff, qacc_rk, atol=1e-4)
    np.testing.assert_allclose(d.qacc.numpy()[0, 0], qacc_rk, atol=1e-4)
    np.testing.assert_allclose(d.qacc_warmstart.numpy()[0, 0], a3, atol=1e-4)
    self.assertGreater(abs(qacc_rk - a3), 0.01)

    mujoco.mj_RungeKutta(mjm, mjd, 4)
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    _assert_eq(d.qacc_warmstart.numpy()[0], mjd.qacc_warmstart, "qacc_warmstart")

  def test_rungekutta4_delayed_sensor_and_actuator_state(self):
    """RK4 evaluates delayed sensors and activation updates at stage 0."""

    def make_fixture(nodelay_sensor: str):
      return test_data.fixture(
        xml=f"""
        <mujoco>
          <option integrator="RK4" timestep="0.015625">
            <flag contact="disable"/>
          </option>
          <worldbody>
            <body>
              <joint name="hinge" axis="0 1 0"/>
              <geom size="0.1" pos="0.3 0 0" mass="1"/>
              <site name="s" pos="0.3 0 0" euler="20 35 10"/>
            </body>
            <body pos="1 0 0">
              <joint name="ball" type="ball"/>
              <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            </body>
            <body pos="2 0 0">
              <joint name="dc_jnt"/>
              <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            </body>
          </worldbody>
          <actuator>
            <motor joint="hinge"/>
            <general joint="ball" dyntype="integrator" gaintype="fixed" biastype="affine"
              gainprm="1" biasprm="0 -1 0" gear="1 0 0"/>
            <dcmotor joint="dc_jnt" motorconst="1" resistance="1"
              lugre="100 1 0.5 1.5 0.1"/>
          </actuator>
          <sensor>
            {nodelay_sensor}
            <accelerometer site="s" delay="0.046875" nsample="10" interp="zoh"/>
          </sensor>
          <keyframe>
            <key qvel="2.5 25 0 0 0.2" act="3.2415927 0.01"/>
          </keyframe>
        </mujoco>
        """,
        keyframe=0,
      )

    mjm1, mjd1, m1, d1 = make_fixture('<accelerometer site="s"/>')
    mjm2, mjd2, m2, d2 = make_fixture("")
    self.assertTrue(m1.has_actuator_wrap)
    self.assertTrue(m1.has_actuator_dcmotor)

    nodelay_hist = []
    for step in range(8):
      ctrl = np.array([[4.0 * np.sin(0.7 * step), 0.0, 25.0]], dtype=np.float32)
      d1.ctrl.assign(ctrl)
      d2.ctrl.assign(ctrl)
      mjd1.ctrl[:] = ctrl[0]
      mjd2.ctrl[:] = ctrl[0]

      mjw.step(m1, d1)
      mjw.step(m2, d2)
      mujoco.mj_step(mjm1, mjd1)
      mujoco.mj_step(mjm2, mjd2)

      s1 = d1.sensordata.numpy()[0]
      s2 = d2.sensordata.numpy()[0]
      act1 = d1.act.numpy()[0]
      nodelay_hist.append(s1[:3].copy())

      _assert_eq(s1, mjd1.sensordata, f"sensordata_both_step{step}")
      _assert_eq(s2, mjd2.sensordata, f"sensordata_delayed_only_step{step}")
      _assert_eq(act1, mjd1.act, f"act_step{step}")
      if step == 0:
        self.assertLess(float(act1[0]), 0.0)
      if step >= 3:
        _assert_eq(s1[3:6], nodelay_hist[step - 3], f"pure_shift_both_step{step}")
        _assert_eq(s2[:3], nodelay_hist[step - 3], f"pure_shift_delayed_only_step{step}")

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE),
    actuation=(0, DisableBit.ACTUATION),
    spring=(0, DisableBit.SPRING),
    damper=(0, DisableBit.DAMPER),
  )
  def test_implicit(self, jacobian, actuation, spring, damper):
    mjm, mjd, _, _ = test_data.fixture(
      "pendula.xml",
      overrides={
        "opt.jacobian": jacobian,
        "opt.disableflags": DisableBit.CONTACT | actuation | spring | damper,
        "opt.integrator": IntegratorType.IMPLICITFAST,
        # TODO(team): remove override when mujoco warp feature matches mujoco
        "opt.enableflags": EnableBit.INVDISCRETE,
      },
    )

    mjm.actuator_gainprm[:, 2] = np.random.uniform(low=0.01, high=10.0, size=mjm.actuator_gainprm[:, 2].shape)

    # change actuators to velocity/damper to cover all codepaths
    mjm.actuator_gaintype[3] = GainType.AFFINE
    mjm.actuator_gaintype[6] = GainType.AFFINE
    mjm.actuator_biastype[0:3] = BiasType.AFFINE
    mjm.actuator_biastype[4:6] = BiasType.AFFINE
    mjm.actuator_biasprm[0:3, 2] = -1.0
    mjm.actuator_biasprm[4:6, 2] = -1.0
    mjm.actuator_ctrlrange[3:7] = 10.0
    mjm.actuator_gear[:] = 1.0

    mjd.qvel = np.random.uniform(low=-0.01, high=0.01, size=mjd.qvel.shape)
    mjd.ctrl = np.random.uniform(low=-0.1, high=0.1, size=mjd.ctrl.shape)
    mjd.act = np.random.uniform(low=-0.1, high=0.1, size=mjd.act.shape)
    mujoco.mj_forward(mjm, mjd)

    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd)
    # compute efc.Ma - used by mjw.implicit
    d.efc.Ma = wp.array(mjd.qfrc_constraint + mjd.qfrc_smooth, dtype=wp.float32, shape=(1, -1))

    mujoco.mj_implicit(mjm, mjd)
    mjw.implicit(m, d)

    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "qpos")
    _assert_eq(d.act.numpy()[0], mjd.act, "act")

  def test_implicit_position(self):
    mjm, mjd, m, d = test_data.fixture(
      "actuation/position.xml",
      keyframe=0,
      qvel_noise=0.01,
      ctrl_noise=0.1,
      overrides={"opt.integrator": IntegratorType.IMPLICITFAST},
    )

    mujoco.mj_implicit(mjm, mjd)

    mjw.solve(m, d)  # compute efc.Ma
    mjw.implicit(m, d)

    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "qpos")
    _assert_eq(d.qvel.numpy()[0], mjd.qvel, "qvel")

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    fluidshape=("none", "ellipsoid"),
    integrator=("implicit", "implicitfast"),
  )
  def test_implicit_fluid(self, jacobian, fluidshape, integrator):
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <option density="1.225" viscosity="1.8e-5" wind="0 0 0" integrator="{integrator}"/>
      <worldbody>
        <body pos="0 0 1">
          <freejoint/>
          <body pos="0.025 0 0">
            <geom type="box" size=".025 .01 0.0001" euler="20 0 0" mass="1.0" fluidshape="{fluidshape}"/>
          </body>
          <body pos="-0.025 0 0">
            <geom type="box" size=".025 .01 0.0001" euler="-19 0 0" mass="1.0" fluidshape="{fluidshape}"/>
          </body>
        </body>
      </worldbody>
      <keyframe>
        <key qvel="10 -10 1 5 -4 10"/>
      </keyframe>
    </mujoco>
    """,
      keyframe=0,
      overrides={"opt.jacobian": jacobian},
    )

    mujoco.mj_implicit(mjm, mjd)

    # 1. Directly check smooth velocity derivatives (qDeriv) at this state
    out_smooth_vel = wp.zeros((1, m.nC), dtype=float)

    mjw.deriv_smooth_vel(m, d, out_smooth_vel)

    mjw_qDeriv = np.zeros((m.nv, m.nv))
    M_elemid = m.M_elemid.numpy()
    for i in range(m.nv):
      for j in range(m.nv):
        madr = M_elemid[i, j]
        if madr >= 0:
          mjw_qDeriv[i, j] = out_smooth_vel.numpy()[0, madr]

    mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
    mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)

    mj_M = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    expected_out = mj_M - mjm.opt.timestep * mj_qDeriv

    # Check M - dt * qDeriv directly with very tight tolerance
    np.testing.assert_allclose(mjw_qDeriv, expected_out, atol=1e-3, rtol=1e-3, err_msg="qDeriv")

    # 2. Step forward the integrator and compare qvel
    mjw.solve(m, d)
    mjw.implicit(m, d)

    np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, atol=1e-3, rtol=1e-3, err_msg="qvel")

  def test_implicit_coriolis_two_hinge(self):
    """Verify implicit integrator with non-planar multi-body Coriolis coupling tracks MuJoCo."""
    mjm, mjd, m_warp, d_warp = test_data.fixture(
      xml="""
      <mujoco model="two_hinges">
        <option timestep="0.001" integrator="implicit" gravity="0 0 0"/>
        <worldbody>
          <body name="body1" pos="0 0 0">
            <joint name="joint1" type="hinge" pos="0 0 0" axis="0 1 0"/>
            <geom type="cylinder" size="0.05 0.2" pos="0 0 0.2" mass="1"/>
            <body name="body2" pos="0 0 0.4">
              <joint name="joint2" type="hinge" pos="0 0 0" axis="1 0 0"/>
              <geom type="cylinder" size="0.05 0.2" pos="0 0 0.2" mass="1"/>
            </body>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0.5 0.5" qvel="30 -30"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    with wp.ScopedCapture() as capture:
      mjw.step(m_warp, d_warp)

    for i in range(20):
      wp.capture_launch(capture.graph)
      mujoco.mj_step(mjm, mjd)

      np.testing.assert_allclose(
        d_warp.qvel.numpy()[0],
        mjd.qvel,
        atol=1e-3,
        rtol=1e-3,
        err_msg=f"step {i} qvel mismatch between implicit integrator and MuJoCo",
      )

  @parameterized.parameters(IntegratorType.IMPLICIT, IntegratorType.IMPLICITFAST)
  def test_standalone_free_body_implicit_fluid(self, integrator):
    """Verify IMPLICIT and IMPLICITFAST match MuJoCo for standalone free body in fluid."""
    mjm, mjd, m_warp, d_warp = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" density="1.2" viscosity="0.002" wind="1 2 3"/>
        <worldbody>
          <body pos="0.1 -0.2 0.5" euler="20 -30 40">
            <joint type="free"/>
            <geom type="ellipsoid" size=".1 .2 .3" mass="2" pos=".04 -.02 .03"
                  fluidshape="ellipsoid"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0.1 -0.2 0.5 1 0 0 0" qvel="1 -0.5 0.8 5 -3 2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.integrator": integrator},
    )

    with wp.ScopedCapture() as capture:
      mjw.step(m_warp, d_warp)

    for i in range(10):
      wp.capture_launch(capture.graph)
      mujoco.mj_step(mjm, mjd)

      np.testing.assert_allclose(
        d_warp.qvel.numpy()[0],
        mjd.qvel,
        atol=1e-3,
        rtol=1e-3,
        err_msg=f"step {i} qvel mismatch between {integrator} and MuJoCo",
      )

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.product(
    integrator=(IntegratorType.IMPLICIT, IntegratorType.IMPLICITFAST),
    nworld=(1, 2),
  )
  def test_standalone_free_body_implicit_fluid_coef(self, integrator, nworld):
    """Verify standalone free body implicit step scales fluid derivative by geom_fluid coef."""
    mjm, mjd, m_warp, d_warp = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.05" density="5" viscosity="0.05" wind="1 -0.5 0.3"/>
        <worldbody>
          <body pos="0.1 -0.2 0.5" euler="20 -30 40">
            <freejoint/>
            <geom size="0.05" mass="0.5"/>
            <geom type="ellipsoid" size="0.15 0.25 0.4" mass="0.5" pos="0.04 -0.02 0.03"
                  euler="15 -25 35" fluidshape="ellipsoid"/>
            <geom type="ellipsoid" size="0.12 0.08 0.22" mass="0.5" pos="-0.03 0.05 -0.02"
                  euler="-20 10 -30" fluidshape="ellipsoid"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0.1 -0.2 0.5 1 0 0 0" qvel="1 -0.5 0.8 5 -3 2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      overrides={"opt.integrator": integrator},
      batch_sizes={"geom_fluid": nworld},
    )
    geom_fluid = np.tile(mjm.geom_fluid, (nworld, 1, 1))
    geom_fluid[0, 1, 0] = 2.3
    geom_fluid[0, 2, 0] = 0.0
    if nworld == 2:
      geom_fluid[1, 1, 0] = 0.6
      geom_fluid[1, 2, 0] = 1.7
    m_warp.geom_fluid.assign(geom_fluid)

    d_warp.qacc.fill_(wp.inf)
    mjw.step(m_warp, d_warp)
    qvel_warp = d_warp.qvel.numpy()

    for w in range(nworld):
      mjm.geom_fluid[:] = geom_fluid[w]
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = mjd.qpos
      mjd_w.qvel[:] = mjd.qvel
      mujoco.mj_step(mjm, mjd_w)
      _assert_eq(qvel_warp[w], mjd_w.qvel, f"qvel ({integrator}, world {w})")

    if nworld == 2:
      self.assertFalse(np.allclose(qvel_warp[0], qvel_warp[1]))

  @parameterized.parameters(IntegratorType.IMPLICIT, IntegratorType.IMPLICITFAST)
  def test_free_root_massless_fluid_child(self, integrator):
    """Verify free root with massless welded child carrying fluid geom matches MuJoCo."""
    mjm, mjd, m_warp, d_warp = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" density="1.2" viscosity="0.002" wind="1 2 3"/>
        <worldbody>
          <body name="root" pos="0.1 -0.2 0.5" euler="20 -30 40">
            <joint type="free"/>
            <geom type="sphere" size=".1" mass="2"/>
            <body name="child" pos="0 0 0.2">
              <geom type="ellipsoid" size=".1 .2 .3" mass="0" fluidshape="ellipsoid"/>
            </body>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0.1 -0.2 0.5 1 0 0 0" qvel="1 -0.5 0.8 5 -3 2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.integrator": integrator},
    )

    # Free root with massless welded child is admitted as free body in MuJoCo C
    self.assertTrue(bool(m_warp.body_is_free.numpy().any()))

    inputs = {
      "qpos",
      "qvel",
      "time",
      "ctrl",
      "qfrc_applied",
      "xfrc_applied",
      "mocap_pos",
      "mocap_quat",
      "userdata",
      "eq_active",
    }
    for name, arr in vars(d_warp).items():
      if name in inputs:
        continue
      if isinstance(arr, wp.array):
        if arr.dtype == float:
          arr.fill_(wp.inf)
        elif arr.dtype in (int, wp.int32, wp.uint32):
          arr.fill_(-1)

    with wp.ScopedCapture() as capture:
      mjw.step(m_warp, d_warp)

    for i in range(10):
      wp.capture_launch(capture.graph)
      mujoco.mj_step(mjm, mjd)

      np.testing.assert_allclose(
        d_warp.qvel.numpy()[0],
        mjd.qvel,
        atol=1e-3,
        rtol=1e-3,
        err_msg=f"step {i} qvel mismatch for free root + massless child ({integrator})",
      )

  @parameterized.parameters(1, 2)
  def test_free_root_inertial_fluid_child(self, nworld):
    """Verify free root with inertial child carrying fluid geom matches MuJoCo."""
    mjm, mjd, m_warp, d_warp = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" density="1.2" viscosity="0.002" wind="1 2 3"/>
        <worldbody>
          <body name="root" pos="0.1 -0.2 0.5" euler="20 -30 40">
            <joint type="free"/>
            <geom type="sphere" size=".1" mass="1"/>
            <body name="child" pos="0 0 0.2">
              <geom type="ellipsoid" size=".1 .2 .3" mass="0.5" fluidshape="ellipsoid"/>
            </body>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0.1 -0.2 0.5 1 0 0 0" qvel="1 -0.5 0.8 5 -3 2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.integrator": IntegratorType.IMPLICIT},
      nworld=nworld,
    )

    self.assertTrue(bool(m_warp.body_is_free.numpy().any()))

    mj_datas = [mjd]
    if nworld == 2:
      mjd2 = mujoco.MjData(mjm)
      mujoco.mj_resetDataKeyframe(mjm, mjd2, 0)
      qvel_np = d_warp.qvel.numpy()
      qvel_np[1, 0] += 2.0
      d_warp.qvel.assign(qvel_np)
      mjd2.qvel[0] += 2.0
      mj_datas.append(mjd2)

    with wp.ScopedCapture() as capture:
      mjw.step(m_warp, d_warp)

    for i in range(10):
      wp.capture_launch(capture.graph)
      for w in range(nworld):
        mujoco.mj_step(mjm, mj_datas[w])
        np.testing.assert_allclose(
          d_warp.qvel.numpy()[w],
          mj_datas[w].qvel,
          atol=1e-3,
          rtol=1e-3,
          err_msg=f"step {i} qvel mismatch for world {w}",
        )

    if nworld == 2:
      self.assertFalse(np.allclose(d_warp.qvel.numpy()[0], d_warp.qvel.numpy()[1]))

  def test_free_rigid_subtree_gyro_stable(self):
    """Verify free root with inertial child remains stable under implicitfast."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast" timestep="0.001" gravity="0 0 0">
          <flag energy="enable"/>
        </option>
        <worldbody>
          <body>
            <freejoint/>
            <body>
              <inertial pos="0 0 0" mass="0.12"
                        diaginertia="0.00017231 0.00000658 0.00017243"/>
            </body>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="0 0 0 100 30 100"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    self.assertTrue(bool(m.body_is_free.numpy().any()))

    d.energy.fill_(wp.inf)
    mjw.forward(m, d)
    initial_energy = float(d.energy.numpy()[0, 1])

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for i in range(20):
      d.energy.fill_(wp.inf)
      wp.capture_launch(capture.graph)
      energy = float(d.energy.numpy()[0, 1])
      self.assertLess(energy, 1.01 * initial_energy, f"step {i}")

  @parameterized.product(integrator=(IntegratorType.IMPLICIT, IntegratorType.IMPLICITFAST), nworld=(1, 2), dense=(False, True))
  def test_standalone_free_body_actuator_tendon_damping(self, integrator, nworld, dense):
    """Verify a standalone free body keeps actuator and tendon damping implicit, as MuJoCo does.

    The site/refsite actuators' velocity bias and the spatial tendon's damping contribute to
    the free-body block M - h * qDeriv. Explicit damping would make this system unstable.
    """
    mjm, mjd, m_warp, d_warp = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <site name="anchor" pos="0 .1 1.2"/>
          <site name="ref" pos="0 0 1" euler="10 0 0"/>
          <body pos="0 0 1" euler="5 -10 15">
            <freejoint/>
            <geom type="box" size=".05 .02 .01" mass=".05"/>
            <site name="base"/>
            <site name="tip" pos=".05 0 0"/>
            {'<body pos=".02 .01 0"><geom type="sphere" size=".01" mass=".01"/></body>' if dense else ""}
          </body>
        </worldbody>
        <tendon>
          <spatial damping="2">
            <site site="anchor"/>
            <site site="tip"/>
          </spatial>
        </tendon>
        <actuator>
          <general site="base" refsite="ref" gear="0 0 0 1 0 0" biastype="affine" biasprm="0 -1 -.5"/>
          <general site="base" refsite="ref" gear="0 0 0 0 1 0" biastype="affine" biasprm="0 -1 -.5"/>
          <general site="base" refsite="ref" gear="1 0 0 0 0 0" biastype="affine" biasprm="0 0 -5"/>
        </actuator>
        <keyframe>
          <key qpos="0 0 1 1 0 0 0" qvel=".3 -.2 .1 2 -1 .5"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      overrides={"opt.integrator": integrator},
    )
    self.assertEqual(m_warp.body_freeadr.size, 1)
    rownnz = m_warp.M_rownnz.numpy()
    self.assertEqual(rownnz[5], 6 if dense else 1)
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mujoco.mj_resetDataKeyframe(mjm, mjd1, 0)
      qvel = d_warp.qvel.numpy()
      qvel[1] *= -0.5
      d_warp.qvel.assign(qvel)
      mjd1.qvel[:] = qvel[1]
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)

    with wp.ScopedCapture() as capture:
      mjw.step(m_warp, d_warp)

    for i in range(10):
      wp.capture_launch(capture.graph)
      qvel = d_warp.qvel.numpy()
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
        np.testing.assert_allclose(qvel[w], mjds[w].qvel, atol=1e-5, rtol=1e-5, err_msg=f"step {i} world {w}")
    if nworld == 2:
      self.assertFalse(np.allclose(qvel[0], qvel[1]))

    mjm.opt.enableflags |= EnableBit.INVDISCRETE
    m_warp.opt.enableflags |= EnableBit.INVDISCRETE
    d_warp.qfrc_inverse.fill_(wp.inf)
    mjw.inverse(m_warp, d_warp)
    for w in range(nworld):
      mujoco.mj_inverse(mjm, mjds[w])
      np.testing.assert_allclose(d_warp.qfrc_inverse.numpy()[w], mjds[w].qfrc_inverse, atol=1e-4, rtol=1e-4)

  def test_free_body_block_skips_sleeping_tree(self):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable" actuation="disable" damper="disable"/>
        </option>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="sphere" size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
    )
    d.tree_awake.assign(np.array([[1], [0]], dtype=np.int32))
    out = wp.empty((2, m.nC), dtype=float)
    block = wp.empty((2, m.body_freeadr.size), dtype=mat66)
    block.fill_(wp.inf)
    derivative.deriv_smooth_vel(m, d, out, block)
    result = block.numpy()
    self.assertTrue(np.isfinite(result[0]).all())
    self.assertTrue(np.isinf(result[1]).all())

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  def test_implicit_tendon_damping(self, jacobian):
    mjm, mjd, m, d = test_data.fixture(
      "tendon/damping.xml",
      keyframe=0,
      qvel_noise=0.01,
      ctrl_noise=0.1,
      overrides={"opt.integrator": IntegratorType.IMPLICITFAST, "opt.jacobian": jacobian},
    )

    mujoco.mj_implicit(mjm, mjd)

    mjw.solve(m, d)  # compute efc.Ma
    mjw.implicit(m, d)

    _assert_eq(d.qpos.numpy()[0], mjd.qpos, "qpos")
    _assert_eq(d.qvel.numpy()[0], mjd.qvel, "qvel")

  @parameterized.product(
    xml=("humanoid/humanoid.xml", "pendula.xml", "constraints.xml", "collision.xml"), graph_conditional=(True, False)
  )
  def test_graph_capture(self, xml, graph_conditional):
    # TODO(team): test more environments
    _, _, m, d = test_data.fixture(xml, overrides={"opt.graph_conditional": graph_conditional})

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    # step a few times to ensure no errors at the step boundary
    wp.capture_launch(capture.graph)
    wp.capture_launch(capture.graph)
    wp.capture_launch(capture.graph)

    self.assertTrue(d.time.numpy()[0] > 0.0)

  def test_forward_energy(self):
    _, mjd, _, d = test_data.fixture(
      "humanoid/humanoid.xml", qvel_noise=0.01, ctrl_noise=0.1, overrides={"opt.enableflags": EnableBit.ENERGY}
    )

    _assert_eq(d.energy.numpy()[0][0], mjd.energy[0], "potential energy")
    _assert_eq(d.energy.numpy()[0][1], mjd.energy[1], "kinetic energy")

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  def test_tendon_actuator_force_limits(self, jacobian):
    for keyframe in range(7):
      _, mjd, m, d = test_data.fixture(
        "actuation/tendon_force_limit.xml", keyframe=keyframe, overrides={"opt.jacobian": jacobian}
      )

      d.actuator_force.fill_(wp.inf)

      mjw.forward(m, d)

      _assert_eq(d.actuator_force.numpy()[0], mjd.actuator_force, "actuator_force")

  @parameterized.product(xml=("humanoid/humanoid.xml",), energy=(0, EnableBit.ENERGY))
  def test_step1(self, xml, energy):
    # TODO(team): test more mjcfs
    mjm, mjd, m, d = test_data.fixture(
      xml, qpos_noise=0.1, qvel_noise=0.01, ctrl_noise=0.1, overrides={"opt.enableflags": energy}
    )

    # some of the fields updated by step1
    step1_field = [
      "xpos",
      "xquat",
      "xipos",
      "xiquat",
      "xanchor",
      "xaxis",
      "geom_xpos",
      "geom_xquat",
      "site_xquat",
      "subtree_com",
      "cinert",
      "cdof",
      "cam_xpos",
      "cam_xmat",
      "light_xpos",
      "light_xdir",
      "ten_length",
      "ten_J",
      "ten_wrapadr",
      "ten_wrapnum",
      "wrap_obj",
      "wrap_xpos",
      "M",
      "qLD",
      "nefc",
      "efc_type",
      "efc_id",
      "efc_J",
      "efc_pos",
      "efc_margin",
      "efc_D",
      "efc_vel",
      "efc_aref",
      "efc_frictionloss",
      "actuator_length",
      "actuator_moment",
      "actuator_velocity",
      "ten_velocity",
      "cvel",
      "cdof_dot",
      "qfrc_spring",
      "qfrc_damper",
      "qfrc_gravcomp",
      "qfrc_fluid",
      "qfrc_passive",
      "qfrc_bias",
      "energy",
    ]
    if m.nflexvert:
      step1_field += ["flexvert_xpos"]
    if m.nflexedge:
      step1_field += ["flexedge_length", "flexedge_velocity"]

    # quaternion fields are compared as the rotation matrices mjData stores
    mat_of_quat = {"xiquat": "ximat", "geom_xquat": "geom_xmat", "site_xquat": "site_xmat"}

    def _getattr(arr):
      if (len(arr) >= 4) & (arr[:4] == "efc_"):
        return getattr(d.efc, arr[4:]), True
      return getattr(d, arr), False

    for arr in step1_field:
      if arr in ("geom_xpos", "geom_xquat"):
        # leave geom_xpos and geom_xquat untouched because they have static data
        continue
      attr, _ = _getattr(arr)
      if arr in ("xquat", "xiquat"):
        # xquat, xiquat need to retain identity for world body
        attr = attr[:, 1:]
      if attr.dtype == float:
        attr.fill_(wp.nan)
      elif attr.dtype == int:
        attr.fill_(-1)
      else:
        attr.zero_()

    mujoco.mj_step1(mjm, mjd)
    mjw.step1(m, d)

    # Precompute sorting for efc fields to avoid non determinism
    nefc = d.nefc.numpy()[0]
    if nefc > 0:
      nv = m.nv
      if m.is_sparse:
        # Reconstruct dense J from sparse representation
        d_efc_J = np.zeros((nefc, nv))
        mujoco.mju_sparse2dense(
          d_efc_J,
          d.efc.J.numpy()[0, 0],
          d.efc.J_rownnz.numpy()[0, :nefc],
          d.efc.J_rowadr.numpy()[0, :nefc],
          d.efc.J_colind.numpy()[0, 0],
        )
      else:
        d_efc_J = d.efc.J.numpy()[0, :nefc, :nv]
      if mjd.efc_J.shape[0] != mjd.nefc * mjm.nv:
        mjd_efc_J = np.zeros((mjd.nefc, mjm.nv))
        mujoco.mju_sparse2dense(mjd_efc_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
      else:
        mjd_efc_J = mjd.efc_J.reshape((mjd.nefc, mjm.nv))

      # Sort by efc_type, then efc_J columns (tiebreaker)
      d_sort = np.lexsort((*d_efc_J.T, d.efc.type.numpy()[0, :nefc]))
      mjd_sort = np.lexsort((*mjd_efc_J.T, mjd.efc_type[:nefc]))
      _assert_eq(d_efc_J[d_sort].reshape(-1), mjd_efc_J[mjd_sort].reshape(-1), "efc_J")

      # Check efc_id here as a contact may have a different id
      _assert_eq(sorted(d.efc.id.numpy()[0, :nefc]), sorted(mjd.efc_id[:nefc]), "efc_id")

    for arr in step1_field:
      d_arr, is_efc = _getattr(arr)

      d_arr = d_arr.numpy()[0]
      mjd_arr = getattr(mjd, mat_of_quat.get(arr, arr))
      if arr in mat_of_quat:
        mjd_arr = mjd_arr.reshape(-1)
        d_arr = test_data.quat_to_mat(d_arr).reshape(-1)
      elif arr in ["cam_xmat"]:
        mjd_arr = mjd_arr.reshape(-1)
        d_arr = d_arr.reshape(-1)
      elif arr == "M":
        mjd_arr = mjd.M
      elif arr == "actuator_moment":
        actuator_moment = np.zeros((mjm.nu, mjm.nv))
        mujoco.mju_sparse2dense(actuator_moment, mjd.actuator_moment, mjd.moment_rownnz, mjd.moment_rowadr, mjd.moment_colind)
        mjd_arr = actuator_moment
        d_arr = np.zeros((mjm.nu, mjm.nv))
        mujoco.mju_sparse2dense(
          d_arr,
          d.actuator_moment.numpy()[0],
          d.moment_rownnz.numpy()[0],
          d.moment_rowadr.numpy()[0],
          d.moment_colind.numpy()[0],
        )
      elif arr == "ten_J":
        # convert warp sparse ten_J to dense for comparison
        d_ten_J = np.zeros((mjm.ntendon, mjm.nv))
        if mjm.ntendon:
          mujoco.mju_sparse2dense(d_ten_J, d_arr, m.ten_J_rownnz.numpy(), m.ten_J_rowadr.numpy(), m.ten_J_colind.numpy())
        d_arr = d_ten_J
        ten_J = np.zeros((mjm.ntendon, mjm.nv))
        if mjm.ntendon:
          mujoco.mju_sparse2dense(ten_J, mjd.ten_J, mjm.ten_J_rownnz, mjm.ten_J_rowadr, mjm.ten_J_colind)
        mjd_arr = ten_J
      elif arr == "efc_J" or arr == "efc_id":
        # Already checked earlier
        continue
      elif arr == "qLD":
        vec = np.ones((1, mjm.nv))
        res = np.zeros((1, mjm.nv))
        mujoco.mj_solveM(mjm, mjd, res, vec)

        vec_wp = wp.array(vec, dtype=float)
        res_wp = wp.zeros((1, mjm.nv), dtype=float)
        mjw.solve_m(m, d, res_wp, vec_wp)

        d_arr = res_wp.numpy()[0]
        mjd_arr = res[0]

      if is_efc:
        nefc = d.nefc.numpy()[0]
        nv = m.nv
        d_arr = d_arr[:nefc]
        d_arr = d_arr[d_sort].reshape(-1)
        mjd_arr = mjd_arr[mjd_sort].reshape(-1)

      _assert_eq(d_arr, mjd_arr, arr)

    # TODO(team): sensor_pos
    # TODO(team): sensor_vel

  @parameterized.product(
    xml=("humanoid/humanoid.xml",),
    integrator=list(IntegratorType),
  )
  def test_step2(self, xml, integrator):
    # TODO(team): remove enableflags override when mujoco warp feature matches mujoco
    enableflags = EnableBit.INVDISCRETE if integrator in (IntegratorType.IMPLICITFAST, IntegratorType.IMPLICIT) else 0
    mjm, mjd, m, _ = test_data.fixture(
      xml, qvel_noise=0.01, ctrl_noise=0.1, overrides={"opt.integrator": integrator, "opt.enableflags": enableflags}
    )

    # some of the fields updated by step2
    step2_field = [
      "act_dot",
      "actuator_force",
      "qfrc_actuator",
      "qfrc_smooth",
      "qacc",
      "qacc_warmstart",
      "qvel",
      "qpos",
      "efc_force",
      "qfrc_constraint",
    ]

    def _getattr(arr):
      if (len(arr) >= 4) & (arr[:4] == "efc_"):
        return getattr(d.efc, arr[4:]), True
      return getattr(d, arr), False

    mujoco.mj_step1(mjm, mjd)

    # input
    ctrl = 0.1 * np.random.rand(mjm.nu)
    qfrc_applied = 0.1 * np.random.rand(mjm.nv)
    xfrc_applied = 0.1 * np.random.rand(mjm.nbody, 6)

    mjd.ctrl = ctrl
    mjd.qfrc_applied = qfrc_applied
    mjd.xfrc_applied = xfrc_applied

    d = mjw.put_data(mjm, mjd)

    for arr in step2_field:
      if arr in ["qpos", "qvel"]:
        continue
      attr, _ = _getattr(arr)
      if attr.dtype == float:
        attr.fill_(wp.nan)
      elif attr.dtype == int:
        attr.fill_(-1)
      else:
        attr.zero_()

    mujoco.mj_step2(mjm, mjd)
    mjw.step2(m, d)

    for arr in step2_field:
      d_arr, is_efc = _getattr(arr)
      d_arr = d_arr.numpy()[0]
      if is_efc:
        d_arr = d_arr[: d.nefc.numpy()[0]]
      tol = 0.005 if integrator == IntegratorType.IMPLICIT else _TOLERANCE * 10
      np.testing.assert_allclose(
        d_arr,
        getattr(mjd, arr),
        err_msg=f"mismatch: {arr}",
        atol=tol,
        rtol=tol,
      )

  @parameterized.product(
    integrator=(IntegratorType.EULER, IntegratorType.IMPLICIT, IntegratorType.IMPLICITFAST, IntegratorType.RK4),
    damping=(0.0, 0.2),
    nworld=(1, 2),
  )
  def test_step_no_constraint_rows(self, integrator, damping, nworld):
    """Zero constraint capacity must not leave the integrator's inertia product stale."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <default>
        <geom contype="0" conaffinity="0"/>
      </default>
      <worldbody>
        <body>
          <joint axis="0 1 0" damping="{damping}"/>
          <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.02" mass="1"/>
        </body>
        <body pos="2 0 2">
          <freejoint/>
          <geom type="ellipsoid" size="0.1 0.2 0.3" mass="1"/>
        </body>
      </worldbody>
      <keyframe>
        <key qvel="0.2 0.1 -0.2 0.3 0.4 -0.5 0.6"/>
      </keyframe>
    </mujoco>
    """,
      keyframe=0,
      overrides={"opt.integrator": integrator},
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    references = []
    for world in range(nworld):
      reference = mujoco.MjData(mjm)
      reference.qpos[:] = mjd.qpos
      reference.qvel[:] = mjd.qvel
      if world:
        reference.qpos[0] += 0.3
        reference.qvel[:] += 0.1
      references.append(reference)
    d.qpos.assign(np.stack([reference.qpos for reference in references]))
    d.qvel.assign(np.stack([reference.qvel for reference in references]))
    d.efc.Ma.fill_(wp.inf)
    d.solver_niter.fill_(-1)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(10):
      for reference in references:
        mujoco.mj_step(mjm, reference)
      wp.capture_launch(capture.graph)

    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    np.testing.assert_allclose(qpos, np.stack([ref.qpos for ref in references]), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(qvel, np.stack([ref.qvel for ref in references]), atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(d.solver_niter.numpy(), 0)
    if nworld == 2:
      self.assertFalse(np.allclose(qvel[0], qvel[1]))

  def test_step_no_dofs(self):
    """Tests step with no degrees of freedom."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <body>
        <geom type="sphere" size="1"/>
      </body>
    </mujoco>
    """
    )
    mjw.step(m, d)
    self.assertGreater(d.time.numpy()[0], 0.0)

  @parameterized.product(
    capacity=((2, 64, mjw.OverflowType.BROADPHASE), (4, 4, mjw.OverflowType.NEFC)),
    falling=(False, True),
  )
  def test_overflow_every_pass(self, capacity, falling):
    """Tests that contacts and rows dropped by any forward pass set the overflow flags."""
    nconmax, njmax, overflow = capacity
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <option timestep=".002" integrator="RK4"/>
      <worldbody>
        <geom type="box" size="1 1 .001"/>
        <body pos="0 0 .02">
          <freejoint/>
          <geom size=".005"/>
        </body>
        <body pos=".1 0 .02">
          <freejoint/>
          <geom size=".005"/>
        </body>
        <body pos=".2 0 .02">
          <freejoint/>
          <geom size=".005"/>
        </body>
      </worldbody>
    </mujoco>
    """,
      nconmax=nconmax,
      njmax=njmax,
    )
    m.opt.warn_overflow = 0
    d.overflow.zero_()

    if falling:
      # spheres falling through the plate: only RK4 stages 2 and 3 are inside it
      qvel = d.qvel.numpy()
      qvel[0, 2::6] = -20.0
      d.qvel.assign(qvel)
      mjw.step(m, d)
    else:
      # spheres inside the plate: 3 contacts and 12 rows
      qpos = d.qpos.numpy()
      qpos[0, 2::7] = 0.0
      d.qpos.assign(qpos)
      mjw.forward(m, d)

    self.assertEqual(d.overflow.numpy()[0] & overflow, overflow)

  def test_control_callback(self):
    """Tests control_callback is called during forward and skipped when actuation disabled."""
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <geom size="1"/>
          <joint name="hinge"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="hinge"/>
      </actuator>
    </mujoco>
    """

    def my_control(m, d):
      wp.launch(_set_ctrl, dim=(d.nworld,), outputs=[d.ctrl])

    _, _, m, d = test_data.fixture(xml=xml)
    m.callback.control = my_control
    mjw.forward(m, d)
    self.assertEqual(d.ctrl.numpy()[0, 0], 2.0)

    # reset ctrl, disable actuation, verify callback not called
    d.ctrl.fill_(5.0)
    m.opt.disableflags |= DisableBit.ACTUATION
    mjw.forward(m, d)
    self.assertEqual(d.ctrl.numpy()[0, 0], 5.0)

  # EULER, IMPLICIT, IMPLICITFAST, and DISCRETE share advance(); only RK4 has a distinct stage path
  # (IMPLICIT/IMPLICITFAST actearly derivatives are tested in derivative_test.py).
  @parameterized.product(integrator=(IntegratorType.EULER, IntegratorType.RK4), nworld=(1, 2))
  def test_act_dyn_callback(self, integrator, nworld):
    """Tests act_dyn callback integration and clamping with a harmonic oscillator."""

    def oscillator(m, d):
      for actadr, ctrladr in ((1, 1), (3, 2)):
        wp.launch(
          _oscillator_act_dot,
          dim=(d.nworld,),
          inputs=[d.act, d.ctrl, actadr, ctrladr],
          outputs=[d.act_dot],
        )

    def mj_oscillator(mjm, mjd, actid):
      adr = mjm.actuator_actadr[actid]
      omega = 2.0 * np.pi * mjd.ctrl[mjm.actuator_ctrladr[actid]]
      mjd.act_dot[adr] = -mjd.act[adr + 1] * omega
      mjd.act_dot[adr + 1] = mjd.act[adr] * omega
      return 0.0

    c0 = np.cos(0.25 * np.pi)
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <geom size="1"/>
            <joint name="hinge"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="hinge" dyntype="integrator"/>
          <general joint="hinge" dyntype="user" actdim="2"/>
          <general joint="hinge" dyntype="user" actdim="2" actrange="-0.8 0.8"/>
        </actuator>
        <keyframe>
          <key ctrl="0.2 1.5 1.5" act="0.1 {c0} {c0} {c0} {c0}"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      overrides={"opt.integrator": integrator},
    )
    m.callback.act_dyn = oscillator

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mujoco.mj_resetDataKeyframe(mjm, mjd1, 0)
      ctrl = d.ctrl.numpy().copy()
      act_init = d.act.numpy().copy()
      ctrl[1] = [-0.3, 0.5, 0.5]
      act_init[1] = [-0.2, -c0, -c0, -c0, -c0]
      d.ctrl.assign(ctrl)
      d.act.assign(act_init)
      mjd1.ctrl[:] = ctrl[1]
      mjd1.act[:] = act_init[1]
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)

    act0 = d.act.numpy().copy()
    d.act_dot.fill_(wp.inf)
    d.actuator_force.fill_(wp.inf)

    nstep = 8
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(nstep):
      wp.capture_launch(capture.graph)

    prev_cb = mujoco.get_mjcb_act_dyn()
    mujoco.set_mjcb_act_dyn(mj_oscillator)
    try:
      for _ in range(nstep):
        for w in range(nworld):
          mujoco.mj_step(mjm, mjds[w])
    finally:
      mujoco.set_mjcb_act_dyn(prev_cb)

    act = d.act.numpy()
    act_dot = d.act_dot.numpy()
    force = d.actuator_force.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(act[w], mjds[w].act, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(act_dot[w], mjds[w].act_dot, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(force[w], mjds[w].actuator_force, rtol=1e-5, atol=1e-5)
      self.assertFalse(np.allclose(act[w, 1:3], act0[w, 1:3], atol=0.1))
      self.assertFalse(np.allclose(act[w, 3:5], act0[w, 3:5], atol=0.1))

    # confirm the unlimited actuator exceeds 0.8 while the limited one hits both actrange bounds
    self.assertGreater(act[0, 2], 0.8)
    np.testing.assert_allclose(act[0, 4], 0.8, atol=1e-6)
    if integrator == IntegratorType.RK4:
      # confirm fourth-order stage updates match the analytical oscillator
      phase = 0.25 * np.pi + 2.0 * np.pi * 1.5 * nstep * mjm.opt.timestep
      np.testing.assert_allclose(act[0, 1:3], [np.cos(phase), np.sin(phase)], atol=1e-5)

    if nworld == 2:
      np.testing.assert_allclose(act[1, 4], -0.8, atol=1e-6)
      self.assertFalse(np.allclose(act[0], act[1]))

  @parameterized.parameters(1, 2)
  def test_act_dyn_user_zero_and_actearly(self, nworld):
    """Tests act_dot zeroing across all slots and actearly for DynType.USER."""
    # Cover all four (actearly, actlimited) combinations alongside a leading integrator actuator.
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <geom size="1"/>
            <joint name="hinge"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="hinge" dyntype="integrator"/>
          <general joint="hinge" dyntype="user" actdim="3" gainprm="2"/>
          <general joint="hinge" dyntype="user" actdim="3" gainprm="2" actearly="true"/>
          <general joint="hinge" dyntype="user" gainprm="3" actrange="-0.4 0.4"/>
          <general joint="hinge" dyntype="user" actdim="3" gainprm="2" actearly="true" actrange="-0.5 0.5"/>
        </actuator>
        <keyframe>
          <key ctrl="0.5 1.0 0.7 -0.5 1.2" act="0.1 0.2 -0.3 0.8 0.1 -0.2 0.8 -0.6 0.3 -0.1 0.8"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mujoco.mj_resetDataKeyframe(mjm, mjd1, 0)
      ctrl = d.ctrl.numpy().copy()
      act_init = d.act.numpy().copy()
      ctrl[1] = [-0.25, 0.5, -0.4, 1.0, -0.8]
      act_init[1] = [-0.2, -0.4, 0.5, -0.9, -0.3, 0.4, -0.9, 0.6, -0.2, 0.3, -0.9]
      d.ctrl.assign(ctrl)
      d.act.assign(act_init)
      mjd1.ctrl[:] = ctrl[1]
      mjd1.act[:] = act_init[1]
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)

    for arr in (d.act_dot, d.actuator_force, d.qfrc_actuator):
      arr.fill_(wp.inf)
    mjw.fwd_actuation(m, d)

    act_dot = d.act_dot.numpy().copy()
    force = d.actuator_force.numpy().copy()
    qfrc = d.qfrc_actuator.numpy().copy()
    for w in range(nworld):
      mjds[w].act_dot[:] = np.inf
      mujoco.mj_fwdActuation(mjm, mjds[w])
      np.testing.assert_allclose(act_dot[w], mjds[w].act_dot, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(force[w], mjds[w].actuator_force, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(qfrc[w], mjds[w].qfrc_actuator, rtol=1e-5, atol=1e-5)

    if nworld == 2:
      self.assertFalse(np.allclose(force[0], force[1]))

    # verify user act_dot slots are cleared before act_dyn and actearly forces include act_dot
    def partial_oscillator(m, d):
      for actadr, ctrladr in ((2, 1), (5, 2), (9, 4)):
        wp.launch(
          _oscillator_act_dot,
          dim=(d.nworld,),
          inputs=[d.act, d.ctrl, actadr, ctrladr],
          outputs=[d.act_dot],
        )

    def mj_partial_oscillator(mjm, mjd, actid):
      if actid in (1, 2, 4):
        adr = mjm.actuator_actadr[actid] + 1
        omega = 2.0 * np.pi * mjd.ctrl[mjm.actuator_ctrladr[actid]]
        mjd.act_dot[adr] = -mjd.act[adr + 1] * omega
        mjd.act_dot[adr + 1] = mjd.act[adr] * omega
      return 0.0

    for arr in (d.act_dot, d.actuator_force, d.qfrc_actuator):
      arr.fill_(wp.inf)
    m.callback.act_dyn = partial_oscillator
    mjw.fwd_actuation(m, d)

    act_dot = d.act_dot.numpy()
    force_cb = d.actuator_force.numpy()
    qfrc_cb = d.qfrc_actuator.numpy()
    prev_cb = mujoco.get_mjcb_act_dyn()
    mujoco.set_mjcb_act_dyn(mj_partial_oscillator)
    try:
      for w in range(nworld):
        mjds[w].act_dot[:] = np.inf
        mujoco.mj_fwdActuation(mjm, mjds[w])
    finally:
      mujoco.set_mjcb_act_dyn(prev_cb)

    for w in range(nworld):
      np.testing.assert_array_equal(act_dot[w, [1, 4, 7, 8]], 0.0)
      np.testing.assert_allclose(act_dot[w], mjds[w].act_dot, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(force_cb[w], mjds[w].actuator_force, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(qfrc_cb[w], mjds[w].qfrc_actuator, rtol=1e-5, atol=1e-5)
      # confirm the unlimited actearly actuator force reflects the non-zero callback act_dot
      self.assertFalse(np.allclose(force_cb[w, 2], force[w, 2], atol=1e-3))

  def test_act_dyn_callback_skipped_when_na_zero(self):
    """Tests that act_dyn callback is not invoked when the model has no activation states."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <geom size="1"/>
            <joint name="hinge"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="hinge"/>
        </actuator>
      </mujoco>
      """
    )
    called = False

    def act_dyn(m, d):
      nonlocal called
      called = True

    m.callback.act_dyn = act_dyn
    mjw.fwd_actuation(m, d)
    self.assertFalse(called)

  @parameterized.parameters(
    ({}, True),
    ({"opt.integrator": IntegratorType.IMPLICITFAST}, True),
    ({"opt.integrator": IntegratorType.DISCRETE}, True),
    ({"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE}, True),
    ({"opt.enableflags": EnableBit.SLEEP}, True),
    ({"opt.solver": SolverType.CG}, True),
    ({"opt.integrator": IntegratorType.DISCRETE, "opt.solver": SolverType.CG}, True),
    ({"opt.disableflags": DisableBit.WARMSTART}, True),
    ({"opt.noslip_iterations": 5}, True),
    ({"opt.noslip_iterations": 5, "opt.enableflags": EnableBit.PRIMALNOSLIP}, True),
    ({"opt.integrator": IntegratorType.DISCRETE, "opt.noslip_iterations": 5, "opt.enableflags": EnableBit.PRIMALNOSLIP}, True),
    (
      {
        "opt.integrator": IntegratorType.DISCRETE,
        "opt.solver": SolverType.CG,
        "opt.noslip_iterations": 5,
        "opt.enableflags": EnableBit.PRIMALNOSLIP,
      },
      True,
    ),
    # Unrolled (graph_conditional=False) loop coverage on representative solver paths.
    ({}, False),
    ({"opt.solver": SolverType.CG}, False),
    ({"opt.integrator": IntegratorType.DISCRETE, "opt.solver": SolverType.CG}, False),
    ({"opt.noslip_iterations": 5, "opt.enableflags": EnableBit.PRIMALNOSLIP}, False),
  )
  def test_run_qacc_smooth(self, overrides, graph_conditional):
    """Tests run_qacc_smooth option in forward and captured steps."""
    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if (overrides.get("opt.enableflags", 0) & EnableBit.PRIMALNOSLIP) and not util_pkg.check_version("mujoco>=4.1.1"):
      self.skipTest("Requires MuJoCo >= 4.1.1")
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="5 5 .1" margin=".02"/>
          <body pos="0 0 .1">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
            <body pos=".2 0 0">
              <joint name="hinge" type="hinge" axis="0 1 0" damping=".5"/>
              <geom type="capsule" fromto="0 0 0 .2 0 0" size=".03"/>
            </body>
          </body>
          <body pos="1 0 .1">
            <freejoint/>
            <geom type="sphere" size=".1"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="hinge" kp="20" kv="2"/>
        </actuator>
      </mujoco>
      """,
      qvel_noise=0.5,
      ctrl_noise=0.5,
      overrides=overrides | {"opt.graph_conditional": graph_conditional},
      nworld=2,
    )
    self.assertEqual(m.opt.run_qacc_smooth, m.opt.integrator != IntegratorType.DISCRETE)
    # no effect with non-DISCRETE CG, disabled warmstart, or dual noslip
    skip = (
      (m.opt.solver == SolverType.NEWTON or (m.opt.solver == SolverType.CG and m.opt.integrator == IntegratorType.DISCRETE))
      and (not (m.opt.disableflags & DisableBit.WARMSTART))
      and (m.opt.noslip_iterations == 0 or bool(m.opt.enableflags & EnableBit.PRIMALNOSLIP))
    )

    # world 1 in the air: no constraint rows
    qpos = np.tile(mjd.qpos, (2, 1))
    qpos[1, [2, 10]] += 1.0
    qacc = []
    for qpos_world in qpos:
      mjd.qpos[:] = qpos_world
      mjd.qacc_warmstart[:] = 0
      mujoco.mj_forward(mjm, mjd)
      qacc.append(mjd.qacc.copy())
    d.qpos.assign(qpos.astype(np.float32))
    d.qacc_warmstart.zero_()
    d_ref = mjw.put_data(mjm, mjd, nworld=2)
    wp.copy(d_ref.qpos, d.qpos)
    d_ref.qacc_warmstart.zero_()

    # 1. forward: qacc matches run_qacc_smooth=True and MuJoCo, qacc_smooth is not computed
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d_ref)
    m.opt.run_qacc_smooth = False
    d.qacc.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    if skip:
      for arr in (d.qLD, d.qLDiagInv, d.qHLD, d.qHDiagInv):
        arr.fill_(wp.inf)
    mjw.forward(m, d)

    self.assertGreater(d.nefc.numpy()[0], 0)
    self.assertEqual(d.nefc.numpy()[1], 0)
    _assert_eq(d.qacc.numpy(), d_ref.qacc.numpy(), "qacc")
    if m.opt.solver == SolverType.NEWTON:  # CG stops at its tolerance from a zero warmstart
      for worldid in range(2):
        _assert_eq(d.qacc.numpy()[worldid], qacc[worldid], f"qacc world {worldid}")
    if skip:
      skipped = [
        ("qacc_smooth", d.qacc_smooth),
        ("qLD", d.qLD),
        ("qLDiagInv", d.qLDiagInv),
      ]
      if m.opt.solver == SolverType.NEWTON:
        skipped.extend((("qHLD", d.qHLD), ("qHDiagInv", d.qHDiagInv)))
      for name, arr in skipped:
        self.assertTrue(np.isinf(arr.numpy()).all(), f"{name} should not be computed")
    else:
      _assert_eq(d.qacc_smooth.numpy(), d_ref.qacc_smooth.numpy(), "qacc_smooth")

    # 2. captured steps match run_qacc_smooth=True
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    m.opt.run_qacc_smooth = True
    with wp.ScopedCapture() as capture_ref:
      mjw.step(m, d_ref)

    for _ in range(10):
      wp.capture_launch(capture.graph)
      wp.capture_launch(capture_ref.graph)

    _assert_eq(d.qpos.numpy(), d_ref.qpos.numpy(), "qpos")
    _assert_eq(d.qvel.numpy(), d_ref.qvel.numpy(), "qvel")

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(False, True)
  def test_run_qacc_smooth_discrete_cg_flex(self, with_rigid_body):
    """Tests discrete CG qacc_smooth skip on pure-flex and mixed flex+rigid scenes."""
    rigid_xml = (
      """
      <body pos="0.5 0 0.12">
        <freejoint/>
        <geom type="sphere" size="0.1" mass="0.2"/>
      </body>
      """
      if with_rigid_body
      else ""
    )
    xml = f"""
    <mujoco>
      <option integrator="discrete" solver="CG" iterations="200" tolerance="1e-8" timestep="0.002"/>
      <worldbody>
        <geom type="plane" size="5 5 .1" contype="3" conaffinity="3"/>
        {rigid_xml}
        <flexcomp name="cloth" type="grid" count="4 4 1" spacing="0.05 0.05 0.05"
                  pos="0 0 0.08" euler="15 10 0" radius="0.01" dim="2" mass="0.5" dof="full">
          <contact selfcollide="none" contype="2" conaffinity="2"/>
          <edge equality="true"/>
          <elasticity young="1e3" poisson="0.2" damping="0.05" elastic2d="bend" thickness="0.01"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=2, overrides={"opt.graph_conditional": True})
    self.assertFalse(m.opt.run_qacc_smooth)
    self.assertGreater(m.nefmdof, 0)
    self.assertEqual(3 * m.nefmdof == m.nv, not with_rigid_body)

    # World 0 near ground (contacts + edge equalities), world 1 raised
    qpos = np.tile(mjd.qpos, (2, 1))
    d.qpos.assign(qpos.astype(np.float32))
    d.qacc_warmstart.zero_()
    d_ref = mjw.put_data(mjm, mjd, nworld=2)
    wp.copy(d_ref.qpos, d.qpos)
    d_ref.qacc_warmstart.zero_()

    m.opt.run_qacc_smooth = True
    mjw.forward(m, d_ref)
    m.opt.run_qacc_smooth = False
    d.qacc.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    if m.efm_chol_active:
      d.efm_L_val.fill_(wp.inf)
    d.qHLD.fill_(wp.inf)
    mjw.forward(m, d)

    self.assertTrue(np.isinf(d.qacc_smooth.numpy()).all())
    if m.efm_chol_active:
      self.assertTrue(np.isinf(d.efm_L_val.numpy()).all())
    if not with_rigid_body:
      self.assertTrue(np.isinf(d.qHLD.numpy()).all())
    else:
      self.assertTrue(np.isfinite(d.qHLD.numpy()).all())
    # Float32 CG from zero warmstart stops within ~1e-3 of gravity (~10) vs d_ref's init.
    np.testing.assert_allclose(d.qacc.numpy(), d_ref.qacc.numpy(), rtol=1e-3, atol=1e-2)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    m.opt.run_qacc_smooth = True
    with wp.ScopedCapture() as capture_ref:
      mjw.step(m, d_ref)
    for _ in range(5):
      wp.capture_launch(capture.graph)
      wp.capture_launch(capture_ref.graph)
    np.testing.assert_allclose(d.qpos.numpy(), d_ref.qpos.numpy(), rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(d.qvel.numpy(), d_ref.qvel.numpy(), rtol=1e-3, atol=1e-3)

  @parameterized.parameters(IntegratorType.EULER, IntegratorType.IMPLICITFAST)
  def test_run_qacc_smooth_inverse(self, integrator):
    """Tests that inverse dynamics factorizes M with run_qacc_smooth=False."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="5 5 .1" margin=".02"/>
          <body pos="0 0 .1">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
            <body pos=".2 0 0">
              <joint name="hinge" type="hinge" axis="0 1 0" damping=".5"/>
              <geom type="capsule" fromto="0 0 0 .2 0 0" size=".03"/>
            </body>
          </body>
        </worldbody>
        <actuator>
          <position joint="hinge" kp="20" kv="2"/>
        </actuator>
      </mujoco>
      """,
      qvel_noise=0.5,
      overrides={"opt.integrator": integrator, "opt.enableflags": EnableBit.INVDISCRETE, "opt.run_qacc_smooth": False},
    )
    mujoco.mj_inverse(mjm, mjd)

    d.qLD.fill_(wp.inf)
    d.qfrc_inverse.fill_(wp.inf)
    mjw.inverse(m, d)

    _assert_eq(d.qfrc_inverse.numpy()[0], mjd.qfrc_inverse, "qfrc_inverse")

  @parameterized.parameters(mjw.IntegratorType.IMPLICIT, mjw.IntegratorType.IMPLICITFAST)
  def test_cross_branch_damping_exclusion(self, integrator):
    """Cross-branch damping conserves free-fall momentum and stays SPD in Warp."""
    # free-falling pair coupled by damped tendon -> dv/h == -9.81 (no phantom drag)
    mjm, mjd, m, d = test_data.fixture(
      xml="""
        <mujoco>
          <worldbody>
            <body pos="0 0 1">
              <joint type="slide" axis="0 0 1"/>
              <geom size=".05" mass="1"/>
              <site name="s0"/>
            </body>
            <body pos="0 0 2">
              <joint type="slide" axis="0 0 1"/>
              <geom size=".05" mass="1"/>
              <site name="s1"/>
            </body>
          </worldbody>
          <tendon>
            <spatial damping="100">
              <site site="s0"/>
              <site site="s1"/>
            </spatial>
          </tendon>
          <keyframe>
            <key qvel="-1 -1"/>
          </keyframe>
        </mujoco>
      """,
      keyframe=0,
      overrides={"opt.integrator": integrator},
    )
    mjw.step(m, d)
    a_com = 0.5 * (d.qvel.numpy()[0].sum() - (-2.0)) / mjm.opt.timestep
    np.testing.assert_allclose(a_com, -9.81, atol=1e-4)
    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if util_pkg.check_version("mujoco>=4.1.1"):
      mujoco.mj_step(mjm, mjd)
      np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, atol=1e-5)

    # single step on Y-tree at b=500, 1000 checks SPD/finite factorization (not multi-step
    # stability: h=5 ms exceeds explicit limit h*b*J'M^-1 J = 7.5/15 > 2 and diverges)
    for b in (500.0, 1000.0):
      mjm, mjd, m, d = test_data.fixture(
        xml=f"""
          <mujoco>
            <option timestep="0.005" gravity="0 0 0"/>
            <worldbody>
              <body>
                <joint name="p" type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <body pos="0 0.3 0">
                  <joint name="l" type="slide" axis="1 0 0"/>
                  <geom size=".05" mass="1"/>
                </body>
                <body pos="0 -0.3 0">
                  <joint name="r" type="slide" axis="1 0 0"/>
                  <geom size=".05" mass="1"/>
                </body>
              </body>
            </worldbody>
            <tendon>
              <fixed damping="{b}">
                <joint joint="p" coef="1"/>
                <joint joint="l" coef="1"/>
                <joint joint="r" coef="1"/>
              </fixed>
            </tendon>
            <keyframe>
              <key qvel="0 1 -0.5"/>
            </keyframe>
          </mujoco>
        """,
        keyframe=0,
        overrides={"opt.integrator": integrator},
      )
      mjw.step(m, d)
      self.assertTrue(np.all(np.isfinite(d.qvel.numpy())))
      # TODO(team): remove once mujoco >= 4.1.1 is required.
      if util_pkg.check_version("mujoco>=4.1.1"):
        mujoco.mj_step(mjm, mjd)
        np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, rtol=1e-4, atol=1e-4)

    # k=3 sibling branches stable below explicit limit h*b*J'M^-1 J < 2
    mjm, mjd, m, d = test_data.fixture(
      xml="""
        <mujoco>
          <option gravity="0 0 0"/>
          <worldbody>
            <body>
              <joint name="root" type="slide" axis="1 0 0"/>
              <geom size=".05" mass="1"/>
              <body pos="0 0.2 0">
                <joint name="b1" type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
              </body>
              <body>
                <joint name="b2" type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
              </body>
              <body pos="0 -0.2 0">
                <joint name="b3" type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
              </body>
            </body>
          </worldbody>
          <tendon>
            <fixed damping="200">
              <joint joint="root" coef="0.5"/>
              <joint joint="b1" coef="0.5"/>
              <joint joint="b2" coef="0.5"/>
              <joint joint="b3" coef="0.5"/>
            </fixed>
          </tendon>
          <keyframe>
            <key qvel="0.2 1 -0.6 0.4"/>
          </keyframe>
        </mujoco>
      """,
      keyframe=0,
      overrides={"opt.integrator": integrator},
    )
    # TODO(team): remove once mujoco >= 4.1.1 is required.
    check_cpu = util_pkg.check_version("mujoco>=4.1.1")
    for _ in range(20):
      mjw.step(m, d)
      if check_cpu:
        mujoco.mj_step(mjm, mjd)
    self.assertTrue(np.all(np.isfinite(d.qvel.numpy())))
    if check_cpu:
      np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, rtol=1e-4, atol=1e-4)


class DCMotorTest(parameterized.TestCase):
  def test_dcmotor_stateless_steady_state(self):
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="joint" type="slide" axis="1 0 0"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor name="dcmotor" joint="joint" input="voltage" motorconst="0.05" resistance="2.0"/>
      </actuator>
      <keyframe>
        <key ctrl="12.0" qvel="3.0"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    # Analytical expected force: 0.29625
    force = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force, 0.29625, atol=1e-5)

  def test_dcmotor_current_filter(self):
    xml = """
    <mujoco>
      <option timestep="0.0001"/>
      <worldbody>
        <body>
          <joint name="joint" type="slide" axis="1 0 0"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <general name="dcmotor" joint="joint" dyntype="integrator" actdim="1"/>
      </actuator>
      <keyframe>
        <key ctrl="10.0" act="8.646647"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)

    # Override types (mjDYN_DCMOTOR=6, mjGAIN_DCMOTOR=4, mjBIAS_DCMOTOR=4)
    wp.copy(m.actuator_dyntype, wp.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype))
    wp.copy(m.actuator_gaintype, wp.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype))
    wp.copy(m.actuator_biastype, wp.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype))

    gainprm = np.zeros((1, 1, 10), dtype=np.float32)
    gainprm[0, 0, 0] = 1.0  # R
    gainprm[0, 0, 1] = 1.0  # K
    wp.copy(m.actuator_gainprm, wp.array(gainprm, dtype=m.actuator_gainprm.dtype))

    dynprm = np.zeros((1, 1, 10), dtype=np.float32)
    dynprm[0, 0, 0] = 0.1  # te
    wp.copy(m.actuator_dynprm, wp.array(dynprm, dtype=m.actuator_dynprm.dtype))

    # Verify derivative instead of looping
    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)

    # Analytical derivative: (I_ss - I) / te = (10.0 - 8.646647) / 0.1 = 13.53353
    expected_dot = (10.0 - 8.646647) / 0.1

    act_dot = d.act_dot.numpy()[0, 0]
    np.testing.assert_allclose(act_dot, expected_dot, atol=1e-2)

  def test_dcmotor_cogging_torque(self):
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="joint" type="hinge" axis="0 0 1"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor name="dcmotor" joint="joint" input="voltage" motorconst="0.05" resistance="2.0" cogging="0.1 6.0 0.0"/>
      </actuator>
      <keyframe>
        <key ctrl="5.0" qpos="1.0"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    # Analytical expected force: K/R * V + A * sin(Np * pos + phi)
    electrical_force = 0.05 / 2.0 * 5.0
    cogging = 0.1 * np.sin(6.0 * 1.0 + 0.0)
    expected_force = electrical_force + cogging

    force = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force, expected_force, atol=1e-5)

  def test_dcmotor_lugre_viscous_friction(self):
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="joint" type="slide" axis="1 0 0"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <general name="dcmotor" joint="joint" dyntype="integrator" actdim="1"/>
      </actuator>
      <keyframe>
        <key ctrl="0.0" qvel="2.0"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)

    # Override types in Warp model
    wp.copy(m.actuator_gaintype, wp.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype))
    wp.copy(m.actuator_biastype, wp.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype))
    wp.copy(m.actuator_dyntype, wp.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype))

    # Set parameters
    gainprm = np.zeros((1, 1, 10), dtype=np.float32)
    gainprm[0, 0, 0] = 2.0  # R
    gainprm[0, 0, 1] = 0.05  # K
    wp.copy(m.actuator_gainprm, wp.array(gainprm, dtype=m.actuator_gainprm.dtype))

    dynprm = np.zeros((1, 1, 10), dtype=np.float32)
    dynprm[0, 0, 5] = 100.0  # sigma0
    dynprm[0, 0, 6] = 1.0  # sigma1
    wp.copy(m.actuator_dynprm, wp.array(dynprm, dtype=m.actuator_dynprm.dtype))

    biasprm = np.zeros((1, 1, 10), dtype=np.float32)
    biasprm[0, 0, 3] = 0.5  # coulomb
    biasprm[0, 0, 4] = 0.7  # static
    biasprm[0, 0, 5] = 10.0  # stribeck
    wp.copy(m.actuator_biasprm, wp.array(biasprm, dtype=m.actuator_biasprm.dtype))

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    # Analytical expected force:
    # z = 0 initially
    # z_dot = velocity = 2.0
    # lugre_force = sigma0 * z + sigma1 * z_dot = 100 * 0 + 1.0 * 2.0 = 2.0
    # electrical_force = K / R * (ctrl - K * velocity) = 0.05 / 2.0 * (0 - 0.05 * 2.0) = -0.0025
    # expected_force = electrical_force - lugre_force = -2.0025

    expected_force = -2.0025
    force = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force, expected_force, atol=1e-5)

  def test_dcmotor_thermal_affects_force(self):
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="joint" type="slide" axis="1 0 0"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <general name="dcmotor" joint="joint" dyntype="integrator" actdim="1"/>
      </actuator>
      <keyframe>
        <key ctrl="10.0"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)

    # Override types in Warp model
    wp.copy(m.actuator_gaintype, wp.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype))
    wp.copy(m.actuator_biastype, wp.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype))
    wp.copy(m.actuator_dyntype, wp.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype))

    # Set parameters
    gainprm = np.zeros((1, 1, 10), dtype=np.float32)
    gainprm[0, 0, 0] = 2.0  # R
    gainprm[0, 0, 1] = 0.05  # K
    gainprm[0, 0, 2] = 0.004  # alpha
    gainprm[0, 0, 3] = 25.0  # T0
    wp.copy(m.actuator_gainprm, wp.array(gainprm, dtype=m.actuator_gainprm.dtype))

    dynprm = np.zeros((1, 1, 10), dtype=np.float32)
    dynprm[0, 0, 2] = 1.0  # tau_th > 0 to enable temperature state!
    dynprm[0, 0, 4] = 25.0  # Ta
    wp.copy(m.actuator_dynprm, wp.array(dynprm, dtype=m.actuator_dynprm.dtype))

    # Cold state (T = 0)
    act_numpy = np.zeros((1, 1), dtype=np.float32)
    act_numpy[0, 0] = 0.0
    wp.copy(d.act, wp.array(act_numpy, device=d.act.device))

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)
    force_cold = d.actuator_force.numpy()[0, 0]

    # Expected cold force: K/R * V = 0.05 / 2.0 * 10.0 = 0.25
    np.testing.assert_allclose(force_cold, 0.25, atol=1e-5)

    # Hot state (T = 50)
    act_numpy[0, 0] = 50.0
    wp.copy(d.act, wp.array(act_numpy, device=d.act.device))

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)
    force_hot = d.actuator_force.numpy()[0, 0]

    # Expected hot force: K / (R * (1 + alpha * dT)) * V
    # dT = T + Ta - T0 = 50 + 25 - 25 = 50
    # R_hot = 2.0 * (1 + 0.004 * 50) = 2.0 * 1.2 = 2.4
    # force_hot = 0.05 / 2.4 * 10.0 = 0.5 / 2.4 = 0.208333

    expected_hot_force = 0.5 / 2.4
    np.testing.assert_allclose(force_hot, expected_hot_force, atol=1e-5)
    self.assertLess(force_hot, force_cold)

  def test_dcmotor_stateful_position_mode(self):
    xml = """
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint" type="slide" axis="1 0 0"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor name="dcmotor" joint="joint" input="pos vel"
                 controller="2.0 0.5 0.1 10.0 5.0 120.0"
                 motorconst="0.05" resistance="2.0"/>
      </actuator>
      <keyframe>
        <key ctrl="5.0 0.0" qvel="0.5" act="1.0 2.0"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)

    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)

    # Verify act_dot
    # slew state dot: (1.01 - 1.0) / 0.001 = 10.0
    # integral state dot: u_eff = 1.01
    act_dot = d.act_dot.numpy()[0]
    np.testing.assert_allclose(act_dot[0], 10.0, atol=1e-5)
    np.testing.assert_allclose(act_dot[1], 1.01, atol=1e-5)

    # Verify actuator_force
    # torque = kp*(u_eff - l) + kd*(u_vel - omega) + ki*x_I = 2.0*1.01 - 0.1*0.5 + 0.5*2.0 = 2.97
    force = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force, 2.97, atol=1e-5)

  def test_dcmotor_lugre_exact_integration(self):
    xml = """
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint" type="slide" axis="1 0 0"/>
          <geom size="1" mass="1e6"/>
        </body>
      </worldbody>
      <actuator>
        <general name="dcmotor" joint="joint" dyntype="user" actdim="1"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    # Override types in Warp model
    wp.copy(m.actuator_gaintype, wp.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype))
    wp.copy(m.actuator_biastype, wp.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype))
    wp.copy(m.actuator_dyntype, wp.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype))

    # Set parameters
    gainprm = np.zeros((1, 1, 10), dtype=np.float32)
    gainprm[0, 0, 0] = 2.0  # R
    gainprm[0, 0, 1] = 0.05  # K
    wp.copy(m.actuator_gainprm, wp.array(gainprm, dtype=m.actuator_gainprm.dtype))

    dynprm = np.zeros((1, 1, 10), dtype=np.float32)
    dynprm[0, 0, 5] = 100.0  # sigma0
    dynprm[0, 0, 6] = 1.0  # sigma1
    wp.copy(m.actuator_dynprm, wp.array(dynprm, dtype=m.actuator_dynprm.dtype))

    biasprm = np.zeros((1, 1, 10), dtype=np.float32)
    biasprm[0, 0, 3] = 0.5  # coulomb
    biasprm[0, 0, 4] = 0.7  # static
    biasprm[0, 0, 5] = 10.0  # stribeck
    wp.copy(m.actuator_biasprm, wp.array(biasprm, dtype=m.actuator_biasprm.dtype))

    # Set initial state
    z0 = 0.002
    v = 0.5
    act_numpy = np.zeros((1, 1), dtype=np.float32)
    act_numpy[0, 0] = z0
    wp.copy(d.act, wp.array(act_numpy, device=d.act.device))

    qvel_np = np.zeros((1, m.nv), dtype=np.float32)
    qvel_np[0, 0] = v
    wp.copy(d.qvel, wp.array(qvel_np, device=d.qvel.device))

    # Analytical expected z_new:
    sigma0 = 100.0
    F_C = 0.5
    F_S = 0.7
    v_S = 10.0
    h = 0.001

    ratio = v / v_S
    g_v = F_C + (F_S - F_C) * np.exp(-ratio * ratio)
    a = -sigma0 * np.abs(v) / g_v
    exp_ah = np.exp(a * h)
    int_h = (exp_ah - 1.0) / a
    z_new = exp_ah * z0 + int_h * v

    mjw.step(m, d)

    np.testing.assert_allclose(d.act.numpy()[0, 0], z_new, atol=1e-5)

  def test_dcmotor_current_filter_exact_integration(self):
    xml = """
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint" type="slide" axis="1 0 0"/>
          <geom size="1" mass="10000"/>
        </body>
      </worldbody>
      <actuator>
        <general name="dcmotor" joint="joint" dyntype="user" actdim="1"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    # Override types in Warp model
    wp.copy(m.actuator_gaintype, wp.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype))
    wp.copy(m.actuator_biastype, wp.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype))
    wp.copy(m.actuator_dyntype, wp.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype))

    # Set parameters
    gainprm = np.zeros((1, 1, 10), dtype=np.float32)
    gainprm[0, 0, 0] = 2.0  # R
    gainprm[0, 0, 1] = 0.05  # K
    wp.copy(m.actuator_gainprm, wp.array(gainprm, dtype=m.actuator_gainprm.dtype))

    dynprm = np.zeros((1, 1, 10), dtype=np.float32)
    dynprm[0, 0, 0] = 0.005  # te (L/R)
    wp.copy(m.actuator_dynprm, wp.array(dynprm, dtype=m.actuator_dynprm.dtype))

    # Set control
    V = 12.0
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = V
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    mjw.step(m, d)

    R = 2.0
    te = 0.01 / R
    h = 0.001
    exact_current = V / R * (1.0 - np.exp(-h / te))
    euler_current = V / R * h / te

    current_actual = d.act.numpy()[0, 0]
    np.testing.assert_allclose(current_actual, exact_current, atol=1e-5)

    # Verify it is better than Euler
    self.assertLess(np.abs(current_actual - exact_current), np.abs(current_actual - euler_current))

  def test_dcmotor_stateful_position_with_current_mode(self):
    xml = """
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint" type="slide" axis="1 0 0"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor name="dcmotor" joint="joint" input="pos vel"
                 controller="2.0 0.5 0.1 10.0 5.0 120.0" inductance="1.0"
                 motorconst="0.05" resistance="2.0"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    adr = m.actuator_actadr.numpy()[0]
    wp.copy(m.actuator_actearly, wp.array([True], dtype=m.actuator_actearly.dtype))

    # Set initial state
    # Controller states: slew (0), ki (1), current (2)
    act_numpy = np.zeros((1, m.na), dtype=np.float32)
    act_numpy[0, adr] = 1.0  # u_prev
    act_numpy[0, adr + 1] = 2.0  # x_I
    act_numpy[0, adr + 2] = 0.5  # current
    wp.copy(d.act, wp.array(act_numpy, device=d.act.device))

    # Target 5.0 position, velocity 0.0
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = 5.0
    ctrl_np[0, 1] = 0.0
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    qvel_np = np.zeros((1, m.nv), dtype=np.float32)
    qvel_np[0, 0] = 0.5
    wp.copy(d.qvel, wp.array(qvel_np, device=d.qvel.device))

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    act_dot_actual = d.act_dot.numpy()[0]

    np.testing.assert_allclose(act_dot_actual[adr], 10.0, atol=1e-3)
    np.testing.assert_allclose(act_dot_actual[adr + 1], 1.01, atol=1e-3)
    np.testing.assert_allclose(act_dot_actual[adr + 2], 117.8, atol=1e-2)

    force_actual = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force_actual, 0.030884, atol=1e-5)

  @absltest.skip("TODO(team): Support dcmotor setpoint controller redesign.")
  def test_dcmotor_int_velocity_equivalence(self):
    xml = """
    <mujoco>
      <worldbody>
        <body pos="0 0 0">
          <joint name="slide1" type="slide" axis="1 0 0"/>
          <geom size=".1"/>
        </body>
        <body pos="0 1 0">
          <joint name="slide2" type="slide" axis="1 0 0"/>
          <geom size=".1"/>
        </body>
      </worldbody>
      <actuator>
        <intvelocity name="intvel" joint="slide1" kp="10" kv="5" actrange="-0.01 0.01"/>
        <dcmotor name="dcmotor" joint="slide2" motorconst="1" resistance="0.2" input="velocity" controller="0 2 0 0 0.01"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    # Apply a time-varying velocity command
    for _ in range(10):
      t = d.time.numpy()[0]
      ctrl_val = np.sin(20.0 * t)

      ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
      ctrl_np[0, 0] = ctrl_val
      ctrl_np[0, 1] = ctrl_val
      wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

      wp.capture_launch(capture.graph)

    # Both actuators should integrate identical states
    np.testing.assert_allclose(d.act.numpy()[0, 0], d.act.numpy()[0, 1], atol=1e-5)

    # Both bodies should move identically
    np.testing.assert_allclose(d.qpos.numpy()[0, 0], d.qpos.numpy()[0, 1], atol=1e-5)
    np.testing.assert_allclose(d.qvel.numpy()[0, 0], d.qvel.numpy()[0, 1], atol=1e-5)
    np.testing.assert_allclose(d.qacc.numpy()[0, 0], d.qacc.numpy()[0, 1], atol=1e-4)

    # Both actuators should produce identical force
    np.testing.assert_allclose(d.actuator_force.numpy()[0, 0], d.actuator_force.numpy()[0, 1], atol=1e-4)

  def test_dcmotor_cogging_bypasses_saturation(self):
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="joint"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <general name="dcmotor" joint="joint" dyntype="user" actdim="1"
                 forcerange="0 0.001" forcelimited="true"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    # Override types in Warp model
    wp.copy(m.actuator_gaintype, wp.array([int(GainType.DCMOTOR)], dtype=m.actuator_gaintype.dtype))
    wp.copy(m.actuator_biastype, wp.array([int(BiasType.DCMOTOR)], dtype=m.actuator_biastype.dtype))
    wp.copy(m.actuator_dyntype, wp.array([int(DynType.DCMOTOR)], dtype=m.actuator_dyntype.dtype))

    # Set parameters
    dynprm = np.zeros((1, 1, 10), dtype=np.float32)
    wp.copy(m.actuator_dynprm, wp.array(dynprm, dtype=m.actuator_dynprm.dtype))

    gainprm = np.zeros((1, 1, 10), dtype=np.float32)
    gainprm[0, 0, 0] = 2.0  # R
    gainprm[0, 0, 1] = 0.05  # K
    wp.copy(m.actuator_gainprm, wp.array(gainprm, dtype=m.actuator_gainprm.dtype))

    biasprm = np.zeros((1, 1, 10), dtype=np.float32)
    biasprm[0, 0, 0] = 0.1  # A
    biasprm[0, 0, 1] = 6.0  # Np
    biasprm[0, 0, 2] = 0.0  # phi
    wp.copy(m.actuator_biasprm, wp.array(biasprm, dtype=m.actuator_biasprm.dtype))

    # Set position
    pos = 1.0
    qpos_np = np.zeros((1, m.nq), dtype=np.float32)
    qpos_np[0, 0] = pos
    wp.copy(d.qpos, wp.array(qpos_np, device=d.qpos.device))

    # Large control to trigger saturation
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = 100.0
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    A = 0.1
    Np = 6.0
    phi = 0.0
    cogging = A * np.sin(Np * pos + phi)

    force_actual = d.actuator_force.numpy()[0, 0]

    # Expect 0.001 (saturated) + cogging
    np.testing.assert_allclose(force_actual, 0.001 + cogging, atol=1e-5)

  def test_dcmotor_thermal_rise_and_fall(self):
    xml = """
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint" damping="10000"/>
          <geom size="1" mass="10000"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"
                 thermal="10 5 0 0 25 25"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    adr = m.actuator_actadr.numpy()[0]

    # Apply voltage
    V = 10.0
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = V
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    # Step 1
    wp.capture_launch(capture.graph)

    R = 2.0
    P = V * V / R
    C = 5.0
    h = 0.001
    dT1 = h * P / C

    act_actual = d.act.numpy()[0, adr]
    np.testing.assert_allclose(act_actual, dT1, atol=1e-4)

    # Step 2
    wp.capture_launch(capture.graph)
    RT = 10.0
    dT2 = dT1 + h * (P - dT1 / RT) / C

    act_actual = d.act.numpy()[0, adr]
    np.testing.assert_allclose(act_actual, dT2, atol=1e-4)

    # Step 3 (fall)
    ctrl_np[0, 0] = 0.0
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    wp.capture_launch(capture.graph)
    dT3 = dT2 + h * (0.0 - dT2 / RT) / C

    act_actual = d.act.numpy()[0, adr]
    np.testing.assert_allclose(act_actual, dT3, atol=1e-4)

  def test_dcmotor_thermal_steady_state(self):
    xml = """
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint" damping="10000"/>
          <geom size="1" mass="10000"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"
                 thermal="0.1 0.1 0 0 25 25"/>
      </actuator>
      <keyframe>
        <key ctrl="10.0" act="5.0"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)

    # Verify derivative is zero instead of looping
    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)

    adr = m.actuator_actadr.numpy()[0]
    act_dot = d.act_dot.numpy()[0, adr]

    # Expect act_dot to be close to zero
    np.testing.assert_allclose(act_dot, 0.0, atol=1e-4)

  @absltest.skip("TODO(team): Support dcmotor setpoint controller redesign.")
  def test_dcmotor_thermal_affects_force_with_controller(self):
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="joint"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"
                 input="pos" controller="1.0 1.0 0 5.0"
                 thermal="0.1 0.1 0 0.004 25 25"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    adr = m.actuator_actadr.numpy()[0]

    # Set states
    act_np = np.zeros((1, m.na), dtype=np.float32)
    act_np[0, adr] = 1.0  # slew state = ctrl: no rate-limiting applied
    act_np[0, adr + 1] = 0.0  # integral state x_I = 0
    act_np[0, adr + 2] = 50.0  # temperature rise above ambient
    wp.copy(d.act, wp.array(act_np, device=d.act.device))

    # Set control
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = 1.0  # position setpoint = 1.0, qpos = 0, error = 1.0
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    K = 0.05
    R = 2.0
    alpha = 0.004
    dT = 50.0

    R_hot = R * (1.0 + alpha * dT)
    force_expected = (R / R_hot) * 1.0

    force_actual = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force_actual, force_expected, atol=1e-5)

  @absltest.skip("TODO(team): Support dcmotor setpoint controller redesign.")
  def test_dcmotor_stateless_position_mode(self):
    xml = """
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" input="pos vel" controller="2.0 0 0.5"
                 motorconst="0.05" resistance="2.0"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    # Position target 5.0, velocity target 0.0
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = 5.0
    ctrl_np[0, 1] = 0.0
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    # torque = kp * error = 2.0 * 5.0 = 10.0
    force_actual = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force_actual, 10.0, atol=1e-5)

    # Velocity penalty
    qvel_np = np.zeros((1, m.nv), dtype=np.float32)
    qvel_np[0, 0] = 2.0
    wp.copy(d.qvel, wp.array(qvel_np, device=d.qvel.device))

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    # torque = 10.0 - kd * omega = 10.0 - 0.5 * 2.0 = 9.0
    force_actual = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force_actual, 9.0, atol=1e-5)

  @absltest.skip("TODO(team): Support dcmotor setpoint controller redesign.")
  def test_dcmotor_stateless_velocity_mode(self):
    xml = """
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" input="vel" controller="0 0 3.0"
                 motorconst="0.05" resistance="2.0"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    # Velocity target 4.0, current vel 1.0
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = 4.0
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    qvel_np = np.zeros((1, m.nv), dtype=np.float32)
    qvel_np[0, 0] = 1.0
    wp.copy(d.qvel, wp.array(qvel_np, device=d.qvel.device))

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    # torque = kd * (u - omega) = 3.0 * (4.0 - 1.0) = 9.0
    force_actual = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force_actual, 9.0, atol=1e-5)

  @absltest.skip("TODO(team): Support dcmotor setpoint controller redesign.")
  def test_dcmotor_stateful_velocity_mode(self):
    xml = """
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" input="pos vel" controller="0 1.0 3.0"
                 motorconst="0.05" resistance="2.0"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    adr = m.actuator_actadr.numpy()[0]

    # Set state: x_I = 2.0
    act_np = np.zeros((1, m.na), dtype=np.float32)
    act_np[0, adr] = 2.0
    wp.copy(d.act, wp.array(act_np, device=d.act.device))

    # target pos 0.0, target vel 4.0, current vel 1.0
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = 0.0
    ctrl_np[0, 1] = 4.0
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    qvel_np = np.zeros((1, m.nv), dtype=np.float32)
    qvel_np[0, 0] = 1.0
    wp.copy(d.qvel, wp.array(qvel_np, device=d.qvel.device))

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    # torque = kd*(4.0 - 1.0) + ki*2.0 = 9.0 + 2.0 = 11.0
    force_actual = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force_actual, 11.0, atol=1e-5)

    # repeat with non-zero joint position
    qpos_np = np.zeros((1, m.nq), dtype=np.float32)
    qpos_np[0, 0] = 1.5
    wp.copy(d.qpos, wp.array(qpos_np, device=d.qpos.device))

    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)

    # integral state dot: ctrl[0] - length = 0.0 - 1.5 = -1.5
    act_dot = d.act_dot.numpy()[0, adr]
    np.testing.assert_allclose(act_dot, -1.5, atol=1e-5)

  def test_dcmotor_passive_no_inputs(self):
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="joint"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" motorconst="0.05" resistance="2.0" input="none"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    qvel_np = np.zeros((1, m.nv), dtype=np.float32)
    qvel_np[0, 0] = 2.0
    wp.copy(d.qvel, wp.array(qvel_np, device=d.qvel.device))

    mjw.forward(m, d)

    # force = - K^2/R * omega = -0.0025 / 2.0 * 2.0 = -0.0025
    force_actual = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force_actual, -0.0025, atol=1e-5)

  def test_dcmotor_current_plus_thermal(self):
    xml = """
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint" damping="10000"/>
          <geom size="1" mass="10000"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"
                 inductance="0.01" thermal="10 5 0 0.004 25 25"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    adr = m.actuator_actadr.numpy()[0]

    # Set states
    dT = 10.0
    current = 3.0
    act_np = np.zeros((1, m.na), dtype=np.float32)
    act_np[0, adr] = dT
    act_np[0, adr + 1] = current
    wp.copy(d.act, wp.array(act_np, device=d.act.device))

    # Set control
    V = 12.0
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = V
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    d.act_dot.fill_(wp.inf)
    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    K = 0.05
    R = 2.0
    te = 0.01 / R
    RT = 10.0
    C = 5.0
    h = 0.001

    R_hot = R * (1.0 + 0.004 * dT)

    # Verify act_dot for temperature
    T_dot_expected = (R_hot * current * current - dT / RT) / C
    act_dot_actual = d.act_dot.numpy()[0, adr]
    np.testing.assert_allclose(act_dot_actual, T_dot_expected, atol=1e-3)

    # Verify act_dot for current
    omega = d.qvel.numpy()[0, 0]
    i_dot_expected = (V / R_hot - K / R_hot * omega - current) / te
    act_dot_actual = d.act_dot.numpy()[0, adr + 1]
    np.testing.assert_allclose(act_dot_actual, i_dot_expected, atol=1e-2)

    # Verify force
    act_dot_from_data = d.act_dot.numpy()[0, adr + 1]
    next_i = current + act_dot_from_data * te * (1.0 - np.exp(-h / te))
    force_expected = K * next_i

    force_actual = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force_actual, force_expected, atol=1e-4)

  def test_dcmotor_current_rate_limit(self):
    xml = """
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint" damping="10000"/>
          <geom size="1" mass="10000"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"
                 inductance="0.01 0" saturation="0 0 100"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    adr = m.actuator_actadr.numpy()[0]

    # Set state: current = 0
    act_np = np.zeros((1, m.na), dtype=np.float32)
    act_np[0, adr] = 0.0
    wp.copy(d.act, wp.array(act_np, device=d.act.device))

    # Set control
    V = 12.0
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = V
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)

    dimax = 100.0
    act_dot_actual = d.act_dot.numpy()[0, adr]
    np.testing.assert_allclose(act_dot_actual, dimax, atol=1e-5)

    # reverse: large negative drive
    ctrl_np[0, 0] = -V
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)

    act_dot_actual = d.act_dot.numpy()[0, adr]
    np.testing.assert_allclose(act_dot_actual, -dimax, atol=1e-5)

  @absltest.skip("TODO(team): Support dcmotor setpoint controller redesign.")
  def test_dcmotor_voltage_limit(self):
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="joint"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"
                 input="pos" controller="1 0 0 0 0 10.0"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    # Vmax = 10.0, ctrl = 20.0
    # force = K/R * Vmax = 0.05 / 2.0 * 10.0 = 0.25
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = 20.0
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    mjw.forward(m, d)

    force_actual = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force_actual, 0.25, atol=1e-5)

    # negative drive
    ctrl_np[0, 0] = -20.0
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    force_actual = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force_actual, -0.25, atol=1e-5)

  @absltest.skip("TODO(team): Support dcmotor setpoint controller redesign.")
  def test_dcmotor_integral_clamp(self):
    xml = """
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" input="pos vel" controller="2.0 0.5 0 0 5.0"
                 motorconst="0.05" resistance="2.0"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    adr = m.actuator_actadr.numpy()[0]

    # set integral state to Imax
    act_np = np.zeros((1, m.na), dtype=np.float32)
    act_np[0, adr] = 5.0
    wp.copy(d.act, wp.array(act_np, device=d.act.device))

    # set target to generate positive error (ctrl - length)
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    ctrl_np[0, 0] = 1.0  # target
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    # ensure length = 0
    qpos_np = np.zeros((1, m.nq), dtype=np.float32)
    wp.copy(d.qpos, wp.array(qpos_np, device=d.qpos.device))

    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)

    # act_dot should be clamped to 0 because act >= Imax and error > 0
    act_dot_actual = d.act_dot.numpy()[0, adr]
    np.testing.assert_allclose(act_dot_actual, 0.0, atol=1e-5)

    # set target to generate negative error
    ctrl_np[0, 0] = -1.0
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)

    # act_dot should be negative (not clamped)
    act_dot_actual = d.act_dot.numpy()[0, adr]
    np.testing.assert_allclose(act_dot_actual, -1.0, atol=1e-5)

    # set integral state to -Imax
    act_np[0, adr] = -5.0
    wp.copy(d.act, wp.array(act_np, device=d.act.device))

    # set target to generate negative error
    ctrl_np[0, 0] = -1.0
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)

    # act_dot should be clamped to 0 because act <= -Imax and error < 0
    act_dot_actual = d.act_dot.numpy()[0, adr]
    np.testing.assert_allclose(act_dot_actual, 0.0, atol=1e-5)

  def test_dcmotor_skips_actlimited(self):
    """Test that DC motor ignores actuator_actlimited in forward dynamics matching C."""
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="joint"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" motorconst="1.0" resistance="1.0"
                 inductance="0.01" input="voltage"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)
    mjm.actuator_actlimited[0] = 1
    mjm.actuator_actrange[0] = [-0.1, 0.1]
    m.actuator_actlimited.assign(np.array([True]))
    m.actuator_actrange.assign(np.array([[-0.1, 0.1]]))

    d.ctrl.assign(np.array([[10.0]]))
    mjd.ctrl[0] = 10.0
    for _ in range(5):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)

    self.assertGreater(d.act.numpy()[0, 0], 0.1)
    np.testing.assert_allclose(d.act.numpy()[0, 0], mjd.act[0], atol=1e-5)
    np.testing.assert_allclose(d.actuator_force.numpy()[0, 0], mjd.actuator_force[0], atol=1e-5)

  def test_dcmotor_lugre_steady_state(self):
    v_S = 10.0
    F_C = 0.5
    F_S = 0.7
    sigma0 = 100.0
    v = 0.5
    ratio = v / v_S
    g_v = F_C + (F_S - F_C) * np.exp(-ratio * ratio)
    z_ss = g_v / sigma0

    xml = f"""
    <mujoco>
      <option timestep="0.001"/>
      <worldbody>
        <body>
          <joint name="joint"/>
          <geom size="1" mass="1e6"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"
                 damping="0.01" lugre="100 1 0.5 0.7 10"/>
      </actuator>
      <keyframe>
        <key qpos="0" qvel="{v}" act="{z_ss}"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)

    adr = m.actuator_actadr.numpy()[0]

    # Verify derivative and force instead of looping
    d.act_dot.fill_(wp.inf)
    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    # Verify steady state bristle deflection (loaded from keyframe)
    act_actual = d.act.numpy()[0, adr]
    np.testing.assert_allclose(act_actual, z_ss, atol=1e-4)

    # Verify derivative is zero
    act_dot_actual = d.act_dot.numpy()[0, adr]
    np.testing.assert_allclose(act_dot_actual, 0.0, atol=1e-4)

    # Verify force
    K = 0.05
    R = 2.0
    back_emf = K * K / R * v
    lugre_ss = g_v
    force_expected = -back_emf - lugre_ss

    force_actual = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force_actual, force_expected, atol=1e-3)

  def test_dcmotor_lugre_bristle_spring(self):
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint name="joint"/>
          <geom size="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="joint" motorconst="0.05" resistance="2.0"
                 damping="0.01" lugre="100 1 0.5 0.7 10"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    adr = m.actuator_actadr.numpy()[0]

    # Set state: deflection = 0.01
    X = 0.01
    act_np = np.zeros((1, m.na), dtype=np.float32)
    act_np[0, adr] = X
    wp.copy(d.act, wp.array(act_np, device=d.act.device))

    # Set control = 0
    ctrl_np = np.zeros((1, m.nu), dtype=np.float32)
    wp.copy(d.ctrl, wp.array(ctrl_np, device=d.ctrl.device))

    d.actuator_force.fill_(wp.inf)
    mjw.forward(m, d)

    sigma0 = 100.0
    force_expected = -sigma0 * X

    force_actual = d.actuator_force.numpy()[0, 0]
    np.testing.assert_allclose(force_actual, force_expected, atol=1e-5)

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters(1, 2)
  def test_dcmotor_thermal_current_clamp_and_resistance_floor(self, nworld):
    """Tests DC motor thermal current clamping and MJ_MINVAL resistance floor."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="j"/>
            <geom size="1"/>
          </body>
        </worldbody>
        <actuator>
          <dcmotor joint="j" motorconst="0.5" resistance="2" saturation="0 3" thermal="10 5 0 0 25 25"/>
          <dcmotor joint="j" motorconst="0.5" resistance="2" inductance="0.01" saturation="0 3" thermal="10 5 0 0 25 25"/>
          <dcmotor joint="j" motorconst="0.5" resistance="2" thermal="10 5 0 0.004 25 25"/>
          <dcmotor joint="j" motorconst="0.5" resistance="2" saturation="0 2" thermal="10 5 0 0.004 25 25"/>
          <dcmotor joint="j" motorconst="0.5" resistance="2" inductance="0.01" saturation="0 2" thermal="10 5 0 0.004 25 25"/>
          <general joint="j" dyntype="dcmotor" gaintype="dcmotor" actearly="true" dynprm="0.5" gainprm="0 1"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )
    # Asymmetric forcerange [-0.5, 1.5] -> current bounds [-1, 3].
    mjm.actuator_forcerange[0, 0] = -0.5
    mjm.actuator_forcerange[1, 0] = -0.5
    m.actuator_forcerange.assign(mjm.actuator_forcerange[None, :, :].astype(np.float32))

    ctrl_np = np.zeros((nworld, mjm.nu), dtype=np.float32)
    act_np = np.zeros((nworld, mjm.na), dtype=np.float32)
    # world 0: positive clamp (i=10 -> 3), dT=-250 (1 + alpha*dT == 0)
    ctrl_np[0] = [20.0, 20.0, 0.0, 1.0, 100.0 * mujoco.mjMINVAL, mujoco.mjMINVAL]
    act_np[0] = [5.0, 5.0, 10.0, -250.0, -250.0, -250.0, 1.0, 0.0]
    if nworld == 2:
      # world 1: negative clamp (i=-10/-8 -> -1), dT=-300 (1 + alpha*dT < 0)
      ctrl_np[1] = [-20.0, -20.0, 0.0, 1.0, 50.0 * mujoco.mjMINVAL, -mujoco.mjMINVAL]
      act_np[1] = [5.0, 5.0, -8.0, -300.0, -300.0, -300.0, 1.0, 0.0]

    mjds = []
    for w in range(nworld):
      mw = mujoco.MjData(mjm)
      mw.ctrl[:] = ctrl_np[w]
      mw.act[:] = act_np[w]
      mujoco.mj_forward(mjm, mw)
      mjds.append(mw)

    d.ctrl.assign(ctrl_np)
    d.act.assign(act_np)
    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)

    act_dot = d.act_dot.numpy()
    self.assertTrue(np.all(np.isfinite(act_dot)))
    # Last motor: no thermal state, R = 0, te = 0.5.
    np.testing.assert_allclose(act_dot[:, -1], [2.0, -2.0][:nworld], rtol=1e-6)
    for w in range(nworld):
      np.testing.assert_allclose(act_dot[w], mjds[w].act_dot, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(act_dot[0], act_dot[1]))

    # Zero motor constant skips clamping without dividing by zero; interior current stays unclamped.
    mjm.actuator_gainprm[0, 1] = 0.0
    m.actuator_gainprm.assign(mjm.actuator_gainprm[None, :, :].astype(np.float32))
    ctrl_np[0, 0] = 20.0
    act_np[0, 2] = 2.0
    d.ctrl.assign(ctrl_np)
    d.act.assign(act_np)
    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)
    mjds[0].ctrl[:] = ctrl_np[0]
    mjds[0].act[:] = act_np[0]
    mujoco.mj_forward(mjm, mjds[0])
    np.testing.assert_allclose(d.act_dot.numpy()[0, :2], mjds[0].act_dot[:2], rtol=1e-5, atol=1e-5)

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters(1, 2)
  def test_dcmotor_disabled_freezes_bristle(self, nworld):
    """Tests that disableactuator freezes all DC motor states including the LuGre bristle."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="j"/>
            <geom size="1"/>
          </body>
        </worldbody>
        <actuator>
          <dcmotor joint="j" motorconst="0.5" resistance="2" inductance="0.01" input="pos vel"
                   controller="10 2 1 10 5" thermal="10 5 0 0 25 25" lugre="100 1 0.5 0.7 0.1"/>
          <dcmotor joint="j" group="1" motorconst="0.5" resistance="2" lugre="100 1 0.5 0.7 0.1"/>
        </actuator>
      </mujoco>
      """,
      overrides={"opt.disableactuator": 1},
      nworld=nworld,
    )
    qvel_np = np.full((nworld, mjm.nv), 3.0, dtype=np.float32)
    ctrl_np = np.tile(np.array([2.0, 0.0, 1.0], dtype=np.float32), (nworld, 1))
    act_init = np.tile(np.array([0.1, 0.2, 4.0, 0.003, 1.5, 0.003], dtype=np.float32), (nworld, 1))
    if nworld == 2:
      qvel_np[1] = -2.0
      act_init[1] = [-0.1, -0.2, 2.0, -0.002, -0.5, -0.002]

    mjds = []
    for w in range(nworld):
      mw = mujoco.MjData(mjm)
      mw.qvel[:] = qvel_np[w]
      mw.ctrl[:] = ctrl_np[w]
      mw.act[:] = act_init[w]
      mujoco.mj_step(mjm, mw)
      mjds.append(mw)

    d.qvel.assign(qvel_np)
    d.ctrl.assign(ctrl_np)
    d.act.assign(act_init)
    d.actuator_force.fill_(wp.inf)
    mjw.step(m, d)

    act = d.act.numpy()
    for w in range(nworld):
      np.testing.assert_array_equal(act[w, :5], act_init[w, :5])
      np.testing.assert_allclose(act[w], mjds[w].act, rtol=1e-5, atol=1e-5)
      self.assertNotAlmostEqual(float(act[w, 5]), float(act_init[w, 5]))
    if nworld == 2:
      self.assertFalse(np.allclose(act[0], act[1]))

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters(1, 2)
  def test_dcmotor_ironsat(self, nworld):
    """Tests DC motor magnetic saturation, tendon ordering, and atanh thermal current clamping."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.001"/>
        <worldbody>
          <body>
            <joint name="j"/>
            <geom size="1"/>
          </body>
          <body pos="0 2 0">
            <joint name="jt" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="ten" actuatorfrclimited="true" actuatorfrcrange="-1.8 1.8">
            <joint joint="jt" coef="1"/>
          </fixed>
        </tendon>
        <actuator>
          <dcmotor joint="j" motorconst="0.105" resistance="1" ironsat="2.44" thermal="10 2 0 0 25 25"/>
          <dcmotor joint="j" motorconst="0.105" resistance="1" inductance="0.002" ironsat="2.44" cogging="0.3 4 0.2"/>
          <dcmotor joint="j" motorconst="0.105" resistance="1" ironsat="2.44" saturation="0 20.4" thermal="10 2 0 0 25 25"/>
          <dcmotor joint="j" motorconst="0.105" resistance="1" ironsat="2.44" saturation="0.1 0" thermal="10 2 0 0 25 25"/>
          <dcmotor joint="j" motorconst="0.105" resistance="1" ironsat="2.44" saturation="3.0 0" thermal="10 2 0 0 25 25"/>
          <dcmotor tendon="ten" motorconst="1" resistance="1" ironsat="2.0" cogging="0.2 3 0.1"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )
    qpos_np = np.tile(np.array([0.25, 0.3], dtype=np.float32), (nworld, 1))
    qvel_np = np.tile(np.array([2.0, 0.0], dtype=np.float32), (nworld, 1))
    ctrl_np = np.tile(np.array([20.61, 25.0, 50.21, 50.21, 50.21, 2.0], dtype=np.float32), (nworld, 1))
    act_np = np.zeros((nworld, mjm.na), dtype=np.float32)
    act_np[0, mjm.actuator_actadr[1]] = 10.0
    if nworld == 2:
      qvel_np[1] = [-2.0, 0.0]
      ctrl_np[1] = [-20.61, -25.0, -50.21, -50.21, -50.21, 4.0]
      act_np[1, mjm.actuator_actadr[1]] = -10.0

    mjds = []
    for w in range(nworld):
      mw = mujoco.MjData(mjm)
      mw.qpos[:] = qpos_np[w]
      mw.qvel[:] = qvel_np[w]
      mw.ctrl[:] = ctrl_np[w]
      mw.act[:] = act_np[w]
      mujoco.mj_forward(mjm, mw)
      mjds.append(mw)

    d.qpos.assign(qpos_np)
    d.qvel.assign(qvel_np)
    d.ctrl.assign(ctrl_np)
    d.act.assign(act_np)
    d.actuator_force.fill_(wp.inf)
    d.act_dot.fill_(wp.inf)
    mjw.forward(m, d)

    force = d.actuator_force.numpy()
    act_dot = d.act_dot.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(force[w], mjds[w].actuator_force, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(act_dot[w], mjds[w].act_dot, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(force[0], force[1]))

    # Degenerate and near-boundary forceranges produce finite clamped/unclamped results without NaN.
    tau_sat_f32 = float(np.float32(2.44))
    near_one = float(np.nextafter(np.float32(tau_sat_f32), np.float32(0.0)))
    mjm.actuator_gainprm[4, 8] = tau_sat_f32
    m.actuator_gainprm.assign(mjm.actuator_gainprm[None, :, :].astype(np.float32))
    for lo, hi in ((3.0, 4.0), (-4.0, -3.0), (-tau_sat_f32, tau_sat_f32), (-near_one, near_one)):
      mjm.actuator_forcerange[4] = [lo, hi]
      m.actuator_forcerange.assign(mjm.actuator_forcerange[None, :, :].astype(np.float32))
      d.act_dot.fill_(wp.inf)
      mjw.forward(m, d)
      mujoco.mj_forward(mjm, mjds[0])
      got = d.act_dot.numpy()[0, mjm.actuator_actadr[4]]
      self.assertTrue(np.isfinite(got))
      np.testing.assert_allclose(got, mjds[0].act_dot[mjm.actuator_actadr[4]], rtol=1e-5, atol=1e-5)

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE),
    actuation=(0, DisableBit.ACTUATION),
    damper=(0, DisableBit.DAMPER),
  )
  def test_implicit_full(self, jacobian, actuation, damper):
    """Test IMPLICIT integrator parity with MuJoCo C."""
    mjm, mjd, _, _ = test_data.fixture(
      "pendula.xml",
      overrides={
        "opt.jacobian": jacobian,
        "opt.disableflags": DisableBit.CONTACT | actuation | damper,
        "opt.integrator": IntegratorType.IMPLICIT,
        # TODO(team): remove override when mujoco warp feature matches mujoco
        "opt.enableflags": EnableBit.INVDISCRETE,
      },
    )

    mjm.actuator_gainprm[:, 2] = np.random.uniform(low=0.01, high=10.0, size=mjm.actuator_gainprm[:, 2].shape)

    # change actuators to velocity/damper to cover all codepaths
    mjm.actuator_gaintype[3] = GainType.AFFINE
    mjm.actuator_gaintype[6] = GainType.AFFINE
    mjm.actuator_biastype[0:3] = BiasType.AFFINE
    mjm.actuator_biastype[4:6] = BiasType.AFFINE
    mjm.actuator_biasprm[0:3, 2] = -1.0
    mjm.actuator_biasprm[4:6, 2] = -1.0
    mjm.actuator_ctrlrange[3:7] = 10.0
    mjm.actuator_gear[:] = 1.0

    mjd.qvel = np.random.uniform(low=-0.01, high=0.01, size=mjd.qvel.shape)
    mjd.ctrl = np.random.uniform(low=-0.1, high=0.1, size=mjd.ctrl.shape)
    mjd.act = np.random.uniform(low=-0.1, high=0.1, size=mjd.act.shape)
    mujoco.mj_forward(mjm, mjd)

    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd)
    # compute efc.Ma - used by mjw.implicit
    d.efc.Ma = wp.array(mjd.qfrc_constraint + mjd.qfrc_smooth, dtype=float, shape=(1, -1))

    mujoco.mj_implicit(mjm, mjd)
    mjw.implicit(m, d)

    np.testing.assert_allclose(d.qpos.numpy()[0], mjd.qpos, atol=1e-3, rtol=1e-3, err_msg="qpos")
    np.testing.assert_allclose(d.act.numpy()[0], mjd.act, atol=1e-3, rtol=1e-3, err_msg="act")

  def test_euler_implicit_equivalent(self):
    """Euler and IMPLICIT produce near-identical results with only joint damping.

    Ported from MuJoCo C engine_forward_test.cc EulerImplicitEquivalent.
    """
    xml = """
    <mujoco>
      <option integrator="Euler">
        <flag contact="disable"/>
      </option>
      <worldbody>
        <body>
          <joint type="hinge" damping="2"/>
          <geom size="0.1"/>
          <body pos="0.1 0 0">
            <joint type="hinge" damping="3"/>
            <geom size="0.1"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm_euler = mujoco.MjModel.from_xml_string(xml)
    mjd_euler = mujoco.MjData(mjm_euler)

    mjm_implicit = mujoco.MjModel.from_xml_string(xml)
    mjm_implicit.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
    mjd_implicit = mujoco.MjData(mjm_implicit)

    # set identical initial velocities
    qvel = np.array([1.0, -1.0])
    mjd_euler.qvel = qvel.copy()
    mjd_implicit.qvel = qvel.copy()

    # step both
    mujoco.mj_step(mjm_euler, mjd_euler)
    mujoco.mj_step(mjm_implicit, mjd_implicit)

    # now test Warp IMPLICIT
    m = mjw.put_model(mjm_implicit)
    d = mjw.put_data(mjm_implicit, mujoco.MjData(mjm_implicit))
    d.qvel = wp.array(qvel.reshape(1, -1), dtype=float)
    mjw.step(m, d)

    # Euler and IMPLICIT should be very close for joint damping
    np.testing.assert_allclose(
      d.qpos.numpy()[0],
      mjd_euler.qpos,
      atol=1e-3,
      err_msg="Euler and IMPLICIT should produce similar results with only joint damping",
    )

  def test_energy_conservation(self):
    """Energy conservation: IMPLICIT should conserve energy better than Euler.

    Ported from MuJoCo C engine_forward_test.cc EnergyConservation.
    """
    xml = """
    <mujoco>
      <option integrator="Euler" timestep="0.01">
        <flag energy="enable" contact="disable"/>
      </option>
      <worldbody>
        <body>
          <joint type="hinge"/>
          <geom size="0.1" mass="1"/>
          <body pos="0.1 0 0">
            <joint type="hinge"/>
            <geom size="0.1" mass="1"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    qvel0 = np.array([1.0, -1.0])

    # Euler
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    mjd.qvel = qvel0.copy()
    for _ in range(5):
      mujoco.mj_step(mjm, mjd)
    energy_euler = mjd.energy.sum()

    # IMPLICIT
    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
    mjd = mujoco.MjData(mjm)
    mjd.qvel = qvel0.copy()
    for _ in range(5):
      mujoco.mj_step(mjm, mjd)
    energy_implicit_c = mjd.energy.sum()

    # Warp IMPLICIT
    mjm_warp = mujoco.MjModel.from_xml_string(xml)
    mjm_warp.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
    m = mjw.put_model(mjm_warp)
    d = mjw.put_data(mjm_warp, mujoco.MjData(mjm_warp))
    d.qvel.assign(qvel0.reshape(1, -1))
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(5):
      wp.capture_launch(capture.graph)
    energy_implicit_warp = d.energy.numpy()[0].sum()

    # Initial energy
    mjd_init = mujoco.MjData(mjm)
    mjd_init.qvel = qvel0.copy()
    mujoco.mj_forward(mjm, mjd_init)
    energy_init = mjd_init.energy.sum()

    # Warp IMPLICIT should match C IMPLICIT
    np.testing.assert_allclose(
      energy_implicit_warp, energy_implicit_c, atol=1e-3, err_msg="Warp IMPLICIT energy should match C IMPLICIT energy"
    )

  @parameterized.product(
    surfacevel=[("0.5 0 0 0 0 0", 1), ("0 0 0 0 0 1", 6)],
    cone=[ConeType.PYRAMIDAL, ConeType.ELLIPTIC],
  )
  def test_surfacevel_step(self, surfacevel, cone):
    """Test stepping a box on a surfacevel geom over time."""
    svel_str, condim_val = surfacevel
    xml = f"""
      <mujoco>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="{condim_val}" surfacevel="{svel_str}"/>
          <body pos="0 0 .1">
            <freejoint/>
            <geom type="box" size=".1 .1 .1" mass="1" condim="{condim_val}"/>
          </body>
        </worldbody>
      </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, overrides={"opt.cone": cone})

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(10):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, atol=1e-3, rtol=1e-3)

  def test_run_rne_postconstraint(self):
    """Tests run_rne_postconstraint option in forward and step2."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="body0" pos="0 0 1">
            <freejoint/>
            <geom type="sphere" size=".1" mass="1"/>
            <site name="site0"/>
          </body>
        </worldbody>
        <sensor>
          <accelerometer site="site0"/>
        </sensor>
      </mujoco>
      """,
      overrides={"opt.disableflags": DisableBit.SENSOR, "opt.run_rne_postconstraint": True},
    )
    self.assertTrue(m.opt.run_rne_postconstraint)
    mujoco.mj_forward(mjm, mjd)
    mujoco.mj_rnePostConstraint(mjm, mjd)

    # 1. run_rne_postconstraint=True: RNE runs in forward and step2, sensors skipped
    d.cacc.fill_(wp.inf)
    d.cfrc_int.fill_(wp.inf)
    d.cfrc_ext.fill_(wp.inf)
    mjw.forward(m, d)

    _assert_eq(d.cacc.numpy()[0], mjd.cacc, "cacc")
    _assert_eq(d.cfrc_int.numpy()[0], mjd.cfrc_int, "cfrc_int")
    _assert_eq(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, "cfrc_ext")
    self.assertFalse(d.sensordata.numpy().any(), "Sensors should not be computed when disabled")

    # Verify step2 also runs RNE
    d.cacc.fill_(wp.inf)
    mjw.step2(m, d)
    _assert_eq(d.cacc.numpy()[0], mjd.cacc, "step2 cacc")

    # 2. run_rne_postconstraint=False: RNE skipped when sensors disabled
    m.opt.run_rne_postconstraint = False
    d.cfrc_ext.fill_(wp.inf)
    mjw.forward(m, d)
    self.assertTrue(
      np.isinf(d.cfrc_ext.numpy()[0]).all(), "cfrc_ext should remain inf when RNE is not requested and sensors disabled"
    )


class DiscreteIntegratorTest(parameterized.TestCase):
  @parameterized.parameters(1, 2)
  def test_discrete_dissipation_analytic(self, nworld):
    """On an undamped oscillator, discrete dissipates at the analytic rate.

    Ported from MuJoCo C engine_forward_test.cc DiscreteDissipationAnalytic.
    Step map eigenvalues satisfy |lambda|^2 = 1 / (1 + (h*omega)^2).
    """
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" gravity="0 0 0" integrator="discrete">
          <flag energy="enable"/>
        </option>
        <worldbody>
          <body>
            <joint name="slide" type="slide" axis="1 0 0" stiffness="1000"/>
            <geom type="sphere" size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = np.full((nworld, 1), 1.0, dtype=np.float32)
    if nworld == 2:
      qpos[1, 0] = 1.5
    d.qpos.assign(qpos)

    nstep = 20
    h = 0.01
    k = 1000.0
    homega2 = h * h * k

    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    energy_0 = d.energy.numpy()[:, 0] + d.energy.numpy()[:, 1]

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(nstep):
      wp.capture_launch(capture.graph)

    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    energy_n = d.energy.numpy()[:, 0] + d.energy.numpy()[:, 1]
    measured = energy_n / energy_0
    predicted = (1.0 + homega2) ** (-nstep)

    for w in range(nworld):
      self.assertLess(measured[w], 0.2)
      self.assertGreater(measured[w] / predicted, 0.8)
      self.assertLess(measured[w] / predicted, 1.25)

    if nworld == 2:
      self.assertFalse(np.allclose(energy_n[0], energy_n[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_stability_envelope(self, nworld):
    """Beyond the explicit stability bound (h*omega = 3 > 2), discrete remains stable.

    Ported from MuJoCo C engine_forward_test.cc IntegratorStabilityEnvelope.
    """
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" gravity="0 0 0" integrator="discrete"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" axis="1 0 0" stiffness="9e4"/>
            <geom type="sphere" size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = np.full((nworld, 1), 0.5, dtype=np.float32)
    if nworld == 2:
      qpos[1, 0] = 0.8
    d.qpos.assign(qpos)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    # 20 steps at h*omega = 3 (explicit Euler explodes, discrete decays)
    for _ in range(20):
      wp.capture_launch(capture.graph)

    qpos_final = d.qpos.numpy()
    qvel_final = d.qvel.numpy()
    for w in range(nworld):
      self.assertFalse(np.isnan(qpos_final[w, 0]))
      self.assertFalse(np.isnan(qvel_final[w, 0]))
      self.assertLess(abs(float(qpos_final[w, 0])), 0.5)

  @parameterized.parameters(1, 2)
  def test_discrete_pendulum_step1_step2_equivalence(self, nworld):
    """Test step vs step1 + step2 equivalence for discrete integrator."""
    _, _, m1, d1 = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete"/>
        <worldbody>
          <body>
            <joint name="hinge" type="hinge" axis="0 1 0" damping="2" stiffness="50"/>
            <geom type="capsule" size=".02" fromto="0 0 0 .5 0 0" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    _, _, m2, d2 = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete"/>
        <worldbody>
          <body>
            <joint name="hinge" type="hinge" axis="0 1 0" damping="2" stiffness="50"/>
            <geom type="capsule" size=".02" fromto="0 0 0 .5 0 0" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qvel = np.full((nworld, 1), 2.0, dtype=np.float32)
    if nworld == 2:
      qvel[1, 0] = -1.5
    d1.qvel.assign(qvel)
    d2.qvel.assign(qvel)

    with wp.ScopedCapture() as capture1:
      mjw.step(m1, d1)
    with wp.ScopedCapture() as capture2:
      mjw.step1(m2, d2)
      mjw.step2(m2, d2)

    for _ in range(20):
      wp.capture_launch(capture1.graph)
      wp.capture_launch(capture2.graph)

    np.testing.assert_allclose(d1.qpos.numpy(), d2.qpos.numpy(), atol=1e-5)
    np.testing.assert_allclose(d1.qvel.numpy(), d2.qvel.numpy(), atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(d1.qpos.numpy()[0], d1.qpos.numpy()[1]))

  @parameterized.product(
    nworld=(1, 2),
    solver=(SolverType.CG, SolverType.NEWTON),
  )
  def test_discrete_tendon_spring(self, nworld, solver):
    """Test discrete integrator with tendon stiffness, damping, and contact under CG and Newton."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete"/>
        <worldbody>
          <geom type="plane" size="2 2 0.1"/>
          <body pos="0 0 0.095">
            <joint name="slide1" type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.1" mass="1"/>
            <site name="s1" pos="0 0 0"/>
          </body>
          <body pos="0.5 0 0.095">
            <joint name="slide2" type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.1" mass="1"/>
            <site name="s2" pos="0 0 0"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="tendon" stiffness="100" damping="5" springlength="0.5">
            <site site="s1"/>
            <site site="s2"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.solver": solver},
    )

    qpos = np.zeros((nworld, 2), dtype=np.float32)
    qpos[:, 1] = 0.2
    mjds = [mjd]
    if nworld == 2:
      qpos[1, 1] = 0.3
      mjd1 = mujoco.MjData(mjm)
      mjd1.qpos[:] = qpos[1]
      mjds.append(mjd1)
    mjd.qpos[:] = qpos[0]
    d.qpos.assign(qpos)
    d.qacc.fill_(wp.inf)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(10):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
      wp.capture_launch(capture.graph)

    final_qpos = d.qpos.numpy()
    final_qvel = d.qvel.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(final_qpos[w], mjds[w].qpos, atol=1e-4, rtol=1e-4)
      np.testing.assert_allclose(final_qvel[w], mjds[w].qvel, atol=1e-3, rtol=1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(final_qpos[0], final_qpos[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(
    nworld=(1, 2),
    elastic2d=("both", "bend"),
  )
  def test_discrete_flex_simulation(self, nworld, elastic2d):
    """Verifies that discrete simulation with a 2D flex sheet matches C MuJoCo across worlds."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="CG" integrator="discrete"/>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="4 4 1" spacing="0.05 0.05 0.05"
                    radius=".005" dim="2" mass="0.5" pos="0 0 1" dof="full">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e3" poisson="0.2" damping="0.1" elastic2d="{elastic2d}" thickness="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertGreater(m.nefmK, 0)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1] += 0.05
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mjds.append(mjd1)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(20):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
      d.qacc.fill_(wp.inf)
      wp.capture_launch(capture.graph)

    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(qpos[w], mjds[w].qpos, atol=1e-3, rtol=1e-3)
      np.testing.assert_allclose(qvel[w], mjds[w].qvel, atol=1e-2, rtol=1e-2)

    if nworld == 2:
      self.assertFalse(np.allclose(qpos[0], qpos[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  def test_discrete_flex_graph_capture(self):
    """Verifies that discrete integrator with flex is compatible with graph capture."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete"/>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="4 4 1" spacing="0.05 0.05 0.05"
                    radius=".005" dim="2" mass="0.5" pos="0 0 1" dof="full">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e3" poisson="0.2" damping="0.1" elastic2d="both" thickness="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )

    # Warmup
    mjw.step(m, d)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    wp.capture_launch(capture.graph)
    qpos = d.qpos.numpy()[0]
    self.assertFalse(np.isnan(qpos).any())

  @parameterized.parameters(1, 2)
  def test_discrete_contact_coupling_joint_damping(self, nworld):
    """Under discrete, contact solve and joint damper share metric solve, avoiding split error."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" integrator="discrete" solver="CG" tolerance="1e-14"/>
        <worldbody>
          <geom type="plane" size="1 1 .1" condim="1"/>
          <body pos="0 0 0.099">
            <joint name="press" type="slide" axis="0 0 1" stiffness="400" springref="-0.05" damping="300"/>
            <geom type="sphere" size="0.1" mass="1" condim="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    def ref_endpoint_cpu(integrator, h):
      mjm.opt.integrator = int(integrator)
      mjm.opt.timestep = h
      nstep = int(round(0.1 / h))
      qpos_out = np.zeros((nworld, 1), dtype=np.float32)
      qvel_out = np.zeros((nworld, 1), dtype=np.float32)
      for w in range(nworld):
        mjd_w = mujoco.MjData(mjm)
        mjd_w.qvel[0] = -0.2 if w == 0 else -0.15
        for _ in range(nstep):
          mujoco.mj_step(mjm, mjd_w)
        qpos_out[w, 0] = mjd_w.qpos[0]
        qvel_out[w, 0] = mjd_w.qvel[0]
      return qpos_out, qvel_out

    def endpoint(integrator, h):
      m.opt.integrator = integrator
      m.opt.timestep.fill_(h)
      d.qpos.zero_()
      qvel = np.full((nworld, 1), -0.2, dtype=np.float32)
      if nworld == 2:
        qvel[1, 0] = -0.15
      d.qvel.assign(qvel)
      d.qacc.fill_(wp.inf)
      nstep = int(round(0.1 / h))
      with wp.ScopedCapture() as capture:
        mjw.step(m, d)
      for _ in range(nstep):
        wp.capture_launch(capture.graph)
      return d.qpos.numpy().copy(), d.qvel.numpy().copy()

    ref_qpos, ref_qvel = ref_endpoint_cpu(IntegratorType.IMPLICITFAST, 1e-4)
    ref2_qpos, ref2_qvel = ref_endpoint_cpu(IntegratorType.DISCRETE, 1e-4)
    for w in range(nworld):
      dref = abs(float(ref2_qpos[w, 0] - ref_qpos[w, 0])) + abs(float(ref2_qvel[w, 0] - ref_qvel[w, 0]))
      self.assertLess(dref, 1e-3)

    disc_qpos, disc_qvel = endpoint(IntegratorType.DISCRETE, 0.01)
    fast_qpos, fast_qvel = endpoint(IntegratorType.IMPLICITFAST, 0.01)
    for w in range(nworld):
      dref = abs(float(ref2_qpos[w, 0] - ref_qpos[w, 0])) + abs(float(ref2_qvel[w, 0] - ref_qvel[w, 0]))
      err_disc = abs(float(disc_qpos[w, 0] - ref_qpos[w, 0])) + abs(float(disc_qvel[w, 0] - ref_qvel[w, 0]))
      err_fast = abs(float(fast_qpos[w, 0] - ref_qpos[w, 0])) + abs(float(fast_qvel[w, 0] - ref_qvel[w, 0]))
      self.assertGreater(err_fast, 5.0 * max(err_disc, dref))

    if nworld == 2:
      self.assertFalse(np.allclose(disc_qpos[0], disc_qpos[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_stiff_leg_press(self, nworld):
    """Discrete integrator settles quietly when stiff leg springs are far beyond explicit limit."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.02" integrator="discrete"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 .1"/>
          <body name="upper" pos="0 0 0.5532">
            <joint name="slide" type="slide" axis="0 0 1" stiffness="10000" springref="-0.05" damping="50"/>
            <joint name="hip" type="hinge" axis="0 -1 0" stiffness="4000" damping="12"/>
            <geom name="upper" type="capsule" size="0.04" fromto="0 0 0 0.3064 0 -0.2571"/>
            <body name="lower" pos="0.3064 0 -0.2571">
              <joint name="knee" type="hinge" axis="0 -1 0" stiffness="4000" damping="12"/>
              <geom name="lower" type="capsule" size="0.04" fromto="0 0 0 -0.3064 0 -0.2571"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    d.qpos.zero_()
    qvel = np.tile(np.array([-2.0, 0.0, 0.0], dtype=np.float32), (nworld, 1))
    if nworld == 2:
      qvel[1] = np.array([-1.5, 0.5, -0.2], dtype=np.float32)
    d.qvel.assign(qvel)
    d.qacc.fill_(wp.inf)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(20):
      wp.capture_launch(capture.graph)

    final_qpos = d.qpos.numpy()
    final_qvel = d.qvel.numpy()
    for w in range(nworld):
      self.assertFalse(np.isnan(final_qpos[w]).any())
      self.assertFalse(np.isnan(final_qvel[w]).any())
      self.assertLess(np.linalg.norm(final_qvel[w]), 1.0)

    if nworld == 2:
      self.assertFalse(np.allclose(final_qpos[0], final_qpos[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_gyro_matches_implicitfast(self, nworld):
    """Standalone free body tumbling gyroscopically matches implicitfast under discrete."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" solver="CG" tolerance="1e-14" gravity="0 0 0"/>
        <worldbody>
          <body pos="0 0 1">
            <freejoint/>
            <geom type="box" size=".3 .1 .02" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    def step_with(integrator):
      m.opt.integrator = integrator
      d.qpos.zero_()
      qvel = np.tile(np.array([0.0, 0.0, 0.0, 1.0, 6.0, 0.5], dtype=np.float32), (nworld, 1))
      if nworld == 2:
        qvel[1] = np.array([0.0, 0.0, 0.0, 1.5, -4.0, 1.0], dtype=np.float32)
      d.qvel = wp.array(qvel, dtype=float, device=d.qvel.device)
      d.qacc.fill_(wp.inf)
      mjw.step(m, d)
      return d.qvel.numpy().copy()

    v_fast = step_with(IntegratorType.IMPLICITFAST)
    v_discrete = step_with(IntegratorType.DISCRETE)

    np.testing.assert_allclose(v_discrete, v_fast, atol=2e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(v_discrete[0], v_discrete[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_gyro_with_unrelated_contacts(self, nworld):
    """Tumbling free body is unaffected by unrelated contacts elsewhere in the scene."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" solver="CG" tolerance="1e-14" gravity="0 0 0"/>
        <worldbody>
          <geom type="plane" size="2 2 .1"/>
          <body pos="1 0 .049">
            <freejoint/>
            <geom type="sphere" size=".05" mass="1" condim="1"/>
          </body>
          <body pos="0 0 1">
            <freejoint/>
            <geom type="box" size=".3 .1 .02" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    def step_with(integrator):
      m.opt.integrator = integrator
      d.qpos.zero_()
      qpos = d.qpos.numpy()
      qpos[:, 2] = 0.049
      qpos[:, 9] = 1.0
      if nworld == 2:
        qpos[1, 9] = 1.2
      d.qpos = wp.array(qpos, dtype=float, device=d.qpos.device)
      qvel = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 6.0, 0.5], dtype=np.float32), (nworld, 1))
      if nworld == 2:
        qvel[1, 6:] = np.array([0.0, 0.0, 0.0, 1.5, -4.0, 1.0], dtype=np.float32)
      d.qvel = wp.array(qvel, dtype=float, device=d.qvel.device)
      d.qacc.fill_(wp.inf)
      mjw.step(m, d)
      return d.qvel.numpy().copy()

    v_fast = step_with(IntegratorType.IMPLICITFAST)
    v_discrete = step_with(IntegratorType.DISCRETE)

    # Free body (dofs 6..11) matches implicitfast tightly
    np.testing.assert_allclose(v_discrete[:, 6:], v_fast[:, 6:], atol=2e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(v_discrete[0], v_discrete[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_actuator_kv_matches_implicitfast(self, nworld):
    """Velocity-gain actuator with no stiffness: discrete matches implicitfast."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" solver="CG" tolerance="1e-14"/>
        <worldbody>
          <body pos="0 0 1">
            <joint name="hinge" type="hinge" axis="0 1 0" damping="1"/>
            <geom type="capsule" size=".02" fromto="0 0 0 .5 0 0" mass="1"/>
          </body>
        </worldbody>
        <actuator><velocity joint="hinge" kv="20"/></actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    def step_with(integrator):
      m.opt.integrator = integrator
      d.qpos.zero_()
      qvel = np.full((nworld, 1), 2.0, dtype=np.float32)
      ctrl = np.full((nworld, 1), 0.7, dtype=np.float32)
      if nworld == 2:
        qvel[1, 0] = 3.5
        ctrl[1, 0] = -0.4
      d.qvel = wp.array(qvel, dtype=float, device=d.qvel.device)
      d.ctrl = wp.array(ctrl, dtype=float, device=d.ctrl.device)
      d.qacc.fill_(wp.inf)
      mjw.step(m, d)
      return d.qvel.numpy().copy()

    v_fast = step_with(IntegratorType.IMPLICITFAST)
    v_discrete = step_with(IntegratorType.DISCRETE)
    np.testing.assert_allclose(v_discrete, v_fast, atol=2e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(v_discrete[0], v_discrete[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_wrong_sign_gain_clamped(self, nworld):
    """Destabilizing wrong-sign position gain is clamped out of the metric."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" solver="CG" tolerance="1e-14"/>
        <worldbody>
          <body pos="0 0 1">
            <joint name="hinge" type="hinge" axis="0 1 0" damping="2"/>
            <geom type="capsule" size=".02" fromto="0 0 0 .5 0 0" mass="1"/>
          </body>
        </worldbody>
        <actuator><general joint="hinge" gaintype="fixed" gainprm="1" biastype="affine" biasprm="0 50 0"/></actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    def step_with(integrator):
      m.opt.integrator = integrator
      qpos = np.full((nworld, 1), 0.3, dtype=np.float32)
      qvel = np.full((nworld, 1), -1.0, dtype=np.float32)
      if nworld == 2:
        qpos[1, 0] = 0.5
        qvel[1, 0] = 1.2
      d.qpos = wp.array(qpos, dtype=float, device=d.qpos.device)
      d.qvel = wp.array(qvel, dtype=float, device=d.qvel.device)
      d.qacc.fill_(wp.inf)
      mjw.step(m, d)
      return d.qvel.numpy().copy()

    v_fast = step_with(IntegratorType.IMPLICITFAST)
    v_discrete = step_with(IntegratorType.DISCRETE)
    np.testing.assert_allclose(v_discrete, v_fast, atol=2e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(v_discrete[0], v_discrete[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_matches_implicit_damping_only(self, nworld):
    """With damping only, Euler, implicitfast, and discrete compute the same velocity update."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" solver="CG" tolerance="1e-14"/>
        <worldbody>
          <body pos="0 0 1">
            <joint name="hinge" type="hinge" axis="0 1 0" damping="3"/>
            <geom type="capsule" size=".02" fromto="0 0 0 .5 0 0" mass="1"/>
            <body pos=".5 0 0">
              <joint name="ball" type="ball" damping="1.5"/>
              <geom type="capsule" size=".02" fromto="0 0 0 .3 0 0" mass=".5"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    def step_with(integrator):
      m.opt.integrator = integrator
      d.qpos.zero_()
      qvel = np.tile(np.array([2.0, 0.5, -0.3, 0.7], dtype=np.float32), (nworld, 1))
      if nworld == 2:
        qvel[1] = np.array([1.2, -0.4, 0.6, -1.0], dtype=np.float32)
      d.qvel = wp.array(qvel, dtype=float, device=d.qvel.device)
      d.qacc.fill_(wp.inf)
      mjw.step(m, d)
      return d.qvel.numpy().copy()

    v_euler = step_with(IntegratorType.EULER)
    v_fast = step_with(IntegratorType.IMPLICITFAST)
    v_discrete = step_with(IntegratorType.DISCRETE)

    np.testing.assert_allclose(v_discrete, v_euler, atol=1e-5)
    np.testing.assert_allclose(v_discrete, v_fast, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(v_discrete[0], v_discrete[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_stiff_spring_stable(self, nworld):
    """Discrete integrator is stable with stiff spring and dissipates toward reference."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" integrator="discrete" solver="CG" gravity="0 0 0"/>
        <worldbody>
          <body pos="0 0 1">
            <joint name="hinge" type="hinge" axis="0 1 0" stiffness="1e5"/>
            <geom type="capsule" size=".02" fromto="0 0 0 .5 0 0" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qpos = np.full((nworld, 1), 0.5, dtype=np.float32)
    if nworld == 2:
      qpos[1, 0] = 0.8
    d.qpos.assign(qpos)
    d.qvel.zero_()
    d.qacc.fill_(wp.inf)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for step in range(20):
      wp.capture_launch(capture.graph)
      if step == 1 and nworld == 2:
        qpos_step1 = d.qpos.numpy()
        self.assertFalse(np.allclose(qpos_step1[0], qpos_step1[1]))

    final_qpos = d.qpos.numpy()
    final_qvel = d.qvel.numpy()
    for w in range(nworld):
      self.assertLess(abs(float(final_qpos[w, 0])), 0.05)
      self.assertLess(abs(float(final_qvel[w, 0])), 10.0)
      self.assertFalse(np.isnan(final_qpos[w, 0]))

  @parameterized.parameters(1, 2)
  def test_discrete_qacc_is_step_map(self, nworld):
    """Under discrete integrator, stepping advances velocity by exactly h * qacc."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .049">
            <freejoint/>
            <geom type="sphere" size=".05" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] += 0.05
      d.qpos.assign(qpos)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    h = float(m.opt.timestep.numpy()[0])
    for _ in range(10):
      qvel_before = d.qvel.numpy().copy()
      d.qacc.fill_(wp.inf)
      wp.capture_launch(capture.graph)
      qvel_after = d.qvel.numpy()
      qacc = d.qacc.numpy()
      np.testing.assert_allclose(qvel_after, qvel_before + h * qacc, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_fluid_metric(self, nworld):
    """Discrete integrator with fluid drag verifies efm_fluid and solver consistency."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" integrator="discrete" solver="CG" tolerance="1e-14" iterations="1000"
                density="1.2" viscosity="0.02"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 0.049">
            <joint name="slidex" type="slide" axis="1 0 0"/>
            <joint name="slidez" type="slide" axis="0 0 1" stiffness="500" damping="2" springref="-0.1"/>
            <geom type="sphere" size="0.05" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qvel = np.zeros((nworld, m.nv), dtype=np.float32)
    qvel[:, 0] = 0.5
    mjds = [mjd]
    if nworld == 2:
      qvel[1, 0] = 0.8
      mjd1 = mujoco.MjData(mjm)
      mjd1.qvel[:] = qvel[1]
      mjds.append(mjd1)
    d.qvel = wp.array(qvel, dtype=float, device=d.qvel.device)
    mjd.qvel[:] = qvel[0]

    # Pre-fill tested arrays
    d.efm_fluid.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    # Run forward in MuJoCo Warp
    mjw.forward(m, d)

    self.assertGreater(int(d.nacon.numpy()[0]), 0)
    efm_fluid = d.efm_fluid.numpy()
    self.assertGreater(np.linalg.norm(efm_fluid[0]), 0.0)

    # Run forward in MuJoCo C and verify per-world parity
    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      if mjds[w].efm_fluid is not None:
        np.testing.assert_allclose(efm_fluid[w], mjds[w].efm_fluid, atol=1e-5, rtol=1e-4)
      np.testing.assert_allclose(d.qacc.numpy()[w], mjds[w].qacc, atol=0.05, rtol=0.005)

    if nworld == 2:
      self.assertFalse(np.allclose(efm_fluid[0], efm_fluid[1]))

  def test_discrete_fluid_metric_slender_ellipsoid(self):
    """Discrete metric keeps the dissipative part of the ellipsoid drag derivative.

    The symmetrized drag derivative of a slender ellipsoid at a small angle of
    attack is indefinite; efm_fluid holds its projection, as in MuJoCo C.
    """
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" density="1000"/>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="ellipsoid" size="0.5 0.05 0.05" pos="0.2 0 0" fluidshape="ellipsoid"/>
          </body>
        </worldbody>
      </mujoco>
      """,
    )
    qvel = np.array([[-1.0, 0.006, 0.018, 0.0, 0.0, 0.0]], dtype=np.float32)
    d.qvel = wp.array(qvel, dtype=float, device=d.qvel.device)
    mjd.qvel[:] = qvel[0]

    d.efm_fluid.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)

    efm_fluid = d.efm_fluid.numpy()[0]
    self.assertTrue(np.all(np.isfinite(efm_fluid)))
    self.assertGreater(np.linalg.norm(efm_fluid), 0.0)
    mujoco.mj_forward(mjm, mjd)
    np.testing.assert_allclose(efm_fluid, mjd.efm_fluid, atol=1e-4, rtol=1e-3)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, atol=1e-3, rtol=1e-3)

  def test_discrete_flex_negative_damping(self):
    """Negative flex damping is clamped in the discrete metric, as in MuJoCo C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <flexcomp name="rod" type="grid" count="8 1 1" spacing="0.05 0.05 0.05" radius="0.01" dim="1" mass="0.1">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e7" damping="-0.01"/>
            <pin id="0 1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=0.1,
    )

    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    self.assertTrue(np.all(np.isfinite(d.qacc.numpy()[0])))

    mujoco.mj_forward(mjm, mjd)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, atol=0.1, rtol=0.005)

  @parameterized.parameters(1, 2)
  def test_discrete_free_gyro_weak_constraint(self, nworld):
    """Verifies discrete free-body gyro solve skips bodies touched by weak constraints."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.01">
          <flag gravity="disable"/>
        </option>
        <worldbody>
          <body name="b0" pos="0 0 0.5">
            <freejoint/>
            <geom type="box" size="0.1 0.2 0.3" mass="1.0"/>
          </body>
        </worldbody>
        <equality>
          <weld body1="b0" solref="1000 1" solimp="1e-8 1e-8 0.0001"/>
        </equality>
        <keyframe>
          <key qpos="1e-8 0 0.5 1 0 0 0" qvel="0 0 0 1e-3 1e-3 1e-3"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
    )
    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1, 3:] = [2e-3, -1e-3, 1.5e-3]
      d.qvel = wp.array(qvel_np, dtype=float)

    d.qacc.fill_(wp.inf)
    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)

    self.assertGreater(mjd.nefc, 0)
    self.assertGreater(np.max(np.abs(mjd.qfrc_constraint)), 0.0)
    self.assertLess(np.max(np.abs(mjd.qfrc_constraint)), 1e-4)
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  def test_snh_requires_discrete_integrator(self):
    """Verifies that 3D SNH flex requires integrator='discrete' in put_model and forward/step."""
    spec = mujoco.MjSpec.from_string(
      """
      <mujoco>
        <option integrator="discrete" timestep="0.005" gravity="0 0 0"/>
        <worldbody>
          <flexcomp name="tet" type="direct" dim="3" mass="1"
                    point="0 0 0  1 0 0  0 1 0  0 0 1" element="0 1 2 3">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="1000" poisson="0.3" damping="0.1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )
    spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd)

    # Succeeds under DISCRETE
    mjw.forward(m, d)
    mjw.step(m, d)

    non_discrete = (
      IntegratorType.EULER,
      IntegratorType.RK4,
      IntegratorType.IMPLICIT,
      IntegratorType.IMPLICITFAST,
    )
    for integrator in non_discrete:
      mjm.opt.integrator = int(integrator)
      with self.assertRaisesRegex(ValueError, "stable Neo-Hookean elasticity requires integrator='discrete'"):
        mjw.put_model(mjm)

      m.opt.integrator = int(integrator)
      with self.assertRaisesRegex(ValueError, "stable Neo-Hookean elasticity requires integrator='discrete'"):
        mjw.forward(m, d)
      with self.assertRaisesRegex(ValueError, "stable Neo-Hookean elasticity requires integrator='discrete'"):
        mjw.step(m, d)
      with self.assertRaisesRegex(ValueError, "stable Neo-Hookean elasticity requires integrator='discrete'"):
        mjw.step1(m, d)

    # 3D StVK (elastic3d=0) succeeds under explicit integrators (EULER and RK4)
    for integrator in (IntegratorType.EULER, IntegratorType.RK4):
      _, _, m_stvk, d_stvk = test_data.fixture(
        xml="""
        <mujoco>
          <option timestep="0.005" gravity="0 0 0"/>
          <worldbody>
            <flexcomp name="tet" type="direct" dim="3" mass="1"
                      point="0 0 0  1 0 0  0 1 0  0 0 1" element="0 1 2 3">
              <contact contype="0" conaffinity="0" selfcollide="none"/>
              <elasticity young="1000" poisson="0.3" damping="0.1"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        overrides={"opt.integrator": integrator},
      )
      mjw.forward(m_stvk, d_stvk)

  @parameterized.parameters(1, 2)
  def test_discrete_snh_graph_capture(self, nworld):
    """Verifies that discrete integrator with 3D SNH flex is compatible with graph capture."""
    spec = mujoco.MjSpec.from_string(
      """
      <mujoco>
        <option solver="CG" integrator="discrete" timestep="0.005"/>
        <worldbody>
          <flexcomp name="tet" type="direct" dim="3" mass="1"
                    point="0 0 0  1 0 0  0 1 0  0 0 1" element="0 1 2 3">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="1000" poisson="0.3" damping="0.1"/>
            <pin id="0 1 2"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )
    spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] = -0.05
      d.qpos.assign(qpos)

    # Warmup
    mjw.step(m, d)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    wp.capture_launch(capture.graph)
    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    self.assertTrue(np.all(np.isfinite(qpos)))
    self.assertTrue(np.all(np.isfinite(qvel)))
    if nworld == 2:
      self.assertFalse(np.allclose(qpos[0], qpos[1]))


class ActuatorDampingTest(parameterized.TestCase):
  """Ports of MuJoCo C ActuatorDampingTest (engine_forward_test.cc)."""

  @parameterized.named_parameters(
    ("joint_damping", '<motor joint="jnt" gear="2" damping="3"/>', 'damping="12"', ""),
    ("tendon_damping", '<motor tendon="ten" gear="2" damping="3"/>', "", 'damping="12"'),
    ("armature", '<motor joint="jnt" gear="3" armature="0.5"/>', 'armature="4.5"', ""),
    (
      "multiple_damping",
      '<motor joint="jnt" gear="3" damping="2"/><motor joint="jnt" gear="4" damping="1"/>',
      'damping="34"',
      "",
    ),
  )
  def test_equivalent_model(self, actuator_spec, joint_spec, tendon_spec):
    """Tests actuator damping and armature match the equivalent joint or tendon model."""
    results = []
    for joint, tendon, actuator in (("", "", actuator_spec), (joint_spec, tendon_spec, "")):
      _, mjd, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <worldbody>
            <body>
              <joint name="jnt" type="slide" axis="0 0 1" {joint}/>
              <geom size="1"/>
            </body>
          </worldbody>
          <tendon>
            <fixed name="ten" {tendon}>
              <joint joint="jnt" coef="1"/>
            </fixed>
          </tendon>
          <actuator>
            {actuator}
          </actuator>
          <keyframe>
            <key qvel="1"/>
          </keyframe>
        </mujoco>
        """,
        keyframe=0,
      )
      d.qfrc_passive.fill_(wp.inf)
      d.qacc.fill_(wp.inf)
      mjw.forward(m, d)
      qfrc_passive = d.qfrc_passive.numpy()[0]
      qacc = d.qacc.numpy()[0]
      _assert_eq(qfrc_passive, mjd.qfrc_passive, "qfrc_passive")
      _assert_eq(qacc, mjd.qacc, "qacc")
      results.append((qfrc_passive, qacc))
    _assert_eq(results[0][0], results[1][0], "qfrc_passive")
    _assert_eq(results[0][1], results[1][1], "qacc")

  @parameterized.product(
    case=(
      ('<motor joint="jnt" gear="2" damping="5"/>', 'damping="20"'),
      ('<motor joint="jnt" gear="3" armature="2"/>', 'armature="18"'),
    ),
    integrator=(
      IntegratorType.EULER,
      IntegratorType.RK4,
      IntegratorType.IMPLICIT,
      IntegratorType.IMPLICITFAST,
      IntegratorType.DISCRETE,
    ),
  )
  def test_simulation_equivalence(self, case, integrator):
    """Tests actuator damping and armature match the equivalent joint model over time."""
    actuator_spec, joint_spec = case
    results = []
    for joint, actuator in (("", actuator_spec), (joint_spec, "")):
      mjm, mjd, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <option gravity="0 0 -10"/>
          <worldbody>
            <body>
              <joint name="jnt" type="slide" axis="0 0 1" {joint}/>
              <geom size="1"/>
            </body>
          </worldbody>
          <actuator>
            {actuator}
          </actuator>
          <keyframe>
            <key qvel="1"/>
          </keyframe>
        </mujoco>
        """,
        keyframe=0,
        overrides={"opt.integrator": integrator},
      )
      for _ in range(20):
        mujoco.mj_step(mjm, mjd)
        mjw.step(m, d)
      results.append((d.qpos.numpy()[0], d.qvel.numpy()[0]))
      _assert_eq(results[-1][0], mjd.qpos, "qpos")
      _assert_eq(results[-1][1], mjd.qvel, "qvel")
    _assert_eq(results[0][0], results[1][0], "qpos")
    _assert_eq(results[0][1], results[1][1], "qvel")

  def test_damping_vs_kv_gear_scaling(self):
    """Tests actuator damping and kv produce the same gear-scaled damping force."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" integrator="implicitfast"/>
        <worldbody>
          <body name="kv_body">
            <joint name="jnt_kv" type="slide" axis="1 0 0"/>
            <geom size="1"/>
          </body>
          <body name="damp_body" pos="5 0 0">
            <joint name="jnt_damp" type="slide" axis="1 0 0"/>
            <geom size="1"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="jnt_kv" kp="0" kv="5" gear="3"/>
          <position joint="jnt_damp" kp="0" damping="5" gear="3"/>
        </actuator>
        <keyframe>
          <key qvel="1 1"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    d.qfrc_actuator.fill_(wp.inf)
    d.qfrc_passive.fill_(wp.inf)
    mjw.forward(m, d)

    # kv force arrives via qfrc_actuator, damping via qfrc_passive: -5 * 3^2 * 1 = -45
    qfrc_actuator = d.qfrc_actuator.numpy()[0]
    qfrc_passive = d.qfrc_passive.numpy()[0]
    _assert_eq(qfrc_actuator, mjd.qfrc_actuator, "qfrc_actuator")
    _assert_eq(qfrc_passive, mjd.qfrc_passive, "qfrc_passive")
    _assert_eq(qfrc_actuator[0], qfrc_passive[1], "kv vs damping")
    _assert_eq(qfrc_passive[1], -45.0, "qfrc_passive")

    # simulate and check trajectory equivalence
    for _ in range(20):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)
    qpos, qvel = d.qpos.numpy()[0], d.qvel.numpy()[0]
    _assert_eq(qpos, mjd.qpos, "qpos")
    _assert_eq(qvel, mjd.qvel, "qvel")
    _assert_eq(qpos[0], qpos[1], "qpos kv vs damping")
    _assert_eq(qvel[0], qvel[1], "qvel kv vs damping")

  @parameterized.product(integrator=(IntegratorType.EULER, IntegratorType.IMPLICIT, IntegratorType.IMPLICITFAST), nworld=(1, 2))
  def test_free_ball_joint(self, integrator, nworld):
    """Tests actuator damping and armature on free and ball joints."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <body>
            <freejoint name="free"/>
            <geom type="box" size=".1 .2 .3"/>
          </body>
          <body pos="1 0 0">
            <joint name="ball" type="ball"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="free" gear="2 0 0 0 0 0" damping=".5 .1 .05" armature=".3"/>
          <motor joint="ball" gear="1.5 0 0" damping=".4 0 .1" armature=".2"/>
        </actuator>
        <keyframe>
          <key qvel="1 -.5 .3 2 -1 .5 .4 -.3 .2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      overrides={"opt.integrator": integrator},
      batch_sizes={"actuator_damping": nworld, "actuator_armature": nworld},
    )
    damping = np.tile(mjm.actuator_damping, (nworld, 1))
    armature = np.tile(mjm.actuator_armature, (nworld, 1))
    if nworld == 2:
      damping[1] *= 2.0
      armature[1] *= 3.0
    m.actuator_damping.assign(damping)
    m.actuator_armature.assign(armature)

    for _ in range(10):
      mjw.step(m, d)
    qpos, qvel = d.qpos.numpy(), d.qvel.numpy()

    for world in range(nworld):
      mjm.actuator_damping[:] = damping[world]
      mjm.actuator_armature[:] = armature[world]
      mujoco.mj_setConst(mjm, mjd)  # dof_M0 of simple bodies includes actuator armature
      mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
      for _ in range(10):
        mujoco.mj_step(mjm, mjd)
      _assert_eq(qpos[world], mjd.qpos, f"qpos_world_{world}")
      _assert_eq(qvel[world], mjd.qvel, f"qvel_world_{world}")
    if nworld == 2:
      self.assertFalse(np.allclose(qvel[0], qvel[1]))

  @parameterized.parameters(1, 2)
  def test_overflow_badqacc(self, nworld):
    """Tests that numerical acceleration instability sets OverflowType.BADQACC."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.002" integrator="Euler"/>
        <worldbody>
          <body>
            <joint name="j" axis="0 1 0"/>
            <geom type="cylinder" size="0.06 0.02" density="900" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <actuator>
          <velocity joint="j" kv="2"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    qvel = np.zeros((nworld, m.nv), dtype=float)
    qvel[0, 0] = 1.0
    d.qvel.assign(qvel)
    d.overflow.zero_()

    # suppress print warning on second pass while still recording OverflowType.BADQACC
    for _ in range(15):
      mjw.step(m, d)

    overflow = d.overflow.numpy()
    self.assertTrue(bool(overflow[0] & OverflowType.BADQACC))
    if nworld == 2:
      self.assertFalse(bool(overflow[1] & OverflowType.BADQACC))

    # reset unstable worlds and verify warning-suppressed detection
    mjw.reset_data(m, d, reset=wp.array((overflow & int(OverflowType.BADQACC)) != 0, dtype=bool))
    self.assertEqual(d.overflow.numpy()[0], 0)

    m.opt.warn_overflow &= ~OverflowType.BADQACC
    d.qvel.assign(qvel)
    for _ in range(15):
      mjw.step(m, d)

    overflow = d.overflow.numpy()
    self.assertTrue(bool(overflow[0] & OverflowType.BADQACC))
    if nworld == 2:
      self.assertFalse(bool(overflow[1] & OverflowType.BADQACC))

  @parameterized.product(
    case=(
      ("Euler", 'damping="100"', 100.0, True),
      ("RK4", 'damping="100"', 100.0, True),
      ("implicit", 'damping="100"', 100.0, True),
      ("implicitfast", 'damping="100"', 100.0, True),
      ("RK4", 'stiffness="100"', 1.0, False),
    ),
    nworld=(1, 2),
  )
  def test_overflow_badqacc_preintegration(self, case, nworld):
    """Tests that OverflowType.BADQACC checks pre-integration d.qacc, matching MuJoCo C."""
    integrator, joint_attr, qvel0, expect_badqacc = case
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.002" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint name="j" type="hinge" axis="0 1 0" {joint_attr}/>
            <geom type="sphere" size="0.001" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjd.qvel[0] = qvel0
    mujoco.mj_step(mjm, mjd)
    if expect_badqacc:
      self.assertGreater(mjd.warning[mujoco.mjtWarning.mjWARN_BADQACC].number, 0)
    else:
      self.assertEqual(mjd.warning[mujoco.mjtWarning.mjWARN_BADQACC].number, 0)

    qvel = np.zeros((nworld, m.nv), dtype=float)
    qvel[0, 0] = qvel0
    d.qvel.assign(qvel)
    d.overflow.zero_()
    m.opt.warn_overflow &= ~OverflowType.BADQACC

    mjw.step(m, d)

    overflow = d.overflow.numpy()
    if expect_badqacc:
      self.assertTrue(bool(overflow[0] & OverflowType.BADQACC))
    else:
      # RK-weighted qacc exceeds MJ_MAXVAL from later stages, but t0 d.qacc is finite
      self.assertGreater(abs(d.qacc.numpy()[0, 0]), MJ_MAXVAL)
      self.assertFalse(bool(overflow[0] & OverflowType.BADQACC))
    if nworld == 2:
      self.assertFalse(bool(overflow[1] & OverflowType.BADQACC))


class PIDTest(parameterized.TestCase):
  """Tests for <pid> actuator dynamics and gain."""

  @parameterized.parameters(1, 2)
  def test_pid_matches_position_servo(self, nworld):
    """<pid kp dampratio/> with vref=0 matches <position kp dampratio/> across worlds."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="j0" type="slide" axis="1 0 0"/>
            <geom size="0.1"/>
          </body>
          <body pos="0 1 0">
            <joint name="j1" type="slide" axis="1 0 0"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="j0" kp="10" dampratio="1"/>
          <pid joint="j1" kp="10" dampratio="1"/>
        </actuator>
        <keyframe>
          <key qpos="0.2 0.2" qvel="-0.3 -0.3" ctrl="0.5 0.5 0.0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
    )
    self.assertEqual(m.actuator_gaintype.numpy()[1], GainType.PID)
    self.assertEqual(m.actuator_dyntype.numpy()[1], DynType.NONE)
    self.assertEqual(m.actuator_ctrladr.numpy()[1], 1)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mujoco.mj_resetDataKeyframe(mjm, mjd1, 0)
      ctrl = d.ctrl.numpy()
      ctrl[1] = [-0.4, -0.4, 0.0]
      d.ctrl.assign(ctrl)
      mjd1.ctrl[:] = ctrl[1]
      mjds.append(mjd1)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(20):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
      wp.capture_launch(capture.graph)

    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    force = d.actuator_force.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(qpos[w], mjds[w].qpos, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(qvel[w], mjds[w].qvel, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(force[w], mjds[w].actuator_force, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(qpos[w, 0], qpos[w, 1], rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(qpos[0], qpos[1]))

  @parameterized.parameters(0, DisableBit.CLAMPCTRL)
  def test_pid_input_subsets_and_ranges(self, disableflags):
    """Tests [pos, vel, ff] input subsets, per-input ranges, forcerange, and tendon actfrcrange."""
    _, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <site name="s0"/>
          <body pos="0.3 0 0">
            <joint name="j0" type="slide" axis="1 0 0"/>
            <joint name="j1" type="slide" axis="0 1 0"/>
            <geom size="0.1"/>
            <site name="s1" pos="0.1 0 0"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="t0" actuatorfrcrange="-2 2">
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
        </tendon>
        <actuator>
          <pid joint="j0" input="pos" kp="10" kv="3" posrange="-0.5 0.5"/>
          <pid joint="j0" input="vel" kp="10" kv="3" velrange="-0.4 0.4"/>
          <pid joint="j0" input="ff" kp="10" kv="3" ffrange="-1.5 1.5"/>
          <pid joint="j0" input="pos vel" kp="10" kv="3" posrange="-0.5 0.5" velrange="-0.4 0.4"/>
          <pid joint="j1" input="pos ff" kp="8" kv="2" posrange="-0.6 0.6" ffrange="-1.2 1.2"/>
          <pid joint="j1" input="vel ff" kp="8" kv="2" velrange="-0.3 0.3" ffrange="-1.2 1.2" forcerange="-3 3"/>
          <pid tendon="t0" input="pos vel ff" kp="6" kv="1.5" posrange="-0.5 0.5" velrange="-0.4 0.4" ffrange="-1 1"/>
        </actuator>
        <keyframe>
          <key qpos="0.15 -0.25" qvel="0.4 -0.35"
               ctrl="1.2 -0.9 2.5 -1.1 0.8 0.9 -2.0 -0.7 2.2 0.8 -0.9 1.7"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.disableflags": disableflags},
    )

    for arr in (d.actuator_force, d.qfrc_actuator):
      arr.fill_(wp.inf)
    mjw.fwd_actuation(m, d)

    np.testing.assert_allclose(d.actuator_force.numpy()[0], mjd.actuator_force, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d.qfrc_actuator.numpy()[0], mjd.qfrc_actuator, rtol=1e-5, atol=1e-5)

  @parameterized.product(
    integrator=(IntegratorType.EULER, IntegratorType.IMPLICITFAST, IntegratorType.RK4, IntegratorType.DISCRETE),
    actearly=(False, True),
    nworld=(1, 2),
  )
  def test_pid_dynamics(self, integrator, actearly, nworld):
    """Tests slew-only, integral with imax anti-windup, combined [slew, integral], and actrange."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="j0" type="slide" axis="1 0 0"/>
            <joint name="j1" type="slide" axis="0 1 0"/>
            <joint name="j2" type="slide"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="j0" dyntype="filter" dynprm="0.05"/>
          <pid joint="j0" kp="20" kv="4" slewmax="2.0"/>
          <pid joint="j1" kp="15" kv="3" ki="50" imax="0.02"/>
          <general joint="j2" input="pos vel" dyntype="pid" gaintype="pid" biastype="affine"
                   gainprm="30" biasprm="0 -12 -2" dynprm="0.05 1.5"
                   actlimited="true" actrange="-0.03 0.03"/>
        </actuator>
        <keyframe>
          <key qpos="0.05 -0.05 0.02" qvel="0.1 -0.1 0.05"
               act="0.1 0.0 0.02 0.0 0.01"
               ctrl="0.3 0.8 -0.2 0.6 0.1 -0.5 0.2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      overrides={
        "opt.integrator": integrator,
        "actuator_actearly": np.array([False, actearly, actearly, actearly], dtype=bool),
      },
    )
    self.assertEqual(m.actuator_dyntype.numpy()[1], DynType.PID)
    self.assertEqual(m.actuator_actadr.numpy()[1], 1)
    self.assertEqual(m.actuator_actnum.numpy()[3], 2)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mujoco.mj_resetDataKeyframe(mjm, mjd1, 0)
      ctrl = d.ctrl.numpy()
      ctrl[1] = [-0.2, -0.7, 0.3, -0.5, -0.1, 0.4, -0.2]
      d.ctrl.assign(ctrl)
      mjd1.ctrl[:] = ctrl[1]
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)

    for arr in (d.act_dot, d.actuator_force, d.qfrc_actuator):
      arr.fill_(wp.inf)
    mjw.fwd_actuation(m, d)

    act_dot = d.act_dot.numpy()
    force = d.actuator_force.numpy()
    for w in range(nworld):
      mujoco.mj_fwdActuation(mjm, mjds[w])
      np.testing.assert_allclose(act_dot[w], mjds[w].act_dot, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(force[w], mjds[w].actuator_force, rtol=1e-5, atol=1e-5)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(15):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
      wp.capture_launch(capture.graph)

    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    act = d.act.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(qpos[w], mjds[w].qpos, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(qvel[w], mjds[w].qvel, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(act[w], mjds[w].act, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(act[0], act[1]))

  def test_pid_rotational_wrapping(self):
    """Tests ball-joint and site/refsite wrapping for stateless, input='vel', slew, and ki."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <site name="s0"/>
          <body>
            <joint name="ball" type="ball"/>
            <geom size="0.1"/>
            <site name="s1"/>
          </body>
        </worldbody>
        <actuator>
          <pid joint="ball" gear="1.5 0 0" kp="20" kv="2" ki="5" slewmax="4"/>
          <pid joint="ball" gear="0 1 0" input="vel" kp="15" kv="2"/>
          <pid site="s1" refsite="s0" gear="0 0 0 0 0 1.2" kp="10" kv="1" ki="3"/>
        </actuator>
        <keyframe>
          <key qpos="{np.cos(1.4)} {np.sin(1.4)} 0 0"
               act="4.2 0.05 -0.02"
               ctrl="-4.1 0.3 0.2 -3.8 -0.1"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    for arr in (d.act_dot, d.actuator_force, d.qfrc_actuator):
      arr.fill_(wp.inf)
    mjw.fwd_actuation(m, d)

    np.testing.assert_allclose(d.act_dot.numpy()[0], mjd.act_dot, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(d.actuator_force.numpy()[0], mjd.actuator_force, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(d.qfrc_actuator.numpy()[0], mjd.qfrc_actuator, rtol=1e-4, atol=1e-4)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(10):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    np.testing.assert_allclose(d.qpos.numpy()[0], mjd.qpos, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(d.act.numpy()[0], mjd.act, rtol=1e-4, atol=1e-4)

  def test_pid_batched_params(self):
    """Tests per-world batched gainprm, biasprm, dynprm, and ctrlrange on <pid>."""
    # Note: mj_compile freezes actuator_actnum and actuator_dyntype from compile-time
    # slewmax > 0 and ki > 0, so new state slots cannot be enabled (0 -> positive)
    # post-compile, whereas scaling or zeroing allocated slots per world is supported.
    nworld = 4
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="j0" type="slide" axis="1 0 0"/>
            <geom size="0.1"/>
          </body>
          <body>
            <joint name="j1" type="slide" axis="1 0 0"/>
            <geom size="0.1"/>
          </body>
          <body>
            <joint name="j2" type="slide" axis="1 0 0"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
        <actuator>
          <pid joint="j0" input="pos vel ff" kp="10" kv="2" ki="5" imax="0.5" slewmax="3"
               posrange="-1 1" velrange="-1 1" ffrange="-1 1"/>
          <pid joint="j1" input="pos" kp="8" slewmax="2"/>
          <general joint="j2" dyntype="integrator" gaintype="fixed" gainprm="4"/>
        </actuator>
        <keyframe>
          <key qpos="0.1 -0.1 0.0" qvel="-0.2 0.1 0.0" act="0.0 0.05 0.1 0.25"
               ctrl="0.8 1.5 -1.5 0.5 1.2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      batch_sizes={
        "actuator_gainprm": nworld,
        "actuator_biasprm": nworld,
        "actuator_dynprm": nworld,
        "actuator_ctrlrange": nworld,
      },
    )

    gainprm = m.actuator_gainprm.numpy()
    biasprm = m.actuator_biasprm.numpy()
    dynprm = m.actuator_dynprm.numpy()
    ctrlrange = m.actuator_ctrlrange.numpy()

    # World 1: scaled positive gains, slewmax, and ctrlrange
    gainprm[1, 0, 0] = 12.0  # ki
    biasprm[1, 0, 1] = -25.0  # -kp
    biasprm[1, 0, 2] = -6.0  # -kv
    dynprm[1, 0, 1] = 1.0  # slewmax
    ctrlrange[1] *= 0.5

    # World 2: ki zeroed on actnum=2 actuator -> act_dot slots [slew_dot, 0.0]
    gainprm[2, 0, 0] = 0.0

    # World 3: slewmax zeroed on actnum=2, plus nonzero ki on slew-only actnum=1 (no OOB)
    dynprm[3, 0, 1] = 0.0
    gainprm[3, 1, 0] = 7.0

    m.actuator_gainprm.assign(gainprm)
    m.actuator_biasprm.assign(biasprm)
    m.actuator_dynprm.assign(dynprm)
    m.actuator_ctrlrange.assign(ctrlrange)

    for arr in (d.act_dot, d.actuator_force, d.qfrc_actuator):
      arr.fill_(wp.inf)
    mjw.fwd_actuation(m, d)

    act_dot = d.act_dot.numpy()
    force = d.actuator_force.numpy()
    for w in range(3):
      mjm.actuator_gainprm[:] = gainprm[w]
      mjm.actuator_biasprm[:] = biasprm[w]
      mjm.actuator_dynprm[:] = dynprm[w]
      mjm.actuator_ctrlrange[:] = ctrlrange[w]
      mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(act_dot[w], mjd.act_dot, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(force[w], mjd.actuator_force, rtol=1e-5, atol=1e-5)

    # World 2: slew slot active, integral slot zeroed
    self.assertNotEqual(act_dot[2, 0], 0.0)
    self.assertEqual(act_dot[2, 1], 0.0)
    self.assertFalse(np.allclose(force[0], force[1]))
    self.assertFalse(np.allclose(force[0], force[2]))

    # World 3: slew slot zeroed, integral stays in act_last (slot 1), and neighbor slot 3 intact
    self.assertEqual(act_dot[3, 0], 0.0)
    np.testing.assert_allclose(act_dot[3, 1], 0.8 - 0.1, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(act_dot[3, 3], 1.2, rtol=1e-5, atol=1e-5)
    # Force on slew-only actuator 1 ignores unallocated ki and preserves neighbor actuator 2
    np.testing.assert_allclose(force[3, 1], force[0, 1], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(force[3, 2], 4.0 * 0.25, rtol=1e-5, atol=1e-5)


class CapstanTest(parameterized.TestCase):
  """Capstan friction in the forward pipeline."""

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.product(stage=("forward", "step2", "inverse"), nworld=(1, 2))
  def test_capstan_tref(self, stage, nworld):
    """Tests that forward, step2 and inverse set the capstan reference tension."""
    mjm, mjd0, m, d = test_data.fixture("tendon/capstan.xml", nworld=nworld, qvel_noise=0.5)
    mjds = []
    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qpos[:] = mjd0.qpos
      mjd.qvel[:] = mjd0.qvel * (1.0 if w == 0 else -0.5)
      mjd.ctrl[:] = np.linspace(-4.0, 1.0, mjm.nu) if w == 0 else np.linspace(-1.5, -0.2, mjm.nu)
      mujoco.mj_forward(mjm, mjd)
      mjds.append(mjd)
    d.qpos.assign(np.stack([mjd.qpos for mjd in mjds]).astype(np.float32))
    d.qvel.assign(np.stack([mjd.qvel for mjd in mjds]).astype(np.float32))
    d.ctrl.assign(np.stack([mjd.ctrl for mjd in mjds]).astype(np.float32))

    d.ten_tref.fill_(wp.nan)
    if stage == "forward":
      mjw.forward(m, d)
    elif stage == "step2":
      mjw.step1(m, d)
      mjw.step2(m, d)
    else:
      for mjd in mjds:
        mujoco.mj_inverse(mjm, mjd)
      mjw.forward(m, d)
      d.ten_tref.fill_(wp.nan)
      mjw.inverse(m, d)

    ten_tref = d.ten_tref.numpy()
    frictional = mjm.tendon_capnum > 0
    for w, mjd in enumerate(mjds):
      self.assertTrue(np.any(mjd.ten_tref[frictional] > 0.0))
      np.testing.assert_allclose(ten_tref[w, frictional], mjd.ten_tref[frictional], rtol=1e-3, atol=1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(ten_tref[0, frictional], ten_tref[1, frictional]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_staged_solve(self):
    """Tests that staged solve refreshes ten_tref and matches forward across distinct worlds."""
    mjm, mjd0, m, dr = test_data.fixture("tendon/capstan.xml", nworld=2, qvel_noise=0.5)
    dr.qvel.assign(np.stack([mjd0.qvel, -0.5 * mjd0.qvel]).astype(np.float32))
    dr.ctrl.assign(np.stack([np.linspace(-4.0, 1.0, mjm.nu), np.linspace(-1.5, -0.2, mjm.nu)]).astype(np.float32))
    dr.qacc_warmstart.zero_()
    d = mjw.make_data(mjm, nworld=2, njmax=dr.njmax)
    for k in ("qpos", "qvel", "ctrl", "qacc_warmstart"):
      wp.copy(getattr(d, k), getattr(dr, k))
    mjw.forward(m, dr)
    d.ten_tref.fill_(wp.nan)
    for fn in (mjw.fwd_position, mjw.fwd_velocity, mjw.fwd_actuation, mjw.fwd_acceleration, mjw.solve):
      fn(m, d)
    tr, ne, et, ef_r = dr.ten_tref.numpy(), dr.nefc.numpy(), dr.efc.type.numpy(), dr.efc.force.numpy()
    mk = (et == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_CAPSTAN)) & (np.arange(et.shape[1]) < ne[:, None])
    self.assertTrue(np.all((tr[:, mjm.tendon_capnum > 0] > 0).any(1)) and not np.allclose(tr[0], tr[1]))
    self.assertTrue(np.array_equal(d.nefc.numpy(), ne) and np.all((np.abs(ef_r) * mk > 0).any(1)))
    for a, b in ((d.ten_tref.numpy(), tr), (d.efc.force.numpy()[mk], ef_r[mk]), (d.qacc.numpy(), dr.qacc.numpy())):
      np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.parameters("tendon/capstan.xml", "tendon/wrap.xml", "humanoid/humanoid.xml")
  def test_capstan_kernels(self, path):
    """Tests that capstan kernels are launched only for models with capstan friction."""
    mjm, mjd, m, d = test_data.fixture(path)
    m.opt.run_rne_postconstraint = True

    kernels = []
    launch = wp.launch

    def record(kernel, *args, **kwargs):
      kernels.append(kernel.func.__qualname__)
      return launch(kernel, *args, **kwargs)

    with mock.patch.object(wp, "launch", record):
      mjw.forward(m, d)

    capstan = [k for k in kernels if "capstan" in k]
    if mjm.ncap:
      self.assertNotEmpty(capstan)
      kernels.clear()
      m.opt.disableflags |= int(mjw.DisableBit.CONSTRAINT)
      with mock.patch.object(wp, "launch", record):
        mjw.forward(m, d)
      self.assertEqual(sorted({k for k in kernels if "capstan" in k}), ["_capstan_tendon", "_capstan_tref.<locals>.kernel"])
    else:
      self.assertEqual(capstan, [])


# TODO(team): remove once mujoco >= 4.2.1 is required.
@absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
class ActuatorEfficiencyTest(parameterized.TestCase):
  """Tests for all-actuator asymmetric efficiency parity with MuJoCo."""

  def _prefill_outputs(self, d, *, staged=False):
    for arr in (
      d.actuator_force,
      d.qfrc_actuator,
      d.qfrc_smooth,
      d.qacc_smooth,
      d.qfrc_constraint,
      d.qacc,
      d.efc.frictionloss,
      d.efc.force,
    ):
      arr.fill_(wp.inf)
    # Staged solves reuse row metadata and reference accelerations from the earlier stages.
    if not staged:
      d.nefc.fill_(-1)
      d.efc.type.fill_(-1)
      d.efc.id.fill_(-1)
      d.efc.aref.fill_(wp.inf)

  def _assert_forward_matches(self, mjm, d, mjds, check_smooth=True, tol=1e-4):
    act_frc = d.actuator_force.numpy()
    qfrc_act = d.qfrc_actuator.numpy()
    qfrc_smooth = d.qfrc_smooth.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qfrc_con = d.qfrc_constraint.numpy()
    qacc = d.qacc.numpy()
    nefc = d.nefc.numpy()
    efc_type = d.efc.type.numpy()
    efc_id = d.efc.id.numpy()
    efc_aref = d.efc.aref.numpy()
    efc_floss = d.efc.frictionloss.numpy()
    efc_force = d.efc.force.numpy()
    for w, mjd in enumerate(mjds):
      np.testing.assert_allclose(act_frc[w], mjd.actuator_force, rtol=tol, atol=tol, err_msg=f"actuator_force[{w}]")
      np.testing.assert_allclose(qfrc_act[w], mjd.qfrc_actuator, rtol=tol, atol=tol, err_msg=f"qfrc_actuator[{w}]")
      np.testing.assert_allclose(qfrc_smooth[w], mjd.qfrc_smooth, rtol=tol, atol=tol, err_msg=f"qfrc_smooth[{w}]")
      if check_smooth:
        np.testing.assert_allclose(qacc_smooth[w], mjd.qacc_smooth, rtol=tol, atol=tol, err_msg=f"qacc_smooth[{w}]")
      np.testing.assert_allclose(qfrc_con[w], mjd.qfrc_constraint, rtol=tol, atol=tol, err_msg=f"qfrc_constraint[{w}]")
      np.testing.assert_allclose(qacc[w], mjd.qacc, rtol=tol, atol=tol, err_msg=f"qacc[{w}]")
      n = int(nefc[w])
      self.assertEqual(n, mjd.nefc)
      w_map = {(int(efc_type[w, i]), int(efc_id[w, i])): i for i in range(n)}
      c_map = {(int(mjd.efc_type[i]), int(mjd.efc_id[i])): i for i in range(n)}
      self.assertEqual(set(w_map), set(c_map))
      for k, ci in c_map.items():
        wi = w_map[k]
        np.testing.assert_allclose(efc_aref[w, wi], mjd.efc_aref[ci], rtol=tol, atol=tol, err_msg=f"aref{k}[{w}]")
        np.testing.assert_allclose(efc_floss[w, wi], mjd.efc_frictionloss[ci], rtol=tol, atol=tol, err_msg=f"floss{k}[{w}]")
        np.testing.assert_allclose(efc_force[w, wi], mjd.efc_force[ci], rtol=tol, atol=tol, err_msg=f"force{k}[{w}]")
    return qacc, qfrc_con

  @parameterized.product(
    solver=(SolverType.NEWTON, SolverType.CG),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    nworld=(1, 2),
  )
  def test_efficiency_regimes_and_solvers(self, solver, jacobian, nworld):
    """Forward, backdrive, stiction, soft-zone passivity, and zero-bound rows match C."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option iterations="200" tolerance="1e-12">
          <flag gravity="disable" contact="disable" warmstart="disable"/>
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
          <body pos="2 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j2"/>
          </body>
          <body pos="3 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j3" frictionloss="0.5"/>
          </body>
          <body pos="4 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j4"/>
          </body>
          <body pos="5 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j5"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="j0" efficiency="0.8"/>
          <motor joint="j1" efficiency="0.8 0.8333333333333334"/>
          <motor joint="j2" efficiency="0.7 0.57"/>
          <motor joint="j3" efficiency="0.6 0.333"/>
          <motor joint="j4" efficiency="0.7 0.57"/>
          <motor joint="j5" efficiency="0.7 0.5"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.solver": solver, "opt.jacobian": jacobian},
    )
    self.assertTrue(m.flg_efficiency)
    self.assertGreaterEqual(d.njmax, 6)
    m.opt.tolerance.fill_(1e-10)

    qvel_w = np.array([[2.0, -2.0, -2.0, -2.0, 0.0, 1.5], [-2.0, 2.0, 2.0, 0.0, 0.0, 0.0]], dtype=np.float32)[:nworld]
    ctrl_w = np.array([[5.0, 5.0, 5.0, 4.0, 10.0, 0.0], [-5.0, -5.0, 5.0, 4.0, -10.0, 0.0]], dtype=np.float32)[:nworld]
    qfrc_w = np.array([[0.0, 0.0, 0.0, 0.0, -10.5, 0.0], [0.0, 0.0, 0.0, -10.0, 10.5, 2.0]], dtype=np.float32)[:nworld]
    d.qvel.assign(qvel_w)
    d.ctrl.assign(ctrl_w)
    d.qfrc_applied.assign(qfrc_w)
    self._prefill_outputs(d)
    mjw.forward(m, d)

    mjds = []
    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qvel[:], mjd.ctrl[:], mjd.qfrc_applied[:] = qvel_w[w], ctrl_w[w], qfrc_w[w]
      mujoco.mj_forward(mjm, mjd)
      mjds.append(mjd)

    qacc, qfrc_con = self._assert_forward_matches(mjm, d, mjds)
    np.testing.assert_allclose(qacc[0, 0], 4.0, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(qacc[0, 1], 6.0, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(qacc[0, 2], 5.0 / 0.57, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(qacc[0, 3], 4.0 / 0.333 + 0.5, rtol=1e-4, atol=1e-4)
    self.assertLess(float(qacc[0, 4]), 0.0)
    self.assertEqual(float(qfrc_con[0, 5]), 0.0)
    if nworld == 2:
      np.testing.assert_allclose(qacc[1, 0], -4.0, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qacc[1, 2], 3.5, rtol=1e-4, atol=1e-4)
      self.assertGreater(float(qacc[1, 4]), 0.0)
      self.assertEqual(float(qfrc_con[1, 5]), 0.0)
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters(1, 2)
  def test_efficiency_transmissions_flags_and_staging(self, nworld):
    """Transmissions, stacked actuators, gear signs, actuator types, disable flags, and staging."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option iterations="200" tolerance="1e-12">
          <flag gravity="disable" contact="disable" warmstart="disable"/>
        </option>
        <worldbody>
          <body>
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j_stack"/>
          </body>
          <body pos="1 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j_slide" type="slide"/>
          </body>
          <body pos="2 0 0" euler="20 30 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j_jip"/>
          </body>
          <body pos="3 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j_t0"/>
          </body>
          <body pos="4 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j_t1"/>
          </body>
          <body pos="5 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j_gp"/>
          </body>
          <body pos="6 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j_gn"/>
          </body>
          <body pos="7 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j_g0"/>
          </body>
          <body pos="8 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j_pid"/>
          </body>
          <body pos="9 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j_dc"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t0">
            <joint joint="j_t0" coef="0.5"/>
            <joint joint="j_t1" coef="-0.8"/>
          </fixed>
        </tendon>
        <actuator>
          <motor joint="j_stack" efficiency="0.7 0.5"/>
          <motor joint="j_stack" efficiency="0.8 0.6"/>
          <position joint="j_slide" kp="20" kv="2" efficiency="0.75 0.5"/>
          <motor jointinparent="j_jip" efficiency="0.7 0.55"/>
          <motor tendon="t0" efficiency="0.65 0.45" group="1"/>
          <motor joint="j_gp" gear="4" efficiency="0.7 0.5"/>
          <motor joint="j_gn" gear="-4" efficiency="0.7 0.5"/>
          <motor joint="j_g0" gear="0" efficiency="0.7 0.5"/>
          <pid joint="j_pid" kp="10" kv="1" efficiency="0.7 0.5"/>
          <dcmotor joint="j_dc" motorconst="0.5" resistance="1" efficiency="0.7 0.5"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertEqual(int(mjm.jnt_actuatorid[0]), -2)
    m.opt.tolerance.fill_(1e-10)

    qvel_w = np.array(
      [
        [1.5, -1.0, 2.0, 1.0, -1.0, -2.0, -2.0, 1.0, -0.5, 1.0],
        [-1.5, 1.0, -2.0, -1.0, 1.0, 2.0, 2.0, -1.0, 0.5, -1.0],
      ],
      dtype=np.float32,
    )[:nworld]
    ctrl_a = np.zeros((nworld, mjm.nu), dtype=np.float32)
    ctrl_a[0, :8] = [3.0, -2.0, 0.8, 4.0, 5.0, 1.5, -1.5, 3.0]
    ctrl_a[0, 8:] = 1.2
    if nworld == 2:
      ctrl_a[1, :8] = [-2.0, 3.5, -0.6, -3.0, -4.0, -1.0, 1.0, -2.0]
      ctrl_a[1, 8:] = -0.9
    ctrl_b = -0.7 * ctrl_a

    base_flags = int(mjm.opt.disableflags)
    for extra_flag, dis_act in (
      (0, 0),
      (int(DisableBit.ACTUATION), 0),
      (int(DisableBit.FRICTIONLOSS), 0),
      (0, 1 << 1),
    ):
      mjm.opt.disableflags = base_flags | extra_flag
      m.opt.disableflags = base_flags | extra_flag
      mjm.opt.disableactuator = dis_act
      m.opt.disableactuator = dis_act
      d.qvel.assign(qvel_w)
      d.ctrl.assign(ctrl_a)
      self._prefill_outputs(d)
      mjw.forward(m, d)
      mjds = []
      for w in range(nworld):
        mjd = mujoco.MjData(mjm)
        mjd.qvel[:], mjd.ctrl[:] = qvel_w[w], ctrl_a[w]
        mujoco.mj_forward(mjm, mjd)
        mjds.append(mjd)
      qacc, qfrc_con = self._assert_forward_matches(mjm, d, mjds)
      if extra_flag == 0 and dis_act == 0:
        np.testing.assert_allclose(qacc[:, 5], qacc[:, 6], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(qfrc_con[:, 7], 0.0, atol=1e-6)
        if nworld == 2:
          self.assertFalse(np.allclose(qacc[0], qacc[1]))

    # Staged fwd_actuation + fwd_acceleration + solve is idempotent across changing ctrl.
    mjm.opt.disableflags = base_flags
    m.opt.disableflags = base_flags
    mjm.opt.disableactuator = 0
    m.opt.disableactuator = 0
    d.qvel.assign(qvel_w)
    self._prefill_outputs(d)
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    for ctrl in (ctrl_a, ctrl_b, ctrl_a):
      d.ctrl.assign(ctrl)
      self._prefill_outputs(d, staged=True)
      mjw.fwd_actuation(m, d)
      mjw.fwd_acceleration(m, d)
      mjw.solve(m, d)
    mjds = []
    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qvel[:], mjd.ctrl[:] = qvel_w[w], ctrl_a[w]
      mujoco.mj_forward(mjm, mjd)
      mjds.append(mjd)
    self._assert_forward_matches(mjm, d, mjds)

    # step1 + step2 matches step.
    d_ref = mjw.make_data(mjm, nworld=nworld, njmax=d.njmax)
    d_s = mjw.make_data(mjm, nworld=nworld, njmax=d.njmax)
    for dt in (d_ref, d_s):
      dt.qvel.assign(qvel_w)
      dt.ctrl.assign(ctrl_a)
    mjw.step(m, d_ref)
    d_s.qacc.fill_(wp.inf)
    mjw.step1(m, d_s)
    mjw.step2(m, d_s)
    np.testing.assert_allclose(d_s.qpos.numpy(), d_ref.qpos.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d_s.qvel.numpy(), d_ref.qvel.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d_s.qacc.numpy(), d_ref.qacc.numpy(), rtol=1e-5, atol=1e-5)

  @parameterized.product(
    case=(
      (IntegratorType.IMPLICIT, True),
      (IntegratorType.IMPLICITFAST, True),
      (IntegratorType.DISCRETE, True),
      (IntegratorType.DISCRETE, False),
    ),
    nworld=(1, 2),
  )
  def test_efficiency_integrators_and_stability(self, case, nworld):
    """Implicit and discrete integrators match C and stay stable for stiff kv and eta_b < 0.5."""
    integrator, run_qacc_smooth = case
    ws_flag = ' warmstart="disable"' if (integrator == IntegratorType.DISCRETE and run_qacc_smooth) else ""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.01" iterations="200" tolerance="1e-12">
          <flag gravity="disable" contact="disable"{ws_flag}/>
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
          <body pos="2 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j2"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t12" stiffness="200" damping="10">
            <joint joint="j1" coef="0.6"/>
            <joint joint="j2" coef="-0.8"/>
          </fixed>
        </tendon>
        <actuator>
          <position joint="j0" kp="100" kv="500" efficiency="0.6 0.333"/>
          <position tendon="t12" kp="80" kv="20" efficiency="0.7 0.45"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.integrator": integrator},
    )
    m.opt.run_qacc_smooth = run_qacc_smooth
    m.opt.tolerance.fill_(1e-10)
    qvel_w = np.array([[-2.0, 1.0, -0.5], [1.5, -0.8, 0.7]], dtype=np.float32)[:nworld]
    ctrl_w = np.array([[0.0, 0.5], [0.0, -0.4]], dtype=np.float32)[:nworld]
    d.qvel.assign(qvel_w)
    d.ctrl.assign(ctrl_w)
    d.qacc_warmstart.zero_()
    self._prefill_outputs(d)
    mjw.step(m, d)

    mjds = []
    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qvel[:], mjd.ctrl[:] = qvel_w[w], ctrl_w[w]
      mujoco.mj_step(mjm, mjd)
      mjds.append(mjd)
    qvel1 = d.qvel.numpy()
    for w, mjd in enumerate(mjds):
      np.testing.assert_allclose(qvel1[w], mjd.qvel, rtol=1e-4, atol=1e-4)
    is_discrete = integrator == IntegratorType.DISCRETE
    self._assert_forward_matches(mjm, d, mjds, check_smooth=run_qacc_smooth and not is_discrete, tol=2e-4)
    if run_qacc_smooth and is_discrete:
      # eff_solve PCG stops at tol_floor=1e-5 relative to ||qfrc_eff|| (~1e3 from stiff j0).
      qacc_s = d.qacc_smooth.numpy()
      for w, mjd in enumerate(mjds):
        np.testing.assert_allclose(qacc_s[w], mjd.qacc_smooth, rtol=2e-4, atol=5e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(qvel1[0], qvel1[1]))

    # Multi-step stability check under stiff backdrive damping.
    for _ in range(15):
      mjw.step(m, d)
    qvel_end = d.qvel.numpy()
    self.assertTrue(np.all(np.isfinite(qvel_end)))
    self.assertTrue(np.all(np.abs(qvel_end[:, 0]) < 1.0))

  def test_efficiency_batched_capture_and_zero_overhead(self):
    """Batched actuator_efficiency, ScopedCapture replay, and zero launches when disabled."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse" iterations="200" tolerance="1e-12">
          <flag gravity="disable" contact="disable" warmstart="disable"/>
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
          <fixed name="t0">
            <joint joint="j0" coef="0.5"/>
            <joint joint="j1" coef="-0.5"/>
          </fixed>
        </tendon>
        <actuator>
          <motor joint="j0" efficiency="0.7 0.5"/>
          <motor tendon="t0" efficiency="0.8 0.6"/>
        </actuator>
      </mujoco>
      """,
      nworld=2,
      batch_sizes={"actuator_efficiency": 2},
    )
    m.opt.tolerance.fill_(1e-10)
    self.assertGreaterEqual(d.njmax, 2)
    self.assertGreaterEqual(d.njmax_nnz, 3)

    eff_w = np.array([[[0.7, 0.5], [0.8, 0.6]], [[0.6, 0.333], [1.0, 1.0]]], dtype=np.float32)
    m.actuator_efficiency.assign(eff_w)
    qvel0 = np.array([[-2.0, 1.0], [-2.0, 1.0]], dtype=np.float32)
    ctrl0 = np.array([[4.0, 3.0], [4.0, 3.0]], dtype=np.float32)
    d.qvel.assign(qvel0)
    d.ctrl.assign(ctrl0)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    d.qpos.zero_()
    d.qvel.assign(qvel0)
    d.ctrl.assign(ctrl0)
    d.time.zero_()
    for _ in range(3):
      wp.capture_launch(capture.graph)

    qvel = d.qvel.numpy()
    qpos = d.qpos.numpy()
    for w in range(2):
      mjm.actuator_efficiency[:] = eff_w[w]
      mujoco.mj_resetData(mjm, mjd)
      mjd.qvel[:], mjd.ctrl[:] = qvel0[w], ctrl0[w]
      for _ in range(3):
        mujoco.mj_step(mjm, mjd)
      np.testing.assert_allclose(qvel[w], mjd.qvel, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qpos[w], mjd.qpos, rtol=1e-4, atol=1e-4)
    self.assertFalse(np.allclose(qvel[0], qvel[1]))

    # Default model without efficiency < 1 sets flg_efficiency=False and launches no kernels.
    _, _, m0, d0 = test_data.fixture("humanoid/humanoid.xml")
    self.assertFalse(m0.flg_efficiency)
    kernels = []
    launch = wp.launch

    def record(kernel, *args, **kwargs):
      kernels.append(kernel.func.__qualname__)
      return launch(kernel, *args, **kwargs)

    with mock.patch.object(wp, "launch", record):
      mjw.forward(m0, d0)
    self.assertEqual([k for k in kernels if "efficiency" in k], [])


if __name__ == "__main__":
  wp.init()
  absltest.main()
