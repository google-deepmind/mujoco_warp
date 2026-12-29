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

"""Tests for inverse dynamics."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import DisableBit
from mujoco_warp import IntegratorType
from mujoco_warp import test_data
from mujoco_warp._src import inverse
from mujoco_warp._src import types
from mujoco_warp._src import util_pkg


def _assert_eq(a, b, name):
  tol = 5e-3  # avoid test noise
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


_XML = """
<mujoco>
  <option timestep=".01" gravity="-1 -1 -1"/>
  <worldbody>
    <body>
      <geom type="sphere" size=".1" pos=".5 0 0"/>
      <joint name="joint1" type="hinge" axis="0 1 0" damping=".1"/>
      <body>
        <geom type="sphere" size=".2" pos="1 0 0"/>
        <joint name="joint2" type="hinge" axis="0 1 0" damping=".2"/>
      </body>
    </body>
    <body pos="0 1 0">
      <freejoint/>
      <geom type="box" size=".1 .2 .3"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="joint1"/>
  </actuator>
  <equality>
    <joint joint1="joint1" joint2="joint2"/>
  </equality>
</mujoco>
"""


class InverseTest(parameterized.TestCase):
  @parameterized.product(
    integrator=(IntegratorType.EULER, IntegratorType.IMPLICIT, IntegratorType.IMPLICITFAST),
    jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE),
    invdiscrete=(True, False),
  )
  def test_inverse(self, integrator, jacobian, invdiscrete):
    """Tests inverse dynamics."""
    mjm, mjd, m, d = test_data.fixture(
      xml=_XML,
      qvel_noise=0.01,
      ctrl_noise=0.1,
      qfrc_noise=0.1,
      xfrc_noise=0.1,
      overrides={"opt.integrator": integrator, "opt.disableflags": DisableBit.CONTACT, "opt.jacobian": jacobian},
    )

    # discrete qacc
    if invdiscrete:
      mjd.qvel[5:8] = [2.0, -3.0, 4.0]
      mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_INVDISCRETE

      # save state
      qpos = mjd.qpos.copy()
      qvel = mjd.qvel.copy()

      # call step, save new qvel
      mujoco.mj_step(mjm, mjd)
      qvel_next = mjd.qvel.copy()

      # reset the state, compute discrete-time (finite-differenced) qacc
      mjd.qpos = qpos
      mjd.qvel = qvel
      qacc_fd = (qvel_next - qvel) / mjm.opt.timestep

      # call forward, overwrite qacc with qacc_fd
      mujoco.mj_forward(mjm, mjd)
      mjd.qacc = qacc_fd

      m = mjw.put_model(mjm)
      d = mjw.put_data(mjm, mjd)

    qacc = d.qacc.numpy()[0].copy()
    qfrc_constraint = d.qfrc_constraint.numpy()[0].copy()

    # qfrc_inverse = qfrc_applied + J.T @ xfrc_applied + qfrc_actuator
    qfrc_xfrc_applied = wp.zeros((d.nworld, m.nv), dtype=float)
    mjw.xfrc_accumulate(m, d, qfrc_xfrc_applied)
    qfrc_inverse = d.qfrc_applied.numpy()[0] + d.qfrc_actuator.numpy()[0] + qfrc_xfrc_applied.numpy()[0]

    for arr in (d.qfrc_constraint, d.qfrc_inverse):
      arr.fill_(wp.inf)

    mjw.inverse(m, d)

    _assert_eq(d.qfrc_constraint.numpy()[0], qfrc_constraint, "qfrc_constraint")
    _assert_eq(d.qfrc_inverse.numpy()[0], qfrc_inverse, "qfrc_inverse")
    _assert_eq(d.qacc.numpy()[0], qacc, "qacc")

  def test_qfrc_constraint_inverse_initialization(self):
    """Verify that qfrc_constraint is zeroed in inverse dynamics when nefc==0."""
    xml = """
    <mujoco>
      <option solver="CG" jacobian="sparse"/>
      <worldbody>
        <geom type="plane" size="10 10 .001"/>
        <body name="sphere" pos="0 0 0.04">
          <freejoint/>
          <geom type="sphere" size="0.05" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml)

    # 1. Position in contact, set some qacc (resisting gravity requires contact force)
    d.qpos.zero_()
    qpos_np = d.qpos.numpy()
    qpos_np[0, 2] = 0.04  # contact
    wp.copy(d.qpos, wp.array(qpos_np))
    d.qvel.zero_()
    d.qacc.zero_()

    mjw.inverse(m, d)

    self.assertGreater(d.nefc.numpy()[0], 0, "Should have active constraints")
    self.assertGreater(np.max(np.abs(d.qfrc_constraint.numpy()[0])), 1.0, "Should have non-zero constraint forces")

    # 2. Teleport sphere up (no contacts)
    qpos_np[0, 2] = 1.0
    wp.copy(d.qpos, wp.array(qpos_np))
    d.qvel.zero_()
    d.qacc.zero_()

    mjw.inverse(m, d)

    self.assertEqual(d.nefc.numpy()[0], 0, "Should have no active constraints after teleport")
    qfrc_constraint_post = d.qfrc_constraint.numpy()[0]
    self.assertLess(
      np.max(np.abs(qfrc_constraint_post)),
      1e-5,
      f"qfrc_constraint should be zeroed, but got max abs: {np.max(np.abs(qfrc_constraint_post))}",
    )

  @parameterized.parameters(DisableBit.EULERDAMP, DisableBit.DAMPER)
  def test_discrete_acc_eulerdamp(self, disableflags):
    _, _, m, d = test_data.fixture(
      xml=_XML,
      qvel_noise=0.01,
      ctrl_noise=0.1,
      qfrc_noise=0.1,
      xfrc_noise=0.1,
      overrides={"opt.integrator": IntegratorType.EULER, "opt.disableflags": disableflags},
    )
    qacc = wp.zeros((1, m.nv), dtype=float)
    inverse.discrete_acc(m, d, qacc)
    _assert_eq(qacc.numpy()[0], d.qacc.numpy()[0], "qacc")

  @parameterized.parameters(1, 2)
  def test_discrete_acc_implicit_preserves_qlu(self, nworld):
    """discrete_acc does not overwrite the forward factorization in d.qLU."""
    _, _, m, d = test_data.fixture(
      xml=_XML,
      nworld=nworld,
      qvel_noise=0.01,
      ctrl_noise=0.1,
      overrides={"opt.integrator": IntegratorType.IMPLICIT},
    )
    mjw.step(m, d)
    mjw.forward(m, d)
    qLU = d.qLU.numpy().copy()
    qacc = wp.zeros((nworld, m.nv), dtype=float)
    inverse.discrete_acc(m, d, qacc)
    np.testing.assert_array_equal(d.qLU.numpy(), qLU)
    self.assertTrue(np.all(np.isfinite(qacc.numpy())))

  def test_discrete_acc_rk4(self):
    _, _, m, d = test_data.fixture(xml=_XML, overrides={"opt.integrator": IntegratorType.RK4})
    qacc = wp.zeros((1, m.nv), dtype=float)

    with self.assertRaises(NotImplementedError):
      inverse.discrete_acc(m, d, qacc)

  def test_inverse_tendon_armature(self):
    """Tests inverse dynamics with tendon armature."""
    _, _, m, d = test_data.fixture(
      "tendon/armature.xml",
      keyframe=0,
      qvel_noise=0.01,
      ctrl_noise=0.1,
      qfrc_noise=0.1,
      xfrc_noise=0.1,
      overrides={"opt.disableflags": DisableBit.GRAVITY | DisableBit.CONSTRAINT},
    )

    qacc = d.qacc.numpy()[0].copy()
    qfrc_constraint = d.qfrc_constraint.numpy()[0].copy()

    # qfrc_inverse = qfrc_applied + J.T @ xfrc_applied + qfrc_actuator
    qfrc_xfrc_applied = wp.zeros((d.nworld, m.nv), dtype=float)
    mjw.xfrc_accumulate(m, d, qfrc_xfrc_applied)
    qfrc_inverse = d.qfrc_applied.numpy()[0] + d.qfrc_actuator.numpy()[0] + qfrc_xfrc_applied.numpy()[0]

    for arr in (d.qfrc_constraint, d.qfrc_inverse):
      arr.fill_(wp.inf)

    mjw.inverse(m, d)

    _assert_eq(d.qfrc_constraint.numpy()[0], qfrc_constraint, "qfrc_constraint")
    _assert_eq(d.qfrc_inverse.numpy()[0], qfrc_inverse, "qfrc_inverse")
    _assert_eq(d.qacc.numpy()[0], qacc, "qacc")

  @parameterized.parameters(1, 2)
  def test_discrete_acc_discrete(self, nworld):
    _, _, m, d = test_data.fixture(xml=_XML, nworld=nworld, overrides={"opt.integrator": IntegratorType.DISCRETE})
    qacc = wp.zeros((nworld, m.nv), dtype=float)
    d.qacc.fill_(1.23)
    if nworld == 2:
      qacc_np = d.qacc.numpy()
      qacc_np[1] = 4.56
      d.qacc.assign(qacc_np)
    inverse.discrete_acc(m, d, qacc)
    for w in range(nworld):
      _assert_eq(qacc.numpy()[w], d.qacc.numpy()[w], f"qacc_{w}")
    if nworld == 2:
      self.assertFalse(np.allclose(qacc.numpy()[0], qacc.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_joint_inverse_consistency(self, nworld):
    """Native discrete inverse dynamics recovers zero applied force for contacting damped joint."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" integrator="discrete" solver="CG" tolerance="1e-14" iterations="200"/>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .1">
            <joint name="hinge" type="hinge" axis="0 1 0" damping="2" stiffness="50" springref="10"/>
            <geom type="capsule" size=".02" fromto="0 0 0 .5 0 0" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(20):
      d.qacc.fill_(wp.inf)
      wp.capture_launch(capture.graph)

    qvel = np.full((nworld, 1), 0.1, dtype=np.float32)
    if nworld == 2:
      qvel[1, 0] = -0.15
    d.qvel.assign(qvel)

    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    self.assertGreater(int(d.nacon.numpy()[0]), 0)

    d.qfrc_inverse.fill_(wp.inf)
    mjw.inverse(m, d)

    qfrc_passive = d.qfrc_passive.numpy()
    qfrc_constraint = d.qfrc_constraint.numpy()
    qfrc_bias = d.qfrc_bias.numpy()
    qfrc_inv = d.qfrc_inverse.numpy()

    for w in range(nworld):
      scale = np.linalg.norm(qfrc_passive[w]) + np.linalg.norm(qfrc_constraint[w]) + np.linalg.norm(qfrc_bias[w])
      self.assertGreater(scale, 0.0)
      rel_err = np.linalg.norm(qfrc_inv[w]) / scale
      self.assertLess(rel_err, 1e-4)

    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_passive[0], qfrc_passive[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_free_joint_inverse_consistency(self, nworld):
    """Forward/inverse consistency for tumbling free joint with stiffness and damping."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005"/>
        <worldbody>
          <geom type="plane" size="2 2 .1"/>
          <body pos="0 0 .5">
            <joint type="free" stiffness="30" damping="2"/>
            <geom type="box" size=".2 .15 .1" mass="2" pos=".02 -.01 .03"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qvel = np.zeros((nworld, 6), dtype=np.float32)
    qvel[0] = [0.3, 0.0, -0.2, 0.5, -0.3, 8.0]
    if nworld == 2:
      qvel[1] = [-0.2, 0.1, 0.4, -0.4, 0.6, -5.0]
    d.qvel.assign(qvel)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    # In flight, tumbling spin, no constraints.
    for _ in range(20):
      d.qacc.fill_(wp.inf)
      wp.capture_launch(capture.graph)

    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    self.assertEqual(int(d.nacon.numpy()[0]), 0)

    d.qfrc_inverse.fill_(wp.inf)
    mjw.inverse(m, d)
    qfrc_inv = d.qfrc_inverse.numpy()
    qfrc_pass = d.qfrc_passive.numpy()

    for w in range(nworld):
      scale = 1.0 + float(np.linalg.norm(qfrc_pass[w]))
      err = float(np.linalg.norm(qfrc_inv[w])) / scale
      self.assertLess(err, 5e-5)

    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_inv[0], qfrc_inv[1]))

  def test_inverse_sensordata(self):
    """Tests that repeated inverse dynamics calls do not accumulate sensor values."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .099">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
            <site name="touch" type="box" size=".11 .11 .11"/>
          </body>
          <body pos="1 0 1">
            <joint name="slide" type="slide" axis="1 0 0"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="tendon">
            <joint joint="slide" coef="1"/>
          </fixed>
        </tendon>
        <actuator>
          <motor tendon="tendon"/>
        </actuator>
        <sensor>
          <touch site="touch"/>
          <tendonactuatorfrc tendon="tendon"/>
          <jointpos joint="slide"/>
        </sensor>
        <keyframe>
          <key qpos="0 0 .099 1 0 0 0 .1" ctrl=".5"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    mujoco.mj_inverse(mjm, mjd)
    self.assertGreater(mjd.sensordata[0], 0.0)

    d.sensordata.fill_(wp.inf)

    for _ in range(2):
      mjw.inverse(m, d)
      _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, "sensordata")

  @parameterized.product(
    sensors=("", "<e_potential/>", "<e_kinetic/>", "<e_potential/><e_kinetic/>"),
    disable_sensor=(False, True),
  )
  def test_inverse_energy(self, sensors, disable_sensor):
    """Tests that inverse dynamics computes energy when the energy flag is enabled."""
    sensor_flag = 'sensor="disable"' if disable_sensor else ""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag energy="enable" {sensor_flag}/>
        </option>
        <worldbody>
          <body pos="0 0 1">
            <joint type="hinge" axis="0 1 0" stiffness="3"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
          </body>
        </worldbody>
        <sensor>
          {sensors}
        </sensor>
        <keyframe>
          <key qpos=".4" qvel="2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    mujoco.mj_inverse(mjm, mjd)
    self.assertNotEqual(mjd.energy[0], 0.0)
    self.assertNotEqual(mjd.energy[1], 0.0)

    d.energy.fill_(wp.inf)
    mjw.inverse(m, d)
    _assert_eq(d.energy.numpy()[0], mjd.energy, "energy")

  @parameterized.product(integrator=(IntegratorType.EULER, IntegratorType.IMPLICITFAST), invdiscrete=(True, False))
  def test_inverse_actuator_damping(self, integrator, invdiscrete):
    """Tests inverse dynamics with actuator damping and armature."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 -10"/>
        <worldbody>
          <body>
            <joint name="j0" axis="0 1 0"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
            <body pos=".3 0 0">
              <joint name="j1" axis="0 1 0"/>
              <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
              <body pos=".3 0 0">
                <joint name="j2" type="slide" axis="1 0 0"/>
                <geom size=".05"/>
              </body>
            </body>
          </body>
          <body pos="0 1 0">
            <freejoint name="free"/>
            <geom size=".1"/>
          </body>
          <body pos="1 1 0">
            <joint name="ball" type="ball"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t0">
            <joint joint="j1" coef="1"/>
            <joint joint="j2" coef="-.5"/>
          </fixed>
        </tendon>
        <actuator>
          <motor joint="j0" gear="2" damping=".3 .1 .05" armature=".3"/>
          <motor joint="j0" gear="-3" damping=".2" armature=".1"/>
          <general jointinparent="j1" gear="1.5" damping=".2 0 .1" armature=".2"/>
          <motor tendon="t0" gear="2" damping=".4 .2 0" armature=".4"/>
          <motor joint="free" gear="2 0 0 0 0 0" damping=".5 .1 .05" armature=".3"/>
          <motor joint="ball" gear="1.5 0 0" damping=".4 0 .1" armature=".2"/>
        </actuator>
        <keyframe>
          <key qpos=".1 .2 .05 0 1 0 1 0 0 0 1 0 0 0" qvel=".3 -.4 .5 1 -.5 .3 2 -1 .5 .4 -.3 .2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.integrator": integrator, "opt.disableflags": DisableBit.CONTACT},
    )

    # discrete qacc
    if invdiscrete:
      mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_INVDISCRETE

      # compute discrete-time (finite-differenced) qacc
      qvel = mjd.qvel.copy()
      mujoco.mj_step(mjm, mjd)
      qacc_fd = (mjd.qvel - qvel) / mjm.opt.timestep
      mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
      mujoco.mj_forward(mjm, mjd)
      mjd.qacc = qacc_fd

      m = mjw.put_model(mjm)
      d = mjw.put_data(mjm, mjd)

    mujoco.mj_inverse(mjm, mjd)

    for arr in (d.qfrc_constraint, d.qfrc_inverse):
      arr.fill_(wp.inf)

    mjw.inverse(m, d)

    _assert_eq(d.qfrc_inverse.numpy()[0], mjd.qfrc_inverse, "qfrc_inverse")

  def test_inverse_ipc_unsupported(self):
    """Verifies discrete inverse rejects IPC while forward/step allow IPC with INVDISCRETE."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <body>
            <joint type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
    )
    with self.assertRaisesRegex(ValueError, "discrete inverse dynamics is not supported with flag ipc"):
      mjw.inverse(m, d)
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_INVDISCRETE
    m.opt.enableflags |= mjw.EnableBit.INVDISCRETE
    mujoco.mj_forward(mjm, mjd)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    with self.assertRaisesRegex(ValueError, "discrete inverse dynamics is not supported with flag ipc"):
      mjw.inverse(m, d)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(mjw.IntegratorType.IMPLICIT, mjw.IntegratorType.IMPLICITFAST)
  def test_inverse_discrete_cross_branch(self, integrator):
    """INVDISCRETE self-consistency guard plus check that cross-branch terms stay explicit."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
        <mujoco>
          <option>
            <flag invdiscrete="enable"/>
          </option>
          <worldbody>
            <body pos="0 0 1">
              <joint name="j0" type="slide" axis="0 0 1" damping="1"/>
              <geom size=".05" mass="1"/>
              <site name="s0"/>
            </body>
            <body pos="0.3 0 1.2">
              <joint name="j1" type="slide" axis="0 0 1" damping="2"/>
              <geom size=".05" mass="1"/>
              <site name="s1"/>
            </body>
          </worldbody>
          <tendon>
            <spatial stiffness="50" damping="15" springlength="0 0.1">
              <site site="s0"/>
              <site site="s1"/>
            </spatial>
            <fixed name="tf" damping="10">
              <joint joint="j0" coef="0.5"/>
              <joint joint="j1" coef="0.5"/>
            </fixed>
          </tendon>
          <actuator>
            <general tendon="tf" biastype="affine" biasprm="0 -20 -8"/>
            <general site="s0" refsite="s1" gear="0 0 1 0 0 0" biastype="affine" biasprm="0 0 -6"/>
          </actuator>
          <keyframe>
            <key qvel="0.7 -0.3"/>
          </keyframe>
        </mujoco>
      """,
      keyframe=0,
      overrides={"opt.integrator": integrator},
    )
    qvel0 = mjd.qvel.copy()
    mjd.qfrc_applied[:] = [1.5, 0.0]
    mujoco.mj_step(mjm, mjd)
    qacc_fd = (mjd.qvel - qvel0) / mjm.opt.timestep
    mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    mjd.qfrc_applied[:] = [1.5, 0.0]
    mujoco.mj_forward(mjm, mjd)
    # Round-trip passes under any matched forward/inverse derivative rule; check that qacc_fd
    # uses only the joint damping diagonal (1, 2) and excludes the cross-branch terms.
    expected_qacc = mjd.qfrc_smooth / (1.0 + mjm.opt.timestep * np.array([1.0, 2.0]))
    np.testing.assert_allclose(qacc_fd, expected_qacc, rtol=1e-6, atol=1e-6)
    mjd.qacc[:] = qacc_fd
    d.qacc.assign(qacc_fd[None, :].astype(np.float32))
    mujoco.mj_inverse(mjm, mjd)
    d.qfrc_inverse.fill_(wp.inf)
    mjw.inverse(m, d)
    _assert_eq(d.qfrc_inverse.numpy()[0], mjd.qfrc_inverse, "qfrc_inverse cross-branch")
    _assert_eq(d.qfrc_inverse.numpy()[0], mjd.qfrc_applied + mjd.qfrc_actuator, "fwd-inv round-trip")

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    nworld=(1, 2),
  )
  def test_inverse_capstan(self, jacobian, nworld):
    """Tests inverse dynamics parity with capstan friction against MuJoCo."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005"/>
        <worldbody>
          <site name="s0" pos="0 0 0.5"/>
          <site name="p1" pos="0.2 0.15 0.5"/>
          <body pos="0.4 -0.1 0.5">
            <joint type="slide" axis="0 1 0" damping="0.2"/>
            <geom size="0.04" mass="0.5"/>
            <site name="p2"/>
          </body>
          <body pos="0.6 0.1 0.5">
            <joint type="slide" axis="1 0 0" damping="0.3" frictionloss="0.5"/>
            <geom size="0.05" mass="1"/>
            <site name="s1"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="rope" stiffness="200" damping="2" springlength="0 0.3" tensionref="mean">
            <site site="s0"/>
            <site site="p1" capstan="0.4"/>
            <site site="p2" capstan="0.3"/>
            <site site="s1"/>
          </spatial>
        </tendon>
        <actuator>
          <motor tendon="rope"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.jacobian": jacobian},
    )
    states = (
      ([0.05, 0.15], [0.4, -0.6], [-8.0], [0.8, -1.2]),
      ([-0.04, 0.28], [-0.5, 0.7], [-3.5], [-0.6, 1.1]),
    )
    mjds = []
    for qpos_w, qvel_w, ctrl_w, qacc_w in states[:nworld]:
      mjd = mujoco.MjData(mjm)
      mjd.qpos[:], mjd.qvel[:], mjd.ctrl[:] = qpos_w, qvel_w, ctrl_w
      mujoco.mj_forward(mjm, mjd)
      mjd.qacc[:] = qacc_w
      mjds.append(mjd)
    for field in ("qpos", "qvel", "ctrl", "qacc", "actuator_force"):
      getattr(d, field).assign(np.stack([getattr(mjd, field) for mjd in mjds]).astype(np.float32))
    for mjd in mjds:
      mujoco.mj_inverse(mjm, mjd)

    d.ten_tref.fill_(wp.nan)
    for arr in (d.qfrc_constraint, d.qfrc_inverse, d.efc.force):
      arr.fill_(wp.inf)
    mjw.inverse(m, d)

    nefc_all = d.nefc.numpy()
    ten_tref, qfrc_c, qfrc_i = d.ten_tref.numpy(), d.qfrc_constraint.numpy(), d.qfrc_inverse.numpy()
    efc_type, efc_id, efc_force = d.efc.type.numpy(), d.efc.id.numpy(), d.efc.force.numpy()
    for w, mjd in enumerate(mjds):
      nefc = int(nefc_all[w])
      self.assertEqual(nefc, mjd.nefc)
      self.assertGreater(mjd.ten_tref[0], 0.0)
      self.assertIn(types.ConstraintType.FRICTION_CAPSTAN, mjd.efc_type[:nefc])
      _assert_eq(ten_tref[w], mjd.ten_tref, f"ten_tref world {w}")
      _assert_eq(qfrc_c[w], mjd.qfrc_constraint, f"qfrc_constraint world {w}")
      _assert_eq(qfrc_i[w], mjd.qfrc_inverse, f"qfrc_inverse world {w}")
      w_map = {(int(t), int(i)): f for t, i, f in zip(efc_type[w, :nefc], efc_id[w, :nefc], efc_force[w, :nefc])}
      c_map = {(int(t), int(i)): f for t, i, f in zip(mjd.efc_type[:nefc], mjd.efc_id[:nefc], mjd.efc_force[:nefc])}
      self.assertEqual(set(w_map), set(c_map))
      for k, val in c_map.items():
        _assert_eq(w_map[k], val, f"efc_force{k} world {w}")
    if nworld == 2:
      self.assertFalse(np.allclose(ten_tref[0], ten_tref[1]))
      self.assertFalse(np.allclose(qfrc_c[0], qfrc_c[1]))
      self.assertFalse(np.allclose(qfrc_i[0], qfrc_i[1]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.parameters(1, 2)
  def test_inverse_capstan_njmax_zero(self, nworld):
    """Tests that inv_constraint still refreshes ten_tref when njmax == 0."""
    mjm, _, m, d = test_data.fixture("tendon/capstan.xml", nworld=nworld, njmax=0, overrides={"opt.disableflags": "constraint"})
    self.assertEqual(d.njmax, 0)
    mjds = []
    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.ctrl[:] = np.linspace(-5.0, -1.0, mjm.nu) * (1.0 if w == 0 else 0.4)
      mujoco.mj_forward(mjm, mjd)
      mjd.qacc[:] = 0.2 * (w + 1)
      mjds.append(mjd)
    for field in ("qpos", "qvel", "ctrl", "qacc", "actuator_force"):
      getattr(d, field).assign(np.stack([getattr(mjd, field) for mjd in mjds]).astype(np.float32))
    for mjd in mjds:
      mujoco.mj_inverse(mjm, mjd)

    d.ten_tref.fill_(-999.0)
    d.qfrc_constraint.fill_(wp.inf)
    mjw.inverse(m, d)
    ten_tref, qfrc_c, qfrc_i = d.ten_tref.numpy(), d.qfrc_constraint.numpy(), d.qfrc_inverse.numpy()
    for w, mjd in enumerate(mjds):
      self.assertTrue(np.any(mjd.ten_tref > 0.0))
      _assert_eq(ten_tref[w], mjd.ten_tref, f"ten_tref world {w}")
      np.testing.assert_array_equal(qfrc_c[w], 0.0)
      _assert_eq(qfrc_i[w], mjd.qfrc_inverse, f"qfrc_inverse world {w}")
    if nworld == 2:
      self.assertFalse(np.allclose(ten_tref[0], ten_tref[1]))
      self.assertFalse(np.allclose(qfrc_i[0], qfrc_i[1]))

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.product(
    integrator=(mjw.IntegratorType.EULER, mjw.IntegratorType.IMPLICITFAST, mjw.IntegratorType.DISCRETE),
    nworld=(1, 2),
  )
  def test_inverse_actuator_gravcomp(self, integrator, nworld):
    """Tests inverse dynamics matches MuJoCo C and forward actuation with actuator/gravcomp."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 -10"/>
        <worldbody>
          <body gravcomp="1">
            <joint name="j0" axis="0 1 0" range="-0.1 0.1" damping="0.5"/>
            <geom pos="0.5 0 0" size=".05" mass="1.5"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="j0" gear="2" kp="10" kv="1" forcerange="-20 20" gravcomp="true"/>
        </actuator>
      </mujoco>
      """,
      overrides={"opt.integrator": integrator},
      nworld=nworld,
    )
    qpos_np = np.array([[0.15], [-0.14]][:nworld], dtype=np.float32)
    qvel_np = np.array([[0.2], [-0.3]][:nworld], dtype=np.float32)
    ctrl_np = np.array([[0.1], [-0.2]][:nworld], dtype=np.float32)
    d.qpos.assign(qpos_np)
    d.qvel.assign(qvel_np)
    d.ctrl.assign(ctrl_np)
    mjw.forward(m, d)
    qfrc_actuator = d.qfrc_actuator.numpy()

    d.qfrc_inverse.fill_(wp.inf)
    mjw.inverse(m, d)
    qfrc_inverse = d.qfrc_inverse.numpy()
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos_np[w]
      mjd_w.qvel[:] = qvel_np[w]
      mjd_w.ctrl[:] = ctrl_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      mujoco.mj_inverse(mjm, mjd_w)
      _assert_eq(qfrc_inverse[w], mjd_w.qfrc_inverse, f"qfrc_inverse_w{w}")
      _assert_eq(qfrc_inverse[w], qfrc_actuator[w], f"fwd_inv_w{w}")
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_inverse[0], qfrc_inverse[1]))

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.product(
    integrator=(IntegratorType.EULER, IntegratorType.IMPLICIT, IntegratorType.IMPLICITFAST, IntegratorType.DISCRETE),
    invdiscrete=(False, True),
    nworld=(1, 2),
  )
  def test_inverse_efficiency(self, integrator, invdiscrete, nworld):
    """Tests inverse dynamics with asymmetric actuator efficiency across integrators."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" iterations="200" tolerance="1e-12">
          <flag gravity="disable" contact="disable" warmstart="disable"/>
        </option>
        <worldbody>
          <body>
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j0" damping="0.2"/>
            <body pos="0.4 0 0">
              <inertial pos="0 0 0" mass="1" diaginertia="0.5 0.5 0.5"/>
              <joint name="j1" frictionloss="0.3"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t0">
            <joint joint="j0" coef="0.5"/>
            <joint joint="j1" coef="-0.7"/>
          </fixed>
        </tendon>
        <actuator>
          <position joint="j0" kp="20" kv="5" efficiency="0.6 0.35"/>
          <motor tendon="t0" efficiency="0.7 0.5"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.integrator": integrator},
    )
    if invdiscrete:
      mjm.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_INVDISCRETE)
      m.opt.enableflags |= int(mjw.EnableBit.INVDISCRETE)

    qpos_w = np.array([[0.1, -0.2], [-0.3, 0.25]], dtype=np.float32)[:nworld]
    qvel_w = np.array([[0.0, 1.5], [-2.0, 0.0]], dtype=np.float32)[:nworld]
    ctrl_w = np.array([[0.8, 3.0], [-0.6, -2.5]], dtype=np.float32)[:nworld]
    qfrc_w = np.array([[-15.0, 0.5], [10.0, -1.0]], dtype=np.float32)[:nworld]

    mjds = []
    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qpos[:], mjd.qvel[:], mjd.ctrl[:], mjd.qfrc_applied[:] = qpos_w[w], qvel_w[w], ctrl_w[w], qfrc_w[w]
      if invdiscrete and integrator != IntegratorType.DISCRETE:
        mujoco.mj_step(mjm, mjd)
        qvel_next = mjd.qvel.copy()
        mjd.qpos[:], mjd.qvel[:] = qpos_w[w], qvel_w[w]
        mjd.qacc[:] = (qvel_next - qvel_w[w]) / mjm.opt.timestep
      else:
        mujoco.mj_forward(mjm, mjd)
      mjds.append(mjd)

    for field in ("qpos", "qvel", "ctrl", "qacc", "actuator_force"):
      getattr(d, field).assign(np.stack([getattr(mjd, field) for mjd in mjds]).astype(np.float32))
    for mjd in mjds:
      mujoco.mj_inverse(mjm, mjd)

    for arr in (d.qfrc_constraint, d.qfrc_inverse, d.efc.force, d.efc.aref):
      arr.fill_(wp.inf)
    mjw.inverse(m, d)

    qfrc_c = d.qfrc_constraint.numpy()
    qfrc_i = d.qfrc_inverse.numpy()
    nefc = d.nefc.numpy()
    efc_type, efc_id = d.efc.type.numpy(), d.efc.id.numpy()
    efc_force, efc_aref = d.efc.force.numpy(), d.efc.aref.numpy()
    for w, mjd in enumerate(mjds):
      np.testing.assert_allclose(qfrc_c[w], mjd.qfrc_constraint, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qfrc_i[w], mjd.qfrc_inverse, rtol=1e-4, atol=1e-4)
      n = int(nefc[w])
      self.assertEqual(n, mjd.nefc)
      w_map = {(int(efc_type[w, i]), int(efc_id[w, i])): i for i in range(n)}
      c_map = {(int(mjd.efc_type[i]), int(mjd.efc_id[i])): i for i in range(n)}
      self.assertEqual(set(w_map), set(c_map))
      for k, ci in c_map.items():
        wi = w_map[k]
        np.testing.assert_allclose(efc_force[w, wi], mjd.efc_force[ci], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(efc_aref[w, wi], mjd.efc_aref[ci], rtol=1e-4, atol=1e-4)
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_i[0], qfrc_i[1]))

    # Zeroed actuator_force resets load-dependent frictionloss back to base only.
    if integrator == IntegratorType.EULER and not invdiscrete:
      if nworld == 2:
        mjw.reset_data(m, d, reset=wp.array([True, False], dtype=bool))
        forces = d.actuator_force.numpy()
        np.testing.assert_array_equal(forces[0], 0.0)
        np.testing.assert_array_equal(forces[1], mjds[1].actuator_force.astype(np.float32))

      mjw.reset_data(m, d)
      for field in ("qpos", "qvel", "ctrl", "qacc"):
        getattr(d, field).assign(np.stack([getattr(mjd, field) for mjd in mjds]).astype(np.float32))
      d.qfrc_constraint.fill_(wp.inf)
      d.qfrc_inverse.fill_(wp.inf)
      mjw.inverse(m, d)
      qfrc_c0 = d.qfrc_constraint.numpy()
      qfrc_i0 = d.qfrc_inverse.numpy()
      for w, mjd in enumerate(mjds):
        mjd.actuator_force[:] = 0.0
        mujoco.mj_inverse(mjm, mjd)
        np.testing.assert_allclose(qfrc_c0[w], mjd.qfrc_constraint, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(qfrc_i0[w], mjd.qfrc_inverse, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
  wp.init()
  absltest.main()
