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

"""Tests for derivative functions."""

import copy
import dataclasses

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import derivative
from mujoco_warp._src import forward
from mujoco_warp._src import passive
from mujoco_warp._src import solver as solver_mod
from mujoco_warp._src import types
from mujoco_warp._src import util_pkg

# tolerance for difference between MuJoCo and mjwarp smooth calculations - mostly
# due to float precision
_TOLERANCE = 5e-5


def _assert_eq(a, b, name):
  tol = _TOLERANCE * 10
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


@wp.kernel(enable_backward=False)
def _drag_dissipative_kernel(
  # In:
  deriv: wp.array[wp.mat33],
  # Out:
  out: wp.array[wp.mat33],
):
  i = wp.tid()
  out[i] = derivative._drag_dissipative(deriv[i])


class DerivativeTest(parameterized.TestCase):
  @parameterized.product(nworld=(1, 2), control=(-2.0, 0.2, 2.0), disable_clamp=(False, True))
  def test_smooth_vel_mapped_clamped_control(self, nworld, control, disable_clamp):
    """Affine velocity gains use their mapped control and its limits, matching C."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast" timestep=".01" gravity="0 0 0"/>
        <default>
          <geom size=".1" mass="1" contype="0" conaffinity="0"/>
        </default>
        <worldbody>
          <body>
            <joint name="passive" type="slide"/>
            <geom/>
          </body>
          <body pos="1 0 0">
            <joint name="controlled" type="slide"/>
            <geom mass="2"/>
          </body>
          <body pos="2 0 0">
            <joint name="other" type="slide"/>
            <geom/>
          </body>
        </worldbody>
        <actuator>
          <dcmotor joint="passive" input="none" motorconst=".05" resistance="2"/>
          <general joint="controlled" gaintype="affine" gainprm="1 0 -.4"
                   biastype="affine" biasprm="0 0 -.3" ctrlrange="-.5 .7"/>
          <motor joint="other"/>
        </actuator>
      </mujoco>
      """,
      overrides={"opt.disableflags": types.DisableBit.CLAMPCTRL if disable_clamp else 0},
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={"actuator_ctrlrange": nworld},
    )
    self.assertEqual(mjm.actuator_ctrlnum[0], 0)
    self.assertEqual(mjm.actuator_ctrladr[1], 0)  # Actuator 1 consumes control 0, not control 1.
    qpos = np.array([[0.1, -0.2, 0.3], [-0.3, 0.4, -0.1]], dtype=np.float32)[:nworld]
    qvel = np.array([[0.4, -0.2, 0.1], [-0.3, 0.6, -0.2]], dtype=np.float32)[:nworld]
    ctrl = np.array([[control, 0.15], [-control + 0.1, -0.25]], dtype=np.float32)[:nworld]
    ranges = m.actuator_ctrlrange.numpy()
    if nworld == 2:
      ranges[1, 0] = [-0.25, 0.45]
      m.actuator_ctrlrange.assign(ranges)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.ctrl.assign(ctrl)
    mjw.forward(m, d)
    out = wp.full((nworld, m.nC), wp.inf, dtype=float)
    mjw.deriv_smooth_vel(m, d, out)
    actual = out.numpy()
    for world in range(nworld):
      mjm.actuator_ctrlrange[:] = ranges[world]
      mjd = mujoco.MjData(mjm)
      mjd.qpos[:], mjd.qvel[:], mjd.ctrl[:] = qpos[world], qvel[world], ctrl[world]
      mjd.qDeriv.fill(np.nan)
      # implicitfast evaluates mjd_smooth_vel(flg_bias=0) at the input state.
      mujoco.mj_step(mjm, mjd)
      expected = mjd.M - mjm.opt.timestep * mjd.qDeriv[mjm.mapD2M]
      np.testing.assert_allclose(actual[world], expected, atol=1e-5, rtol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(actual[0], actual[1]))

  @parameterized.product(
    nworld=(1, 2),
    disableflags=(0, types.DisableBit.ACTUATION, types.DisableBit.DAMPER, types.DisableBit.ACTUATION | types.DisableBit.DAMPER),
  )
  def test_smooth_vel_independent_disable_flags(self, nworld, disableflags):
    """Disabling actuation or damping preserves the other velocity derivative."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast" timestep=".01" gravity="0 0 0"/>
        <default>
          <geom size=".1" contype="0" conaffinity="0"/>
        </default>
        <worldbody>
          <body>
            <joint name="j0" axis="0 1 0" damping="1.5"/>
            <geom pos=".2 0 0" mass="2"/>
            <body pos=".4 0 0">
              <joint name="j1" axis="0 1 0" damping="2"/>
              <geom pos=".2 0 0" mass="1"/>
            </body>
          </body>
        </worldbody>
        <actuator>
          <general joint="j0" gaintype="affine" gainprm="1 0 -.4" biastype="affine" biasprm="0 0 -.3"/>
          <velocity joint="j1" kv="2"/>
        </actuator>
      </mujoco>
      """,
      overrides={"opt.disableflags": disableflags},
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    qpos = np.array([[0.2, -0.4], [-0.3, 0.7]], dtype=np.float32)[:nworld]
    qvel = np.array([[0.4, -0.2], [-0.3, 0.6]], dtype=np.float32)[:nworld]
    ctrl = np.array([[0.5, -0.1], [-0.2, 0.3]], dtype=np.float32)[:nworld]
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.ctrl.assign(ctrl)
    mjw.forward(m, d)
    out = wp.full((nworld, m.nC), wp.inf, dtype=float)
    mjw.deriv_smooth_vel(m, d, out)
    actual = out.numpy()
    for world in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qpos[:], mjd.qvel[:], mjd.ctrl[:] = qpos[world], qvel[world], ctrl[world]
      mjd.qDeriv.fill(np.nan)
      mujoco.mj_step(mjm, mjd)
      expected = mjd.M - mjm.opt.timestep * mjd.qDeriv[mjm.mapD2M]
      np.testing.assert_allclose(actual[world], expected, atol=1e-5, rtol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(actual[0], actual[1]))

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)
  def test_smooth_vel(self, jacobian):
    """Tests qDeriv."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <option>
        <flag gravity="disable"/>
      </option>
      <worldbody>
        <body>
          <geom type="sphere" size=".1"/>
          <joint name="joint0" type="hinge" axis="0 1 0"/>
          <site name="site0" pos="0 0 1"/>
          <body pos="1 0 0">
            <geom type="sphere" size=".1"/>
            <joint name="joint1" type="hinge" axis="0 1 0"/>
            <site name="site1" pos="0 0 1"/>
            <body pos="1 0 0">
              <geom type="sphere" size=".1"/>
              <joint name="joint2" type="hinge" axis="0 1 0"/>
              <site name="site2" pos="0 0 1"/>
            </body>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial name="tendon0">
          <site site="site0"/>
          <site site="site1"/>
        </spatial>
        <spatial name="tendon1">
          <site site="site0"/>
          <site site="site1"/>
          <site site="site2"/>
        </spatial>
        <spatial name="tendon2">
          <site site="site0"/>
          <site site="site2"/>
        </spatial>
      </tendon>
      <actuator>
        <general joint="joint0" dyntype="filter" gaintype="affine" biastype="affine" dynprm="1 1 1 0 0 0 0 0 0 0" gainprm="1 1 1 0 0 0 0 0 0 0" biasprm="1 1 1 0 0 0 0 0 0 0"/>
        <general joint="joint1" dyntype="filter" gaintype="affine" biastype="affine" dynprm="1 1 1 0 0 0 0 0 0 0" gainprm="1 1 1 0 0 0 0 0 0 0" biasprm="1 1 1 0 0 0 0 0 0 0"/>
        <general tendon="tendon0" dyntype="filter" gaintype="affine" biastype="affine" dynprm="1 1 1 0 0 0 0 0 0 0" gainprm="1 1 1 0 0 0 0 0 0 0" biasprm="1 1 1 0 0 0 0 0 0 0"/>
        <general tendon="tendon1" dyntype="filter" gaintype="affine" biastype="affine" dynprm="1 1 1 0 0 0 0 0 0 0" gainprm="1 1 1 0 0 0 0 0 0 0" biasprm="1 1 1 0 0 0 0 0 0 0"/>
        <general tendon="tendon2" dyntype="filter" gaintype="affine" biastype="affine" dynprm="1 1 1 0 0 0 0 0 0 0" gainprm="1 1 1 0 0 0 0 0 0 0" biasprm="1 1 1 0 0 0 0 0 0 0"/>
      </actuator>
      <keyframe>
        <key qpos="0.5 1 1.5" qvel="1 2 3" act="1 2 3 4 5" ctrl="1 2 3 4 5"/>
      </keyframe>
    </mujoco>
    """,
      keyframe=0,
      overrides={"opt.jacobian": jacobian},
    )

    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    mujoco.mj_step(mjm, mjd)

    # deriv_smooth_vel outputs in M's CSR layout (nC entries).
    out_smooth_vel = wp.zeros((1, m.nC), dtype=float)

    # Compute kinematics without factorizing M to allow direct comparison
    forward.fwd_position(m, d, factorize=False)
    forward.fwd_velocity(m, d)

    # 1. Test with RNE Disabled (Matches MuJoCo's ImplicitFast)
    mjw.deriv_smooth_vel(m, d, out_smooth_vel)

    mjw_out = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(
      mjw_out, out_smooth_vel.numpy().reshape(-1).astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind
    )

    # Symmetrize mjw_out (use lower triangle)
    mjw_out = np.tril(mjw_out) + np.tril(mjw_out, -1).T

    mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
    mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)

    mj_M = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    mj_out = mj_M - mjm.opt.timestep * mj_qDeriv

    _assert_eq(mjw_out, mj_out, "M - dt * qDeriv")

  _TENDON_SERIAL_CHAIN_XML = """
    <mujoco>
      <compiler angle="radian" autolimits="true"/>
      <option integrator="implicitfast"/>
      <default>
        <general biastype="affine"/>
      </default>
      <worldbody>
        <body>
          <inertial mass="1" pos="0 0 0" diaginertia="0.01 0.01 0.01"/>
          <joint name="parent_j" axis="0 1 0"/>
          <body pos="0 0.03 0.1">
            <inertial mass="0.01" pos="0 0 0" diaginertia="1e-06 1e-06 1e-06"/>
            <joint name="j_r" axis="1 0 0" armature="0.005" damping="0.1"/>
          </body>
          <body pos="0 -0.03 0.1">
            <inertial mass="0.01" pos="0 0 0" diaginertia="1e-06 1e-06 1e-06"/>
            <joint name="j_l" axis="1 0 0" armature="0.005" damping="0.1"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <fixed name="split">
          <joint joint="j_r" coef="0.5"/>
          <joint joint="j_l" coef="0.5"/>
        </fixed>
      </tendon>
      <actuator>
        <general name="grip" tendon="split" gainprm="80 0 0" biasprm="0 -100 -10"/>
      </actuator>
      <keyframe>
        <key qpos="0 0 0" qvel="0 0 0" ctrl="0"/>
      </keyframe>
    </mujoco>
  """

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)
  def test_smooth_vel_tendon_serial_chain(self, jacobian):
    """Tests qDeriv for tendon actuator on serial chain."""
    mjm, mjd, m, d = test_data.fixture(
      xml=self._TENDON_SERIAL_CHAIN_XML,
      keyframe=0,
      overrides={"opt.jacobian": jacobian},
    )

    mujoco.mj_step(mjm, mjd)

    # deriv_smooth_vel outputs in M's CSR layout (nC entries).
    out_smooth_vel = wp.full((1, m.nC), wp.inf, dtype=float)

    mjw.deriv_smooth_vel(m, d, out_smooth_vel)

    mjw_out = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(
      mjw_out, out_smooth_vel.numpy().reshape(-1).astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind
    )

    mj_M = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)

    self.assertFalse(np.any(np.isnan(mjw_out)))
    # Cross-branch split tendon actuator damping is excluded; only joint damping remains.
    expected = mj_M + mjm.opt.timestep * np.diag(mjm.dof_damping)
    _assert_eq(mjw_out, expected, "M - dt * qDeriv (split tendon excluded)")
    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if util_pkg.check_version("mujoco>=4.1.1"):
      mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
      mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
      mj_out = mj_M - mjm.opt.timestep * mj_qDeriv
      _assert_eq(mjw_out, mj_out, "M - dt * qDeriv (tendon serial chain)")

  def test_step_tendon_serial_chain_no_nan(self):
    """Regression: implicitfast + tendon on serial chain must not NaN."""
    mjm, mjd, m, d = test_data.fixture(
      xml=self._TENDON_SERIAL_CHAIN_XML,
      keyframe=0,
    )

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(10):
      wp.capture_launch(capture.graph)

    mjw.get_data_into(mjd, mjm, d)
    self.assertFalse(np.any(np.isnan(mjd.qpos)))
    self.assertFalse(np.any(np.isnan(mjd.qvel)))

  def test_smooth_vel_sparse_tendon_coupled(self):
    """Tests qDeriv kernel with nv > 32 and moment_rownnz > 1.

    Builds a chain of 35 DOFs (forcing sparse path) with a fixed tendon
    coupling two joints, producing an actuator with moment_rownnz=2.
    """
    # Build a chain long enough to force sparse (nv > 32)
    xml = f"""
    <mujoco>
      <option integrator="implicitfast">
        <flag gravity="disable"/>
      </option>
      <worldbody>
        <body pos="0.1 0 0">
          <geom type="sphere" size=".05"/>
          <joint name="j0" type="hinge" axis="0 1 0"/>
          <body pos="0.1 0 0">
            <geom type="sphere" size=".05"/>
            <joint name="j1" type="hinge" axis="0 1 0"/>
            <body pos="0.1 0 0">
              <geom type="sphere" size=".05"/>
              <joint name="j2" type="hinge" axis="0 1 0"/>
              <body pos="0.1 0 0">
                <geom type="sphere" size=".05"/>
                <joint name="j3" type="hinge" axis="0 1 0"/>
                <body pos="0.1 0 0">
                  <geom type="sphere" size=".05"/>
                  <joint name="j4" type="hinge" axis="0 1 0"/>
                  <body pos="0.1 0 0">
                    <geom type="sphere" size=".05"/>
                    <joint name="j5" type="hinge" axis="0 1 0"/>
                    <body pos="0.1 0 0">
                      <geom type="sphere" size=".05"/>
                      <joint name="j6" type="hinge" axis="0 1 0"/>
                      <body pos="0.1 0 0">
                        <geom type="sphere" size=".05"/>
                        <joint name="j7" type="hinge" axis="0 1 0"/>
                        <body pos="0.1 0 0">
                          <geom type="sphere" size=".05"/>
                          <joint name="j8" type="hinge" axis="0 1 0"/>
                          <body pos="0.1 0 0">
                            <geom type="sphere" size=".05"/>
                            <joint name="j9" type="hinge" axis="0 1 0"/>
                            <body pos="0.1 0 0">
                              <geom type="sphere" size=".05"/>
                              <joint name="j10" type="hinge" axis="0 1 0"/>
                              <body pos="0.1 0 0">
                                <geom type="sphere" size=".05"/>
                                <joint name="j11" type="hinge" axis="0 1 0"/>
                                <body pos="0.1 0 0">
                                  <geom type="sphere" size=".05"/>
                                  <joint name="j12" type="hinge" axis="0 1 0"/>
                                  <body pos="0.1 0 0">
                                    <geom type="sphere" size=".05"/>
                                    <joint name="j13" type="hinge" axis="0 1 0"/>
                                    <body pos="0.1 0 0">
                                      <geom type="sphere" size=".05"/>
                                      <joint name="j14" type="hinge" axis="0 1 0"/>
                                      <body pos="0.1 0 0">
                                        <geom type="sphere" size=".05"/>
                                        <joint name="j15" type="hinge" axis="0 1 0"/>
                                        <body pos="0.1 0 0">
                                          <geom type="sphere" size=".05"/>
                                          <joint name="j16" type="hinge" axis="0 1 0"/>
                                          <body pos="0.1 0 0">
                                            <geom type="sphere" size=".05"/>
                                            <joint name="j17" type="hinge" axis="0 1 0"/>
                                            <body pos="0.1 0 0">
                                              <geom type="sphere" size=".05"/>
                                              <joint name="j18" type="hinge" axis="0 1 0"/>
                                              <body pos="0.1 0 0">
                                                <geom type="sphere" size=".05"/>
                                                <joint name="j19" type="hinge" axis="0 1 0"/>
                                                <body pos="0.1 0 0">
                                                  <geom type="sphere" size=".05"/>
                                                  <joint name="j20" type="hinge" axis="0 1 0"/>
                                                  <body pos="0.1 0 0">
                                                    <geom type="sphere" size=".05"/>
                                                    <joint name="j21" type="hinge" axis="0 1 0"/>
                                                    <body pos="0.1 0 0">
                                                      <geom type="sphere" size=".05"/>
                                                      <joint name="j22" type="hinge" axis="0 1 0"/>
                                                      <body pos="0.1 0 0">
                                                        <geom type="sphere" size=".05"/>
                                                        <joint name="j23" type="hinge" axis="0 1 0"/>
                                                        <body pos="0.1 0 0">
                                                          <geom type="sphere" size=".05"/>
                                                          <joint name="j24" type="hinge" axis="0 1 0"/>
                                                          <body pos="0.1 0 0">
                                                            <geom type="sphere" size=".05"/>
                                                            <joint name="j25" type="hinge" axis="0 1 0"/>
                                                            <body pos="0.1 0 0">
                                                              <geom type="sphere" size=".05"/>
                                                              <joint name="j26" type="hinge" axis="0 1 0"/>
                                                              <body pos="0.1 0 0">
                                                                <geom type="sphere" size=".05"/>
                                                                <joint name="j27" type="hinge" axis="0 1 0"/>
                                                                <body pos="0.1 0 0">
                                                                  <geom type="sphere" size=".05"/>
                                                                  <joint name="j28" type="hinge" axis="0 1 0"/>
                                                                  <body pos="0.1 0 0">
                                                                    <geom type="sphere" size=".05"/>
                                                                    <joint name="j29" type="hinge" axis="0 1 0"/>
                                                                    <body pos="0.1 0 0">
                                                                      <geom type="sphere" size=".05"/>
                                                                      <joint name="j30" type="hinge" axis="0 1 0"/>
                                                                      <body pos="0.1 0 0">
                                                                        <geom type="sphere" size=".05"/>
                                                                        <joint name="j31" type="hinge" axis="0 1 0"/>
                                                                        <body pos="0.1 0 0">
                                                                          <geom type="sphere" size=".05"/>
                                                                          <joint name="j32" type="hinge" axis="0 1 0"/>
                                                                          <body pos="0.1 0 0">
                                                                            <geom type="sphere" size=".05"/>
                                                                            <joint name="j33" type="hinge" axis="0 1 0"/>
                                                                            <body pos="0.1 0 0">
                                                                              <geom type="sphere" size=".05"/>
                                                                              <joint name="j34" type="hinge" axis="0 1 0"/>
                                                                            </body>
                                                                          </body>
                                                                        </body>
                                                                      </body>
                                                                    </body>
                                                                  </body>
                                                                </body>
                                                              </body>
                                                            </body>
                                                          </body>
                                                        </body>
                                                      </body>
                                                    </body>
                                                  </body>
                                                </body>
                                              </body>
                                            </body>
                                          </body>
                                        </body>
                                      </body>
                                    </body>
                                  </body>
                                </body>
                              </body>
                            </body>
                          </body>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
      <tendon>
        <fixed name="coupled">
          <joint joint="j10" coef="1"/>
          <joint joint="j11" coef="0.5"/>
        </fixed>
      </tendon>
      <actuator>
        <general tendon="coupled" gainprm="100" biasprm="0 -100 0"
                 dyntype="none" gaintype="fixed" biastype="affine"/>
        <motor joint="j0" gear="1"/>
        <motor joint="j5" gear="1"/>
        <motor joint="j20" gear="1"/>
      </actuator>
      <keyframe>
        <key qpos="0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1 0.1" qvel="1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1" ctrl="1 1 1 1"/>
      </keyframe>
    </mujoco>
    """

    mjm, mjd, m, d = test_data.fixture(
      xml=xml,
      keyframe=0,
      overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE},
    )

    self.assertTrue(m.is_sparse, "Model should use sparse path (nv > 32)")

    mujoco.mj_step(mjm, mjd)

    out_smooth_vel = wp.zeros((1, m.nC), dtype=float)
    mjw.deriv_smooth_vel(m, d, out_smooth_vel)

    mjw_out = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(
      mjw_out, out_smooth_vel.numpy().reshape(-1).astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind
    )

    mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
    mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)

    mj_M = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    mj_out = mj_M - mjm.opt.timestep * mj_qDeriv

    self.assertFalse(np.any(np.isnan(mjw_out)))
    _assert_eq(mjw_out, mj_out, "M - dt * qDeriv (sparse tendon coupled)")

  def test_smooth_vel_sparse_free_joint_precedes_actuator(self):
    """A free joint preceding an actuator must not shift its damping contribution."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <option integrator="implicitfast">
        <flag gravity="disable"/>
      </option>
      <worldbody>
        <body>
          <joint type="free"/>
          <geom type="sphere" size="0.05" mass="1"/>
        </body>
        <body pos="1 0 0">
          <joint name="hinge0" type="hinge" axis="0 1 0"/>
          <geom type="sphere" size="0.05" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <position joint="hinge0" kp="10" kv="1"/>
      </actuator>
      <keyframe>
        <key qpos="0 0 0 1 0 0 0 0" qvel="0 0 0 0 0 0 1" ctrl="0.1"/>
      </keyframe>
    </mujoco>
    """,
      keyframe=0,
      overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE},
    )

    mujoco.mj_step(mjm, mjd)

    out_smooth_vel = wp.zeros((1, m.nC), dtype=float)
    mjw.deriv_smooth_vel(m, d, out_smooth_vel)

    mjw_out = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(
      mjw_out, out_smooth_vel.numpy().reshape(-1).astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind
    )

    mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
    mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
    mj_M = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    mj_out = mj_M - mjm.opt.timestep * mj_qDeriv

    self.assertFalse(np.any(np.isnan(mjw_out)))
    _assert_eq(mjw_out, mj_out, "M - dt * qDeriv (sparse, free joint precedes actuated dof)")

  def test_actearly_derivative(self):
    """Implicit derivatives should use next activation when actearly is set."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <option timestep="1" integrator="implicitfast"/>
      <worldbody>
        <body>
          <joint name="early" type="slide"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
        <body pos="1 0 0">
          <joint name="late" type="slide"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <general joint="early" dyntype="integrator" gaintype="affine"
                 gainprm="1 0 1" actearly="true"/>
        <general joint="late" dyntype="integrator" gaintype="affine"
                 gainprm="1 0 1" actearly="false"/>
      </actuator>
      <keyframe>
        <key ctrl="1 1" act="0 0"/>
      </keyframe>
    </mujoco>
    """,
      keyframe=0,
    )

    # both should have same act_dot (ctrl = 1 for integrator dynamics)
    _assert_eq(d.act_dot.numpy()[0, 0], d.act_dot.numpy()[0, 1], "act_dot")

    # compute qDeriv using deriv_smooth_vel (M's CSR layout, nC entries)
    out_smooth_vel = wp.zeros((1, m.nC), dtype=float)
    mjw.deriv_smooth_vel(m, d, out_smooth_vel)
    mjw_out = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(mjw_out, out_smooth_vel.numpy()[0].astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)

    # with actearly=true and nonzero act_dot, derivative should differ
    # because actearly uses next activation: act + act_dot*dt
    # for our model: next_act = 0 + 1*1 = 1, current_act = 0
    # derivative adds gain_vel * act to qDeriv diagonal
    # qDeriv = M - dt * actuator_vel_derivative
    # for independent bodies with mass=1: M diagonal = 1.0
    # actearly=true: vel = gain_vel * next_act = 1 * 1 = 1, out = 1 - 1*1 = 0
    # actearly=false: vel = gain_vel * current_act = 1 * 0 = 0, out = 1 - 1*0 = 1
    self.assertNotAlmostEqual(
      mjw_out[0, 0],
      mjw_out[1, 1],
      msg="actearly=true should use next activation in derivative",
    )
    _assert_eq(mjw_out[0, 0], 0.0, "actearly=true: M - dt*gain_vel*next_act = 1 - 1*1 = 0")
    _assert_eq(mjw_out[1, 1], 1.0, "actearly=false: M - dt*gain_vel*current_act = 1 - 1*0 = 1")

  def test_deriv_smooth_vel_delay_history(self):
    """deriv_smooth_vel matches C with actuator delay/history (nhistory > 0)."""
    xml = """
    <mujoco>
      <option timestep="0.005" integrator="implicitfast"/>
      <worldbody>
        <body>
          <joint name="slide" type="slide" axis="1 0 0"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor joint="slide" delay="0.01" nsample="3" interp="linear"
                 input="pos vel" controller="20 0 5"
                 motorconst="1" resistance="1"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)
    d.ctrl.assign(np.array([[0.5]]))
    mjd.ctrl[0] = 0.5
    for _ in range(5):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)

    out_smooth_vel = wp.zeros((1, m.nC), dtype=float)
    mjw.deriv_smooth_vel(m, d, out_smooth_vel)

    mjw_out = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(mjw_out, out_smooth_vel.numpy()[0].astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)

    mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
    mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
    mj_M = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    mj_out = mj_M - mjm.opt.timestep * mj_qDeriv

    self.assertFalse(np.any(np.isnan(mjw_out)))
    _assert_eq(mjw_out, mj_out, "M - dt * qDeriv with nhistory > 0")

  def test_forcerange_clamped_derivative(self):
    """Implicit integration is more accurate than Euler with active forcerange clamping."""
    xml = """
    <mujoco>
      <option timestep="0.01" integrator="implicitfast"/>
      <worldbody>
        <geom type="plane" size="10 10 0.001"/>
        <body pos="0 0 1">
          <joint name="slide" type="slide" axis="1 0 0"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <position joint="slide" kp="10000" kv="1000" forcerange="-10 10"/>
      </actuator>
    </mujoco>
    """

    dt_small = 5e-4
    dt_large = 5e-2
    duration = 1.0
    nsteps_large = int(duration / dt_large)
    nsubstep = int(dt_large / dt_small)

    # ground truth: Euler with small timestep
    mjm_gt = mujoco.MjModel.from_xml_string(xml)
    mjd_gt = mujoco.MjData(mjm_gt)
    mjm_gt.opt.timestep = dt_small
    mjm_gt.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    mujoco.mj_resetData(mjm_gt, mjd_gt)
    mjd_gt.ctrl[0] = 0.5

    # implicitfast at large timestep
    mjm_impl, mjd_impl, m_impl, d_impl = test_data.fixture(xml=xml)
    m_impl.opt.timestep.fill_(dt_large)
    m_impl.opt.integrator = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    d_impl.ctrl.fill_(0.5)

    # euler at large timestep
    mjm_euler, mjd_euler, m_euler, d_euler = test_data.fixture(xml=xml)
    m_euler.opt.timestep.fill_(dt_large)
    m_euler.opt.integrator = int(mujoco.mjtIntegrator.mjINT_EULER)
    d_euler.ctrl.fill_(0.5)

    error_implicit = 0.0
    error_euler = 0.0

    with wp.ScopedCapture() as capture_impl:
      mjw.step(m_impl, d_impl)
    with wp.ScopedCapture() as capture_euler:
      mjw.step(m_euler, d_euler)

    for _ in range(nsteps_large):
      # ground truth: small steps with Euler
      mujoco.mj_step(mjm_gt, mjd_gt, nsubstep)

      # implicit at large timestep
      wp.capture_launch(capture_impl.graph)

      # euler at large timestep
      wp.capture_launch(capture_euler.graph)

      # accumulate errors
      gt_qpos = mjd_gt.qpos[0]
      diff_implicit = gt_qpos - d_impl.qpos.numpy()[0, 0]
      diff_euler = gt_qpos - d_euler.qpos.numpy()[0, 0]
      error_implicit += diff_implicit * diff_implicit
      error_euler += diff_euler * diff_euler

    self.assertLess(
      error_implicit,
      error_euler,
      "implicitfast should be more accurate than Euler at large timestep when forcerange derivatives are correctly handled",
    )

  @parameterized.parameters(
    mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    mujoco.mjtIntegrator.mjINT_IMPLICIT,
    mujoco.mjtIntegrator.mjINT_DISCRETE,
  )
  def test_jnt_actfrcrange_saturation(self, integrator):
    """Tests skipping implicit actuator derivatives under joint actuatorfrcrange saturation."""
    # world 0: unsaturated; world 1: upper-clamped; world 2: lower-clamped via actuatorgravcomp
    ctrls = np.array(
      [
        [0.1, 0.01, 0.01],
        [-0.2, 0.052, 0.08],
        [0.3, -0.015, -0.02],
      ],
      dtype=np.float32,
    )
    qvels = np.array(
      [
        [0.2, -0.1],
        [-0.3, 0.15],
        [0.1, -0.05],
      ],
      dtype=np.float32,
    )
    nworld = len(ctrls)
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="j0" axis="0 1 0" damping="1.5"/>
            <geom pos="0.5 0 0" size="0.05" mass="1"/>
            <body pos="0.5 0 0" gravcomp="1">
              <joint name="j1" axis="0 1 0" damping="2" actuatorgravcomp="true"
                actuatorfrclimited="true" actuatorfrcrange="-12 12"/>
              <geom pos="1 0 0" size="0.05" mass="1"/>
            </body>
          </body>
        </worldbody>
        <actuator>
          <position joint="j0" kp="20" kv="3"/>
          <position joint="j1" kp="500" kv="50" forcerange="-20 20"/>
          <general jointinparent="j1" biastype="affine" gainprm="100" biasprm="0 -100 -10"/>
        </actuator>
      </mujoco>
      """,
      overrides={"opt.integrator": integrator, "opt.run_qacc_smooth": True},
      nworld=nworld,
    )

    d.qvel.assign(qvels)
    d.ctrl.assign(ctrls)

    if integrator in (
      mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
      mujoco.mjtIntegrator.mjINT_IMPLICIT,
    ):
      out_smooth_vel = wp.empty((nworld, m.nC), dtype=float)
      out_smooth_vel.fill_(wp.inf)
      d.qpos.assign(np.zeros((nworld, mjm.nq), dtype=np.float32))
      forward.fwd_position(m, d, factorize=False)
      forward.fwd_velocity(m, d)
      forward.fwd_actuation(m, d)
      mjw.deriv_smooth_vel(m, d, out_smooth_vel)
      d.qacc_smooth.fill_(wp.inf)
      d.qacc.fill_(wp.inf)
      mjw.step(m, d)

      actuator_force = d.actuator_force.numpy()
      qfrc_actuator = d.qfrc_actuator.numpy()
      smooth_vel = out_smooth_vel.numpy()
      qpos_next = d.qpos.numpy()
      qvel_next = d.qvel.numpy()

      for w in range(nworld):
        mjd = mujoco.MjData(mjm)
        mjd.qvel[:] = qvels[w]
        mjd.ctrl[:] = ctrls[w]
        mujoco.mj_forward(mjm, mjd)
        _assert_eq(actuator_force[w], mjd.actuator_force, f"actuator_force_w{w}")
        _assert_eq(qfrc_actuator[w], mjd.qfrc_actuator, f"qfrc_actuator_w{w}")

        mujoco.mj_step(mjm, mjd)
        if integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST:
          mj_M = np.zeros((mjm.nv, mjm.nv))
          mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
          mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
          mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
          mjw_out = np.zeros((mjm.nv, mjm.nv))
          mujoco.mju_sym2dense(mjw_out, smooth_vel[w].astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
          _assert_eq(mjw_out, mj_M - mjm.opt.timestep * mj_qDeriv, f"M - dt * qDeriv_w{w}")

        _assert_eq(qpos_next[w], mjd.qpos, f"qpos_next_w{w}")
        _assert_eq(qvel_next[w], mjd.qvel, f"qvel_next_w{w}")

      # worlds 1 and 2 saturate jnt_actfrcrange while individual actuator 1 stays inside (-20, 20)
      self.assertTrue(np.all(np.abs(actuator_force[:, 1]) < 19.0))
      self.assertLess(np.abs(qfrc_actuator[0, 1]), 12.0)
      _assert_eq(qfrc_actuator[1, 1], 12.0, "upper_clamped_j1")
      _assert_eq(qfrc_actuator[2, 1], -12.0, "lower_clamped_j1")
      self.assertGreater(smooth_vel[0, -1] - smooth_vel[1, -1], 0.5)
      _assert_eq(smooth_vel[1, -1], smooth_vel[2, -1], "clamped_diag_j1")
    else:
      for arr in (d.qacc_smooth, d.qacc, d.efm_as):
        arr.fill_(wp.inf)
      mjw.forward(m, d)
      actuator_force = d.actuator_force.numpy()
      qfrc_actuator = d.qfrc_actuator.numpy()
      qacc_smooth = d.qacc_smooth.numpy()
      qacc = d.qacc.numpy()
      efm_as = d.efm_as.numpy()
      for w in range(nworld):
        mjd = mujoco.MjData(mjm)
        mjd.qvel[:] = qvels[w]
        mjd.ctrl[:] = ctrls[w]
        mujoco.mj_forward(mjm, mjd)
        _assert_eq(actuator_force[w], mjd.actuator_force, f"actuator_force_w{w}")
        _assert_eq(qfrc_actuator[w], mjd.qfrc_actuator, f"qfrc_actuator_w{w}")
        _assert_eq(qacc_smooth[w], mjd.qacc_smooth, f"qacc_smooth_w{w}")
        _assert_eq(qacc[w], mjd.qacc, f"qacc_w{w}")
        self.assertGreater(efm_as[w, 0], 0.0)
        if w == 0:
          self.assertTrue(np.all(efm_as[w, 1:] > 0.0))
        else:
          np.testing.assert_allclose(efm_as[w, 1:], 0.0, atol=0.0)

  @parameterized.product(
    integrator=(
      mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
      mujoco.mjtIntegrator.mjINT_IMPLICIT,
      mujoco.mjtIntegrator.mjINT_DISCRETE,
    ),
    nworld=(1, 2),
  )
  def test_dcmotor_jnt_actfrcrange_saturation(self, integrator, nworld):
    """Tests that joint actuatorfrcrange clamping zeroes DC motor derivatives."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.002"/>
        <worldbody>
          <body>
            <joint name="j" type="slide" actuatorfrclimited="true" actuatorfrcrange="-2 2"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <dcmotor joint="j" motorconst="1" resistance="1" input="pos vel" controller="20 0 4"
                   cogging="0.5 3 0" lugre="100 2 5 6 0.1"/>
          <position joint="j" kp="4" kv="1"/>
        </actuator>
        <keyframe>
          <key qpos="0.9" ctrl="1.1 0 1.0" act="0.005"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.integrator": integrator},
      nworld=nworld,
    )

    # world 0: clamped (ctrl pushes qfrc_actuator to +2.0)
    # world 1: unsaturated (ctrl keeps qfrc_actuator inside [-2, 2])
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mujoco.mj_resetDataKeyframe(mjm, mjd1, 0)
      mjd1.ctrl[:] = [0.95, 0, 0.95]
      mjd1.qpos[:] = [0.9]
      mjd1.qvel[:] = [0.05]
      mjd1.act[0] = 0.005
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)
      ctrl_np = d.ctrl.numpy()
      qvel_np = d.qvel.numpy()
      act_np = d.act.numpy()
      ctrl_np[1] = mjd1.ctrl
      qvel_np[1] = mjd1.qvel
      act_np[1] = mjd1.act
      d.ctrl.assign(ctrl_np)
      d.qvel.assign(qvel_np)
      d.act.assign(act_np)

    for arr in (d.actuator_force, d.qfrc_actuator, d.qacc, d.efm_as):
      arr.fill_(wp.inf)
    mjw.forward(m, d)

    actuator_force = d.actuator_force.numpy()
    qfrc_actuator = d.qfrc_actuator.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      _assert_eq(actuator_force[w], mjds[w].actuator_force, f"actuator_force (world {w})")
      _assert_eq(qfrc_actuator[w], mjds[w].qfrc_actuator, f"qfrc_actuator (world {w})")
      _assert_eq(qacc[w], mjds[w].qacc, f"qacc (world {w})")

    # In world 0, joint is clamped to 2.0; in world 1, unclamped (< 2.0)
    _assert_eq(qfrc_actuator[0, 0], 2.0, "clamped_world0")
    if nworld == 2:
      self.assertLess(np.abs(qfrc_actuator[1, 0]), 2.0)

    if integrator == mujoco.mjtIntegrator.mjINT_DISCRETE:
      efm_as = d.efm_as.numpy()
      for w in range(nworld):
        expected = np.zeros(mjm.nactuator)
        for t in range(mjds[w].nefmA):
          expected[mjds[w].efm_aid[t]] = mjds[w].efm_as[t]
        _assert_eq(efm_as[w], expected, f"efm_as (world {w})")
      # Clamped world has no active actuators in efm_as
      np.testing.assert_allclose(efm_as[0], 0.0, atol=0.0)
      if nworld == 2:
        self.assertTrue(np.all(efm_as[1] > 0.0))
        self.assertFalse(np.allclose(efm_as[0], efm_as[1]))
      return

    out = wp.empty((nworld, m.nC), dtype=float)
    out.fill_(wp.inf)
    derivative.deriv_smooth_vel(m, d, out)
    out_np = out.numpy()

    for w in range(nworld):
      mujoco.mj_step(mjm, mjds[w])
      expected = mjds[w].M - mjm.opt.timestep * mjds[w].qDeriv
      _assert_eq(out_np[w], expected, f"M - dt * qDeriv (world {w})")

    if nworld == 2:
      self.assertFalse(np.allclose(out_np[0], out_np[1]))

  _RNE_MODELS = {
    "hinge_chain": """
    <mujoco>
      <option>
        <flag gravity="disable"/>
      </option>
      <worldbody>
        <body>
          <geom type="capsule" size=".05" fromto="0 0 0 0.3 0 0"/>
          <joint name="j0" type="hinge" axis="0 1 0"/>
          <body pos="0.3 0 0">
            <geom type="capsule" size=".05" fromto="0 0 0 0.3 0 0"/>
            <joint name="j1" type="hinge" axis="0 1 0"/>
            <body pos="0.3 0 0">
              <geom type="capsule" size=".05" fromto="0 0 0 0.3 0 0"/>
              <joint name="j2" type="hinge" axis="0 0 1"/>
              <body pos="0.3 0 0">
                <geom type="capsule" size=".05" fromto="0 0 0 0.3 0 0"/>
                <joint name="j3" type="hinge" axis="1 0 0"/>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
      <keyframe>
        <key qpos="0.5 1.0 -0.3 0.7" qvel="2.0 -1.5 3.0 -0.5"/>
      </keyframe>
    </mujoco>
    """,
    "free_joint": """
    <mujoco>
      <option>
        <flag gravity="disable" contact="disable"/>
      </option>
      <worldbody>
        <body>
          <freejoint/>
          <geom type="box" size=".1 .2 .3" mass="1"/>
        </body>
      </worldbody>
      <keyframe>
        <key qpos="0 0 1 1 0 0 0" qvel="1.0 -0.5 0.3 0.2 -0.8 1.5"/>
      </keyframe>
    </mujoco>
    """,
    "mixed_chain": """
    <mujoco>
      <option>
        <flag constraint="disable"/>
      </option>
      <worldbody>
        <body pos="0.15 0 0">
          <joint type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.02" fromto="0 0 0 .1 0 0"/>
          <body pos="0.1 0 0">
            <joint type="slide" axis="1 0 0"/>
            <geom type="capsule" size="0.015" fromto="-.1 0 0 .1 0 0"/>
            <body pos=".1 0 0">
              <joint type="ball"/>
              <geom type="box" size=".02" fromto="0 0 0 0 .1 0"/>
              <body pos="0 .1 0">
                <joint axis="1 0 0"/>
                <geom type="capsule" size="0.02" fromto="0 0 0 0 .1 0"/>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
      <keyframe>
        <key qpos="0.974068045 0.09778919028 0.8824329717 0.2947814751 -0.3653561696 0.03050904378 -0.5772862322"
             qvel="5.241365683 1.565431578 3.319814864 -2.229322074 -0.2737814514 -1.358480177"/>
      </keyframe>
    </mujoco>
    """,
    "branched": """
    <mujoco>
      <option/>
      <worldbody>
        <body>
          <joint type="slide" axis="0 0 1"/>
          <geom size=".03"/>
          <body>
            <joint axis="0 1 0"/>
            <geom type="capsule" size=".01" fromto="0 0 0 .1 0 0"/>
          </body>
        </body>
        <body pos="0 0.1 0">
          <joint name="slide" type="slide" axis="0 0 1"/>
          <geom size=".03"/>
          <body>
            <joint name="hinge" axis="0 1 0"/>
            <geom type="capsule" size=".01" fromto="0 0 0 .1 0 0"/>
          </body>
        </body>
      </worldbody>
      <keyframe>
        <key qpos="-0.198162 0 -0.198162 0" qvel="-1.962 0 -1.962 0"/>
      </keyframe>
    </mujoco>
    """,
    "tumbling_thin_object": """
    <mujoco>
      <option density="1.225" viscosity="1.8e-5" wind="0 0 1">
        <flag constraint="disable"/>
      </option>
      <worldbody>
        <body>
          <freejoint/>
          <body>
            <geom type="box" size=".025 .01 0.0001" pos=".025 0 0" euler="20 0 0" mass="1e-4"/>
          </body>
          <body>
            <geom type="box" size=".025 .01 0.0001" pos="-.025 0 0" euler="-19 0 0" mass="1e-4"/>
          </body>
        </body>
      </worldbody>
      <keyframe>
        <key qpos="0.0004946999296 -0.001202060483 -0.0555835832 0.7523249953 0.001535295742 0.01207989364 -0.6586796038"
             qvel="0.007826319845 -0.0166791028 -0.4384455175 0.09592236433 0.1566970362 -15.31785051"/>
      </keyframe>
    </mujoco>
    """,
    "tumbling_ellipsoid": """
    <mujoco>
      <option density="1.225" viscosity="1.8e-5" wind="0 0 1">
        <flag constraint="disable"/>
      </option>
      <worldbody>
        <body>
          <freejoint/>
          <geom type="box" size=".025 .01 0.0001" pos=".025 0 0" euler="20 0 0" mass="1e-4" fluidshape="ellipsoid"/>
          <geom type="box" size=".025 .01 0.0001" pos="-.025 0 0" euler="-19 0 0" mass="1e-4" fluidshape="ellipsoid"/>
        </body>
      </worldbody>
      <keyframe>
        <key qpos="-7.555310792e-05 9.606312749e-05 -0.03860222825 0.3270616399 -0.002154923278 0.005836083002 -0.944982529"
             qvel="-0.0002248200636 3.956744354e-06 -0.1660734509 0.000756193568 0.2852354411 -23.83662532"/>
      </keyframe>
    </mujoco>
    """,
    "pendulum_stiffness": """
    <mujoco>
      <option>
        <flag constraint="disable"/>
      </option>
      <worldbody>
        <body pos="0.15 0 0">
          <joint type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.02" fromto="0 0 0 .1 0 0"/>
          <body pos="0.1 0 0">
            <joint type="slide" axis="1 0 0" stiffness="200"/>
            <geom type="capsule" size="0.015" fromto="-.1 0 0 .1 0 0"/>
            <body pos=".1 0 0">
              <joint type="ball"/>
              <geom type="box" size=".02" fromto="0 0 0 0 .1 0"/>
              <body pos="0 .1 0">
                <joint axis="1 0 0"/>
                <geom type="capsule" size="0.02" fromto="0 0 0 0 .1 0"/>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
      <keyframe>
        <key qpos="1.046766071 0.02856001812 0.9491354349 0.2279934469 -0.09267758993 -0.1963969926 0.05635068068"
             qvel="6.031731375 0.1635244246 -3.466530779 9.931235553 -9.339705364 16.62432373"/>
      </keyframe>
    </mujoco>
    """,
    "damped_pendulum": """
    <mujoco>
      <default>
        <joint damping=".01"/>
      </default>
      <option>
        <flag constraint="disable"/>
      </option>
      <worldbody>
        <body pos="0.15 0 0">
          <joint name="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.02" fromto="0 0 0 .1 0 0"/>
          <body pos="0.1 0 0">
            <joint type="slide" axis="1 0 0" stiffness="200"/>
            <geom type="capsule" size="0.015" fromto="-.1 0 0 .1 0 0"/>
            <body pos=".1 0 0">
              <joint type="ball"/>
              <geom type="box" size=".02" fromto="0 0 0 0 .1 0"/>
              <body pos="0 .1 0">
                <joint axis="1 0 0"/>
                <geom type="capsule" size="0.02" fromto="0 0 0 0 0 .1"/>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
      <keyframe>
        <key qpos="0.9260158353 0.02554858795 0.9692205685 0.07944192314 -0.115133083 -0.2025952704 -0.12351129"
             qvel="6.446399218 0.2195989631 0.230254317 0.2110774142 -9.605579935 -3.906956847"/>
      </keyframe>
    </mujoco>
    """,
  }

  @parameterized.named_parameters(
    [dict(testcase_name=f"{name}_dense", xml_name=name, jacobian=mujoco.mjtJacobian.mjJAC_DENSE) for name in _RNE_MODELS]
    + [dict(testcase_name=f"{name}_sparse", xml_name=name, jacobian=mujoco.mjtJacobian.mjJAC_SPARSE) for name in _RNE_MODELS]
  )
  def test_rne_derivative(self, xml_name, jacobian):
    """Tests RNE derivative matches MuJoCo's qDeriv with mjINT_IMPLICIT."""
    mjm, mjd, m, d = test_data.fixture(
      xml=self._RNE_MODELS[xml_name],
      keyframe=0,
      overrides={"opt.jacobian": jacobian},
    )

    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
    mujoco.mj_step(mjm, mjd)

    out_rne = wp.zeros((1, m.nD), dtype=float)
    derivative.deriv_rne_vel(m, d, out_rne)

    mjw_rne = np.zeros((m.nv, m.nv))
    for elem, (i, j) in enumerate(zip(m.qD_fullm_i.numpy(), m.qD_fullm_j.numpy())):
      mjw_rne[i, j] = out_rne.numpy()[0, elem]

    mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
    mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)

    _assert_eq(mjw_rne, -mjm.opt.timestep * mj_qDeriv, f"RNE {xml_name}")

  def test_passive_derivatives(self):
    """Tests derivatives for passive forces (joint and tendon stiffness/damping)."""
    xml = """
    <mujoco>
      <option integrator="implicitfast"/>
      <worldbody>
        <body name="box">
          <joint type="hinge" axis="0 1 0" stiffness="10" damping="1"/>
          <geom type="sphere" size=".1" mass="1"/>
          <site name="site1" pos="0 0 0.1"/>
        </body>
        <site name="site2" pos="0 0 1"/>
      </worldbody>
      <tendon>
        <spatial stiffness="100" damping="10">
          <site site="site1"/>
          <site site="site2"/>
        </spatial>
      </tendon>
      <keyframe>
        <key qpos="0.5" qvel="2.0"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(
      xml=xml,
      keyframe=0,
    )

    mujoco.mj_step(mjm, mjd)

    # deriv_smooth_vel outputs in M's CSR layout (nC entries).
    out_smooth_vel = wp.zeros((1, m.nC), dtype=float)
    forward.fwd_position(m, d, factorize=False)
    forward.fwd_velocity(m, d)
    mjw.deriv_smooth_vel(m, d, out_smooth_vel)

    mjw_out = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(mjw_out, out_smooth_vel.numpy()[0].astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)

    mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
    mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)

    mj_M = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    expected_out = mj_M - mjm.opt.timestep * mj_qDeriv

    self.assertFalse(np.any(np.isnan(mjw_out)))
    _assert_eq(mjw_out, expected_out, "M - dt * qDeriv")

  _DCMOTOR_XML = """
    <mujoco>
      <worldbody>
        <body name="motor1" pos="0 0.1 0">
          <joint name="slide1" type="slide" axis="0 0 1"/>
          <geom size=".03"/>
        </body>
        <body name="motor2" pos="0 0.2 0">
          <joint name="slide2" type="slide" axis="0 0 1"/>
          <geom size=".03"/>
        </body>
        <body name="motor3" pos="0 0.3 0">
          <joint name="slide3" type="slide" axis="0 0 1"/>
          <geom size=".03"/>
        </body>
        <body name="motor4" pos="0 0.4 0">
          <joint name="joint4"/>
          <geom size=".03"/>
        </body>
        <body name="motor5" pos="0 0.5 0">
          <joint name="slide5" type="slide" axis="0 0 1"/>
          <geom size=".03"/>
        </body>
        <body name="motor6" pos="0 0.6 0">
          <joint name="slide6" type="slide" axis="0 0 1"/>
          <geom size=".03"/>
        </body>
        <body name="motor7" pos="0 0.7 0">
          <joint name="slide7" type="slide" axis="0 0 1"/>
          <geom size=".03"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor name="dc_bias" joint="slide1"
                 motorconst="2.0" resistance="0.5" input="voltage"/>
        <dcmotor name="dc_vel" joint="slide2"
                 motorconst="1.0" resistance="1.0"
                 input="vel" controller="0 0 5"/>
        <dcmotor name="dc_pos" joint="slide3"
                 motorconst="1.0" resistance="1.0"
                 input="pos vel" controller="10 0 5"/>
        <dcmotor name="dc_lugre" joint="joint4"
                 motorconst="0.05" resistance="2.0"
                 input="none"
                 lugre="1e4 100 0.005 0.008 0.1"/>
        <dcmotor name="dc_stateful_v" joint="slide5"
                 motorconst="2.0" resistance="0.5"
                 inductance="0.001" input="voltage"/>
        <dcmotor name="dc_stateful_pos" joint="slide6"
                 motorconst="1.0" resistance="1.0"
                 inductance="0.001"
                 input="pos vel" controller="10 0 5"/>
        <dcmotor name="dc_stateful_vel" joint="slide7"
                 motorconst="1.0" resistance="1.0"
                 inductance="0.001"
                 input="vel" controller="0 0 5"/>
      </actuator>
      <keyframe>
        <key qvel="1 2 3 4 5 6 7" ctrl=".1 .2 .3 .4 .5 .6 .7 .8"/>
      </keyframe>
    </mujoco>
  """

  @absltest.skip("TODO(team): Support dcmotor setpoint controller redesign.")
  @parameterized.parameters(
    mujoco.mjtJacobian.mjJAC_DENSE,
    mujoco.mjtJacobian.mjJAC_SPARSE,
  )
  @absltest.skip("TODO(team): Support dcmotor setpoint controller redesign.")
  def test_smooth_vel_dcmotor(self, jacobian):
    """Tests qDeriv parity with MuJoCo C for all DCMotor modes."""
    mjm, mjd, m, d = test_data.fixture(
      xml=self._DCMOTOR_XML,
      keyframe=0,
      overrides={"opt.jacobian": jacobian},
    )

    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    mujoco.mj_step(mjm, mjd)

    # deriv_smooth_vel outputs in M's CSR layout (nC entries).
    out = wp.zeros((1, m.nC), dtype=float)

    forward.fwd_position(m, d, factorize=False)
    forward.fwd_velocity(m, d)
    derivative.deriv_smooth_vel(m, d, out)

    mjw_out = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(mjw_out, out.numpy()[0].astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)

    mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
    mujoco.mju_sparse2dense(
      mj_qDeriv,
      mjd.qDeriv,
      mjm.D_rownnz,
      mjm.D_rowadr,
      mjm.D_colind,
    )

    mj_M = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(mj_M, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    expected_out = mj_M - mjm.opt.timestep * mj_qDeriv

    _assert_eq(mjw_out, expected_out, "M - dt * qDeriv DCMotor")

  @absltest.skip("TODO(team): Support dcmotor setpoint controller redesign.")
  def test_dcmotor_stateful_analytical(self):
    """Stateful DCMotor derivative matches analytical formula."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <option timestep="0.002"/>
      <worldbody>
        <body>
          <joint name="j" type="slide"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor name="dc" joint="j" motorconst="2.0"
                 resistance="0.5" inductance="0.0005"
                 input="pos vel" controller="10 0 5"/>
      </actuator>
    </mujoco>
    """,
    )

    # Set nonzero velocity and ctrl
    mjd.qvel[0] = 1.0
    mjd.ctrl[0] = 0.5
    mjd.ctrl[1] = 0.0
    mujoco.mj_forward(mjm, mjd)
    d = mjw.put_data(mjm, mjd)

    out = wp.zeros((1, m.nC), dtype=float)
    forward.fwd_position(m, d, factorize=False)
    forward.fwd_velocity(m, d)
    derivative.deriv_smooth_vel(m, d, out)

    # Expected: K*(dVdw - K)*(1 - exp(-h/te))/R = -kd*(1 - exp(-h/te))
    # K=2, R=0.5, te=0.001 (L/R = 0.0005/0.5), h=0.002, kd=5
    te, h, kd = 0.001, 0.002, 5.0
    expected = -kd * (1.0 - np.exp(-h / te))

    # Extract diagonal
    out_diag = out.numpy()[0, 0]
    dt = mjm.opt.timestep
    qDeriv_diag = (1.0 - out_diag) / dt

    np.testing.assert_allclose(
      qDeriv_diag,
      expected,
      atol=1e-4,
      err_msg="stateful DCMotor derivative vs formula",
    )

  @absltest.skip("TODO(team): Support dcmotor setpoint controller redesign.")
  def test_dcmotor_stateful_converges_to_stateless(self):
    """Stateful DCMotor derivative converges to stateless as te->0."""
    xml_stateless = """
    <mujoco>
      <option timestep="0.002"/>
      <worldbody>
        <body>
          <joint name="j" type="slide"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor name="dc" joint="j" motorconst="1.0"
                 resistance="1.0" input="pos vel"
                 controller="10 0 5"/>
      </actuator>
    </mujoco>
    """

    xml_stateful = """
    <mujoco>
      <option timestep="0.002"/>
      <worldbody>
        <body>
          <joint name="j" type="slide"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <dcmotor name="dc" joint="j" motorconst="1.0"
                 resistance="1.0" inductance="1e-8"
                 input="pos vel" controller="10 0 5"/>
      </actuator>
    </mujoco>
    """

    # Stateless
    mjm_sl, mjd_sl, m_sl, d_sl = test_data.fixture(xml=xml_stateless)
    mjd_sl.qvel[0] = 1.0
    mjd_sl.ctrl[0] = 0.5
    mujoco.mj_forward(mjm_sl, mjd_sl)
    d_sl = mjw.put_data(mjm_sl, mjd_sl)
    out_sl = wp.zeros((1, m_sl.nC), dtype=float)
    forward.fwd_position(m_sl, d_sl, factorize=False)
    forward.fwd_velocity(m_sl, d_sl)
    derivative.deriv_smooth_vel(m_sl, d_sl, out_sl)

    # Stateful (te ≈ 0)
    mjm_sf, mjd_sf, m_sf, d_sf = test_data.fixture(xml=xml_stateful)
    mjd_sf.qvel[0] = 1.0
    mjd_sf.ctrl[0] = 0.5
    mujoco.mj_forward(mjm_sf, mjd_sf)
    d_sf = mjw.put_data(mjm_sf, mjd_sf)
    out_sf = wp.zeros((1, m_sf.nC), dtype=float)
    forward.fwd_position(m_sf, d_sf, factorize=False)
    forward.fwd_velocity(m_sf, d_sf)
    derivative.deriv_smooth_vel(m_sf, d_sf, out_sf)

    # Extract diagonals
    val_sl = out_sl.numpy()[0, 0]
    val_sf = out_sf.numpy()[0, 0]

    np.testing.assert_allclose(
      val_sf,
      val_sl,
      atol=1e-4,
      err_msg="stateful should converge to stateless as te->0",
    )

  @parameterized.parameters(1, 2)
  def test_dcmotor_thermal_derivative(self, nworld):
    """Verify hot winding resistance is used for stateless and stateful DC motor derivatives."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast"/>
        <worldbody>
          <body>
            <joint name="sl_bemf" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body>
            <joint name="sf_bemf" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body>
            <joint name="sl_ctrl" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body>
            <joint name="sf_ctrl" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <dcmotor joint="sl_bemf" motorconst="1" resistance="1"
                   thermal="1 1 0 0.004 25 25"/>
          <dcmotor joint="sf_bemf" motorconst="1" resistance="1"
                   inductance="0 0.01" thermal="1 1 0 0.004 25 25"/>
          <dcmotor joint="sl_ctrl" motorconst="1" resistance="1"
                   input="vel" controller="0 0 5"
                   thermal="1 1 0 0.004 25 25"/>
          <dcmotor joint="sf_ctrl" motorconst="1" resistance="1"
                   input="vel" controller="0 0 5"
                   inductance="0 0.01" thermal="1 1 0 0.004 25 25"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    # World 0: 250-degree rise -> R = 2.0; World 1: 500-degree rise -> R = 3.0.
    temp_rises = [250.0, 500.0]
    mjds = []
    act_np = d.act.numpy()
    qvel_np = d.qvel.numpy()
    for w in range(nworld):
      mjd_w = mjd if w == 0 else mujoco.MjData(mjm)
      for i in range(4):
        mjd_w.act[mjm.actuator_actadr[i]] = temp_rises[w]
        mjd_w.qvel[i] = 0.5
      mujoco.mj_forward(mjm, mjd_w)
      act_np[w] = mjd_w.act
      qvel_np[w] = mjd_w.qvel
      mjds.append(mjd_w)

    d.act.assign(act_np)
    d.qvel.assign(qvel_np)

    out = wp.empty((nworld, m.nC), dtype=float)
    out.fill_(wp.inf)

    forward.fwd_position(m, d, factorize=False)
    forward.fwd_velocity(m, d)
    derivative.deriv_smooth_vel(m, d, out)

    dt = mjm.opt.timestep
    te = 0.01
    s = 1.0 - np.exp(-dt / te)
    out_np = out.numpy()

    for w in range(nworld):
      R = 1.0 * (1.0 + 0.004 * temp_rises[w])
      expected_qderiv = np.array(
        [
          -1.0 / R,  # stateless back-EMF: -K^2 / R
          -1.0 * s / R,  # stateful back-EMF: -K^2 * s / R
          -5.0 * (1.0 / R),  # stateless ctrl: -kd * (R0 / R)
          -5.0 * (1.0 / R) * s,  # stateful ctrl: -kd * (R0 / R) * s
        ]
      )
      actual_qderiv = (1.0 - out_np[w, :4]) / dt

      np.testing.assert_allclose(
        actual_qderiv,
        expected_qderiv,
        atol=1e-4,
        err_msg=f"thermal DCMotor velocity derivative vs expected (world {w})",
      )

      mujoco.mj_step(mjm, mjds[w])
      np.testing.assert_allclose(
        actual_qderiv,
        mjds[w].qDeriv[:4],
        atol=1e-4,
        err_msg=f"thermal DCMotor velocity derivative vs mjd.qDeriv (world {w})",
      )

    if nworld == 2:
      self.assertFalse(np.allclose(out_np[0], out_np[1]))

  @parameterized.product(
    integrator=(mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtIntegrator.mjINT_DISCRETE),
    nworld=(1, 2),
  )
  def test_dcmotor_saturation_derivative(self, integrator, nworld):
    """Tests DC motor derivatives under force, tendon, Vmax and dimax saturation."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="clamp" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body>
            <joint name="sl_vmax" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body>
            <joint name="sf_vmax" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body>
            <joint name="sf_dimax" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body>
            <joint name="ten_clamp" type="slide"/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="ten" actuatorfrclimited="true" actuatorfrcrange="-2 2">
            <joint joint="ten_clamp" coef="1"/>
          </fixed>
        </tendon>
        <actuator>
          <dcmotor joint="clamp" motorconst="1" resistance="1" input="pos vel" controller="20 0 4"
                   saturation="2" cogging="0.5 3 0" lugre="100 2 5 6 0.1"/>
          <dcmotor joint="sl_vmax" motorconst="2" resistance="1" input="pos vel"
                   controller="20 0 6 0 0 3"/>
          <dcmotor joint="sf_vmax" motorconst="2" resistance="1" inductance="0 0.005"
                   input="pos vel" controller="20 0 6 0 0 3"/>
          <dcmotor joint="sf_dimax" motorconst="2" resistance="1" inductance="0 0.005"
                   saturation="0 0 5" input="pos vel" controller="20 0 6"/>
          <dcmotor tendon="ten" motorconst="1" resistance="1" input="pos vel" controller="20 0 4"
                   cogging="0.5 3 0" lugre="100 2 5 6 0.1"/>
          <position tendon="ten" kp="4" kv="1"/>
        </actuator>
        <keyframe>
          <key qpos="0.9 0 0 0 0.9" ctrl="1.1 0 2 0 2 0 2 0 1.1 0 1.0" act="0.015 0 0 0.015"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.integrator": integrator},
      nworld=nworld,
    )

    # world 0: electrical force, tendon actfrcrange, Vmax and dimax saturated;
    # world 1: unsaturated (with LuGre pushing raw tendon force sum > 2.0)
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mujoco.mj_resetDataKeyframe(mjm, mjd1, 0)
      mjd1.ctrl[:] = [0.95, 0, 0.05, 0, 2, 0, 0.001, 0, 0.95, 0, 0.95]
      mjd1.qvel[:] = [0.05, 0.1, -0.2, 0, 0.05]
      mjd1.act[3] = -0.025
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)
      ctrl_np = d.ctrl.numpy()
      qvel_np = d.qvel.numpy()
      act_np = d.act.numpy()
      ctrl_np[1] = mjd1.ctrl
      qvel_np[1] = mjd1.qvel
      act_np[1] = mjd1.act
      d.ctrl.assign(ctrl_np)
      d.qvel.assign(qvel_np)
      d.act.assign(act_np)

    for arr in (d.actuator_force, d.qacc, d.efm_as):
      arr.fill_(wp.inf)
    mjw.forward(m, d)

    actuator_force = d.actuator_force.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      _assert_eq(actuator_force[w], mjds[w].actuator_force, f"actuator_force (world {w})")
      _assert_eq(qacc[w], mjds[w].qacc, f"qacc (world {w})")

    if integrator == mujoco.mjtIntegrator.mjINT_DISCRETE:
      efm_as = d.efm_as.numpy()
      for w in range(nworld):
        expected = np.zeros(mjm.nactuator)
        for t in range(mjds[w].nefmA):
          expected[mjds[w].efm_aid[t]] = mjds[w].efm_as[t]
        _assert_eq(efm_as[w], expected, f"efm_as (world {w})")
      if nworld == 2:
        self.assertFalse(np.allclose(efm_as[0], efm_as[1]))
      return

    out = wp.empty((nworld, m.nC), dtype=float)
    out.fill_(wp.inf)
    derivative.deriv_smooth_vel(m, d, out)
    out_np = out.numpy()

    for w in range(nworld):
      mujoco.mj_step(mjm, mjds[w])
      expected = mjds[w].M - mjm.opt.timestep * mjds[w].qDeriv
      _assert_eq(out_np[w], expected, f"M - dt * qDeriv (world {w})")

    if nworld == 2:
      self.assertFalse(np.allclose(out_np[0], out_np[1]))

  _FLUID_SCENARIOS = {
    "basic": """
      <mujoco>
        <option integrator="implicitfast" density="1000" viscosity="0.002"/>
        <worldbody>
          <body>
            <joint type="free"/>
            <geom type="ellipsoid" size="0.1 0.15 0.2" pos="0.05 0.05 0.05"
                  euler="10 20 30" fluidshape="ellipsoid"
                  fluidcoef="1.0 1.5 2.0 0.5 0.8"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="1 2 3 0.5 0.8 1.2"/>
        </keyframe>
      </mujoco>
      """,
    "chain": """
      <mujoco>
        <option integrator="implicitfast" density="1000" viscosity="0.002"/>
        <worldbody>
          <body>
            <joint type="hinge" axis="0 1 0"/>
            <geom type="sphere" size="0.05" pos="0.01 0.02 0.03" euler="5 10 15"
                  fluidshape="ellipsoid"/>
            <body pos="0.2 0 0">
              <joint type="hinge" axis="0 1 0"/>
              <geom type="ellipsoid" size="0.1 0.15 0.2" pos="0.02 0.03 0.04"
                    euler="10 15 20" fluidshape="ellipsoid"
                    fluidcoef="1.0 1.5 2.0 0.5 0.8"/>
            </body>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0.5 1.0" qvel="1.0 2.0"/>
        </keyframe>
      </mujoco>
      """,
    "multi_geom": """
      <mujoco>
        <option integrator="implicitfast" density="1.225" viscosity="1.8e-5"/>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="box" size=".025 .01 0.0001" pos=".025 0 0"
                  euler="20 0 0" mass="1e-4" fluidshape="ellipsoid"/>
            <geom type="box" size=".025 .01 0.0001" pos="-.025 0 0"
                  euler="-19 0 0" mass="1e-4" fluidshape="ellipsoid"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="0.1 -0.2 0.3 0.5 0.8 -0.4"/>
        </keyframe>
      </mujoco>
      """,
    "wind": """
      <mujoco>
        <option integrator="implicitfast" density="1000" viscosity="0.002"
                wind="1 0.5 0"/>
        <worldbody>
          <body>
            <joint type="free"/>
            <geom type="ellipsoid" size="0.1 0.15 0.2" pos="-0.05 0.05 -0.05"
                  euler="-10 20 -30" fluidshape="ellipsoid"
                  fluidcoef="1.0 1.5 2.0 0.5 0.8"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="1 2 3 0.5 0.8 1.2"/>
        </keyframe>
      </mujoco>
      """,
    "density_only": """
      <mujoco>
        <option integrator="implicitfast" density="1000" viscosity="0"/>
        <worldbody>
          <body>
            <joint type="free"/>
            <geom type="ellipsoid" size="0.1 0.15 0.2" pos="0.05 -0.05 0.05"
                  euler="10 -20 30" fluidshape="ellipsoid"
                  fluidcoef="1.0 1.5 2.0 0.5 0.8"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="1 2 3 0.5 0.8 1.2"/>
        </keyframe>
      </mujoco>
      """,
    "viscosity_only": """
      <mujoco>
        <option integrator="implicitfast" density="0" viscosity="0.01"/>
        <worldbody>
          <body>
            <joint type="free"/>
            <geom type="ellipsoid" size="0.1 0.15 0.2" pos="-0.05 -0.05 0.05"
                  euler="-10 -20 30" fluidshape="ellipsoid"
                  fluidcoef="1.0 1.5 2.0 0.5 0.8"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="1 2 3 0.5 0.8 1.2"/>
        </keyframe>
      </mujoco>
      """,
    "capsule": """
      <mujoco>
        <option integrator="implicitfast" density="1000" viscosity="0.002"/>
        <worldbody>
          <body>
            <joint type="free"/>
            <geom type="capsule" size="0.05 0.15" pos="0.03 0.04 0.05"
                  euler="15 25 35" fluidshape="ellipsoid"
                  fluidcoef="1.0 1.5 2.0 0.5 0.8"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="1 2 3 0.5 0.8 1.2"/>
        </keyframe>
      </mujoco>
      """,
    "inertia_box": """
      <mujoco>
        <option integrator="implicitfast" density="1.225" viscosity="1.8e-5"/>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="box" size="0.1 0.15 0.2" pos="0.05 0.05 0.05" euler="10 20 30" mass="1"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="1 2 3 0.5 0.8 1.2"/>
        </keyframe>
      </mujoco>
      """,
  }

  @parameterized.product(
    scenario=list(_FLUID_SCENARIOS.keys()),
    jacobian=[mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE],
  )
  def test_smooth_vel_fluid(self, scenario, jacobian):
    """Tests qDeriv with various ellipsoid fluid force configurations."""
    mjm, mjd, m, d = test_data.fixture(
      xml=self._FLUID_SCENARIOS[scenario],
      keyframe=0,
      overrides={"opt.jacobian": jacobian},
    )
    mujoco.mj_step(mjm, mjd)

    out_smooth_vel = wp.zeros(d.M.shape, dtype=float)
    mjw.deriv_smooth_vel(m, d, out_smooth_vel)

    mjw_out = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(
      mjw_out,
      out_smooth_vel.numpy().reshape(-1).astype(np.float64),
      mjm.M_rownnz,
      mjm.M_rowadr,
      mjm.M_colind,
    )

    mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
    mujoco.mju_sparse2dense(mj_qDeriv, mjd.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)

    mj_M = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(
      mj_M,
      mjd.M,
      mjm.M_rownnz,
      mjm.M_rowadr,
      mjm.M_colind,
    )
    mj_out = mj_M - mjm.opt.timestep * mj_qDeriv

    has_free_body = bool(m.body_is_free.numpy().any())
    if has_free_body:
      mj_out = 0.5 * (mj_out + mj_out.T)
    name = f"M - dt * qDeriv (fluid {scenario})"
    if jacobian == mujoco.mjtJacobian.mjJAC_SPARSE:
      mask = m.M_elemid.numpy() >= 0
      _assert_eq(mjw_out[mask], mj_out[mask], name)
    else:
      _assert_eq(mjw_out, mj_out, name)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_discrete_flex_stiffness_and_solve(self, nworld):
    """Tests discrete flex stiffness assembly, velocity shift, and PCG solve."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete"/>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="6 6 1" spacing="0.05 0.05 0.05"
                    radius=".005" dim="2" mass="0.5" pos="0 0 1" dof="full">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e3" poisson="0.2" damping="0.1" elastic2d="both" thickness="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1, 2] += 0.05
      d.qpos = wp.array(qpos, dtype=float, device=d.qpos.device)
      mjd1.qpos[:] = qpos[1]
      mjds.append(mjd1)

    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])

    d.qacc_smooth.fill_(wp.inf)
    d.efm_K_val.fill_(wp.inf)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    # Verify efm_K_val matches MuJoCo C exactly
    for w in range(nworld):
      np.testing.assert_allclose(d.efm_K_val.numpy()[w], mjds[w].efm_K_val, atol=1e-5, rtol=1e-5)

    # Verify efm_c matches MuJoCo C with non-zero velocity
    np.random.seed(42)
    qvel = np.random.randn(nworld, mjm.nv).astype(np.float32)
    for w in range(nworld):
      mjds[w].qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjds[w])
    d.qvel = wp.array(qvel, dtype=float, device=d.qvel.device)
    d.efm_c.fill_(wp.inf)
    mjw.forward(m, d)
    for w in range(nworld):
      np.testing.assert_allclose(d.efm_c.numpy()[w], mjds[w].efm_c, atol=1e-5, rtol=1e-5)
      # Verify qacc_smooth from PCG matches MuJoCo C
      np.testing.assert_allclose(d.qacc_smooth.numpy()[w], mjds[w].qacc_smooth, atol=1e-3, rtol=1e-3)

    if nworld == 2:
      self.assertFalse(np.allclose(d.efm_c.numpy()[0], d.efm_c.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_flex_3d_tetrahedral(self, nworld):
    """Verifies discrete flex stiffness and PCG solve for 3D volumetric flex."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete"/>
        <worldbody>
          <flexcomp name="box" type="grid" count="3 3 3" spacing="0.05 0.05 0.05"
                    radius=".005" dim="3" mass="0.5" pos="0 0 1" dof="full">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e3" poisson="0.2" damping="0.1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    qvel = d.qvel.numpy()
    qvel[0, 0] = 0.1
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1, 2] += 0.02
      qvel[1, 2] = -0.2
      d.qpos = wp.array(qpos, dtype=float, device=d.qpos.device)
      mjd1.qpos[:] = qpos[1]
      mjds.append(mjd1)

    d.qvel = wp.array(qvel, dtype=float, device=d.qvel.device)
    for w in range(nworld):
      mjds[w].qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjds[w])

    d.qacc_smooth.fill_(wp.inf)
    d.efm_K_val.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    self.assertGreater(m.nefmK, 0)
    self.assertEqual(int(m.flex_dim.numpy()[0]), 3)

    # Verify CSR stiffness matrix matches MuJoCo C
    for w in range(nworld):
      np.testing.assert_allclose(d.efm_K_val.numpy()[w], mjds[w].efm_K_val, atol=1e-5, rtol=1e-5)
      # Verify velocity shift c = -h*K*v matches MuJoCo C
      np.testing.assert_allclose(d.efm_c.numpy()[w], mjds[w].efm_c, atol=1e-5, rtol=1e-5)
      # Verify qacc_smooth from PCG matches MuJoCo C
      np.testing.assert_allclose(d.qacc_smooth.numpy()[w], mjds[w].qacc_smooth, atol=1e-3, rtol=1e-3)

    if nworld == 2:
      self.assertFalse(np.allclose(d.efm_K_val.numpy()[0], d.efm_K_val.numpy()[1]))
      self.assertFalse(np.allclose(d.efm_c.numpy()[0], d.efm_c.numpy()[1]))

  @parameterized.product(
    config=["deformed", "collapsed", "inverted"],
    nworld=[1, 2],
  )
  def test_discrete_flex_3d_snh_psd_projection(self, config, nworld):
    """Verifies SNH PSD-projected material Hessian, velocity shift, and inversion recovery."""
    spec = mujoco.MjSpec.from_string(
      """
      <mujoco>
        <option solver="CG" integrator="discrete" timestep="0.01" gravity="0 0 0"/>
        <worldbody>
          <body name="v0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="1 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v2" pos="0 1 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v3" pos="0 0 1">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="tet" dim="3" body="v0 v1 v2 v3"
                vertex="0 0 0  0 0 0  0 0 0  0 0 0" element="0 1 2 3">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1200" poisson="0.3" damping="0.1"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    damping, h = 0.1, 0.01
    qpos = np.zeros((nworld, mjm.nq), dtype=np.float32)
    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    if config == "deformed":
      qpos[0] = np.array([0.02, -0.01, 0.03, 0.14, 0.03, -0.04, -0.02, 0.09, 0.01, 0.05, -0.03, 0.18], dtype=np.float32)
    elif config == "collapsed":
      qpos[0] = np.array([0.0, 0.0, 0.0, 0.08, 0.02, 0.0, -0.03, 0.11, 0.0, 0.25, 0.30, -1.0], dtype=np.float32)
    else:
      qpos[0] = np.array([0.0, 0.0, 0.0, 0.10, -0.03, 0.02, -0.04, 0.08, -0.01, 0.15, 0.12, -1.7], dtype=np.float32)
    qvel[0] = np.array([0.3, -0.4, 0.2, -0.5, 0.2, -0.1, 0.4, -0.3, 0.5, -0.2, 0.6, -0.8], dtype=np.float32)
    if nworld == 2:
      qpos[1] = qpos[0] + np.array(
        [0.01, -0.02, 0.01, 0.03, 0.01, -0.01, -0.02, 0.02, 0.01, -0.01, 0.02, -0.15], dtype=np.float32
      )
      qvel[1] = qvel[0] * 1.4 - 0.15

    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    for arr in (d.efm_K_val, d.qHLD, d.efm_c, d.qfrc_damper, d.qacc_smooth, d.qacc):
      arr.fill_(wp.inf)

    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    scale = h * h + h * damping
    rownnz = m.efm_K_rownnz.numpy()
    rowadr = m.efm_K_rowadr.numpy()
    colind = m.efm_K_colind.numpy()
    v_elem = mjm.flex_elem[:4]
    xpos0 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Dm = np.column_stack([xpos0[v_elem[v + 1]] - xpos0[v_elem[0]] for v in range(3)])
    Dm_inv = np.linalg.inv(Dm)
    vol0 = abs(np.linalg.det(Dm)) / 6.0
    grad_n = np.zeros((4, 3), dtype=np.float64)
    grad_n[1:] = Dm_inv
    grad_n[0] = -np.sum(grad_n[1:], axis=0)
    mu_v = -72.0 * mjm.flex_stiffness[21] * vol0 * vol0
    lambda_v = 2.0 * mjm.flex_stiffness[22] - mu_v

    for w in range(nworld):
      val_w = d.efm_K_val.numpy()[w]
      K_dense = np.zeros((mjm.nv, mjm.nv), dtype=np.float64)
      for r in range(mjm.nv):
        for k in range(rownnz[r]):
          K_dense[r, colind[rowadr[r] + k]] = val_w[rowadr[r] + k] / scale

      xpos_w = xpos0 + qpos[w].reshape(4, 3).astype(np.float64)
      Ds = np.column_stack([xpos_w[v_elem[v + 1]] - xpos_w[v_elem[0]] for v in range(3)])
      F = Ds @ Dm_inv
      H9 = np.zeros((9, 9), dtype=np.float64)
      cof = np.zeros(9, dtype=np.float64)
      for i in range(3):
        for a in range(3):
          for j in range(3):
            for b in range(3):
              for l in range(3):
                for c in range(3):
                  eps_ijl = (i - j) * (j - l) * (l - i) // 2
                  eps_abc = (a - b) * (b - c) * (c - a) // 2
                  term = eps_ijl * eps_abc * F[l, c]
                  H9[3 * i + a, 3 * j + b] += term
                  cof[3 * i + a] += 0.5 * term * F[j, b]
      J = float(np.dot(F[0], cof[:3]))
      H9 = mu_v * np.eye(9) + lambda_v * np.outer(cof, cof) + (lambda_v * (J - 1.0) - mu_v) * H9
      evals, evecs = np.linalg.eigh(H9)
      H9_proj = (evecs * np.maximum(0.0, evals)) @ evecs.T
      H_ref = np.zeros((12, 12), dtype=np.float64)
      for i in range(4):
        vi = v_elem[i]
        for j in range(4):
          vj = v_elem[j]
          for x in range(3):
            for y in range(3):
              H_ref[3 * vi + x, 3 * vj + y] = grad_n[i] @ H9_proj[3 * x : 3 * x + 3, 3 * y : 3 * y + 3] @ grad_n[j]

      np.testing.assert_allclose(K_dense, H_ref, atol=1e-3, rtol=1e-4)
      np.testing.assert_allclose(K_dense, K_dense.T, atol=1e-4)
      k_evals = np.linalg.eigvalsh(0.5 * (K_dense + K_dense.T))
      norm_K = float(np.max(np.abs(k_evals)))
      self.assertGreaterEqual(float(np.min(k_evals)), -1e-6 * max(norm_K, 1.0))
      np.testing.assert_allclose(d.efm_c.numpy()[w], -h * (H_ref @ qvel[w]), atol=1e-3, rtol=1e-4)
      np.testing.assert_allclose(d.qfrc_damper.numpy()[w], -damping * (H_ref @ qvel[w]), atol=1e-3, rtol=1e-4)
      self.assertTrue(np.all(np.isfinite(d.qHLD.numpy()[w])))
      self.assertTrue(np.all(np.isfinite(d.qacc_smooth.numpy()[w])))

    if nworld == 2:
      self.assertFalse(np.allclose(d.efm_K_val.numpy()[0], d.efm_K_val.numpy()[1]))
      self.assertFalse(np.allclose(d.efm_c.numpy()[0], d.efm_c.numpy()[1]))

    if config == "inverted" and nworld == 1:
      d.qvel.zero_()
      with wp.ScopedCapture() as capture:
        mjw.step(m, d)
      for _ in range(80):
        wp.capture_launch(capture.graph)
      xpos_final = xpos0 + d.qpos.numpy()[0].reshape(4, 3)
      Ds_final = np.column_stack([xpos_final[v_elem[v + 1]] - xpos_final[v_elem[0]] for v in range(3)])
      self.assertGreater(float(np.linalg.det(Ds_final @ Dm_inv)), 0.1)

  @parameterized.parameters(1, 2)
  def test_eff_contact_stiffness_and_scale(self, nworld):
    """Verifies passive flex contact stiffness and scale calculation."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete" timestep="0.002" gravity="0 0 0"/>
        <worldbody>
          <geom type="sphere" size="0.2" pos="0 0 0"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.19" dim="2" mass="0.09">
            <contact passive="true" contype="1" conaffinity="1"/>
            <elasticity young="1e3" poisson="0.3" thickness="1e-3" damping="0" elastic2d="stretch"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] += 0.005
      d.qpos = wp.array(qpos, dtype=float, device=d.qpos.device)

    d.qacc.fill_(wp.inf)
    d.qfrc_spring.fill_(wp.inf)
    mjw.forward(m, d)
    _, _, efm_con_scale, _, _ = derivative.build_efm_contact(m, d)
    scales = efm_con_scale.numpy()
    normal_scales = scales[0::3]
    active_normal_scales = normal_scales[normal_scales > 0]
    self.assertGreater(len(active_normal_scales), 0)
    # 3x3 2D grid has 8 equal triangles (w = 1/8) and M_dyn = 0.09 kg:
    # h^2 * 5e7 * (0.09 / 8) = 0.002^2 * 5e7 * 0.01125 = 2.25.
    # TODO(team): remove version branch once mujoco >= 4.1.1 is required.
    expected_scale = 2.25 if util_pkg.check_version("mujoco>=4.1.1.dev0") else 2.0
    np.testing.assert_allclose(active_normal_scales, expected_scale, atol=1e-5)
    tan_scales = np.concatenate([scales[1::3], scales[2::3]])
    active_tan_scales = tan_scales[tan_scales > 0]
    self.assertGreater(len(active_tan_scales), 0)
    self.assertTrue(np.all(active_tan_scales <= expected_scale + 1e-5))
    if nworld == 2:
      self.assertFalse(np.allclose(d.qfrc_spring.numpy()[0], d.qfrc_spring.numpy()[1]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_eff_contact_quadrature_parity(self, nworld):
    """Verifies surface quadrature, M_dyn * w, pair multiplicity, and mixed flex parity with C."""
    xml = """
    <mujoco>
      <option solver="CG" integrator="discrete" timestep="0.002" gravity="0 0 0"/>
      <worldbody>
        <geom type="box" pos="0 0 -0.05" size="1 1 0.05" condim="1" contype="1" conaffinity="1"/>
        <geom name="vert_plane" type="plane" pos="0 0 0" size="2 2 0.1" condim="1" contype="2" conaffinity="2"/>
        <body name="v0" pos="0 0 0.005">
          <inertial pos="0 0 0" mass="0.08333333333333333" diaginertia="1e-4 1e-4 1e-4"/>
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
        </body>
        <body name="v1" pos="0.1 0 0.005">
          <inertial pos="0 0 0" mass="0.3333333333333333" diaginertia="1e-4 1e-4 1e-4"/>
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
        </body>
        <body name="v2" pos="0.4 0 0.005">
          <inertial pos="0 0 0" mass="0.25" diaginertia="1e-4 1e-4 1e-4"/>
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
        </body>
        <body name="v3" pos="0 0.2 0.005">
          <inertial pos="0 0 0" mass="0.3333333333333333" diaginertia="1e-4 1e-4 1e-4"/>
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
        </body>
        <flexcomp name="passive_sheet" type="grid" dim="2" count="3 3 1"
                  spacing="0.12 0.12 0.12" radius="0.01" mass="0.4" pos="0 0.5 0.02">
          <contact selfcollide="none" passive="true" condim="1" contype="1" conaffinity="1"/>
          <elasticity young="1e4" poisson="0.2" thickness="2e-3" elastic2d="stretch"/>
        </flexcomp>
        <flexcomp name="nonpassive_rod" type="grid" dim="1" count="2 1 1"
                  spacing="0.04 0.04 0.04" radius="0.01" mass="0.2" pos="0.06 0.522 0.055" euler="0 90 0">
          <contact selfcollide="none" passive="false" condim="1" contype="1" conaffinity="1"/>
        </flexcomp>
        <flexcomp name="vert_sheet" type="grid" dim="2" count="2 2 1"
                  spacing="0.05 0.05 0.05" radius="0.01" mass="0.2" pos="-0.6 0 0.004">
          <contact selfcollide="none" passive="true" condim="1" contype="2" conaffinity="2"/>
          <elasticity young="1e4" poisson="0.2" thickness="2e-3" elastic2d="stretch"/>
        </flexcomp>
      </worldbody>
      <deformable>
        <flex name="lumped" dim="2" body="v0 v1 v2 v3" radius="0.01"
              element="0 1 3  1 2 3">
          <contact selfcollide="none" passive="true" condim="1" contype="1" conaffinity="1"/>
          <elasticity young="1e4" poisson="0.2" thickness="2e-3" elastic2d="stretch"/>
        </flex>
      </deformable>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=nworld, batch_sizes={"body_mass": nworld})
    np.testing.assert_allclose(m.flexvert_weight0.numpy(), mjm.flexvert_weight0, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(m.flexelem_weight0.numpy(), mjm.flexelem_weight0, rtol=1e-6, atol=1e-7)

    body_mass = m.body_mass.numpy()
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2::3] -= 0.001
      d.qpos.assign(qpos)
      body_mass[1] *= 1.5
      m.body_mass.assign(body_mass)

    d.qfrc_spring.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    qfrc_spring = d.qfrc_spring.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qpos_all = d.qpos.numpy()
    _, _, efm_con_scale, _, efm_con_nnz = derivative.build_efm_contact(m, d)
    nacon = int(d.nacon.numpy()[0])
    stride = m.efm_con_stride
    con_scale = efm_con_scale.numpy()[: stride * nacon : stride]
    con_nnz = efm_con_nnz.numpy()[: stride * nacon : stride]
    con_worldid = d.contact.worldid.numpy()[:nacon]
    con_flex = d.contact.flex.numpy()[:nacon]
    con_vert = d.contact.vert.numpy()[:nacon]
    passive_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "passive_sheet")
    nonpassive_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "nonpassive_rod")
    vert_sheet_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "vert_sheet")
    lumped_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "lumped")
    self.assertGreaterEqual(lumped_id, 0)
    for w in range(nworld):
      mjm_w = mujoco.MjModel.from_xml_string(xml)
      mjm_w.body_mass[:] = body_mass[w]
      mjd = mujoco.MjData(mjm_w)
      mujoco.mj_setConst(mjm_w, mjd)  # updates dof_M0 of simple bodies after body_mass change
      mjd.qpos[:] = qpos_all[w]
      mujoco.mj_forward(mjm_w, mjd)
      self.assertGreater(mjd.nefmcon, 0)
      # Analytic box-triangle contacts on the non-uniform lumped flex (DOFs 0..11) match C tightly.
      lumped_scale = max(1.0, float(np.abs(mjd.qfrc_spring[:12]).max()))
      np.testing.assert_allclose(qfrc_spring[w, :12], mjd.qfrc_spring[:12], rtol=5e-4, atol=5e-4 * lumped_scale)
      lumped_acc_scale = max(1.0, float(np.abs(mjd.qacc_smooth[:12]).max()))
      np.testing.assert_allclose(qacc_smooth[w, :12], mjd.qacc_smooth[:12], rtol=5e-4, atol=5e-4 * lumped_acc_scale)
      # Verify boxTriangle produces multi-contact duplicates (mult > 1) and matches C scales.
      c_lumped_scales = []
      c_lumped_pairs = {}
      c_vert_scales = []
      c_mixed_scales = []
      adr = 0
      while adr < mjd.nefmcon:
        nnz, tag = int(mjd.efm_con_ind[adr]), int(mjd.efm_con_ind[adr + 1])
        if tag >= 0:
          fpair = set(mjd.contact.flex[tag].tolist())
          if fpair == {passive_id, nonpassive_id}:
            c_mixed_scales.append(float(mjd.efm_con_val[adr]))
          elif lumped_id in fpair:
            c_lumped_scales.append(float(mjd.efm_con_val[adr]))
            key = (
              tuple(mjd.contact.geom[tag].tolist()),
              tuple(mjd.contact.flex[tag].tolist()),
              tuple(mjd.contact.elem[tag].tolist()),
            )
            c_lumped_pairs[key] = c_lumped_pairs.get(key, 0) + 1
          elif vert_sheet_id in fpair and (mjd.contact.vert[tag] >= 0).any():
            c_vert_scales.append(float(mjd.efm_con_val[adr]))
        adr += 2 + nnz
      self.assertGreater(max(c_lumped_pairs.values(), default=0), 1)
      w_lumped_scales = [
        float(con_scale[i])
        for i in range(nacon)
        if con_worldid[i] == w and con_nnz[i] > 0 and lumped_id in con_flex[i].tolist()
      ]
      self.assertEqual(len(w_lumped_scales), len(c_lumped_scales))
      np.testing.assert_allclose(sorted(w_lumped_scales), sorted(c_lumped_scales), rtol=1e-5, atol=1e-5)
      # Vertex-plane path (vert >= 0) exercises flexvert_weight0 and matches C scales exactly.
      w_vert_scales = [
        float(con_scale[i])
        for i in range(nacon)
        if con_worldid[i] == w and con_nnz[i] > 0 and vert_sheet_id in con_flex[i].tolist() and (con_vert[i] >= 0).any()
      ]
      self.assertNotEmpty(c_vert_scales)
      self.assertEqual(len(w_vert_scales), len(c_vert_scales))
      np.testing.assert_allclose(sorted(w_vert_scales), sorted(c_vert_scales), rtol=1e-5, atol=1e-5)
      # Passive vs non-passive flex-flex contacts have positive stiffness matching C exactly.
      w_mixed = [
        float(con_scale[i])
        for i in range(nacon)
        if con_worldid[i] == w and con_nnz[i] > 0 and set(con_flex[i].tolist()) == {passive_id, nonpassive_id}
      ]
      self.assertNotEmpty(c_mixed_scales)
      self.assertEqual(len(w_mixed), len(c_mixed_scales))
      np.testing.assert_allclose(sorted(w_mixed), sorted(c_mixed_scales), rtol=1e-5, atol=1e-5)
      # Full-system force/acceleration parity.
      frc_scale = max(1.0, float(np.abs(mjd.qfrc_spring).max()))
      np.testing.assert_allclose(qfrc_spring[w], mjd.qfrc_spring, rtol=5e-4, atol=5e-4 * frc_scale)
      acc_scale = max(1.0, float(np.abs(mjd.qacc_smooth).max()))
      np.testing.assert_allclose(qacc_smooth[w], mjd.qacc_smooth, rtol=5e-4, atol=5e-4 * acc_scale)

    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_spring[0], qfrc_spring[1]))
      # Verify batched body_mass yields distinct flex_dyn_mass stiffness (1.5x in world 1).
      w0_vert = sorted(
        float(con_scale[i])
        for i in range(nacon)
        if con_worldid[i] == 0 and con_nnz[i] > 0 and vert_sheet_id in con_flex[i].tolist()
      )
      w1_vert = sorted(
        float(con_scale[i])
        for i in range(nacon)
        if con_worldid[i] == 1 and con_nnz[i] > 0 and vert_sheet_id in con_flex[i].tolist()
      )
      np.testing.assert_allclose(w1_vert, 1.5 * np.array(w0_vert), rtol=1e-5, atol=1e-5)

    # Verify duplicate pairs divide stiffness by multiplicity and ignore non-passive slots,
    # both in contiguous C narrowphase layout and in out-of-order GPU narrowphase layout.
    ncon = 4
    nmax = d.naconmax
    d.nacon.fill_(ncon)
    worldid = np.zeros(nmax, dtype=np.int32)
    geom = np.full((nmax, 2), -1, dtype=np.int32)
    flex = np.full((nmax, 2), -1, dtype=np.int32)
    elem = np.full((nmax, 2), -1, dtype=np.int32)
    vert = np.full((nmax, 2), -1, dtype=np.int32)
    dist = np.zeros(nmax, dtype=np.float32)
    pos = np.zeros((nmax, 3), dtype=np.float32)
    frame = np.zeros((nmax, 3, 3), dtype=np.float32)
    dim = np.ones(nmax, dtype=np.int32)
    ctype = np.zeros(nmax, dtype=np.int32)
    geom[:ncon] = [[0, -1], [0, -1], [0, -1], [0, -1]]
    flex[:ncon] = [[-1, lumped_id], [-1, lumped_id], [-1, lumped_id], [-1, lumped_id]]
    dist[:ncon] = [-0.002, -0.002, -0.002, -0.002]
    frame[:ncon] = np.eye(3, dtype=np.float32)
    # Contiguous layout matching C's contactPairMultiplicity scan:
    # [elem 0, elem 0, elem 1, elem 0 (CONSTRAINT)].
    elem[:ncon] = [[-1, 0], [-1, 0], [-1, 1], [-1, 0]]
    pos[:ncon] = [[0.05, 0.05, 0.0], [0.05, 0.05, 0.0], [0.2, 0.05, 0.0], [0.05, 0.05, 0.0]]
    ctype[:ncon] = [
      int(types.ContactType.PASSIVE),
      int(types.ContactType.PASSIVE),
      int(types.ContactType.PASSIVE),
      int(types.ContactType.CONSTRAINT),
    ]
    d.contact.worldid.assign(worldid)
    d.contact.geom.assign(geom)
    d.contact.flex.assign(flex)
    d.contact.elem.assign(elem)
    d.contact.vert.assign(vert)
    d.contact.dist.assign(dist)
    d.contact.pos.assign(pos)
    d.contact.frame.assign(frame)
    d.contact.dim.assign(dim)
    d.contact.type.assign(ctype)
    _, _, efm_con_scale, _, _ = derivative.build_efm_contact(m, d)
    scales = efm_con_scale.numpy()
    # For "lumped", M_dyn = 1.0, flexelem_weight0 = [0.25, 0.75], h = 0.002 -> h^2 * 5e7 = 200.
    np.testing.assert_allclose(scales[0 * stride], 200.0 * 0.25 / 2.0, rtol=1e-5)
    np.testing.assert_allclose(scales[1 * stride], 200.0 * 0.25 / 2.0, rtol=1e-5)
    np.testing.assert_allclose(scales[2 * stride], 200.0 * 0.75, rtol=1e-5)
    self.assertEqual(scales[3 * stride], 0.0)

    # Non-contiguous layout (GPU narrowphase emits contacts out of order across threads).
    elem[:ncon] = [[-1, 0], [-1, 1], [-1, 0], [-1, 0]]
    pos[:ncon] = [[0.05, 0.05, 0.0], [0.2, 0.05, 0.0], [0.05, 0.05, 0.0], [0.05, 0.05, 0.0]]
    d.contact.elem.assign(elem)
    d.contact.pos.assign(pos)
    _, _, efm_con_scale, _, _ = derivative.build_efm_contact(m, d)
    scales = efm_con_scale.numpy()
    np.testing.assert_allclose(scales[0 * stride], 200.0 * 0.25 / 2.0, rtol=1e-5)
    np.testing.assert_allclose(scales[1 * stride], 200.0 * 0.75, rtol=1e-5)
    np.testing.assert_allclose(scales[2 * stride], 200.0 * 0.25 / 2.0, rtol=1e-5)
    self.assertEqual(scales[3 * stride], 0.0)

    # Verify w <= 0 fallback uses uniform 1 / flex_vertnum for both element and vertex contacts.
    m.flexvert_weight0.zero_()
    m.flexelem_weight0.zero_()
    d.nacon.fill_(2)
    elem[:2] = [[-1, 1], [-1, -1]]
    vert[:2] = [[-1, -1], [-1, 0]]
    pos[:2] = [[0.2, 0.05, 0.0], [0.0, 0.0, 0.0]]
    ctype[:2] = [int(types.ContactType.PASSIVE), int(types.ContactType.PASSIVE)]
    d.contact.elem.assign(elem)
    d.contact.vert.assign(vert)
    d.contact.pos.assign(pos)
    d.contact.type.assign(ctype)
    _, _, efm_con_scale, _, _ = derivative.build_efm_contact(m, d)
    scales = efm_con_scale.numpy()
    # "lumped" has nvert = 4, M_dyn = 1.0 -> uniform fallback w = 1/4 = 0.25 -> scale = 50.0.
    np.testing.assert_allclose(scales[0 * stride], 200.0 * 0.25, rtol=1e-5)
    np.testing.assert_allclose(scales[1 * stride], 200.0 * 0.25, rtol=1e-5)

  @parameterized.product(
    solver=(mujoco.mjtSolver.mjSOL_CG, mujoco.mjtSolver.mjSOL_NEWTON),
    nworld=(1, 2),
  )
  def test_eff_contact_interp_parity(self, solver, nworld):
    """Tests trilinear interpolated flex passive contact parity against MuJoCo C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" iterations="200" tolerance="1e-10"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" condim="3" friction="0.6 0.005 0.0001"/>
          <body name="ball" pos="0.02 -0.01 0.14">
            <freejoint/>
            <geom type="sphere" size="0.05" mass="0.5" condim="3" friction="0.6 0.005 0.0001"/>
          </body>
          <flexcomp name="pad" type="grid" count="3 3 3" cellcount="2 2 2"
                    spacing="0.05 0.05 0.05" pos="0 0 0.045" dim="3" radius="0.005"
                    mass="0.6" dof="trilinear">
            <contact passive="true" selfcollide="none" condim="3" friction="0.6 0.005 0.0001"/>
            <elasticity young="5e3" poisson="0.3" damping="0.02"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver, "opt.run_qacc_smooth": True},
      nworld=nworld,
    )
    self.assertTrue(m.has_flex_passive)
    self.assertEqual(int(mjm.flex_interp[0]), 1)
    # 8 trilinear cell nodes * 3 DOFs + 6 free-joint DOFs on box = 30
    self.assertEqual(m.efm_con_max_dof, 30)

    qvel = np.tile(0.2 * np.sin(np.arange(mjm.nv, dtype=np.float32)), (nworld, 1))
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] -= 0.003
      qvel[1] = qvel[0] * 1.4 - 0.1
      d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    d.qfrc_spring.fill_(wp.inf)
    d.qfrc_damper.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mjw.forward(m, d)
    nacon = int(d.nacon.numpy()[0])
    efm_con = derivative.build_efm_contact(m, d)
    con_dof, con_val, con_scale, con_force, con_nnz = (x.numpy()[: m.efm_con_stride * nacon] for x in efm_con)
    con_pos = d.contact.pos.numpy()[:nacon]
    con_elem = d.contact.elem.numpy()[:nacon]
    con_vert = d.contact.vert.numpy()[:nacon]
    con_geom = d.contact.geom.numpy()[:nacon]
    con_worldid = d.contact.worldid.numpy()[:nacon]

    qfrc_spring = d.qfrc_spring.numpy()
    qfrc_damper = d.qfrc_damper.numpy()
    efm_c = d.efm_c.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()

    for w in range(nworld):
      mjd.qpos[:] = d.qpos.numpy()[w]
      mjd.qvel[:] = d.qvel.numpy()[w]
      mujoco.mj_forward(mjm, mjd)
      c_ncon = int(mjd.ncon)
      w_ids = np.nonzero(con_worldid == w)[0]
      self.assertGreater(c_ncon, 0)
      self.assertEqual(len(w_ids), c_ncon)

      # Unpack C efm_con rows by contact id
      c_rows = {}
      c_tans = {}
      adr = 0
      while adr < mjd.nefmcon:
        nnz, tag = int(mjd.efm_con_ind[adr]), int(mjd.efm_con_ind[adr + 1])
        row = np.zeros(mjm.nv)
        row[mjd.efm_con_ind[adr + 2 : adr + 2 + nnz]] = mjd.efm_con_val[adr + 2 : adr + 2 + nnz]
        if tag >= 0:
          c_rows[tag] = (mjd.efm_con_val[adr], mjd.efm_con_val[adr + 1], row)
        elif mjd.efm_con_val[adr] > 0:
          c_tans.setdefault(~tag, []).append((mjd.efm_con_val[adr], mjd.efm_con_val[adr + 1], row))
        adr += 2 + nnz

      stride = m.efm_con_stride
      nvert_con = 0
      nelem_con = 0
      for cid in w_ids:
        r0 = stride * cid
        if con_nnz[r0] == 0:
          continue
        match = [
          c
          for c in c_rows
          if (mjd.contact.geom[c] == con_geom[cid]).all()
          and (mjd.contact.elem[c] == con_elem[cid]).all()
          and (mjd.contact.vert[c] == con_vert[cid]).all()
          and np.allclose(mjd.contact.pos[c], con_pos[cid], atol=5e-4)
        ]
        self.assertLen(match, 1)
        scale_c, force_c, row_c = c_rows[match[0]]
        row_w = np.zeros(mjm.nv)
        row_w[con_dof[r0, : con_nnz[r0]]] = con_val[r0, : con_nnz[r0]]
        np.testing.assert_allclose(con_scale[r0], scale_c, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(con_force[r0], force_c, rtol=5e-3, atol=1e-3 * max(1.0, abs(force_c)))
        np.testing.assert_allclose(row_w, row_c, rtol=1e-4, atol=5e-4)
        nvert_con += int((con_vert[cid] >= 0).any())
        nelem_con += int((con_elem[cid] >= 0).any())
      self.assertGreater(nvert_con, 0)
      self.assertGreater(nelem_con, 0)

      for name, w_arr, c_arr in (
        ("qfrc_spring", qfrc_spring[w], mjd.qfrc_spring),
        ("qfrc_damper", qfrc_damper[w], mjd.qfrc_damper),
        ("efm_c", efm_c[w], mjd.efm_c),
        ("qacc_smooth", qacc_smooth[w], mjd.qacc_smooth),
        ("qacc", qacc[w], mjd.qacc),
      ):
        scale = max(1.0, float(np.abs(c_arr).max()))
        np.testing.assert_allclose(w_arr, c_arr, rtol=5e-3, atol=2e-3 * scale, err_msg=f"{name} mismatch")

    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.1.1.dev0") or not hasattr(mujoco.MjModel, "nflexcagevert"),
    "Requires MuJoCo >= 4.1.1",
  )
  @parameterized.product(
    solver=(mujoco.mjtSolver.mjSOL_CG, mujoco.mjtSolver.mjSOL_NEWTON),
    nworld=(1, 2),
  )
  def test_eff_contact_interp_shell_and_articulated(self, solver, nworld):
    """Tests passive contacts on shell-mode (cage, flex_interp=-1) and hinged interpolated flexes."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" iterations="300" tolerance="1e-10"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" condim="3" friction="0.5 0.005 0.0001"/>
          <geom name="ball" type="sphere" pos="0.02 0.01 0.04" size="0.06" condim="3"/>
          <flexcomp name="shell" type="grid" count="4 4 4" cellcount="3 3 3"
                    spacing="0.04 0.04 0.04" pos="0 0 0.09" dim="3" radius="0.005"
                    mass="0.8" dof="trilinear">
            <contact passive="true" selfcollide="none" condim="3"/>
            <elasticity young="5e3" poisson="0.3" thickness="0.005" elastic2d="stretch" damping="0.01"/>
          </flexcomp>
          <body name="arm" pos="0.5 0 0.12">
            <joint type="hinge" axis="0 1 0" damping="0.05"/>
            <geom type="sphere" size="0.02" mass="0.2" contype="0" conaffinity="0"/>
            <flexcomp name="arm_pad" type="grid" count="2 2 2" cellcount="1 1 1"
                      spacing="0.05 0.05 0.05" pos="0 0 -0.09" dim="3" radius="0.01"
                      mass="0.3" dof="trilinear">
              <pin id="4 5 6 7"/>
              <contact passive="true" selfcollide="none" condim="3"/>
              <elasticity young="5e3" poisson="0.3" damping="0.01"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver, "opt.run_qacc_smooth": True},
      qvel_noise=0.15,
      nworld=nworld,
    )
    self.assertTrue(m.has_flex_passive)
    self.assertEqual(int(mjm.flex_interp[0]), -1)
    self.assertFalse(m.flex_interp_assemblable)
    # Shell interior TFI cells expand well beyond 4 bodies (>12 DOFs)
    self.assertGreater(m.efm_con_max_dof, 24)

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.002 * np.cos(np.arange(mjm.nq))
      qvel = d.qvel.numpy()
      qvel[1] = -qvel[0] * 1.2 + 0.05
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)

    d.qfrc_spring.fill_(wp.inf)
    d.qfrc_damper.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    qfrc_spring = d.qfrc_spring.numpy()
    qfrc_damper = d.qfrc_damper.numpy()
    efm_c = d.efm_c.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()

    for w in range(nworld):
      mjd.qpos[:] = d.qpos.numpy()[w]
      mjd.qvel[:] = d.qvel.numpy()[w]
      mujoco.mj_forward(mjm, mjd)
      self.assertGreater(mjd.ncon, 0)
      for name, w_arr, c_arr in (
        ("qfrc_spring", qfrc_spring[w], mjd.qfrc_spring),
        ("qfrc_damper", qfrc_damper[w], mjd.qfrc_damper),
        ("efm_c", efm_c[w], mjd.efm_c),
        ("qacc_smooth", qacc_smooth[w], mjd.qacc_smooth),
        ("qacc", qacc[w], mjd.qacc),
      ):
        scale = max(1.0, float(np.abs(c_arr).max()))
        np.testing.assert_allclose(w_arr, c_arr, rtol=5e-3, atol=2e-3 * scale, err_msg=f"{name} mismatch")

    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters(1, 2)
  def test_eff_contact_interp_no_fps_cap_and_flex_flex(self, nworld):
    """Tests no MJ_MAXCONPAIR FPS cap on passive interpolated flexes and mixed flex-flex parity."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete" iterations="200" tolerance="1e-10"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" condim="1" contype="1" conaffinity="1"/>
          <flexcomp name="dense_pad" type="grid" count="8 8 2" cellcount="2 2 1"
                    spacing="0.02 0.02 0.02" pos="0 0 0.008" dim="3" radius="0.005"
                    mass="0.6" dof="trilinear">
            <contact passive="true" selfcollide="none" condim="1" contype="1" conaffinity="1"/>
            <elasticity young="5e3" poisson="0.3" damping="0.01"/>
          </flexcomp>
          <flexcomp name="interp_a" type="grid" count="3 3 2" cellcount="1 1 1"
                    spacing="0.05 0.05 0.04" pos="0.6 0 0.05" dim="3" radius="0.005"
                    mass="0.4" dof="trilinear">
            <contact passive="true" selfcollide="none" condim="1" contype="2" conaffinity="2"/>
            <elasticity young="2e3" poisson="0.3" damping="0.01"/>
          </flexcomp>
          <flexcomp name="std_b" type="grid" count="2 2 1" spacing="0.08 0.08 0.08"
                    pos="0.6 0 0.028" euler="15 10 0" dim="2" radius="0.005" mass="0.2">
            <contact passive="false" selfcollide="none" condim="1" contype="2" conaffinity="2"/>
            <elasticity young="2e3" poisson="0.3" thickness="0.002" elastic2d="stretch" damping="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=256,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2::3] -= 0.001
      d.qpos.assign(qpos)

    d.qfrc_spring.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)
    nacon = int(d.nacon.numpy()[0])
    con_worldid = d.contact.worldid.numpy()[:nacon]
    con_geom = d.contact.geom.numpy()[:nacon]
    con_flex = d.contact.flex.numpy()[:nacon]
    _, _, efm_con_scale, _, _ = derivative.build_efm_contact(m, d)
    scales = efm_con_scale.numpy()
    stride = m.efm_con_stride

    for w in range(nworld):
      mjd.qpos[:] = d.qpos.numpy()[w]
      mujoco.mj_forward(mjm, mjd)
      # Bottom face of 8x8x2 pad has 64 > MJ_MAXCONPAIR(50) contacts; none dropped by FPS
      w_plane_ncon = int(np.sum((con_worldid == w) & (con_geom[:, 0] == 0) & (con_flex[:, 1] == 0)))
      c_plane_ncon = int(np.sum((mjd.contact.geom[: mjd.ncon, 0] == 0) & (mjd.contact.flex[: mjd.ncon, 1] == 0)))
      self.assertGreater(c_plane_ncon, 50)
      self.assertEqual(w_plane_ncon, c_plane_ncon)

      # Mixed passive trilinear vs non-passive 2D flex-flex contacts have positive stiffness
      w_ff_scales = [
        float(scales[cid * stride])
        for cid in np.nonzero((con_worldid == w) & (con_flex[:, 0] >= 0) & (con_flex[:, 1] >= 0))[0]
        if scales[cid * stride] > 0
      ]
      c_ff_scales = []
      adr = 0
      while adr < mjd.nefmcon:
        nnz, tag = int(mjd.efm_con_ind[adr]), int(mjd.efm_con_ind[adr + 1])
        if tag >= 0 and mjd.contact.flex[tag, 0] >= 0 and mjd.contact.flex[tag, 1] >= 0:
          c_ff_scales.append(float(mjd.efm_con_val[adr]))
        adr += 2 + nnz
      self.assertNotEmpty(c_ff_scales)
      self.assertNotEmpty(w_ff_scales)

      frc_scale = max(1.0, float(np.abs(mjd.qfrc_spring).max()))
      np.testing.assert_allclose(d.qfrc_spring.numpy()[w], mjd.qfrc_spring, rtol=2e-2, atol=2e-3 * frc_scale)
      acc_scale = max(1.0, float(np.abs(mjd.qacc_smooth).max()))
      np.testing.assert_allclose(d.qacc_smooth.numpy()[w], mjd.qacc_smooth, rtol=2e-2, atol=2e-3 * acc_scale)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qfrc_spring.numpy()[0], d.qfrc_spring.numpy()[1]))

  @parameterized.product(
    solver=(mujoco.mjtSolver.mjSOL_CG, mujoco.mjtSolver.mjSOL_NEWTON),
    nworld=(1, 2),
  )
  def test_eff_contact_gpu_aggregation(self, solver, nworld):
    """Tests GPU support-group passive contact aggregation, compression, and mixed worklists."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" iterations="200" tolerance="1e-10"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" condim="3" friction="0.6 0.005 0.0001"/>
          <body name="ball" pos="0.01 -0.01 0.08">
            <freejoint/>
            <geom type="sphere" size="0.055" mass="0.5" condim="3" friction="0.6 0.005 0.0001"/>
          </body>
          <flexcomp name="dense_pad" type="grid" count="6 6 2" cellcount="2 2 1"
                    spacing="0.025 0.025 0.025" pos="0 0 0.014" dim="3" radius="0.005"
                    mass="0.6" dof="trilinear">
            <contact passive="true" selfcollide="none" condim="3" friction="0.6 0.005 0.0001"/>
            <elasticity young="5e3" poisson="0.3" damping="0.02"/>
          </flexcomp>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.08 0.08 0.08"
                    pos="0.5 0 0.004" euler="10 15 0" dim="2" radius="0.01" mass="0.2">
            <contact passive="true" selfcollide="none" condim="1"/>
            <elasticity young="1e3" poisson="0.3" thickness="0.002" elastic2d="stretch" damping="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver, "opt.run_qacc_smooth": True},
      nworld=nworld,
      nconmax=512,
    )
    qvel_init = np.tile(0.2 * np.sin(np.arange(mjm.nv, dtype=np.float32)), (nworld, 1))
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] -= 0.002
      qvel_init[1] = qvel_init[0] * 1.3 - 0.1
      d.qpos.assign(qpos)
    d.qvel.assign(qvel_init)

    for arr in (d.qfrc_spring, d.qfrc_damper, d.efm_c, d.qacc_smooth, d.qacc):
      arr.fill_(wp.inf)
    mjw.forward(m, d)
    efm_con_raw = passive.build_efm_contact(m, d)
    efm_con_agg = passive.aggregate_efm_contact(m, d, efm_con_raw)

    ndense = int(efm_con_agg.ndense.numpy()[0])
    nrank1 = int(efm_con_agg.nrank1.numpy()[0])
    raw_active = int(np.sum((efm_con_raw[2].numpy() > 0.0) & (efm_con_raw[4].numpy() > 0)))
    # Dense trilinear pad rows collapse into a small number of support blocks while isolated
    # cloth contacts exercise the rank-1 worklist simultaneously.
    self.assertGreater(ndense, 0)
    self.assertGreater(nrank1, 0)
    self.assertLess(ndense + nrank1, raw_active // 2)

    # 1. eff_mul_m parity: aggregated vs unaggregated raw 5-tuple (with and without world skip)
    vec_np = np.cos(np.arange(nworld * m.nv, dtype=np.float32)).reshape(nworld, m.nv)
    vec = wp.array(vec_np, dtype=float)
    res_agg = wp.zeros((nworld, m.nv), dtype=float)
    res_raw = wp.zeros((nworld, m.nv), dtype=float)
    derivative.eff_mul_m(m, d, res_agg, vec, efm_con=efm_con_agg)
    derivative.eff_mul_m(m, d, res_raw, vec, efm_con=efm_con_raw)
    mul_scale = max(1.0, float(np.abs(res_raw.numpy()).max()))
    np.testing.assert_allclose(res_agg.numpy(), res_raw.numpy(), rtol=1e-4, atol=1e-5 * mul_scale)

    if nworld == 2:
      skip = wp.array([True, False], dtype=bool)
      res_agg_s = wp.zeros((nworld, m.nv), dtype=float)
      res_raw_s = wp.zeros((nworld, m.nv), dtype=float)
      derivative.eff_mul_m(m, d, res_agg_s, vec, skip=skip, efm_con=efm_con_agg)
      derivative.eff_mul_m(m, d, res_raw_s, vec, skip=skip, efm_con=efm_con_raw)
      np.testing.assert_allclose(res_agg_s.numpy(), res_raw_s.numpy(), rtol=1e-4, atol=1e-5 * mul_scale)

    # 2. eff_prec_fold parity: aggregated block diagonals vs raw rank-1
    tw_agg = wp.zeros((nworld, m.nv), dtype=float)
    tw_raw = wp.zeros((nworld, m.nv), dtype=float)
    derivative.eff_prec_fold(m, d, tw_diag=tw_agg, efm_con=efm_con_agg)
    derivative.eff_prec_fold(m, d, tw_diag=tw_raw, efm_con=efm_con_raw)
    tw_scale = max(1.0, float(np.abs(tw_raw.numpy()).max()))
    np.testing.assert_allclose(tw_agg.numpy(), tw_raw.numpy(), rtol=1e-4, atol=1e-5 * tw_scale)

    # 3. Newton dense Hessian assembly parity: aggregated blocks vs raw rank-1
    done = wp.zeros(nworld, dtype=bool)
    h_agg = wp.zeros((nworld, m.nv_pad, m.nv_pad), dtype=float)
    h_raw = wp.zeros((nworld, m.nv_pad, m.nv_pad), dtype=float)
    solver_mod._add_discrete_metric_h(m, d, h_agg, done, efm_con=efm_con_agg)
    solver_mod._add_discrete_metric_h(m, d, h_raw, done, efm_con=efm_con_raw)
    h_scale = max(1.0, float(np.abs(h_raw.numpy()).max()))
    np.testing.assert_allclose(h_agg.numpy(), h_raw.numpy(), rtol=1e-4, atol=1e-5 * h_scale)

    # 4. Full forward dynamics parity against C MuJoCo
    qpos_np = d.qpos.numpy()
    qvel_np = d.qvel.numpy()
    qfrc_spring = d.qfrc_spring.numpy()
    qfrc_damper = d.qfrc_damper.numpy()
    efm_c = d.efm_c.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      mjd.qpos[:] = qpos_np[w]
      mjd.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd)
      for name, w_arr, c_arr in (
        ("qfrc_spring", qfrc_spring[w], mjd.qfrc_spring),
        ("qfrc_damper", qfrc_damper[w], mjd.qfrc_damper),
        ("efm_c", efm_c[w], mjd.efm_c),
        ("qacc_smooth", qacc_smooth[w], mjd.qacc_smooth),
        ("qacc", qacc[w], mjd.qacc),
      ):
        scale = max(1.0, float(np.abs(c_arr).max()))
        np.testing.assert_allclose(w_arr, c_arr, rtol=5e-3, atol=2e-3 * scale, err_msg=f"{name} mismatch")

    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))
    self.assertIsNotNone(passive.build_efm_con(m, d).B_pool)

  @parameterized.parameters(1, 2)
  def test_eff_contact_force_and_jacobian(self, nworld):
    """Verifies passive flex contact normal Jacobian and repulsive forces."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete" timestep="0.002" gravity="0 0 0"/>
        <worldbody>
          <geom type="sphere" size="0.2" pos="0 0 0"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.19" dim="2" mass="0.09">
            <contact passive="true" contype="1" conaffinity="1"/>
            <elasticity young="1e3" poisson="0.3" thickness="1e-3" damping="0" elastic2d="stretch"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] += 0.005
      d.qpos = wp.array(qpos, dtype=float, device=d.qpos.device)

    d.qacc.fill_(wp.inf)
    d.qfrc_spring.fill_(wp.inf)
    mjw.forward(m, d)
    for w in range(nworld):
      # Spring force on generalized coordinates should be non-zero and repulsive
      qfrc_spring = d.qfrc_spring.numpy()[w]
      self.assertGreater(np.max(np.abs(qfrc_spring)), 0)

    # Passive contact forces should be positive (repulsive)
    efm_con_dof, efm_con_val, _, efm_con_force, efm_con_nnz = derivative.build_efm_contact(m, d)
    forces = efm_con_force.numpy()
    active_forces = forces[forces > 0]
    self.assertGreater(len(active_forces), 0)

    # For each contact, check that Jacobian row DOFs are valid and NNZ > 0
    con_nnz = efm_con_nnz.numpy()
    con_dof = efm_con_dof.numpy()
    con_val = efm_con_val.numpy()
    for i in range(len(forces)):
      if forces[i] > 0:
        nnz_i = con_nnz[i]
        # at most 3 dofs for each of the 3 element vertices; vertices with zero barycentric weight
        # and zero components of the contact normal are compacted out
        self.assertBetween(nnz_i, 1, 9)
        dofs = con_dof[i, :nnz_i]
        self.assertTrue(np.all(dofs >= 0) and np.all(dofs < m.nv))
        vals = con_val[i, :nnz_i]
        self.assertGreater(np.sum(vals**2), 0)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qfrc_spring.numpy()[0], d.qfrc_spring.numpy()[1]))

  @parameterized.product(dim=(2, 3), nworld=(1, 2))
  def test_eff_contact_element_weights(self, dim, nworld):
    """Passive flex element contacts weight the element vertices as MuJoCo C does."""
    if dim == 2:
      flexcomp = """
        <flexcomp name="flex" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0.03 0.02 0.19" dim="2"
                  mass="0.09">
          <contact passive="true" selfcollide="none"/>
          <elasticity young="1e3" poisson="0.3" thickness="1e-3" damping="0" elastic2d="stretch"/>
        </flexcomp>
      """
    else:
      flexcomp = """
        <flexcomp name="flex" type="grid" count="3 3 2" spacing="0.1 0.1 0.1" pos="0.03 0.02 0.24" dim="3"
                  mass="0.18">
          <contact passive="true" selfcollide="none"/>
          <elasticity young="1e3" poisson="0.3" damping="0"/>
        </flexcomp>
      """
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="CG" integrator="discrete" timestep="0.002"/>
        <worldbody>
          <geom type="sphere" size="0.2"/>
          {flexcomp}
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.002 * np.sin(np.arange(mjm.nq))
      d.qpos = wp.array(qpos, dtype=float)

    mjw.forward(m, d)
    nacon = d.nacon.numpy()[0]
    efm_con = derivative.build_efm_contact(m, d)
    con_dof, con_val, con_scale, con_force, con_nnz = (x.numpy()[: 3 * nacon] for x in efm_con)
    con_pos = d.contact.pos.numpy()[:nacon]
    con_elem = d.contact.elem.numpy()[:nacon]
    con_worldid = d.contact.worldid.numpy()[:nacon]

    for worldid in range(nworld):
      mjd.qpos[:] = d.qpos.numpy()[worldid]
      mujoco.mj_forward(mjm, mjd)

      # MuJoCo C rows, packed [nnz, conid, colind...] and [scale, force, val...];
      # conid >= 0 is normal row, ~conid (< 0) are tangent friction rows
      rows = {}
      tan_rows = {}
      adr = 0
      while adr < mjd.nefmcon:
        nnz, tag = int(mjd.efm_con_ind[adr]), int(mjd.efm_con_ind[adr + 1])
        row = np.zeros(mjm.nv)
        row[mjd.efm_con_ind[adr + 2 : adr + 2 + nnz]] = mjd.efm_con_val[adr + 2 : adr + 2 + nnz]
        if tag >= 0:
          rows[tag] = (mjd.efm_con_val[adr], mjd.efm_con_val[adr + 1], row)
        elif mjd.efm_con_val[adr] > 0:
          tan_rows.setdefault(~tag, []).append((mjd.efm_con_val[adr], mjd.efm_con_val[adr + 1], row))
        adr += 2 + nnz

      # each MuJoCo Warp contact matches C rows of the contact with same element and position
      nelem = 0
      for i in np.nonzero((con_worldid == worldid) & (con_nnz[0::3] > 0))[0]:
        match = [
          c
          for c in rows
          if (mjd.contact.elem[c] == con_elem[i]).all() and np.allclose(mjd.contact.pos[c], con_pos[i], atol=1e-5)
        ]
        self.assertLen(match, 1)
        scale, force, row = rows[match[0]]
        r0 = 3 * i
        row_warp = np.zeros(mjm.nv)
        row_warp[con_dof[r0, : con_nnz[r0]]] = con_val[r0, : con_nnz[r0]]
        _assert_eq(con_scale[r0], scale, "scale")
        _assert_eq(con_force[r0], force, "force")
        _assert_eq(row_warp, row, "row")
        c_tans = tan_rows.get(match[0], [])
        w_tans = []
        for r in (r0 + 1, r0 + 2):
          if con_scale[r] > 0 and con_nnz[r] > 0:
            rw = np.zeros(mjm.nv)
            rw[con_dof[r, : con_nnz[r]]] = con_val[r, : con_nnz[r]]
            w_tans.append((con_scale[r], con_force[r], rw))
        self.assertLen(w_tans, len(c_tans))
        for (sw, fw, rw), (sc, fc, rc) in zip(w_tans, c_tans):
          _assert_eq(sw, sc, "tan_scale")
          _assert_eq(fw, fc, "tan_force")
          _assert_eq(rw, rc, "tan_row")
        nelem += (con_elem[i] >= 0).any()
      self.assertGreater(nelem, 0)

  @parameterized.parameters(1, 2)
  def test_eff_contact_shift_and_mul_add(self, nworld):
    """Verifies contact velocity shift and PCG curvature operator positive semi-definiteness."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete" timestep="0.002" gravity="0 0 0"/>
        <worldbody>
          <geom type="sphere" size="0.2" pos="0 0 0"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.19" dim="2" mass="0.09">
            <contact passive="true" contype="1" conaffinity="1"/>
            <elasticity young="1e3" poisson="0.3" thickness="1e-3" damping="0" elastic2d="stretch"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] += 0.005
      d.qpos = wp.array(qpos, dtype=float, device=d.qpos.device)

    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)

    # Velocity shift: non-zero qvel induces shift in efm_c
    qvel = np.ones((nworld, m.nv), dtype=np.float32)
    if nworld == 2:
      qvel[1] = -1.0
    d.qvel = wp.array(qvel, dtype=float, device=d.qvel.device)
    d.efm_c.fill_(wp.inf)
    derivative.eff_shift(m, d)
    for w in range(nworld):
      efm_c = d.efm_c.numpy()[w]
      self.assertGreater(np.max(np.abs(efm_c)), 0)

    # Curvature operator: eff_mul_m adds h^2 * k * J_n^T (J_n p)
    np.random.seed(42)
    p_vec = np.random.randn(nworld, m.nv).astype(np.float32)
    wp_p = wp.array(p_vec, dtype=float, device=d.qvel.device)
    res_with_contact = wp.zeros_like(wp_p)
    derivative.eff_mul_m(m, d, res_with_contact, wp_p)

    # Disable passive contact to get metric without contact
    m.has_flex_passive = False
    res_without_contact = wp.zeros_like(wp_p)
    derivative.eff_mul_m(m, d, res_without_contact, wp_p)
    m.has_flex_passive = True

    delta_res = res_with_contact.numpy() - res_without_contact.numpy()
    for w in range(nworld):
      curvature = float(np.dot(p_vec[w], delta_res[w]))
      self.assertGreaterEqual(curvature, -1e-6, "Contact metric must be positive semi-definite")

    if nworld == 2:
      self.assertFalse(np.allclose(delta_res[0], delta_res[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(count=(3, 4, 6), constrained=(False, True), nworld=(1, 2))
  def test_passive_flex_contact_newton_eff_solve(self, count, constrained, nworld):
    """Direct Cholesky eff_solve under Newton solves (M + S) qacc_smooth = rhs in one shot."""
    eq_active = "true" if constrained else "false"
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton" integrator="discrete" iterations="1"/>
        <worldbody>
          <geom type="plane" size="2 2 0.1"/>
          <site name="anchor" pos="0.3 0 0.2"/>
          <flexcomp name="cloth" type="grid" dim="2" count="{count} {count} 1" spacing="0.04 0.04 1"
            pos="0 0 0.004" radius="0.005" mass="0.12">
            <contact passive="true" selfcollide="none"/>
            <elasticity young="2e3" poisson="0.3" thickness="1e-3" damping="0.01" elastic2d="both"/>
          </flexcomp>
          <body pos="0.3 0 0.05">
            <joint name="slider" type="slide"/>
            <geom size="0.02" mass="0.05" contype="0" conaffinity="0"/>
            <site name="slider_site"/>
          </body>
        </worldbody>
        <equality>
          <joint joint1="slider" polycoef="0.02 0 0 0 0" active="{eq_active}"/>
        </equality>
        <tendon>
          <spatial name="ten" stiffness="25" damping="1.5" springlength="0.2">
            <site site="anchor"/>
            <site site="slider_site"/>
          </spatial>
        </tendon>
        <actuator>
          <position joint="slider" kp="15" kv="1"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    qvel = np.tile(0.2 * np.sin(np.arange(mjm.nv, dtype=np.float32)), (nworld, 1))
    ctrl = np.full((nworld, mjm.nu), 0.005, dtype=np.float32)
    if nworld == 2:
      qvel[1] *= -1.5
      ctrl[1] = -0.005
    d.qvel.assign(qvel)
    d.ctrl.assign(ctrl)
    d.qacc_warmstart.zero_()

    mjds = [mjd]
    mjd.qvel[:] = qvel[0]
    mjd.ctrl[:] = ctrl[0]
    mjd.qacc_warmstart[:] = 0
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mjd1.qpos[:] = d.qpos.numpy()[1]
      mjd1.qvel[:] = qvel[1]
      mjd1.ctrl[:] = ctrl[1]
      mjds.append(mjd1)

    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.solver_niter.fill_(-1)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    mv = wp.zeros_like(d.qacc_smooth)
    derivative.eff_mul_m(m, d, mv, d.qacc_smooth)
    mv_np = mv.numpy()
    rhs_np = d.qfrc_smooth.numpy() + d.efm_c.numpy() + d.efm_ca.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()
    qfrc_constraint = d.qfrc_constraint.numpy()
    nefc = d.nefc.numpy()
    solver_niter = d.solver_niter.numpy()

    for w in range(nworld):
      rel_res = np.linalg.norm(mv_np[w] - rhs_np[w]) / max(1.0, float(np.linalg.norm(rhs_np[w])))
      self.assertLess(rel_res, 2e-5)
      if not constrained:
        self.assertEqual(int(nefc[w]), 0)
        self.assertEqual(int(solver_niter[w]), 0)
        np.testing.assert_allclose(qfrc_constraint[w], 0.0, atol=1e-7)
        np.testing.assert_allclose(qacc[w], qacc_smooth[w], rtol=1e-6, atol=1e-6)
      else:
        self.assertGreater(int(nefc[w]), 0)
      mujoco.mj_forward(mjm, mjds[w])
      scale = max(1.0, float(np.abs(mjds[w].qacc_smooth).max()))
      np.testing.assert_allclose(qacc_smooth[w], mjds[w].qacc_smooth, rtol=1e-4, atol=1e-4 * scale)
      np.testing.assert_allclose(qacc[w], mjds[w].qacc, rtol=1e-4, atol=1e-4 * scale)

    if nworld == 2:
      self.assertFalse(np.allclose(qacc_smooth[0], qacc_smooth[1]))

    if count == 6 and not constrained:
      mjw.step(m, d)
      self.assertFalse(np.isnan(d.qpos.numpy()).any())

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(solver=("CG", "Newton"), condim=(1, 3), nworld=(1, 2))
  def test_passive_flex_contact_friction(self, solver, condim, nworld):
    """Passive flex contact lagged Coulomb friction matches MuJoCo C."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="{solver}" integrator="discrete"/>
        <worldbody>
          <geom type="plane" size="2 2 0.1" friction="0.6" condim="{condim}"/>
          <flexcomp name="cloth" type="grid" dim="2" count="3 3 1" spacing="0.05 0.05 1"
            pos="0 0 0.004" radius="0.005" mass="0.09">
            <contact passive="true" selfcollide="none" friction="0.6" condim="{condim}"/>
            <elasticity young="1e3" poisson="0.3" thickness="1e-3" elastic2d="both"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    # World 0 slides tangentially in persistent contact (dist = -0.001, vel_z = 0).
    # For nworld == 2, give world 1 downward impact speed (vel_z = -0.6, dist - h*vel_z > 0)
    # on vertices 0..3 (first-impact gate) and higher tangential slip on vertices 4..8.
    rng = np.random.default_rng(7)
    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qvel[0, 0::3] = 0.25
    qvel[0, 1::3] = -0.15 + 0.02 * rng.standard_normal(mjm.nflexvert)
    if nworld == 2:
      qvel[1, :] = qvel[0, :] * 1.8
      qvel[1, 2:12:3] = -0.6
    d.qvel.assign(qvel)

    mjds = [mjd]
    mjd.qvel[:] = qvel[0]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mjd1.qpos[:] = d.qpos.numpy()[1]
      mjd1.qvel[:] = qvel[1]
      mjds.append(mjd1)

    d.qfrc_spring.fill_(wp.inf)
    d.qfrc_damper.fill_(wp.inf)
    d.qfrc_passive.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)
    qfrc_spring = d.qfrc_spring.numpy()
    qfrc_damper = d.qfrc_damper.numpy()
    qfrc_passive = d.qfrc_passive.numpy()
    efm_c = d.efm_c.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()

    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      _assert_eq(qfrc_spring[w], mjds[w].qfrc_spring, f"qfrc_spring_{w}")
      _assert_eq(qfrc_damper[w], mjds[w].qfrc_damper, f"qfrc_damper_{w}")
      _assert_eq(qfrc_passive[w], mjds[w].qfrc_passive, f"qfrc_passive_{w}")
      _assert_eq(efm_c[w], mjds[w].efm_c, f"efm_c_{w}")
      tol = 5e-4
      scale = max(1.0, float(np.abs(mjds[w].qacc_smooth).max()))
      np.testing.assert_allclose(qacc_smooth[w], mjds[w].qacc_smooth, rtol=tol, atol=tol * scale, err_msg=f"qacc_smooth_{w}")
      np.testing.assert_allclose(qacc[w], mjds[w].qacc, rtol=tol, atol=tol * scale, err_msg=f"qacc_{w}")
      if condim == 3:
        self.assertLess(float(np.sum(qfrc_damper[w, 0::3])), 0.0)
      else:
        np.testing.assert_allclose(qfrc_damper[w], 0.0, atol=1e-7)

    if condim == 3:
      self.assertTrue(np.all(qacc[0, 0::3] < -10.0))
    else:
      self.assertTrue(np.all(np.abs(qacc[0, 0::3]) < 1e-2))

    self.assertEqual(m.efm_con_stride, 3 if condim >= 3 else 1)
    efm_con_ref = derivative.build_efm_contact(m, d)
    self.assertEqual(efm_con_ref[0].shape[0], m.efm_con_stride * d.naconmax)

    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))
      if condim == 3:
        # Vertices 0..3 in world 1 had dist - h*vel_z > 0 (first impact): zero damper force
        np.testing.assert_allclose(qfrc_damper[1, :12], 0.0, atol=1e-6)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(solver=("CG", "Newton"), nworld=(1, 2))
  def test_passive_flex_contact_moving_partner(self, solver, nworld):
    """Tests passive flex contact with free, articulated, welded, and mocap geoms."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="{solver}" integrator="discrete" timestep="0.002" iterations="200"/>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1"
                    pos="0 0 0.2" radius="0.008" mass="0.36" dim="2">
            <contact selfcollide="none" passive="true" condim="3" friction="0.6"/>
            <elasticity young="5e3" poisson="0.2" thickness="2e-3" elastic2d="both" damping="0.01"/>
            <pin id="0 2 6 8"/>
          </flexcomp>
          <body name="light_ball" pos="-0.025 -0.025 0.218">
            <freejoint name="ball_jnt"/>
            <geom name="ball_geom" type="sphere" size="0.015" mass="0.002" condim="3" friction="0.6"/>
          </body>
          <body name="arm" pos="0.08 0.02 0.28">
            <joint name="hinge" type="hinge" axis="0 1 0" damping="0.01"/>
            <geom type="capsule" fromto="0 0 0 -0.05 0 -0.058" size="0.006" mass="0.1"
                  contype="0" conaffinity="0"/>
            <body name="tip" pos="-0.05 0 -0.058">
              <geom name="tip_geom" type="sphere" size="0.018" mass="0.0" condim="3" friction="0.6"/>
            </body>
          </body>
          <body name="hinge_bar" pos="0.025 -0.025 0.175">
            <inertial pos="0 0 0" mass="0.005" diaginertia="1e-4 1e-4 1e-4"/>
            <joint name="bar_hinge" type="hinge" axis="0 1 0"/>
            <geom name="bar_geom" type="sphere" pos="0.01 0 0.008" size="0.012" condim="3" friction="0.6"/>
          </body>
          <body name="pusher" mocap="true" pos="-0.025 0.025 0.218">
            <geom name="pusher_geom" type="sphere" size="0.015" condim="3" friction="0.6"/>
          </body>
          <body name="gap_ball" pos="-0.035 0.035 0.155">
            <freejoint name="gap_jnt"/>
            <geom name="gap_geom" type="sphere" size="0.012" mass="0.05" gap="0.035" condim="3" friction="0.6"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertEqual(m.efm_con_stride, 3)

    bar_body = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "hinge_bar")
    self.assertEqual(float(mjm.body_invweight0[bar_body, 0]), 0.0)

    ball_jnt = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "ball_jnt")
    ball_dof = int(mjm.jnt_dofadr[ball_jnt])
    hinge_jnt = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "hinge")
    hinge_dof = int(mjm.jnt_dofadr[hinge_jnt])
    bar_jnt = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "bar_hinge")
    bar_dof = int(mjm.jnt_dofadr[bar_jnt])
    gap_jnt = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "gap_jnt")
    gap_dof = int(mjm.jnt_dofadr[gap_jnt])

    qvel_np = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qvel_np[0, ball_dof + 0] = 0.2
    qvel_np[0, ball_dof + 4] = 1.0
    qvel_np[0, hinge_dof] = 0.5
    qvel_np[0, bar_dof] = -0.4
    qvel_np[0, gap_dof + 2] = 0.5
    if nworld == 2:
      qvel_np[1, ball_dof + 0] = -0.3
      qvel_np[1, ball_dof + 4] = -0.8
      qvel_np[1, hinge_dof] = 0.8
      qvel_np[1, bar_dof] = 0.6
      qvel_np[1, gap_dof + 2] = -0.4
    d.qvel.assign(qvel_np)

    qpos_np = d.qpos.numpy()
    mjds = [mjd]
    mjd.qvel[:] = qvel_np[0]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mjd1.qpos[:] = qpos_np[1]
      mjd1.qvel[:] = qvel_np[1]
      mjds.append(mjd1)

    for arr in (d.efm_c, d.qfrc_spring, d.qfrc_damper, d.qacc_smooth, d.qacc, d.qfrc_inverse):
      arr.fill_(wp.inf)
    for arr in (d.nefc, d.nacon, d.contact.worldid, d.contact.type, d.contact.geom):
      arr.fill_(-1)

    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)
    nefc = d.nefc.numpy()
    nacon = int(d.nacon.numpy()[0])
    contact_worldid = d.contact.worldid.numpy()[:nacon]
    contact_type = d.contact.type.numpy()[:nacon]
    contact_geom = d.contact.geom.numpy()[:nacon]
    qfrc_spring = d.qfrc_spring.numpy()
    qfrc_damper = d.qfrc_damper.numpy()
    efm_c = d.efm_c.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()

    mjw.inverse(m, d)
    qfrc_inverse = d.qfrc_inverse.numpy()

    geom_ids = [
      (name, mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name))
      for name in ("ball_geom", "tip_geom", "bar_geom", "pusher_geom")
    ]
    gap_gid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "gap_geom")
    tol = 5e-4
    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      mujoco.mj_inverse(mjm, mjds[w])

      self.assertGreater(mjds[w].ncon, 0)
      self.assertEqual(mjds[w].nefc, 0)
      self.assertEqual(int(nefc[w]), 0)
      c_geoms = mjds[w].contact.geom[: mjds[w].ncon]
      contact_geoms = set(c_geoms.ravel().tolist())
      for name, gid in geom_ids:
        self.assertIn(gid, contact_geoms, f"{name} did not contact cloth in world {w}")
      self.assertIn(gap_gid, contact_geoms, f"gap_geom did not generate in-gap contact in world {w}")
      c_is_gap = np.any(c_geoms == gap_gid, axis=1)
      np.testing.assert_array_equal(mjds[w].contact.exclude[: mjds[w].ncon][c_is_gap], 1)
      np.testing.assert_array_equal(mjds[w].contact.exclude[: mjds[w].ncon][~c_is_gap], 4)

      w_mask = contact_worldid == w
      self.assertGreater(int(np.sum(w_mask)), 0)
      w_is_gap = np.any(contact_geom[w_mask] == gap_gid, axis=1)
      self.assertTrue(np.any(w_is_gap))
      np.testing.assert_array_equal(contact_type[w_mask][w_is_gap], int(types.ContactType.CONSTRAINT))
      np.testing.assert_array_equal(contact_type[w_mask][~w_is_gap], int(types.ContactType.PASSIVE))
      self.assertGreater(float(np.linalg.norm(mjds[w].qfrc_spring[ball_dof : ball_dof + 6])), 0.0)
      self.assertNotEqual(float(mjds[w].qfrc_spring[hinge_dof]), 0.0)
      self.assertNotEqual(float(mjds[w].qfrc_spring[bar_dof]), 0.0)
      np.testing.assert_array_equal(qfrc_spring[w, gap_dof : gap_dof + 6], 0.0)
      np.testing.assert_array_equal(qfrc_damper[w, gap_dof : gap_dof + 6], 0.0)

      _assert_eq(qfrc_spring[w], mjds[w].qfrc_spring, f"qfrc_spring_{w}")
      _assert_eq(qfrc_damper[w], mjds[w].qfrc_damper, f"qfrc_damper_{w}")
      _assert_eq(efm_c[w], mjds[w].efm_c, f"efm_c_{w}")
      acc_scale = max(1.0, float(np.abs(mjds[w].qacc_smooth).max()))
      np.testing.assert_allclose(
        qacc_smooth[w], mjds[w].qacc_smooth, rtol=tol, atol=tol * acc_scale, err_msg=f"qacc_smooth_{w}"
      )
      np.testing.assert_allclose(qacc[w], mjds[w].qacc, rtol=tol, atol=tol * acc_scale, err_msg=f"qacc_{w}")
      frc_scale = max(1.0, float(np.abs(mjds[w].qfrc_spring).max()))
      np.testing.assert_allclose(
        qfrc_inverse[w], mjds[w].qfrc_inverse, rtol=tol, atol=1e-5 * frc_scale, err_msg=f"qfrc_inverse_{w}"
      )

    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters(
    mujoco.mjtJacobian.mjJAC_DENSE,
    mujoco.mjtJacobian.mjJAC_SPARSE,
  )
  def test_flex_qH_diagonal_preconditioner(self, jacobian):
    """Verifies flex qH diagonal preconditioner includes efm_K diagonal in qHDiagInv."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete" timestep="0.005"/>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <site name="anchor" pos="0 0 0.2"/>
          <flexcomp name="string" type="grid" dim="2" count="3 3 1" spacing="0.05 0.05 1" pos="0 0 0.001" radius="0.005" mass="0.05">
            <contact passive="true" contype="1" conaffinity="1"/>
            <elasticity young="1e4" poisson="0.2" thickness="1e-3" elastic2d="stretch"/>
          </flexcomp>
          <body pos="0.1 0 0.002">
            <joint name="j" type="slide" axis="0 0 1" limited="true" range="-0.01 0.01"/>
            <geom type="sphere" size="0.01" mass="0.1"/>
            <site name="s_body" pos="0 0 0"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="ten" stiffness="50" damping="2" springlength="0.2">
            <site site="anchor"/>
            <site site="s_body"/>
          </spatial>
        </tendon>
        <actuator>
          <position tendon="ten" kp="20" kv="1"/>
        </actuator>
      </mujoco>
      """,
      overrides={"opt.jacobian": jacobian},
    )

    d.ctrl.fill_(0.1)
    mjd.ctrl[:] = 0.1
    d.qHDiagInv.fill_(wp.inf)
    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)
    res = wp.zeros_like(d.qacc)
    derivative.eff_prec(m, d, res, d.qfrc_smooth)

    _assert_eq(d.qHDiagInv.numpy()[0], mjd.qHDiagInv, "qHDiagInv")
    self.assertTrue(np.all(np.isfinite(res.numpy())))
    self.assertGreater(np.linalg.norm(res.numpy()), 0.0)

  @parameterized.parameters(1, 2)
  def test_eff_joint_tendon_actuator(self, nworld):
    """Tests effective metric build, shift, actuation, mul_m, and solve."""
    # Inactive entries leave gaps between packed metric indices and object IDs.
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005"/>
        <worldbody>
          <site name="s0" pos="0 0 0"/>
          <body pos="0 0 0.2">
            <joint name="j0" type="slide" axis="0 0 1" stiffness="40" damping="3"/>
            <geom type="sphere" size="0.05" mass="0.5"/>
            <site name="s1" pos="0 0 0"/>
            <body pos="0 0 0.2">
              <joint name="j1" type="slide" axis="0 0 1" stiffness="25" damping="2"/>
              <geom type="sphere" size="0.05" mass="0.4"/>
              <site name="s2" pos="0 0 0"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <fixed name="inactive">
            <joint joint="j0" coef="1"/>
          </fixed>
          <spatial name="t0" stiffness="80" damping="4">
            <site site="s0"/>
            <site site="s2"/>
          </spatial>
        </tendon>
        <actuator>
          <position joint="j0" kp="30" kv="2" delay="0.01" nsample="4"/>
          <motor name="inactive" joint="j0"/>
          <dcmotor joint="j1" motorconst="1.5" resistance="0.8"/>
          <muscle tendon="t0" lengthrange="0.1 0.6"/>
        </actuator>
      </mujoco>
      """,
      qpos_noise=0.02,
      qvel_noise=0.2,
      ctrl_noise=0.2,
      nworld=nworld,
    )
    mjds = [mjd]
    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1] = qvel_np[0] * 1.5 + 0.1
      d.qvel = wp.array(qvel_np, dtype=float)
      mjd1 = mujoco.MjData(mjm)
      # Preserve delayed actuator history in world 1's CPU reference.
      mujoco.mj_copyData(mjd1, mjm, mjd)
      mjd1.qvel[:] = qvel_np[1]
      mjds.append(mjd1)

    d.efm_diag.fill_(wp.inf)
    d.efm_ts.fill_(wp.inf)
    d.efm_as.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    d.efm_ca.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)

    for mjd_ref in mjds:
      mujoco.mj_forward(mjm, mjd_ref)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    _assert_eq(d.efm_diag.numpy()[0], mjd.efm_diag, "efm_diag")
    for w, mjd_ref in enumerate(mjds):
      self.assertEqual(mjd_ref.nefmT, 1)
      self.assertEqual(mjd_ref.efm_tid[0], 1)
      self.assertIn(0, mjd_ref.efm_aid[: mjd_ref.nefmA])
      self.assertIn(2, mjd_ref.efm_aid[: mjd_ref.nefmA])
      self.assertNotIn(1, mjd_ref.efm_aid[: mjd_ref.nefmA])
      # MuJoCo packs active values; MJWarp indexes them by tendon/actuator ID.
      # Poison unused CPU tails so accidental full-array comparisons always fail.
      mjd_ref.efm_ts[mjd_ref.nefmT :] = np.nan
      mjd_ref.efm_as[mjd_ref.nefmA :] = np.nan
      expected_ts = np.zeros(mjm.ntendon)
      expected_ts[mjd_ref.efm_tid[: mjd_ref.nefmT]] = mjd_ref.efm_ts[: mjd_ref.nefmT]
      expected_as = np.zeros(mjm.nactuator)
      expected_as[mjd_ref.efm_aid[: mjd_ref.nefmA]] = mjd_ref.efm_as[: mjd_ref.nefmA]
      _assert_eq(d.efm_ts.numpy()[w], expected_ts, "efm_ts")
      _assert_eq(d.efm_as.numpy()[w], expected_as, "efm_as")
    _assert_eq(d.efm_c.numpy()[0], mjd.efm_c, "efm_c")
    _assert_eq(d.efm_ca.numpy()[0], mjd.efm_ca, "efm_ca")
    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc_smooth.numpy()[0], d.qacc_smooth.numpy()[1]))

    res_wp = wp.zeros_like(d.qacc_smooth)
    derivative.eff_mul_m(m, d, res_wp, d.qacc_smooth)
    expected_rhs = mjd.qfrc_smooth + mjd.efm_c + mjd.efm_ca
    _assert_eq(res_wp.numpy()[0], expected_rhs, "eff_mul_m")

  @parameterized.product(
    nworld=(1, 2),
    disableflags=(
      0,
      types.DisableBit.SPRING,
      types.DisableBit.DAMPER,
      types.DisableBit.SPRING | types.DisableBit.DAMPER,
    ),
  )
  def test_eff_tendon_cable(self, nworld, disableflags):
    """Tests discrete metric values of pull-only and ordinary tendon spring-dampers."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" gravity="0 0 0"/>
        <worldbody>
          <site name="a0"/>
          <site name="a1" pos="0 1 0"/>
          <body pos="1 0 0">
            <joint name="j0" type="slide" axis="1 0 0" stiffness="10" springyield="0.05"/>
            <geom size=".05"/>
            <site name="s0"/>
          </body>
          <body pos="1 1 0">
            <joint name="j1" type="slide" axis="1 0 0"/>
            <geom size=".05"/>
            <site name="s1"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="100 300 0" damping="20 4 2" springlength="0 .9" springyield="0.05">
            <site site="a0"/>
            <site site="s0"/>
          </spatial>
          <spatial name="actuated" stiffness="50" springlength="0 .9">
            <site site="a1"/>
            <site site="s1"/>
          </spatial>
          <spatial stiffness="100" damping="20" springlength="0 0">
            <site site="a0"/>
            <site site="s0"/>
          </spatial>
          <fixed stiffness="100" damping="20" springlength="0 .9">
            <joint joint="j1" coef="1"/>
          </fixed>
        </tendon>
        <actuator>
          <general tendon="actuated" damping="5"/>
        </actuator>
        <keyframe>
          <key qpos=".02 .05" qvel="-1 2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      overrides={"opt.disableflags": disableflags},
    )
    padr = mjm.tendon_plasticadr[0]
    self.assertGreater(padr, 0)
    plastic = np.tile(mjd.plastic, (nworld, 1))
    plastic[:, 0] = 0.2
    plastic[0, padr + 1] = 0.94
    mjd.plastic[:] = plastic[0]
    mjds = [mjd]
    if nworld == 2:
      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      qpos[1] = [-0.2, 0.05]
      qvel[1] = [0.4, -3.0]
      plastic[1, padr + 1] = 0.96
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjd1 = mujoco.MjData(mjm)
      mujoco.mj_copyData(mjd1, mjm, mjd)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = qvel[1]
      mjd1.plastic[:] = plastic[1]
      mjds.append(mjd1)
    d.plastic.assign(plastic)

    d.efm_ts.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    mjw.forward(m, d)

    efm_ts = d.efm_ts.numpy()
    efm_c = d.efm_c.numpy()
    for w, mjd_ref in enumerate(mjds):
      mujoco.mj_forward(mjm, mjd_ref)
      expected_ts = np.zeros(mjm.ntendon)
      expected_ts[mjd_ref.efm_tid[: mjd_ref.nefmT]] = mjd_ref.efm_ts[: mjd_ref.nefmT]
      _assert_eq(efm_ts[w], expected_ts, f"efm_ts_world_{w}")
      _assert_eq(efm_c[w], mjd_ref.efm_c, f"efm_c_world_{w}")
    if nworld == 2 and not (disableflags & types.DisableBit.SPRING):
      self.assertFalse(np.allclose(efm_ts[0], efm_ts[1]))

  def test_eff_tendon_cable_overflow(self):
    """Tests that overflowing cable partials in _eff_tendon_shift produce no NaNs."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.5" gravity="0 0 0"/>
        <worldbody>
          <site name="anchor"/>
          <body pos="1 0 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size=".05"/>
            <site name="end"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="1" springlength="0 1">
            <site site="anchor"/>
            <site site="end"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
    )
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)

    huge = np.float32(2e38)
    half_inf = np.float32(1.1e19)
    scale = np.float32(1e10)
    gain = np.float32(1e30)
    h = np.float32(0.5)

    cases = [
      ("sat_dD_inf", 1.0, 1.0, (0.0, 0.0), 1.0, 0.0, (huge, 0.0), h * h * 3.0),
      ("sat_D_inf", 1.0, 1.0, (0.0, 0.0), half_inf, 0.0, (0.0, 1.0), h * h * 3.0),
      ("sat_neg_dS_inf", 1.0, 0.0, (huge, 0.0), -half_inf, 0.0, (0.0, 1.0), 0.0),
      ("S_inf_D_ninf", scale, gain, (0.0, 0.0), -scale, gain, (0.0, 0.0), 0.0),
      ("S_inf_D_inf", scale, gain, (0.0, 0.0), scale, gain, (0.0, 0.0), h * h * np.float32(3.0) * gain),
      ("S_inf_D_pos", scale, gain, (0.0, 0.0), 1.0, 10.0, (0.0, 0.0), h * h * gain + h * 10.0),
      ("undamped_v_inf", 1.0, 10.0, (0.0, 0.0), np.inf, 0.0, (0.0, 0.0), h * h * 10.0),
      ("undamped_v_ninf", 1.0, 10.0, (0.0, 0.0), -np.inf, 0.0, (0.0, 0.0), h * h * 10.0),
    ]
    for name, x, k, sp, v, b, dp, exp_ts in cases:
      d.ten_length.assign(np.array([[np.float32(1.0 + x)]], dtype=np.float32))
      d.ten_velocity.assign(np.array([[np.float32(v)]], dtype=np.float32))
      m.tendon_stiffness.assign(np.array([[np.float32(k)]], dtype=np.float32))
      m.tendon_stiffnesspoly.assign(np.array([[sp]], dtype=np.float32))
      m.tendon_damping.assign(np.array([[np.float32(b)]], dtype=np.float32))
      m.tendon_dampingpoly.assign(np.array([[dp]], dtype=np.float32))
      d.efm_c.fill_(wp.inf)
      d.efm_ts.fill_(wp.inf)
      derivative.eff_shift(m, d)
      ts = d.efm_ts.numpy()[0, 0]
      self.assertFalse(np.isnan(ts), name)
      self.assertEqual(ts, np.float32(exp_ts), name)

  @parameterized.product(
    nworld=(1, 2),
    disableflags=(0, types.DisableBit.SPRING),
  )
  def test_smooth_vel_tendon_cable(self, nworld, disableflags):
    """Tests qDeriv of pull-only and ordinary tendon spring-dampers."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast" timestep="0.005" gravity="0 0 0"/>
        <worldbody>
          <site name="a0"/>
          <site name="a1" pos="0 1 0"/>
          <body pos="1 0 0">
            <joint name="j0" type="slide" axis="1 0 0" stiffness="10" springyield="0.05"/>
            <geom size=".05"/>
            <site name="s0"/>
          </body>
          <body pos="1 1 0">
            <joint name="j1" type="slide" axis="1 0 0"/>
            <geom size=".05"/>
            <site name="s1"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="100 300 0" damping="20 4 2" springlength="0 .9" springyield="0.05">
            <site site="a0"/>
            <site site="s0"/>
          </spatial>
          <spatial name="actuated" stiffness="50" springlength="0 .9">
            <site site="a1"/>
            <site site="s1"/>
          </spatial>
          <spatial stiffness="100" damping="20 4 2" springlength="0 0">
            <site site="a0"/>
            <site site="s0"/>
          </spatial>
          <fixed stiffness="100" damping="20" springlength="0 .9">
            <joint joint="j1" coef="1"/>
          </fixed>
        </tendon>
        <actuator>
          <general tendon="actuated" damping="5"/>
        </actuator>
        <keyframe>
          <key qpos=".02 .05" qvel="-1 2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      overrides={"opt.disableflags": disableflags},
    )
    padr = mjm.tendon_plasticadr[0]
    self.assertGreater(padr, 0)
    plastic = np.tile(mjd.plastic, (nworld, 1))
    plastic[:, 0] = 0.2
    plastic[0, padr + 1] = 0.94
    mjd.plastic[:] = plastic[0]
    mjds = [mjd]
    if nworld == 2:
      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      qpos[1] = [-0.2, 0.05]
      qvel[1] = [0.4, -3.0]
      plastic[1, padr + 1] = 0.96
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjd1 = mujoco.MjData(mjm)
      mujoco.mj_copyData(mjd1, mjm, mjd)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = qvel[1]
      mjd1.plastic[:] = plastic[1]
      mjds.append(mjd1)
    d.plastic.assign(plastic)

    forward.fwd_position(m, d, factorize=False)
    forward.fwd_velocity(m, d)

    out_smooth_vel = wp.full((nworld, m.nC), wp.inf, dtype=float)
    mjw.deriv_smooth_vel(m, d, out_smooth_vel)
    out_np = out_smooth_vel.numpy()

    for w, mjd_ref in enumerate(mjds):
      mujoco.mj_step(mjm, mjd_ref)
      mjw_out = np.zeros((m.nv, m.nv))
      mujoco.mju_sym2dense(mjw_out, out_np[w].astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
      mj_qDeriv = np.zeros((mjm.nv, mjm.nv))
      mujoco.mju_sparse2dense(mj_qDeriv, mjd_ref.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
      mj_M = np.zeros((m.nv, m.nv))
      mujoco.mju_sym2dense(mj_M, mjd_ref.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
      _assert_eq(mjw_out, mj_M - mjm.opt.timestep * mj_qDeriv, f"M - dt * qDeriv (cable world {w})")
    if nworld == 2:
      self.assertFalse(np.allclose(out_np[0], out_np[1]))

  @parameterized.product(
    scenario=("basic", "inertia_box"),
    nworld=(1, 2),
  )
  def test_eff_fluid(self, scenario, nworld):
    """Tests discrete integrator fluid drag blocks (efm_fluid, qH, eff_mul_m)."""
    mjm, mjd, m, d = test_data.fixture(
      xml=self._FLUID_SCENARIOS[scenario],
      keyframe=0,
      overrides={"opt.integrator": mujoco.mjtIntegrator.mjINT_DISCRETE, "opt.run_qacc_smooth": True},
      nworld=nworld,
    )
    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1] = qvel_np[0] * 1.5 + 0.2
      d.qvel = wp.array(qvel_np, dtype=float)

    d.efm_fluid.fill_(wp.inf)
    d.qH.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)

    _assert_eq(d.efm_fluid.numpy()[0], mjd.efm_fluid, f"efm_fluid ({scenario})")
    _assert_eq(d.qH.numpy()[0], mjd.M + mjd.efm_fluid, f"qH ({scenario})")
    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, f"qacc_smooth ({scenario})")
    if nworld == 2:
      self.assertFalse(np.allclose(d.efm_fluid.numpy()[0], d.efm_fluid.numpy()[1]))

    res_wp = wp.zeros_like(d.qacc_smooth)
    derivative.eff_mul_m(m, d, res_wp, d.qacc_smooth)
    expected_rhs = mjd.qfrc_smooth + mjd.efm_c
    _assert_eq(res_wp.numpy()[0], expected_rhs, f"eff_mul_m ({scenario})")

  def test_drag_dissipative(self):
    """Tests _drag_dissipative LDL^T fast path and eig3 fallback branches."""
    cases = np.array(
      [
        # strictly negative-definite (asymmetric input -> LDL^T fast path)
        [[-4.0, 1.5, -0.5], [0.5, -3.0, 0.4], [-1.5, -0.4, -2.0]],
        # zero matrix (trace == 0 -> fallback)
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        # rank-2 negative semidefinite (p2 <= 0 -> fallback returns sym)
        [[-1.0, -1.0, 0.0], [-1.0, -2.0, -1.0], [0.0, -1.0, -1.0]],
        # near-singular NSD inside tol = trace * 1e-4 margin (fallback returns sym)
        [[-2.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0e-5]],
        # indefinite failing at b00 <= 0
        [[0.5, 0.1, -0.2], [0.1, -3.0, 0.3], [-0.2, 0.3, -2.0]],
        # indefinite failing at p1 <= 0
        [[-1.0, 2.0, 0.0], [2.0, -1.0, 0.0], [0.0, 0.0, -2.0]],
        # indefinite failing at p2 <= 0
        [[-2.0, 0.5, 1.5], [0.5, -2.0, 1.5], [1.5, 1.5, -1.0]],
        # positive definite (trace < 0 -> clamped to zero)
        [[2.0, 0.3, -0.1], [0.3, 1.5, 0.2], [-0.1, 0.2, 1.0]],
      ],
      dtype=np.float32,
    )
    deriv_wp = wp.array(cases, dtype=wp.mat33)
    out_wp = wp.array(np.full_like(cases, np.inf), dtype=wp.mat33)
    wp.launch(_drag_dissipative_kernel, dim=len(cases), inputs=[deriv_wp], outputs=[out_wp])
    actual = out_wp.numpy()

    # fast path, zero and diagonal NSD cases return sym unchanged
    for i in (0, 1, 3):
      np.testing.assert_array_equal(actual[i], 0.5 * (cases[i] + cases[i].T), err_msg=f"case {i}")

    cases64 = cases.astype(np.float64)
    for i, mat in enumerate(cases64):
      sym = 0.5 * (mat + mat.T)
      eigval, eigvec = np.linalg.eigh(sym)
      expected = eigvec @ np.diag(np.minimum(eigval, 0.0)) @ eigvec.T
      np.testing.assert_allclose(actual[i], expected, atol=1e-5, rtol=1e-5, err_msg=f"case {i}")

  @parameterized.parameters(1, 2)
  def test_discrete_muscle_and_actuator_damping(self, nworld):
    """Tests discrete integrator with active muscle actuators and actuator damping/dampingpoly."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005"/>
        <worldbody>
          <site name="s0" pos="0 0 0"/>
          <body pos="0 0 0.2">
            <joint name="j0" type="slide" axis="0 0 1" stiffness="40" damping="3"/>
            <geom type="sphere" size="0.05" mass="0.5"/>
            <body pos="0 0 0.2">
              <joint name="j1" type="slide" axis="0 0 1" stiffness="25" damping="2"/>
              <geom type="sphere" size="0.05" mass="0.4"/>
              <site name="s1" pos="0 0 0"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <spatial name="t0" stiffness="50" damping="2">
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
        </tendon>
        <actuator>
          <general joint="j0" gear="2.5" damping="1.5 0.4 0.2" gaintype="fixed" gainprm="10"/>
          <general tendon="t0" gear="1.8" damping="1.2 0.3 0.1" gaintype="fixed" gainprm="5"/>
          <muscle tendon="t0" lengthrange="0.2 0.6"/>
        </actuator>
        <keyframe>
          <key qpos="0.03 -0.02" qvel="0.4 -0.3" ctrl="0.5 -0.2 0.8" act="0.6"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
    )
    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1] = [0.7, -0.5]
      d.qvel = wp.array(qvel_np, dtype=float)

    d.efm_diag.fill_(wp.inf)
    d.efm_ts.fill_(wp.inf)
    d.efm_as.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    d.efm_ca.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    _assert_eq(d.efm_diag.numpy()[0], mjd.efm_diag, "efm_diag")
    _assert_eq(d.efm_ts.numpy()[0], mjd.efm_ts, "efm_ts")
    self.assertEqual(mjd.nefmA, 1)
    self.assertEqual(mjd.efm_aid[0], 2)
    np.testing.assert_allclose(d.efm_as.numpy()[0, 2], mjd.efm_as[0], rtol=1e-3, atol=1e-4)
    _assert_eq(d.efm_c.numpy()[0], mjd.efm_c, "efm_c")
    _assert_eq(d.efm_ca.numpy()[0], mjd.efm_ca, "efm_ca")
    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc_smooth.numpy()[0], d.qacc_smooth.numpy()[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_discrete_flex_interp_and_pinned(self, nworld):
    """Tests discrete integrator with pinned non-centered flex."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.002"/>
        <worldbody>
          <flexcomp name="pinned_flex" type="grid" count="3 2 1" spacing="0.05 0.05 0.05"
                    pos="0.3 0 0.3" dim="2" radius="0.01" mass="0.2" dof="full">
            <pin id="0 1"/>
            <contact selfcollide="none"/>
            <elasticity young="2000" damping="0.01" thickness="0.01" elastic2d="both"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.005,
      qvel_noise=0.1,
      nworld=nworld,
    )
    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1] = qvel_np[0] * 1.5 + 1.0
      d.qvel = wp.array(qvel_np, dtype=float)

    d.qHDiagInv.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    _assert_eq(d.qHDiagInv.numpy()[0], mjd.qHDiagInv, "qHDiagInv")
    _assert_eq(d.efm_c.numpy()[0], mjd.efm_c, "efm_c")
    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc_smooth.numpy()[0], d.qacc_smooth.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_flex_passive_contact_rotated(self, nworld):
    """Tests passive flex contact under discrete integrator with rotated body and dynamic geom."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.002"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.01"/>
          <body name="dyn_obstacle" pos="0.2 0 0.02">
            <joint type="slide" axis="1 0 0"/>
            <geom type="box" size="0.1 0.1 0.02" mass="1.0"/>
          </body>
          <flexcomp name="f0" type="grid" count="2 2 1" spacing="0.06 0.06 0.06"
                    pos="0 0 0.005" euler="25 35 15" dim="2" radius="0.015" mass="0.4" dof="full">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=0.2,
      nworld=nworld,
    )
    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1] = qvel_np[0] * 1.5 + 0.05
      d.qvel = wp.array(qvel_np, dtype=float)

    d.efm_c.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    _assert_eq(d.efm_c.numpy()[0], mjd.efm_c, "efm_c")
    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_flex_trilinear_interp_rotated(self, nworld):
    """Tests trilinear interpolated flex (flex_interp=1) with rotated body and cell frames."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete" timestep="0.002"/>
        <worldbody>
          <flexcomp name="interp_box" type="grid" count="3 3 3" spacing="0.05 0.05 0.05"
                    pos="0.1 -0.1 0.3" euler="25 -30 40" dim="3" radius="0.005" mass="0.5" dof="trilinear">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="2e3" poisson="0.25" damping="0.05"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.01,
      qvel_noise=0.1,
      nworld=nworld,
    )
    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1] = qvel_np[0] * 1.5 + 0.05
      d.qvel = wp.array(qvel_np, dtype=float)

    d.efm_K_val.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    _assert_eq(d.efm_K_val.numpy()[0], mjd.efm_K_val, "efm_K_val")
    _assert_eq(d.efm_c.numpy()[0], mjd.efm_c, "efm_c")
    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_discrete_flex_bend_only_and_rotated(self, nworld):
    """Tests 2D bending-only flex with assembled efm_K and rotated bodies."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete" timestep="0.002"/>
        <worldbody>
          <body pos="0 0 0.5">
            <joint type="slide" axis="0 0 1" stiffness="20" damping="1"/>
            <geom type="sphere" size="0.02" mass="0.1"/>
          </body>
          <flexcomp name="bend_cloth" type="grid" count="4 4 1" spacing="0.05 0.05 0.05"
                    pos="0 0 0.4" euler="30 20 -15" dim="2" radius="0.005" mass="0.4" dof="full">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e3" poisson="0.2" damping="0.05" elastic2d="bend" thickness="0.02"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    # Deterministic non-zero initial state (distinct across worlds when nworld == 2)
    qpos_np = d.qpos.numpy()
    qvel_np = d.qvel.numpy()
    qpos_idx = np.arange(mjm.nq, dtype=np.float32)
    qvel_idx = np.arange(mjm.nv, dtype=np.float32)
    qpos_np[0] += 0.005 * np.sin(0.7 * qpos_idx + 0.2)
    qvel_np[0] = 0.1 * np.cos(0.5 * qvel_idx + 0.3)
    if nworld == 2:
      qpos_np[1] += 0.005 * np.cos(0.7 * qpos_idx + 0.4)
      qvel_np[1] = qvel_np[0] * 1.5 + 0.05
    d.qpos.assign(qpos_np)
    d.qvel.assign(qvel_np)
    mjd.qpos[:] = qpos_np[0]
    mjd.qvel[:] = qvel_np[0]

    self.assertGreater(m.nefmK, 0)
    self.assertGreater(m.nefmdof, 0)

    d.efm_c.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    _assert_eq(d.efm_c.numpy()[0], mjd.efm_c, "efm_c")
    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_discrete_flex_bend_only_with_1d_rod(self, nworld):
    """Tests discrete CG with a 2D bend-only cloth combined with an active 1D rod."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete" timestep="0.002"/>
        <worldbody>
          <flexcomp name="bend_cloth" type="grid" count="3 3 1" spacing="0.05 0.05 0.05"
                    pos="0 0 0.4" dim="2" radius="0.005" mass="0.2" dof="full">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e3" poisson="0.2" damping="0.05" elastic2d="bend" thickness="0.02"/>
          </flexcomp>
          <flexcomp name="elastic_rod" type="grid" count="5 1 1" spacing="0.04 0.04 0.04"
                    pos="0.5 0 0.4" dim="1" radius="0.006" mass="0.1">
            <pin id="0"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5e5" poisson="0.3" damping="0.02"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos_np = d.qpos.numpy()
    qvel_np = d.qvel.numpy()
    qpos_idx = np.arange(mjm.nq, dtype=np.float32)
    qvel_idx = np.arange(mjm.nv, dtype=np.float32)
    qpos_np[0] += 0.005 * np.sin(0.7 * qpos_idx + 0.2)
    qvel_np[0] = 0.1 * np.cos(0.5 * qvel_idx + 0.3)
    if nworld == 2:
      qpos_np[1] += 0.005 * np.cos(0.7 * qpos_idx + 0.4)
      qvel_np[1] = qvel_np[0] * 1.5 + 0.05
    d.qpos.assign(qpos_np)
    d.qvel.assign(qvel_np)
    mjd.qpos[:] = qpos_np[0]
    mjd.qvel[:] = qvel_np[0]

    d.qHDiagInv.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)

    _assert_eq(d.qHDiagInv.numpy()[0], mjd.qHDiagInv, "qHDiagInv")
    _assert_eq(d.efm_c.numpy()[0], mjd.efm_c, "efm_c")
    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_discrete_flex_bend_only_shared_vertex_body(self, nworld):
    """Tests discrete CG when two 2D bend-only flexes share a vertex body."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete" timestep="0.002"/>
        <worldbody>
          <body name="v0" pos="0 0 0.4">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="0.1 0 0.4">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v2" pos="0 0.1 0.4">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v3" pos="0.1 0.1 0.4">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v4" pos="0 0.2 0.4">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v5" pos="0.1 0.2 0.4">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="patch_a" dim="2" body="v0 v1 v2 v3" element="0 1 2 1 3 2">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e4" poisson="0.2" thickness="0.01" elastic2d="bend" damping="0.01"/>
          </flex>
          <flex name="patch_b" dim="2" body="v2 v3 v4 v5" element="0 1 2 1 3 2">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e4" poisson="0.2" thickness="0.01" elastic2d="bend" damping="0.2"/>
          </flex>
        </deformable>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos_np = d.qpos.numpy()
    qvel_np = d.qvel.numpy()
    qpos_idx = np.arange(mjm.nq, dtype=np.float32)
    qvel_idx = np.arange(mjm.nv, dtype=np.float32)
    qpos_np[0] += 0.005 * np.sin(0.7 * qpos_idx + 0.2)
    qvel_np[0] = 0.1 * np.cos(0.5 * qvel_idx + 0.3)
    if nworld == 2:
      qpos_np[1] += 0.005 * np.cos(0.7 * qpos_idx + 0.4)
      qvel_np[1] = qvel_np[0] * 1.5 + 0.05
    d.qpos.assign(qpos_np)
    d.qvel.assign(qvel_np)
    mjd.qpos[:] = qpos_np[0]
    mjd.qvel[:] = qvel_np[0]

    d.efm_c.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    _assert_eq(d.efm_c.numpy()[0], mjd.efm_c, "efm_c")
    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

    # Verify eff_mul_m is symmetric on the shared-vertex flexes
    vec_a = np.sin(0.37 * np.arange(nworld * mjm.nv, dtype=np.float32) + 0.1).reshape(nworld, mjm.nv)
    vec_b = np.cos(0.53 * np.arange(nworld * mjm.nv, dtype=np.float32) + 0.2).reshape(nworld, mjm.nv)
    ma = wp.full((nworld, mjm.nv), wp.inf, dtype=float)
    mb = wp.full((nworld, mjm.nv), wp.inf, dtype=float)
    derivative.eff_mul_m(m, d, ma, wp.array(vec_a, dtype=float))
    derivative.eff_mul_m(m, d, mb, wp.array(vec_b, dtype=float))
    ma_np = ma.numpy()
    mb_np = mb.numpy()
    for w in range(nworld):
      _assert_eq(np.dot(vec_b[w], ma_np[w]), np.dot(vec_a[w], mb_np[w]), f"eff_mul_m_sym_world_{w}")

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_discrete_flex_nonconvex_bend_stencil(self, nworld):
    """Tests that CR1 bending on sharp (>90 deg) non-manifold creases stays PSD and matches C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete"/>
        <worldbody>
          <flexcomp name="crease" type="direct" radius="0.005" mass="0.1" point="0 0 0  0.1 0 0  0.05 0.08 0  0.05 0.06 0.06  0.05 0.05 0.03" element="0 1 2  1 0 3  0 4 1">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e4" poisson="0.2" damping="0.05" elastic2d="both" thickness="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=0.1,
      nworld=nworld,
    )
    m_start = int(mjm.flex_bendingadr[0] + mjm.flex_edgenum[0])
    m_tri = mjm.flex_bending[m_start:].reshape(int(mjm.flex_elemnum[0]), 6)
    traces = m_tri[:, 0] + m_tri[:, 3] + m_tri[:, 5]
    self.assertGreaterEqual(np.min(traces), 0.0)
    self.assertGreater(np.max(traces), 0.0)
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qvel_np = d.qvel.numpy()
      qvel_np[1] = qvel_np[0] * 1.5 + 0.05
      d.qvel.assign(qvel_np)
      mjd1.qpos[:] = d.qpos.numpy()[1]
      mjd1.qvel[:] = qvel_np[1]
      mjds.append(mjd1)

    d.efm_K_val.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)

    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)
    efm_K_val = d.efm_K_val.numpy()
    efm_c = d.efm_c.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      _assert_eq(efm_K_val[w], mjds[w].efm_K_val, f"efm_K_val_w{w}")
      _assert_eq(efm_c[w], mjds[w].efm_c, f"efm_c_w{w}")
      _assert_eq(qacc_smooth[w], mjds[w].qacc_smooth, f"qacc_smooth_w{w}")
    if nworld == 2:
      self.assertFalse(np.allclose(efm_c[0], efm_c[1]))

  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_discrete_flex_curved_shell_general_csr(self, nworld):
    """Tests curved-rest CR1 bending wrapping and general_csr assembly against C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="Newton" integrator="discrete" timestep="0.005" gravity="0 0 0"/>
        <worldbody>
          <body name="hinged" pos="0 0 0">
            <inertial pos="0 0 0" mass="0.2" diaginertia="1e-3 1e-3 1e-3"/>
            <joint type="hinge" axis="0 1 0"/>
            <flexcomp name="fold" type="direct" dim="2" radius="0.005" mass="0.1"
                      point="0 0 0  0.1 0 0  0.05 0.1 0  0.05 0.09945 0.01045"
                      element="0 1 2  1 0 3">
              <contact selfcollide="none" contype="0" conaffinity="0"/>
              <elasticity young="1e4" poisson="0.3" damping="0.05" elastic2d="bend" thickness="0.01"/>
              <pin id="0"/>
            </flexcomp>
          </body>
          <flexcomp name="box" type="direct" dim="2" radius="0.005" mass="0.2" pos="0.4 0 0"
                    point="0 0 0  0.1 0 0  0.1 0.1 0  0 0.1 0
                           0 0 0.1  0.1 0 0.1  0.1 0.1 0.1  0 0.1 0.1"
                    element="0 2 1  0 3 2  4 5 6  4 6 7
                             0 1 5  0 5 4  2 3 7  2 7 6
                             0 4 7  0 7 3  1 2 6  1 6 5">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e4" poisson="0.3" damping="0.05" elastic2d="both" thickness="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.02,
      qvel_noise=0.1,
      nworld=nworld,
    )
    self.assertTrue(m.efm_general_csr)
    # Push vertex 3 of the 174-deg fold across the +-pi branch cut in world 0
    qpos_np = d.qpos.numpy()
    qpos_np[0, 1 + 6 + 2] -= 0.025
    d.qpos.assign(qpos_np)

    mjds = [mjd]
    mjd.qpos[:] = qpos_np[0]
    mjd.qvel[:] = d.qvel.numpy()[0]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qvel_np = d.qvel.numpy()
      qvel_np[1] = qvel_np[0] * 1.4 + 0.03
      d.qvel.assign(qvel_np)
      mjd1.qpos[:] = qpos_np[1]
      mjd1.qvel[:] = qvel_np[1]
      mjds.append(mjd1)

    d.qfrc_spring.fill_(wp.inf)
    d.qfrc_damper.fill_(wp.inf)
    d.efm_K_val.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)

    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)
    qfrc_spring = d.qfrc_spring.numpy()
    qfrc_damper = d.qfrc_damper.numpy()
    efm_K_val = d.efm_K_val.numpy()
    efm_c = d.efm_c.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      _assert_eq(qfrc_spring[w], mjds[w].qfrc_spring, f"qfrc_spring_w{w}")
      _assert_eq(qfrc_damper[w], mjds[w].qfrc_damper, f"qfrc_damper_w{w}")
      _assert_eq(efm_K_val[w], mjds[w].efm_K_val, f"efm_K_val_w{w}")
      _assert_eq(efm_c[w], mjds[w].efm_c, f"efm_c_w{w}")
      _assert_eq(qacc_smooth[w], mjds[w].qacc_smooth, f"qacc_smooth_w{w}")
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_spring[0], qfrc_spring[1]))
      self.assertFalse(np.allclose(qfrc_damper[0], qfrc_damper[1]))
      self.assertFalse(np.allclose(efm_c[0], efm_c[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(
    elastic2d=["bend", "both"],
    nworld=[1, 2],
  )
  def test_discrete_flex_welded_and_rotated_vertex(self, elastic2d, nworld):
    """Tests discrete integrator flex stiffness and shift with rotated frames and welded vertex."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="Newton" timestep="0.002"/>
        <worldbody>
          <body name="turned" euler="90 35 20">
            <body name="v0" pos="0 0 0">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
            </body>
            <body name="v1" pos="0.1 0 0">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
            </body>
            <body name="v2" pos="0 0.1 0">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
            </body>
            <body name="carrier" pos="0.1 0.1 0">
              <inertial pos="0 0 0" mass="0.05" diaginertia="5e-5 5e-5 5e-5"/>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
              <body name="v3_welded" pos="0 0 0">
                <inertial pos="0 0 0" mass="0.05" diaginertia="5e-5 5e-5 5e-5"/>
              </body>
            </body>
          </body>
        </worldbody>
        <deformable>
          <flex name="patch" dim="2" body="v0 v1 v2 v3_welded" element="0 1 2 1 3 2">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e4" poisson="0.3" thickness="0.01"
                        elastic2d="{elastic2d}" damping="0.02"/>
          </flex>
        </deformable>
      </mujoco>
      """,
      overrides={
        "opt.disableflags": mjw.DisableBit.CONTACT | mjw.DisableBit.GRAVITY,
        "opt.run_qacc_smooth": True,
      },
      nworld=nworld,
    )

    mjm_ref, mjd_ref, _, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="Newton" timestep="0.002"/>
        <worldbody>
          <body name="v0" pos="0 0 0">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="0.1 0 0">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v2" pos="0 0.1 0">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v3" pos="0.1 0.1 0">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="patch" dim="2" body="v0 v1 v2 v3" element="0 1 2 1 3 2">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e4" poisson="0.3" thickness="0.01"
                        elastic2d="{elastic2d}" damping="0.02"/>
          </flex>
        </deformable>
      </mujoco>
      """,
      overrides={"opt.disableflags": mjw.DisableBit.CONTACT | mjw.DisableBit.GRAVITY},
    )

    rng = np.random.default_rng(42)
    mjds_ref = [mjd_ref]
    if nworld == 2:
      mjds_ref.append(mujoco.MjData(mjm_ref))

    qpos_worlds = []
    qvel_worlds = []
    for w in range(nworld):
      qpos_w = rng.uniform(-5e-3, 5e-3, size=mjm.nq).astype(np.float32)
      qvel_w = rng.uniform(-0.5, 0.5, size=mjm.nv).astype(np.float32)
      qpos_worlds.append(qpos_w)
      qvel_worlds.append(qvel_w)
      mjds_ref[w].qpos[:] = qpos_w
      mjds_ref[w].qvel[:] = qvel_w
      mujoco.mj_forward(mjm_ref, mjds_ref[w])

    d.qpos.assign(np.stack(qpos_worlds))
    d.qvel.assign(np.stack(qvel_worlds))
    for arr in (d.efm_c, d.qfrc_spring, d.qfrc_damper, d.qacc_smooth, d.qacc):
      arr.fill_(wp.inf)

    mjw.forward(m, d)

    for w in range(nworld):
      if d.efm_K_val.size > 0:
        _assert_eq(d.efm_K_val.numpy()[w], mjds_ref[w].efm_K_val, f"efm_K_val_w{w}")
      _assert_eq(d.efm_c.numpy()[w], mjds_ref[w].efm_c, f"efm_c_w{w}")
      _assert_eq(d.qfrc_spring.numpy()[w], mjds_ref[w].qfrc_spring, f"qfrc_spring_w{w}")
      _assert_eq(d.qfrc_damper.numpy()[w], mjds_ref[w].qfrc_damper, f"qfrc_damper_w{w}")
      _assert_eq(d.qacc_smooth.numpy()[w], mjds_ref[w].qacc_smooth, f"qacc_smooth_w{w}")
      _assert_eq(d.qacc.numpy()[w], mjds_ref[w].qacc, f"qacc_w{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_free_gyro_sensor_and_passive_contact(self, nworld):
    """Tests free gyro execution before sensor_acc and rne_postconstraint."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005"/>
        <worldbody>
          <body name="spinner" pos="0 0 1">
            <freejoint/>
            <geom type="box" size="0.1 0.2 0.3" mass="2.0" pos="0.05 -0.03 0.02"/>
            <site name="imu" pos="0.05 0.05 0.05"/>
          </body>
        </worldbody>
        <sensor>
          <accelerometer site="imu"/>
          <frameangacc objtype="body" objname="spinner"/>
        </sensor>
      </mujoco>
      """,
      qvel_noise=2.0,
      nworld=nworld,
    )
    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1] = qvel_np[0] * 1.5 + 0.1
      d.qvel = wp.array(qvel_np, dtype=float)

    d.qacc.fill_(wp.inf)
    d.cacc.fill_(wp.inf)
    d.sensordata.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)

    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    _assert_eq(d.cacc.numpy()[0], mjd.cacc.reshape(-1, 6), "cacc")
    _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, "sensordata")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_sleep(self, nworld):
    """Tests sleep filtering under discrete integrator."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.002" gravity="0 0 0">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 0.01"/>
          <body name="awake_b" pos="0 0 0.05">
            <joint type="slide" axis="0 0 1" stiffness="50" damping="2"/>
            <geom type="sphere" size="0.08" mass="1.0"/>
          </body>
          <body name="asleep_b" pos="0.5 0 0.5">
            <joint type="slide" axis="0 0 1" stiffness="50" damping="2"/>
            <geom type="sphere" size="0.05" mass="1.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Keep awake_b moving while asleep_b is stationary so C MuJoCo puts tree 1 to sleep naturally
    mjd.qvel[0] = -1.0
    for _ in range(mujoco.mjMINAWAKE + 1):
      mujoco.mj_step(mjm, mjd)
    self.assertEqual(int(mjd.tree_awake[1]), 0)

    # Inject a non-zero warmstart value on sleeping DOF 1 to verify it is zeroed
    mjd.qacc_warmstart[1] = 1e6
    d = mjw.put_data(mjm, mjd, nworld=nworld)
    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1, 0] = -1.5
      d.qvel = wp.array(qvel_np, dtype=float)

    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    mujoco.mj_fwdAcceleration(mjm, mjd)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    self.assertEqual(int(d.tree_awake.numpy()[0, 1]), 0)
    self.assertEqual(d.qacc_smooth.numpy()[0, 1], 0.0)
    self.assertEqual(d.qacc.numpy()[0, 1], 0.0)
    self.assertEqual(d.qfrc_constraint.numpy()[0, 1], 0.0)
    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_disabled_actuation_gravcomp(self, nworld):
    """Tests disabled actuation does not add gravcomp into qfrc_actuator for discrete integrator."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005">
          <flag actuation="disable"/>
        </option>
        <worldbody>
          <body gravcomp="1" pos="0 0 1">
            <joint name="j" type="slide" axis="0 0 1" stiffness="10" damping="2"/>
            <geom type="sphere" size="0.1" mass="1.0"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="j" gear="1"/>
        </actuator>
      </mujoco>
      """,
      qpos_noise=0.1,
      ctrl_noise=1.0,
      nworld=nworld,
    )
    if nworld == 2:
      qpos_np = d.qpos.numpy()
      qpos_np[1, 0] += 0.2
      d.qpos = wp.array(qpos_np, dtype=float)

    d.qfrc_actuator.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    _assert_eq(d.qfrc_actuator.numpy()[0], mjd.qfrc_actuator, "qfrc_actuator")
    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_passive_contact_eligibility(self, nworld):
    """Tests passive flex contact eligibility with disabled spring, 1D flex, and dynamic bodies."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.002">
          <flag spring="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <body pos="0 0 0.02">
            <freejoint/>
            <geom type="sphere" size="0.05" mass="1.0"/>
          </body>
          <flexcomp name="f" type="grid" count="2 2 1" spacing="0.1 0.1 0.1" pos="0 0 0.01" radius="0.02" mass="1.0" dim="2">
            <contact passive="true" selfcollide="none"/>
            <elasticity young="100" damping="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=0.5,
      nworld=nworld,
    )
    # Verify put_data preserves CPU contact classification (exclude == 4 -> PASSIVE)
    expected_types = np.where(
      mjd.contact.exclude[: mjd.ncon] == 4,
      int(types.ContactType.PASSIVE),
      int(types.ContactType.CONSTRAINT),
    )
    np.testing.assert_array_equal(d.contact.type.numpy()[: mjd.ncon], expected_types)

    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1] = qvel_np[0] * 1.5 - 0.2
      d.qvel = wp.array(qvel_np, dtype=float)

    d.qacc.fill_(wp.inf)
    d.nefc.fill_(-1)

    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)

    self.assertEqual(int(d.nefc.numpy()[0]), mjd.nefc)
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_direct_solve_with_motor(self, nworld):
    """Tests that eff_solve uses direct qH solve when actuators/tendons add no metric coupling."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" iterations="0" timestep="0.005"/>
        <worldbody>
          <body pos="0 0 1">
            <joint name="j" type="slide" axis="0 0 1" stiffness="10" damping="2"/>
            <geom type="sphere" size="0.1" mass="1.0"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="j" gear="1"/>
        </actuator>
      </mujoco>
      """,
      ctrl_noise=2.0,
      nworld=nworld,
    )
    if nworld == 2:
      ctrl_np = d.ctrl.numpy()
      ctrl_np[1, 0] += 5.0
      d.ctrl = wp.array(ctrl_np, dtype=float)

    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)

    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.product(
    case=[
      "muscle",
      "damper_disabled_servo",
      "tendon_actuator_damping",
      "tendon_dampingpoly",
      "saturated_servo_zero_iterations",
    ],
    nworld=[1, 2],
  )
  def test_discrete_coupling_eligibility(self, case, nworld):
    """Tests effective metric coupling eligibility and direct solve fallback."""
    actuator = ""
    flag = ""
    iterations = 100
    if case == "muscle":
      actuator = '<muscle tendon="t" lengthrange="0.2 0.6" force="10"/>'
    elif case == "damper_disabled_servo":
      actuator = '<position tendon="t" kp="1000"/>'
      flag = '<flag damper="disable"/>'
    elif case == "tendon_actuator_damping":
      actuator = '<general tendon="t" damping="10" gainprm="1"/>'
    elif case == "saturated_servo_zero_iterations":
      actuator = '<position tendon="t" kp="1000" forcerange="-1 1"/>'
      iterations = 0

    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" timestep="0.01" iterations="{iterations}" gravity="0 0 0">
          {flag}
        </option>
        <worldbody>
          <body>
            <joint name="j1" type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
          <body pos="1 0 0">
            <joint name="j2" type="slide" axis="1 0 0"/>
            <geom type="sphere" size="0.1" mass="2" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t">
            <joint joint="j1" coef="1"/>
            <joint joint="j2" coef="1"/>
          </fixed>
        </tendon>
        <actuator>
          {actuator}
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )
    if case == "tendon_dampingpoly":
      mjm.tendon_dampingpoly[:] = [[10.0, 0.0]]
      m = mjw.put_model(mjm)
    m.opt.run_qacc_smooth = True
    mjd.qpos[:] = [0.2, 0.2]
    mjd.qvel[:] = [0.1, 0.2]
    if mjm.nu:
      mjd.ctrl[:] = [0.5] if case == "muscle" else ([0.0] if case == "tendon_actuator_damping" else [0.1])
    if mjm.na:
      mjd.act[:] = [0.5]
    mujoco.mj_forward(mjm, mjd)

    d = mjw.put_data(mjm, mjd, nworld=nworld)
    if nworld == 2:
      qvel_np = d.qvel.numpy()
      qvel_np[1] = [0.25, 0.35]
      d.qvel = wp.array(qvel_np, dtype=float)
      if case == "saturated_servo_zero_iterations":
        ctrl_np = d.ctrl.numpy()
        ctrl_np[1] = [0.8]
        d.ctrl = wp.array(ctrl_np, dtype=float)

    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mjw.forward(m, d)

    _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
    _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc_smooth.numpy()[0], d.qacc_smooth.numpy()[1]))

  @parameterized.product(
    solver=(mujoco.mjtSolver.mjSOL_CG, mujoco.mjtSolver.mjSOL_NEWTON),
    nworld=(1, 2),
  )
  def test_flex_3d_snh_inversion_recovery(self, solver, nworld):
    """Tests that a 3D SNH tetrahedron recovers from inversion under discrete integration."""
    solver_attr = 'solver="CG"' if solver == mujoco.mjtSolver.mjSOL_CG else ""
    spec = mujoco.MjSpec.from_string(
      f"""
      <mujoco>
        <option gravity="0 0 0" integrator="discrete" {solver_attr} timestep="0.01" tolerance="1e-10"/>
        <worldbody>
          <flexcomp name="tet" type="direct" dim="3" mass="1"
                    point="0 0 0  1 0 0  0 1 0  0 0 1" element="0 1 2 3">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="1000" poisson=".3" damping=".03"/>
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

    # Invert apex v3 to z = -0.5 (qpos[2] = -1.5 -> J = -0.5) in world 0, z = -0.8 in world 1
    qpos = np.zeros((nworld, mjm.nq), dtype=np.float32)
    qpos[0, 2] = -1.5
    if nworld == 2:
      qpos[1, 2] = -1.8
    d.qpos.assign(qpos)
    d.qvel.zero_()

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    wp.capture_launch(capture.graph)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

    for _ in range(299):
      wp.capture_launch(capture.graph)

    qpos_final = d.qpos.numpy()
    for w in range(nworld):
      z_final = 1.0 + float(qpos_final[w, 2])
      self.assertGreater(z_final, 0.9)
      np.testing.assert_allclose(qpos_final[w], 0.0, atol=1e-3)

  @parameterized.product(
    case=((2, False), (3, False), (3, True)),
    nworld=(1, 2),
  )
  def test_flex_hessian_cache_lifetime(self, case, nworld):
    """Tests flex_hessian_valid, flexvert_hessian, and flexedge_hessian cache lifecycle."""
    dim, snh = case
    elem_str = "0 1 2" if dim == 2 else "0 1 2 3"
    elast_attr = 'thickness="0.05" elastic2d="stretch"' if dim == 2 else ""
    spec = mujoco.MjSpec.from_string(
      f"""
      <mujoco>
        <option integrator="discrete" timestep="0.005" gravity="0 0 0"/>
        <worldbody>
          <body name="v0"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="1 0 0"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v2" pos="0 1 0"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v3" pos="0 0 1"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="f" dim="{dim}" body="v0 v1 v2 v3"
                vertex="0 0 0  0 0 0  0 0 0  0 0 0" element="{elem_str}">
            <elasticity young="1000" poisson="0.3" damping="0.2" {elast_attr}/>
            <contact selfcollide="none"/>
          </flex>
          <flex name="cable" dim="1" body="v0 v1"
                vertex="0 0 0  0 0 0" element="0 1">
            <contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    if snh:
      spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    # Initially invalid before forward
    self.assertFalse(bool(np.any(d.flex_hessian_valid.numpy())))

    qpos = np.zeros((nworld, mjm.nq), dtype=np.float32)
    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qpos[0, 3] = 0.08
    qpos[0, 7] = 0.05
    qvel[0, 3] = 0.4
    qvel[0, 7] = -0.3
    if nworld == 2:
      qpos[1, 3] = 0.12
      qpos[1, 7] = -0.04
      qvel[1, 3] = -0.5
      qvel[1, 7] = 0.6

    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.flexvert_hessian.fill_(wp.inf)
    d.flexedge_hessian.fill_(wp.inf)

    mjw.forward(m, d)
    self.assertTrue(bool(np.all(d.flex_hessian_valid.numpy())))

    vert_hess_ref = d.flexvert_hessian.numpy().copy()
    edge_hess_ref = d.flexedge_hessian.numpy().copy()

    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    for w in range(nworld):
      mjds[w].qpos[:] = qpos[w]
      mjds[w].qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjds[w])
      _assert_eq(vert_hess_ref[w], mjds[w].flexvert_hessian, f"flexvert_hessian_w{w}")
      _assert_eq(edge_hess_ref[w], mjds[w].flexedge_hessian.reshape(-1, 3, 3), f"flexedge_hessian_w{w}")
      if dim == 2:
        # Unused vertex 3 in 2D flex has zero diagonal Hessian block
        np.testing.assert_allclose(vert_hess_ref[w, 3], 0.0, atol=1e-7)
      # 1D cable flex vertices and edge have zero Hessian blocks
      np.testing.assert_allclose(vert_hess_ref[w, 4:], 0.0, atol=1e-7)
      np.testing.assert_allclose(edge_hess_ref[w, -1], 0.0, atol=1e-7)

    if nworld == 2:
      self.assertFalse(np.allclose(vert_hess_ref[0], vert_hess_ref[1]))

    # Round-trip get_data_into and put_data preserves Hessian cache
    mjd_rt = mujoco.MjData(mjm)
    mjw.get_data_into(mjd_rt, mjm, d)
    self.assertTrue(bool(np.all(mjd_rt.flex_hessian_valid)))
    _assert_eq(mjd_rt.flexvert_hessian, vert_hess_ref[0], "get_data_into_flexvert_hessian")
    _assert_eq(mjd_rt.flexedge_hessian.reshape(-1, 3, 3), edge_hess_ref[0], "get_data_into_flexedge_hessian")
    d_rt = mjw.put_data(mjm, mjd_rt, nworld=nworld)
    self.assertTrue(bool(np.all(d_rt.flex_hessian_valid.numpy())))
    _assert_eq(d_rt.flexvert_hessian.numpy()[0], vert_hess_ref[0], "put_data_flexvert_hessian")
    _assert_eq(d_rt.flexedge_hessian.numpy()[0], edge_hess_ref[0], "put_data_flexedge_hessian")

    # Cache hit: scaling cached Hessian by 2.0 while flex_hessian_valid is True is reused
    d.flexvert_hessian.assign(2.0 * vert_hess_ref)
    d.flexedge_hessian.assign(2.0 * edge_hess_ref)
    mjw.passive(m, d)
    np.testing.assert_allclose(d.flexvert_hessian.numpy(), 2.0 * vert_hess_ref, atol=1e-6)
    if snh:
      for w in range(nworld):
        np.testing.assert_allclose(d.qfrc_damper.numpy()[w], 2.0 * mjds[w].qfrc_damper, atol=1e-3, rtol=1e-3)

    # mjw.flex invalidates cache, and subsequent forward rebuilds exact Hessian
    mjw.flex(m, d)
    self.assertFalse(bool(np.any(d.flex_hessian_valid.numpy())))
    mjw.forward(m, d)
    self.assertTrue(bool(np.all(d.flex_hessian_valid.numpy())))
    _assert_eq(d.flexvert_hessian.numpy(), vert_hess_ref, "rebuilt_flexvert_hessian")
    _assert_eq(d.flexedge_hessian.numpy(), edge_hess_ref, "rebuilt_flexedge_hessian")

    # Selective reset invalidates flex_hessian_valid only on reset world
    if nworld == 2:
      d.flexvert_hessian.assign(2.0 * vert_hess_ref)
      reset_mask = wp.array([True, False], dtype=bool)
      mjw.reset_data(m, d, reset=reset_mask)
      self.assertFalse(bool(np.any(d.flex_hessian_valid.numpy()[0])))
      self.assertTrue(bool(np.all(d.flex_hessian_valid.numpy()[1])))
      mjw.forward(m, d)
      self.assertTrue(bool(np.all(d.flex_hessian_valid.numpy())))
      # World 0 was reset to qpos=0 and rebuilt; world 1 was not reset
      self.assertFalse(np.allclose(d.flexvert_hessian.numpy()[0], vert_hess_ref[0]))
      _assert_eq(d.flexvert_hessian.numpy()[1], vert_hess_ref[1], "unreset_world1_flexvert_hessian")

    # Full reset clears flex_hessian_valid across all worlds
    mjw.reset_data(m, d)
    self.assertFalse(bool(np.any(d.flex_hessian_valid.numpy())))

    # Under EULER (for StVK), forward does not build the flex Hessian cache
    if not snh:
      m.opt.integrator = int(mjw.IntegratorType.EULER)
      mjw.forward(m, d)
      self.assertFalse(bool(np.any(d.flex_hessian_valid.numpy())))

  @parameterized.parameters(1, 2)
  def test_snh_stiffness_through_inversion(self, nworld):
    """Tests two-tetrahedron SNH stiffness matrix and damping across rank collapse and inversion."""
    young, poisson, damping, h = 1200.0, 0.3, 0.15, 0.01
    mu = young / (2.0 * (1.0 + poisson))
    la = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))

    spec = mujoco.MjSpec.from_string(
      f"""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="{h}" gravity="0 0 0"/>
        <worldbody>
          <body name="v0"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="1.2 0.1 -0.1"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v2" pos="-0.2 0.9 0.2"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v3" pos="0.3 0.2 1.1"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v4" pos="0.1 -0.3 -1.0"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="two_tet" dim="3" body="v0 v1 v2 v3 v4"
                vertex="0 0 0  0 0 0  0 0 0  0 0 0  0 0 0" element="0 1 2 3  0 2 1 4">
            <elasticity young="{young}" poisson="{poisson}" damping="{damping}"/>
            <contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    x0 = np.array([mjm.body_pos[mjm.flex_vertbodyid[v]].copy() for v in range(5)], dtype=np.float64)
    elems = mjm.flex_elem.reshape(2, 4)

    def build_ref_hessian(q, project_psd=True):
      pos = x0 + q.reshape(5, 3)
      H_total = np.zeros((15, 15), dtype=np.float64)
      for v_elem in elems:
        Dm = np.column_stack([x0[v_elem[v + 1]] - x0[v_elem[0]] for v in range(3)])
        Dm_inv = np.linalg.inv(Dm)
        vol0 = abs(np.linalg.det(Dm)) / 6.0
        grad_n = np.vstack([-np.sum(Dm_inv, axis=0, keepdims=True), Dm_inv])
        Ds = np.column_stack([pos[v_elem[v + 1]] - pos[v_elem[0]] for v in range(3)])
        F = Ds @ Dm_inv
        mu_v = vol0 * mu
        lambda_v = vol0 * (la + mu)
        cof = np.zeros(9, dtype=np.float64)
        H9 = np.zeros((9, 9), dtype=np.float64)
        for i in range(3):
          for a in range(3):
            for j in range(3):
              for b in range(3):
                for l in range(3):
                  for c in range(3):
                    eps_ijl = (i - j) * (j - l) * (l - i) // 2
                    eps_abc = (a - b) * (b - c) * (c - a) // 2
                    term = eps_ijl * eps_abc * F[l, c]
                    H9[3 * i + a, 3 * j + b] += term
                    cof[3 * i + a] += 0.5 * term * F[j, b]
        J = float(np.dot(F[0], cof[:3]))
        H9 = mu_v * np.eye(9) + lambda_v * np.outer(cof, cof) + (lambda_v * (J - 1.0) - mu_v) * H9
        if project_psd:
          evals, evecs = np.linalg.eigh(H9)
          H9 = (evecs * np.maximum(0.0, evals)) @ evecs.T
        for i in range(4):
          vi = v_elem[i]
          for j in range(4):
            vj = v_elem[j]
            for x in range(3):
              for y in range(3):
                H_total[3 * vi + x, 3 * vj + y] += grad_n[i] @ H9[3 * x : 3 * x + 3, 3 * y : 3 * y + 3] @ grad_n[j]
      return H_total

    def rot_x(a):
      c, s = np.cos(a), np.sin(a)
      return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    def rot_y(a):
      c, s = np.cos(a), np.sin(a)
      return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    def rot_z(a):
      c, s = np.cos(a), np.sin(a)
      return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    U = rot_z(0.5) @ rot_y(-0.3) @ rot_x(0.4)
    V = rot_x(-0.6) @ rot_z(0.2) @ rot_y(0.5)
    qvel = np.zeros((nworld, 15), dtype=np.float32)
    qvel[0] = np.linspace(-0.4, 0.5, 15, dtype=np.float32)
    if nworld == 2:
      qvel[1] = np.linspace(0.5, -0.35, 15, dtype=np.float32)

    rownnz = m.efm_K_rownnz.numpy()
    rowadr = m.efm_K_rowadr.numpy()
    colind = m.efm_K_colind.numpy()

    with wp.ScopedCapture() as capture:
      mjw.forward(m, d)

    for rank in (0, 1, 2, 3):
      for scale in (-1.0, -0.01, 0.0, 0.01, 1.05):
        if rank == 0 and scale != 1.05:
          continue
        sv0 = np.array([1.3, 1.15, 1.08], dtype=np.float64)
        for i in range(3 - rank, 3):
          sv0[i] *= scale
        F0 = U @ np.diag(sv0) @ V.T
        q0 = np.zeros(15, dtype=np.float64)
        for v in range(1, 5):
          q0[3 * v : 3 * v + 3] = (F0 - np.eye(3)) @ (x0[v] - x0[0])

        qpos_batch = np.zeros((nworld, 15), dtype=np.float32)
        qpos_batch[0] = q0.astype(np.float32)
        if nworld == 2:
          sv1 = sv0.copy()
          sv1[0] *= 0.94
          F1 = U @ np.diag(sv1) @ V.T
          q1 = np.zeros(15, dtype=np.float64)
          for v in range(1, 5):
            q1[3 * v : 3 * v + 3] = (F1 - np.eye(3)) @ (x0[v] - x0[0])
          qpos_batch[1] = q1.astype(np.float32)

        d.qpos.assign(qpos_batch)
        d.qvel.assign(qvel)
        for arr in (d.efm_K_val, d.efm_c, d.qfrc_damper):
          arr.fill_(wp.inf)
        wp.capture_launch(capture.graph)

        for w in range(nworld):
          K_dense = np.zeros((15, 15), dtype=np.float64)
          scale_k = h * h + h * damping
          k_val = d.efm_K_val.numpy()[w] / scale_k
          for r in range(15):
            for k in range(rownnz[r]):
              c = colind[rowadr[r] + k]
              K_dense[r, c] = k_val[rowadr[r] + k]
              if c < r:
                K_dense[c, r] = K_dense[r, c]

          H_ref = build_ref_hessian(qpos_batch[w].astype(np.float64), project_psd=True)
          np.testing.assert_allclose(K_dense, H_ref, atol=1e-3, rtol=2e-4)
          k_evals = np.linalg.eigvalsh(0.5 * (K_dense + K_dense.T))
          norm_K = float(np.max(np.abs(k_evals)))
          self.assertGreaterEqual(float(np.min(k_evals)), -1e-6 * max(norm_K, 1.0))
          np.testing.assert_allclose(d.efm_c.numpy()[w], -h * (H_ref @ qvel[w]), atol=1e-3, rtol=2e-4)
          np.testing.assert_allclose(d.qfrc_damper.numpy()[w], -damping * (H_ref @ qvel[w]), atol=1e-3, rtol=2e-4)
          self.assertLessEqual(float(np.dot(qvel[w], d.qfrc_damper.numpy()[w])), 1e-6)

          # When all singular values >= 1 (rank == 0), unprojected Hessian is SPD
          if rank == 0:
            H_unproj = build_ref_hessian(qpos_batch[w].astype(np.float64), project_psd=False)
            np.testing.assert_allclose(K_dense, H_unproj, atol=1e-3, rtol=2e-4)

        if nworld == 2 and rank < 3:
          self.assertFalse(np.allclose(d.efm_K_val.numpy()[0], d.efm_K_val.numpy()[1]))

  @parameterized.parameters(0.0, 0.3, 0.499)
  def test_snh_projection_spectral_reference(self, poisson):
    """Tests SNH PSD projection across spectral cases (repeated, negative, near-zero, zero SVs)."""
    young = 1200.0
    mu = young / (2.0 * (1.0 + poisson))
    la = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))

    spec = mujoco.MjSpec.from_string(
      f"""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.01" gravity="0 0 0"/>
        <worldbody>
          <body name="v0"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="1.2 0.1 -0.1"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v2" pos="-0.2 0.9 0.2"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v3" pos="0.3 0.2 1.1"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="tet" dim="3" body="v0 v1 v2 v3"
                vertex="0 0 0  0 0 0  0 0 0  0 0 0" element="0 1 2 3">
            <elasticity young="{young}" poisson="{poisson}" damping="0.1"/>
            <contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=1)

    x0 = np.array([mjm.body_pos[mjm.flex_vertbodyid[v]].copy() for v in range(4)], dtype=np.float64)
    v_elem = mjm.flex_elem[:4]
    Dm = np.column_stack([x0[v_elem[v + 1]] - x0[v_elem[0]] for v in range(3)])
    Dm_inv = np.linalg.inv(Dm)
    vol0 = abs(np.linalg.det(Dm)) / 6.0
    grad_n = np.vstack([-np.sum(Dm_inv, axis=0, keepdims=True), Dm_inv])

    def rot_x(a):
      c, s = np.cos(a), np.sin(a)
      return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    def rot_y(a):
      c, s = np.cos(a), np.sin(a)
      return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    def rot_z(a):
      c, s = np.cos(a), np.sin(a)
      return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    U = rot_z(0.5) @ rot_y(-0.3) @ rot_x(0.4)
    V = rot_x(-0.6) @ rot_z(0.2) @ rot_y(0.5)
    rownnz = m.efm_K_rownnz.numpy()
    rowadr = m.efm_K_rowadr.numpy()
    colind = m.efm_K_colind.numpy()

    spectral_cases = (
      (1.0, 1.0, 1.0),
      (1.02, 0.99, 1.01),
      (2.1, 1.4, 0.65),
      (1.4, 1.4, 0.7),
      (1.5, 0.8, 0.8),
      (-1.2, -1.2, 1.2),
      (1.3, 1.3, -0.6),
      (1.4, 0.75, -0.75),
      (1.3, 0.9, 1e-4),
      (1.3, 0.9, -1e-4),
      (1.3, 0.9, 0.0),
      (1.3, 0.0, 0.0),
      (0.0, 0.0, 0.0),
    )

    scale_k = 0.01 * 0.01 + 0.01 * 0.1
    with wp.ScopedCapture() as capture:
      mjw.forward(m, d)
    for sv in spectral_cases:
      F_target = U @ np.diag(sv) @ V.T
      q = np.zeros((1, 12), dtype=np.float32)
      for v in range(1, 4):
        q[0, 3 * v : 3 * v + 3] = ((F_target - np.eye(3)) @ (x0[v] - x0[0])).astype(np.float32)
      d.qpos.assign(q)
      d.qvel.zero_()
      d.efm_K_val.fill_(wp.inf)
      wp.capture_launch(capture.graph)

      K_dense = np.zeros((12, 12), dtype=np.float64)
      k_val = d.efm_K_val.numpy()[0] / scale_k
      for r in range(12):
        for k in range(rownnz[r]):
          c = colind[rowadr[r] + k]
          K_dense[r, c] = k_val[rowadr[r] + k]
          if c < r:
            K_dense[c, r] = K_dense[r, c]

      pos = x0 + q[0].astype(np.float64).reshape(4, 3)
      Ds = np.column_stack([pos[v_elem[v + 1]] - pos[v_elem[0]] for v in range(3)])
      F = Ds @ Dm_inv
      mu_v = vol0 * mu
      lambda_v = vol0 * (la + mu)
      cof = np.zeros(9, dtype=np.float64)
      H9 = np.zeros((9, 9), dtype=np.float64)
      for i in range(3):
        for a in range(3):
          for j in range(3):
            for b in range(3):
              for l in range(3):
                for c in range(3):
                  eps_ijl = (i - j) * (j - l) * (l - i) // 2
                  eps_abc = (a - b) * (b - c) * (c - a) // 2
                  term = eps_ijl * eps_abc * F[l, c]
                  H9[3 * i + a, 3 * j + b] += term
                  cof[3 * i + a] += 0.5 * term * F[j, b]
      J = float(np.dot(F[0], cof[:3]))
      H9 = mu_v * np.eye(9) + lambda_v * np.outer(cof, cof) + (lambda_v * (J - 1.0) - mu_v) * H9
      evals, evecs = np.linalg.eigh(H9)
      H9_proj = (evecs * np.maximum(0.0, evals)) @ evecs.T
      H_ref = np.zeros((12, 12), dtype=np.float64)
      for i in range(4):
        vi = v_elem[i]
        for j in range(4):
          vj = v_elem[j]
          for x in range(3):
            for y in range(3):
              H_ref[3 * vi + x, 3 * vj + y] = grad_n[i] @ H9_proj[3 * x : 3 * x + 3, 3 * y : 3 * y + 3] @ grad_n[j]

      np.testing.assert_allclose(K_dense, H_ref, atol=5e-1 if poisson > 0.49 else 5e-2, rtol=5e-4)
      k_evals = np.linalg.eigvalsh(0.5 * (K_dense + K_dense.T))
      norm_K = float(np.max(np.abs(k_evals)))
      self.assertGreaterEqual(float(np.min(k_evals)), -1e-6 * max(norm_K, 1.0))

      # Translation invariance: sum over all 4 vertices along each spatial axis must vanish
      norm_F = max(float(np.linalg.norm(K_dense)), 1.0)
      for axis in range(3):
        trans_sum = K_dense[:, axis::3].sum(axis=1)
        self.assertLessEqual(float(np.linalg.norm(trans_sum)) / norm_F, 1e-5)

  @parameterized.product(
    case=((2, False), (3, False), (3, True), ("mixed", True)),
    nworld=(1, 2),
  )
  def test_discrete_flex_stretch_rotated_and_welded_frames(self, case, nworld):
    """Tests 2D/3D StVK, 3D SNH, and mixed flex models with rotated frames and welded vertices."""
    dim_or_mixed, snh = case
    if dim_or_mixed == "mixed":
      spec = mujoco.MjSpec.from_string(
        """
        <mujoco>
          <option integrator="discrete" solver="CG" timestep="0.002" gravity="0 0 0"/>
          <worldbody>
            <body name="turned" euler="90 35 20">
              <body name="a0"><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
                <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
              </body>
              <body name="a1" pos="0.1 0 0"><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
                <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
              </body>
              <body name="a2" pos="0 0.1 0"><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
                <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
              </body>
              <body name="b0" pos="0.3 0 0"><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
                <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
              </body>
              <body name="b1" pos="0.4 0 0"><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
                <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
              </body>
              <body name="b2" pos="0.3 0.1 0"><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
                <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
              </body>
              <body name="b3_carrier" pos="0.3 0 0.1"><inertial pos="0 0 0" mass="0.05" diaginertia="5e-5 5e-5 5e-5"/>
                <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
                <body name="b3_welded"><inertial pos="0 0 0" mass="0.05" diaginertia="5e-5 5e-5 5e-5"/></body>
              </body>
            </body>
          </worldbody>
          <deformable>
            <flex name="tri2d" dim="2" body="a0 a1 a2" element="0 1 2">
              <contact selfcollide="none" contype="0" conaffinity="0"/>
              <elasticity young="2e3" poisson="0.3" thickness="0.01" elastic2d="stretch" damping="0.05"/>
            </flex>
            <flex name="tet3d" dim="3" body="b0 b1 b2 b3_welded" element="0 1 2 3">
              <contact selfcollide="none" contype="0" conaffinity="0"/>
              <elasticity young="2e3" poisson="0.3" damping="0.05"/>
            </flex>
          </deformable>
        </mujoco>
        """
      )
      spec.flexes[1].elastic3d = 1
    else:
      dim = int(dim_or_mixed)
      elem_str = "0 1 2  1 3 2" if dim == 2 else "0 1 2 3"
      elast_attr = 'thickness="0.01" elastic2d="stretch"' if dim == 2 else ""
      v3_pos = "0.1 0.1 0" if dim == 2 else "0 0 0.1"
      spec = mujoco.MjSpec.from_string(
        f"""
        <mujoco>
          <option integrator="discrete" timestep="0.002" gravity="0 0 0"/>
          <worldbody>
            <body name="turned" euler="90 35 20">
              <body name="v0"><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
                <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
              </body>
              <body name="v1" pos="0.1 0 0"><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
                <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
              </body>
              <body name="v2" pos="0 0.1 0"><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
                <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
              </body>
              <body name="carrier" pos="{v3_pos}"><inertial pos="0 0 0" mass="0.05" diaginertia="5e-5 5e-5 5e-5"/>
                <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
                <body name="v3_welded"><inertial pos="0 0 0" mass="0.05" diaginertia="5e-5 5e-5 5e-5"/></body>
              </body>
            </body>
          </worldbody>
          <deformable>
            <flex name="f" dim="{dim}" body="v0 v1 v2 v3_welded" element="{elem_str}">
              <contact selfcollide="none" contype="0" conaffinity="0"/>
              <elasticity young="2e3" poisson="0.3" damping="0.05" {elast_attr}/>
            </flex>
          </deformable>
        </mujoco>
        """
      )
      if snh:
        spec.flexes[0].elastic3d = 1

    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    m.opt.run_qacc_smooth = True
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    self.assertTrue(np.all(m.flex_simple.numpy()))
    self.assertFalse(m.has_non_simple_flex)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)
    xpos0 = mjd.flexvert_xpos.copy()

    qpos = np.zeros((nworld, mjm.nq), dtype=np.float32)
    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qvel[0] = np.linspace(-0.3, 0.25, mjm.nv, dtype=np.float32)
    if nworld == 2:
      qvel[1] = np.linspace(0.28, -0.22, mjm.nv, dtype=np.float32)
    F_worlds = (np.diag([1.06, 1.04, 1.05]), np.diag([1.03, 1.07, 1.04]))
    for w in range(nworld):
      F_w = F_worlds[w]
      for v in range(mjm.nflexvert):
        bid = mjm.body_weldid[mjm.flex_vertbodyid[v]]
        da = mjm.body_dofadr[bid]
        rot = mjd.xmat[bid].reshape(3, 3)
        dx_world = (F_w - np.eye(3)) @ xpos0[v]
        qpos[w, da : da + 3] = (rot.T @ dx_world).astype(np.float32)

    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    for arr in (
      d.flexvert_hessian,
      d.flexedge_hessian,
      d.efm_K_val,
      d.efm_c,
      d.qfrc_spring,
      d.qfrc_damper,
      d.qacc_smooth,
      d.qacc,
    ):
      arr.fill_(wp.inf)

    mjw.forward(m, d)

    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    for w in range(nworld):
      mjds[w].qpos[:] = qpos[w]
      mjds[w].qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjds[w])
      _assert_eq(d.flexvert_hessian.numpy()[w], mjds[w].flexvert_hessian, f"flexvert_hessian_w{w}")
      _assert_eq(d.flexedge_hessian.numpy()[w], mjds[w].flexedge_hessian.reshape(-1, 3, 3), f"flexedge_hessian_w{w}")
      _assert_eq(d.efm_K_val.numpy()[w], mjds[w].efm_K_val, f"efm_K_val_w{w}")
      _assert_eq(d.efm_c.numpy()[w], mjds[w].efm_c, f"efm_c_w{w}")
      _assert_eq(d.qfrc_spring.numpy()[w], mjds[w].qfrc_spring, f"qfrc_spring_w{w}")
      _assert_eq(d.qfrc_damper.numpy()[w], mjds[w].qfrc_damper, f"qfrc_damper_w{w}")
      _assert_eq(d.qacc_smooth.numpy()[w], mjds[w].qacc_smooth, f"qacc_smooth_w{w}")
      _assert_eq(d.qacc.numpy()[w], mjds[w].qacc, f"qacc_w{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(
    case=("hinge", "ball", "free", "reordered_slides", "moving_ancestor"),
    solver=("CG", "Newton"),
    nworld=(1, 2),
  )
  def test_discrete_flex_articulated_attachments(self, case, solver, nworld):
    """Tests non-simple flex attachments (flex_simple == False) with 3D SNH and 2D bend."""
    inertia = '<inertial pos="0 0 0" mass="0.2" diaginertia="0.01 0.02 0.03"/>'
    slides = '<joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>'
    if case == "hinge":
      v3_xml = f'<body name="v3" pos="0 0 0.2">{inertia}<joint type="hinge" axis="0 1 0"/></body>'
    elif case == "ball":
      v3_xml = f'<body name="v3" pos="0 0 0.2">{inertia}<joint type="ball"/></body>'
    elif case == "free":
      v3_xml = f'<body name="v3" pos="0 0 0.2">{inertia}<freejoint/></body>'
    elif case == "reordered_slides":
      v3_xml = (
        f'<body name="v3" pos="0 0 0.2">{inertia}'
        '<joint type="slide" axis="0 1 0"/><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/></body>'
      )
    elif case == "moving_ancestor":
      v3_xml = (
        f'<body name="carrier" pos="0 0 0.1">{inertia}<joint type="hinge" axis="1 0 0"/>'
        f'<body name="v3" pos="0 0 0.1">{inertia}{slides}</body></body>'
      )

    spec = mujoco.MjSpec.from_string(
      f"""
      <mujoco>
        <option integrator="discrete" solver="{solver}" timestep="0.002" gravity="0 0 0"/>
        <worldbody>
          <body name="v0">{inertia}{slides}</body>
          <body name="v1" pos="0.2 0 0">{inertia}{slides}</body>
          <body name="v2" pos="0 0.2 0">{inertia}{slides}</body>
          {v3_xml}
        </worldbody>
        <deformable>
          <flex name="tet" dim="3" body="v0 v1 v2 v3"
                vertex="0 0 0  0 0 0  0 0 0  0.03 -0.02 0.04" element="0 1 2 3">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="500" poisson="0.3" damping="0.05"/>
          </flex>
          <flex name="patch" dim="2" body="v0 v1 v2 v3"
                vertex="0 0 0  0 0 0  0 0 0  0.03 -0.02 0.04" element="0 1 2  1 3 2">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="500" poisson="0.3" thickness="0.01" elastic2d="both" damping="0.05"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    m.opt.run_qacc_smooth = True
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    self.assertFalse(bool(m.flex_simple.numpy()[0]))
    self.assertFalse(bool(m.flex_simple.numpy()[1]))
    self.assertTrue(m.has_non_simple_flex)
    self.assertEqual(m.efm_general_csr, solver == "Newton")

    qpos = np.zeros((nworld, mjm.nq), dtype=np.float32)
    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qvel[0] = np.linspace(-0.2, 0.18, mjm.nv, dtype=np.float32)
    if nworld == 2:
      qvel[1] = np.linspace(0.19, -0.17, mjm.nv, dtype=np.float32)
    for w in range(nworld):
      q_w = mjm.qpos0.copy()
      dq_w = np.zeros(mjm.nv, dtype=np.float64)
      scale_w = 1.0 if w == 0 else 1.4
      # Expand v0 (-z), v1 (+x), v2 (+y) so the 3D SNH element is strictly dilated (SPD Hessian)
      dq_w[2] = -0.025 * scale_w
      dq_w[3] = 0.02 * scale_w
      dq_w[7] = 0.02 * scale_w
      dq_w[9:] = 0.002 * scale_w
      mujoco.mj_integratePos(mjm, q_w, dq_w, 1.0)
      qpos[w] = q_w.astype(np.float32)

    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    for arr in (d.qfrc_spring, d.qfrc_damper, d.efm_c, d.efm_K_val, d.qacc_smooth, d.qacc):
      arr.fill_(wp.inf)
    mjw.forward(m, d)

    qfrc_spring = d.qfrc_spring.numpy()
    qfrc_damper = d.qfrc_damper.numpy()
    efm_c = d.efm_c.numpy()
    efm_K_rownnz = m.efm_K_rownnz.numpy()
    efm_K_colind = m.efm_K_colind.numpy()
    efm_K_val = d.efm_K_val.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()

    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    for w in range(nworld):
      mjds[w].qpos[:] = qpos[w]
      mjds[w].qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjds[w])
      if solver == "Newton":
        np.testing.assert_array_equal(efm_K_rownnz, mjds[w].efm_K_rownnz)
        np.testing.assert_array_equal(efm_K_colind, mjds[w].efm_K_colind)
        _assert_eq(efm_K_val[w], mjds[w].efm_K_val, f"efm_K_val_{case}_w{w}")
      _assert_eq(qfrc_spring[w], mjds[w].qfrc_spring, f"qfrc_spring_{case}_w{w}")
      _assert_eq(qfrc_damper[w], mjds[w].qfrc_damper, f"qfrc_damper_{case}_w{w}")
      _assert_eq(efm_c[w], mjds[w].efm_c, f"efm_c_{case}_w{w}")
      _assert_eq(qacc_smooth[w], mjds[w].qacc_smooth, f"qacc_smooth_{case}_w{w}")
      _assert_eq(qacc[w], mjds[w].qacc, f"qacc_{case}_w{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(nworld=(1, 2), iterations=(0, 1))
  def test_eff_solve_pcg_overflow(self, nworld, iterations):
    """Verifies eff_solve sets OverflowType.ITERATIONS only when PCG runs and does not converge."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" integrator="discrete" solver="CG" tolerance="1e-10"/>
        <worldbody>
          <flexcomp name="cloth" count="3 3 1" spacing="0.05 0.05 1" radius="0.005" mass="0.09">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="5000" thickness="0.005" elastic2d="both" damping="0.1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.01,
      nworld=nworld,
      overrides={"opt.iterations": iterations},
    )
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)

    qfrc = np.zeros((nworld, m.nv), dtype=np.float32)
    qfrc[0] = np.linspace(-1.0, 1.0, m.nv, dtype=np.float32)
    d.qacc_smooth.fill_(wp.inf)
    d.overflow.zero_()

    derivative.eff_solve(m, d, d.qacc_smooth, qfrc=wp.array(qfrc, dtype=float))

    overflow = d.overflow.numpy()
    if iterations == 0:
      self.assertEqual(int(overflow[0]), 0)
    else:
      self.assertTrue(bool(int(overflow[0]) & int(types.OverflowType.ITERATIONS)))
    if nworld == 2:
      self.assertEqual(int(overflow[1]), 0)

  @parameterized.parameters(1, 2)
  def test_eff_mul_m_passive_flex_disabled_spring_damper(self, nworld):
    """Tests that eff_mul_m ignores passive flex contact when SPRING and DAMPER are disabled."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.01"/>
          <flexcomp name="f0" count="2 2 1" spacing="0.06 0.06 0.06" pos="0 0 0.005" radius="0.015" mass="0.4">
            <contact passive="true" selfcollide="none"/>
            <elasticity young="1000" damping="0.05"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qvel = d.qvel.numpy()
    qfrc = d.qfrc_applied.numpy()
    qvel[0] = -0.2
    qfrc[0, 0] = 1.0
    mjds = [mjd]
    mjd.qvel[:] = qvel[0]
    mjd.qfrc_applied[:] = qfrc[0]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qvel[1] = -0.4
      qfrc[1, 0] = 3.0
      mjd1.qvel[:] = qvel[1]
      mjd1.qfrc_applied[:] = qfrc[1]
      mjds.append(mjd1)
    d.qvel.assign(qvel)
    d.qfrc_applied.assign(qfrc)

    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)
    efm_con = derivative.build_efm_contact(m, d)
    self.assertGreater(int(efm_con[4].numpy().max()), 0)
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SPRING | mujoco.mjtDisableBit.mjDSBL_DAMPER
    m.opt.disableflags = int(mjm.opt.disableflags)
    mjw.forward(m, d)

    res_wp = wp.full_like(d.qacc_smooth, wp.inf)
    derivative.eff_mul_m(m, d, res_wp, d.qacc_smooth, efm_con=efm_con)
    res_np = res_wp.numpy()
    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      expected = np.zeros(mjm.nv)
      mujoco.mj_mulM(mjm, mjds[w], expected, mjds[w].qacc_smooth)
      _assert_eq(res_np[w], expected, f"eff_mul_m_disabled_spring_damper_w{w}")
    if nworld == 2:
      self.assertFalse(np.allclose(res_np[0], res_np[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_free_gyro_skips_stiff_flex_tree_only(self, nworld):
    """Tests that discrete free-body gyro skips stiff-flex trees while running on uncoupled ones."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005" gravity="0 0 0"/>
        <worldbody>
          <body name="free_coupled" pos="0 0 0.5">
            <freejoint/>
            <geom type="box" size="0.1 0.15 0.2" mass="1.5" contype="0" conaffinity="0"/>
          </body>
          <body name="free_uncoupled" pos="1 0 0.5">
            <freejoint/>
            <geom type="box" size="0.1 0.2 0.3" mass="2.0" contype="0" conaffinity="0"/>
          </body>
          <body name="v0" pos="0.2 0 0.5">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="0.2 0.2 0.5">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="patch" dim="2" body="free_coupled v0 v1"
                vertex="0 0 0  0 0 0  0 0 0" element="0 1 2">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="500" poisson="0.3" thickness="0.01" elastic2d="stretch" damping="0.05"/>
          </flex>
        </deformable>
      </mujoco>
      """,
      qvel_noise=2.0,
      nworld=nworld,
    )
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qvel = d.qvel.numpy()
      qvel[1] = qvel[0] * 1.4 - 0.3
      d.qvel.assign(qvel)
      mjd1.qpos[:] = d.qpos.numpy()[1]
      mjd1.qvel[:] = qvel[1]
      mjds.append(mjd1)

    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      _assert_eq(qacc_smooth[w], mjds[w].qacc_smooth, f"qacc_smooth_w{w}")
      _assert_eq(qacc[w], mjds[w].qacc, f"qacc_w{w}")
    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters(1, 2)
  def test_discrete_flex_interp_welded_node_assemblable(self, nworld):
    """Tests that interpolated flex nodes welded to articulated bodies use matrix-free CG."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" gravity="0 0 0"/>
        <worldbody>
          <body name="arm">
            <joint axis="0 1 0"/>
            <geom size="0.05" mass="1" contype="0" conaffinity="0"/>
            <body name="weld_child"/>
          </body>
          <flexcomp name="cube" dim="3" dof="trilinear" count="2 2 2" spacing="0.1 0.1 0.1"
                    radius="0.01" mass="0.8">
            <pin id="0"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1000" damping="0.05"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.05,
      qvel_noise=0.5,
      overrides={"flex_nodebodyid": np.array([2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int32)},
      nworld=nworld,
    )
    self.assertFalse(m.flex_interp_assemblable)
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      qpos[1, 0] += 0.2
      qvel[1] = qvel[0] * 1.3 - 0.1
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = qvel[1]
      mjds.append(mjd1)

    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    m.opt.run_qacc_smooth = True
    mjw.forward(m, d)

    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      _assert_eq(qacc_smooth[w], mjds[w].qacc_smooth, f"qacc_smooth_w{w}")
      _assert_eq(qacc[w], mjds[w].qacc, f"qacc_w{w}")
    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

    m.opt.solver = int(types.SolverType.NEWTON)
    with self.assertRaisesRegex(
      ValueError,
      "discrete integrator: switching solver to 'Newton' with articulated flex attachments requires re-running put_model",
    ):
      mjw.forward(m, d)

  @parameterized.parameters(
    mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    mujoco.mjtIntegrator.mjINT_DISCRETE,
  )
  def test_tendon_actfrcrange_saturation(self, integrator):
    """Tests skipping implicit actuator derivatives under tendon_actfrcrange saturation."""
    ctrls = (0.1, -1.4, 1.0)
    nworld = len(ctrls)
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size="0.05" mass="1"/>
            <site name="s1"/>
          </body>
          <site name="s0" pos="0 0 0.3"/>
        </worldbody>
        <tendon>
          <spatial name="ten" actuatorfrclimited="true" actuatorfrcrange="-19 0">
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
        </tendon>
        <actuator>
          <general tendon="ten" biastype="affine" gainprm="3" biasprm="0 -3 -3"/>
          <general tendon="ten" biastype="affine" gainprm="5" biasprm="0 -5 -5"/>
          <general tendon="ten" biastype="affine" gainprm="7" biasprm="0 -7 -7"/>
          <general tendon="ten" biastype="affine" gainprm="11" biasprm="0 -11 -11"/>
          <general tendon="ten" biastype="affine" gainprm="13" biasprm="0 -13 -13"/>
          <general tendon="ten" biastype="affine" gainprm="17" biasprm="0 -17 -17"/>
        </actuator>
      </mujoco>
      """,
      overrides={"opt.integrator": integrator, "opt.run_qacc_smooth": True},
      nworld=nworld,
    )

    d.ctrl.assign(np.repeat(np.array(ctrls, dtype=np.float32)[:, None], mjm.nu, axis=1))

    if integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST:
      out_smooth_vel = wp.zeros((nworld, m.nC), dtype=float)
      forward.fwd_position(m, d, factorize=False)
      forward.fwd_velocity(m, d)
      forward.fwd_actuation(m, d)
      mjw.deriv_smooth_vel(m, d, out_smooth_vel)
      actuator_force = d.actuator_force.numpy()
      smooth_vel = out_smooth_vel.numpy()
      for w, ctrl in enumerate(ctrls):
        mjd = mujoco.MjData(mjm)
        mjd.ctrl[:] = ctrl
        mujoco.mj_step(mjm, mjd)
        _assert_eq(actuator_force[w], mjd.actuator_force, f"actuator_force_w{w}")
        mj_out = mjd.M - mjm.opt.timestep * mjd.qDeriv
        _assert_eq(smooth_vel[w], mj_out, f"M - dt * qDeriv_w{w}")
    else:
      for arr in (d.qacc_smooth, d.qacc, d.efm_as):
        arr.fill_(wp.inf)
      mjw.forward(m, d)
      actuator_force = d.actuator_force.numpy()
      qacc_smooth = d.qacc_smooth.numpy()
      qacc = d.qacc.numpy()
      efm_as = d.efm_as.numpy()
      for w, ctrl in enumerate(ctrls):
        mjd = mujoco.MjData(mjm)
        mjd.ctrl[:] = ctrl
        mujoco.mj_forward(mjm, mjd)
        _assert_eq(actuator_force[w], mjd.actuator_force, f"actuator_force_w{w}")
        _assert_eq(qacc_smooth[w], mjd.qacc_smooth, f"qacc_smooth_w{w}")
        _assert_eq(qacc[w], mjd.qacc, f"qacc_w{w}")
        if ctrl == 0.1:
          self.assertTrue(np.all(efm_as[w] > 0.0))
        else:
          np.testing.assert_allclose(efm_as[w], 0.0, atol=0.0)

  @parameterized.parameters(1, 2)
  def test_eff_twist_solve_long_rod_and_ktheta(self, nworld):
    """Tests exact O(nedge) _eff_twist_solve on >64 edges and twist-twist Hessian vs FD."""
    # 1. 70-edge circular rod (> old ROD_MAX_EDGES=64): eff_prec inverts eff_mul_m on twist chain
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005" gravity="0 0 0"/>
        <worldbody>
          <flexcomp name="long_rod" type="grid" count="71 1 1" spacing="0.02 0.02 0.02"
                    radius="0.006" dim="1" mass="0.35">
            <pin id="0 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5e6" poisson="0.3" damping="0.02"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertEqual(m.nflexrodedge, 70)
    mjw.forward(m, d)

    twist_dofs = [mjm.jnt_dofadr[j] for j in m.flex_rodedge_jnt.numpy() if j >= 0]
    self.assertLen(twist_dofs, 69)

    rng = np.random.default_rng(7)
    x_np = np.zeros((nworld, mjm.nv), dtype=np.float32)
    x_np[:, twist_dofs] = rng.uniform(-1.0, 1.0, size=(nworld, len(twist_dofs))).astype(np.float32)
    x_wp = wp.array(x_np, dtype=float)
    rhs_wp = wp.zeros_like(x_wp)
    sol_wp = wp.zeros_like(x_wp)

    derivative.eff_mul_m(m, d, rhs_wp, x_wp)
    derivative.eff_prec(m, d, sol_wp, rhs_wp)
    sol_np = sol_wp.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(sol_np[w, twist_dofs], x_np[w, twist_dofs], rtol=1e-4, atol=1e-5)

    # 2. Curved box ribbon at rest: twist-twist block of eff_mul_m matches FD of -qfrc_spring
    h = 0.005
    mjm_box, _, m_box, d_box = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="{h}" gravity="0 0 0"/>
        <worldbody>
          <flexcomp name="arc" type="direct" dim="1" radius="0.005" mass="0.1"
                    point="0 0 0  0.08 0 0  0.15 0.04 0  0.20 0.11 0  0.22 0.19 0"
                    element="0 1  1 2  2 3  3 4">
            <pin id="0 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="2e6" damping="0.0" section="box" sectionsize="0.02 0.006"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )
    mjw.forward(m_box, d_box)
    plastic_rest = d_box.plastic.numpy().copy()
    tw_dofs = [mjm_box.jnt_dofadr[j] for j in m_box.flex_rodedge_jnt.numpy() if j >= 0]
    self.assertLen(tw_dofs, 3)

    eps = 1e-4
    for col in tw_dofs:
      e_vec = np.zeros((1, mjm_box.nv), dtype=np.float32)
      e_vec[0, col] = 1.0
      mv_wp = wp.zeros((1, mjm_box.nv), dtype=float)
      derivative.eff_mul_m(m_box, d_box, mv_wp, wp.array(e_vec, dtype=float))
      # Subtract inertia M[col, col] and divide by h^2 to isolate twist stiffness row
      M_diag = mjm_box.dof_armature[col] + mjm_box.body_inertia[mjm_box.dof_bodyid[col], 0]
      # Read exact M diagonal from d_box.M
      m_adr = m_box.M_rowadr.numpy()[col] + m_box.M_rownnz.numpy()[col] - 1
      M_diag = d_box.M.numpy()[0, m_adr]
      K_col = mv_wp.numpy()[0, tw_dofs].copy()
      K_col[tw_dofs.index(col)] -= M_diag
      K_col /= h * h

      q_plus = mjm_box.qpos0.copy()
      q_minus = mjm_box.qpos0.copy()
      jnt = mjm_box.dof_jntid[col]
      q_plus[mjm_box.jnt_qposadr[jnt]] += eps
      q_minus[mjm_box.jnt_qposadr[jnt]] -= eps

      d_box.qpos.assign(q_plus[None].astype(np.float32))
      d_box.plastic.assign(plastic_rest)
      mjw.fwd_position(m_box, d_box)
      mjw.fwd_velocity(m_box, d_box)
      f_plus = d_box.qfrc_spring.numpy()[0, tw_dofs].copy()

      d_box.qpos.assign(q_minus[None].astype(np.float32))
      d_box.plastic.assign(plastic_rest)
      mjw.fwd_position(m_box, d_box)
      mjw.fwd_velocity(m_box, d_box)
      f_minus = d_box.qfrc_spring.numpy()[0, tw_dofs].copy()

      fd_col = -(f_plus - f_minus) / (2.0 * eps)
      np.testing.assert_allclose(K_col, fd_col, rtol=2e-3, atol=1e-3)

  @parameterized.product(
    cone=[mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC],
    jacobian=[mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE],
  )
  def test_eff_prec_fold_tw_diag_parity(self, cone, jacobian):
    """tw_diag folds contact/efc rows without double-counting tendon or actuator diagonals."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.002"/>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="strip" type="grid" count="5 1 1" spacing="0.08 0.08 0.08" pos="0 0 0.012"
                    radius="0.006" dim="1" mass="0.1">
            <pin id="0 1"/>
            <edge equality="true" solref="0.005 1"/>
            <contact selfcollide="none"/>
            <elasticity young="2e6" damping="0.02" section="box" sectionsize="0.02 0.006"/>
          </flexcomp>
          <flexcomp name="air_rod" type="grid" count="4 1 1" spacing="0.08 0.08 0.08" pos="0 0.3 0.5"
                    radius="0.008" dim="1" mass="0.08">
            <pin id="0 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e6" damping="0.01"/>
          </flexcomp>
        </worldbody>
        <tendon>
          <fixed name="tw_ten" stiffness="30" damping="1.5">
            <joint joint="air_rod_twist" coef="1"/>
          </fixed>
        </tendon>
        <actuator>
          <position joint="air_rod_twist" kp="25" kv="1.2"/>
        </actuator>
      </mujoco>
      """,
      overrides={"opt.cone": cone, "opt.jacobian": jacobian},
    )
    jnt_strip_tw = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "strip_twist")
    jnt_air_tw = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "air_rod_twist")
    dof_strip_tw = mjm.jnt_dofadr[jnt_strip_tw]
    dof_air_tw = mjm.jnt_dofadr[jnt_air_tw]

    qpos = d.qpos.numpy().copy()
    qpos[0, mjm.jnt_qposadr[jnt_strip_tw]] = 0.45
    qpos[0, mjm.jnt_qposadr[jnt_air_tw]] = 0.2
    d.qpos.assign(qpos)
    mjd.qpos[:] = qpos[0]

    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)

    tw_diag = wp.zeros((1, mjm.nv), dtype=float)
    derivative.eff_prec_fold(m, d, tw_diag=tw_diag)
    tw_np = tw_diag.numpy()[0]

    # Contacting tilted box ribbon edge gets positive efc diagonal in tw_diag
    self.assertGreater(tw_np[dof_strip_tw], 0.0)
    # Contact-free air_rod_twist has tendon + actuator in qH, so tw_diag must remain 0
    self.assertEqual(tw_np[dof_air_tw], 0.0)
    scale = max(1.0, float(np.abs(mjd.qacc).max()))
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, atol=2e-3 * scale, rtol=2e-2)

  @parameterized.parameters(1, 2)
  def test_eff_chol_1d_rod_exact(self, nworld):
    """Tests sparse 3x3-blocked reverse Cholesky preconditioner and exact fast path on 1D rods."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005"/>
        <worldbody>
          <body name="crank" pos="0 0 0.5">
            <joint name="drive" axis="0 1 0" damping="0.2"/>
            <geom size="0.03" mass="0.2"/>
          </body>
          <flexcomp name="rod" type="grid" count="8 1 1" spacing="0.06 0.06 0.06" pos="0 0.2 0.5"
                    radius="0.008" dim="1" mass="0.16">
            <pin id="0 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="2e6" poisson="0.3" damping="0.02" section="box" sectionsize="0.015 0.008"/>
          </flexcomp>
          <flexcomp name="ring" type="circle" count="10 1 1" spacing="0.12 0.12 0.05" pos="0 -0.2 0.5"
                    radius="0.008" dim="1" mass="0.2">
            <pin id="0 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e6" damping="0.015"/>
          </flexcomp>
        </worldbody>
        <actuator>
          <position joint="drive" kp="20" kv="2"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertTrue(m.efm_chol_active)
    self.assertTrue(m.efm_prec_exact)
    self.assertFalse(m.efm_all_covered_or_twist)

    rng = np.random.default_rng(42)
    qvel_np = rng.uniform(-0.5, 0.5, size=(nworld, mjm.nv)).astype(np.float32)
    ctrl_np = rng.uniform(-0.3, 0.3, size=(nworld, mjm.nu)).astype(np.float32)
    d.qvel.assign(qvel_np)
    d.ctrl.assign(ctrl_np)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mjw.forward(m, d)

    # Verify eff_prec is an exact inverse of eff_mul_m on all DOFs (rigid + flex + twist)
    x_np = rng.uniform(-1.0, 1.0, size=(nworld, mjm.nv)).astype(np.float32)
    x_wp = wp.array(x_np, dtype=float)
    rhs_wp = wp.zeros_like(x_wp)
    sol_wp = wp.zeros_like(x_wp)
    derivative.eff_mul_m(m, d, rhs_wp, x_wp)
    derivative.eff_prec(m, d, sol_wp, rhs_wp)
    np.testing.assert_allclose(sol_wp.numpy(), x_np, rtol=1e-4, atol=1e-5)

    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qvel[:] = qvel_np[w]
      mjd_w.ctrl[:] = ctrl_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      _assert_eq(qacc_smooth[w], mjd_w.qacc_smooth, f"qacc_smooth_w{w}")
      _assert_eq(qacc[w], mjd_w.qacc, f"qacc_w{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(qacc_smooth[0], qacc_smooth[1]))
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters(1, 2)
  def test_eff_chol_1d_rod_ring_only(self, nworld):
    """Tests 3*nefmdof == nv fast path on a closed 1D rod ring without twist joints."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005"/>
        <worldbody>
          <flexcomp name="ring" type="circle" count="8 1 1" spacing="0.1 0.1 0.05" pos="0 0 0.5"
                    radius="0.008" dim="1" mass="0.2">
            <pin id="0 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e6" damping="0.015"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertTrue(m.efm_chol_active)
    self.assertTrue(m.efm_prec_exact)
    self.assertTrue(m.efm_all_covered_or_twist)
    self.assertEqual(3 * m.nefmdof, m.nv)
    self.assertEqual(m.nflexrodedge, 0)

    rng = np.random.default_rng(43)
    qvel_np = rng.uniform(-0.5, 0.5, size=(nworld, mjm.nv)).astype(np.float32)
    d.qvel.assign(qvel_np)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mjw.forward(m, d)

    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      _assert_eq(qacc_smooth[w], mjd_w.qacc_smooth, f"qacc_smooth_w{w}")
      _assert_eq(qacc[w], mjd_w.qacc, f"qacc_w{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(qacc_smooth[0], qacc_smooth[1]))
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.product(nworld=(1, 2), disable_spring=(False, True))
  def test_eff_chol_1d_rod_twist_only(self, nworld, disable_spring):
    """Tests efm_all_covered_or_twist path on a pure open 1D rod with twist."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005"/>
        <worldbody>
          <flexcomp name="rod" type="grid" count="6 1 1" spacing="0.06 0.06 0.06" pos="0 0 0.5"
                    radius="0.008" dim="1" mass="0.15">
            <pin id="0 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="2e6" poisson="0.3" section="box" sectionsize="0.015 0.008"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.disableflags": mujoco.mjtDisableBit.mjDSBL_SPRING} if disable_spring else {},
      nworld=nworld,
    )
    self.assertTrue(m.efm_chol_active)
    self.assertTrue(m.efm_prec_exact)
    self.assertTrue(m.efm_all_covered_or_twist)
    self.assertGreater(m.nflexrodedge, 0)

    rng = np.random.default_rng(44)
    qvel_np = rng.uniform(-0.5, 0.5, size=(nworld, mjm.nv)).astype(np.float32)
    qfrc_np = rng.uniform(-0.2, 0.2, size=(nworld, mjm.nv)).astype(np.float32)
    d.qvel.assign(qvel_np)
    d.qfrc_applied.assign(qfrc_np)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mjw.forward(m, d)

    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qvel[:] = qvel_np[w]
      mjd_w.qfrc_applied[:] = qfrc_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      _assert_eq(qacc_smooth[w], mjd_w.qacc_smooth, f"qacc_smooth_w{w}")
      _assert_eq(qacc[w], mjd_w.qacc, f"qacc_w{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(qacc_smooth[0], qacc_smooth[1]))
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters(1, 2)
  def test_eff_chol_1d_rod_articulated_child(self, nworld):
    """Tests PCG fallback (efm_prec_exact == False) on a 1D rod vertex with an articulated child."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005"/>
        <worldbody>
          <body name="v0" pos="0 0.1 0.5">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
            <geom size="0.02" mass="0.2" contype="0" conaffinity="0"/>
            <body name="pendulum" pos="0 0 -0.1">
              <joint axis="0 1 0" damping="0.05"/>
              <geom size="0.02" mass="0.2" contype="0" conaffinity="0"/>
            </body>
          </body>
          <body name="v1" pos="0 0 0.5">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
            <geom size="0.02" mass="0.2" contype="0" conaffinity="0"/>
          </body>
          <body name="v2" pos="0.1 0 0.5">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
            <geom size="0.02" mass="0.2" contype="0" conaffinity="0"/>
          </body>
          <body name="v3" pos="0.1 0.1 0.5">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
            <geom size="0.02" mass="0.2" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="zrod" dim="1" radius="0.01" body="v0 v1 v2 v3" element="0 1 1 2 2 3">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e6" poisson="0.25" damping="0.02"/>
          </flex>
        </deformable>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertTrue(m.efm_chol_active)
    self.assertFalse(m.efm_prec_exact)
    self.assertFalse(m.efm_all_covered_or_twist)

    rng = np.random.default_rng(45)
    qvel_np = rng.uniform(-0.5, 0.5, size=(nworld, mjm.nv)).astype(np.float32)
    qfrc_np = rng.uniform(-0.3, 0.3, size=(nworld, mjm.nv)).astype(np.float32)
    d.qvel.assign(qvel_np)
    d.qfrc_applied.assign(qfrc_np)
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mjw.forward(m, d)

    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qvel[:] = qvel_np[w]
      mjd_w.qfrc_applied[:] = qfrc_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      _assert_eq(qacc_smooth[w], mjd_w.qacc_smooth, f"qacc_smooth_w{w}")
      _assert_eq(qacc[w], mjd_w.qacc, f"qacc_w{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(qacc_smooth[0], qacc_smooth[1]))
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters(mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtIntegrator.mjINT_DISCRETE)
  def test_pid_and_multi_input_deriv(self, integrator):
    """Tests <pid>, per-input ctrlrange clamping, and ctrladr indexing in derivatives."""
    derivs = {}
    for disableflags in (0, mjw.DisableBit.CLAMPCTRL):
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <worldbody>
            <body>
              <joint name="j0"/>
              <geom size="0.1"/>
              <body pos="0.2 0 0">
                <joint name="j1"/>
                <geom size="0.1"/>
                <body pos="0.2 0 0">
                  <joint name="j2"/>
                  <geom size="0.1"/>
                </body>
              </body>
            </body>
          </worldbody>
          <actuator>
            <dcmotor joint="j0" motorconst="2" resistance="1" controller="10 0 6 0 0 15"
                     input="pos vel ff" ctrlrange="-1 1"/>
            <pid joint="j1" input="pos vel ff" kp="15" kv="3" ki="4" slewmax="2"
                 posrange="-0.8 0.8" velrange="-0.5 0.5" ffrange="-0.5 0.5" forcerange="-1 20"/>
            <general joint="j2" gaintype="affine" gainprm="0 -2 -3" biastype="affine" biasprm="0 -5 -1"
                     ctrllimited="true" ctrlrange="-0.5 0.5"/>
          </actuator>
          <keyframe>
            <key qpos="0.1 -0.2 0.15" qvel="0.3 -0.4 0.2" act="0.05 0.02"
                 ctrl="0.2 10.0 10.0 1.2 -3.0 2.0 5.0"/>
          </keyframe>
        </mujoco>
        """,
        keyframe=0,
        overrides={"opt.integrator": integrator, "opt.disableflags": disableflags, "opt.run_qacc_smooth": True},
      )

      d.actuator_force.fill_(wp.inf)
      mjw.fwd_actuation(m, d)
      _assert_eq(d.actuator_force.numpy()[0], mjd.actuator_force, "actuator_force")

      if integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST:
        qH = wp.full((1, m.nC), wp.inf, dtype=float)
        mjw.deriv_smooth_vel(m, d, qH)
        mujoco.mj_step(mjm, mjd)
        qH_np = qH.numpy()[0]
        _assert_eq(qH_np, mjd.M - mjm.opt.timestep * mjd.qDeriv[mjm.mapD2M], "M - dt * qDeriv")
        diag_m = mjm.M_rowadr + mjm.M_rownnz - 1
        derivs[disableflags] = (mjd.M[diag_m] - qH_np[diag_m]) / mjm.opt.timestep
      else:
        for arr in (d.qacc_smooth, d.qacc, d.efm_as):
          arr.fill_(wp.inf)
        mjw.forward(m, d)
        efm_as_np = d.efm_as.numpy()[0]
        c_efm_as = np.zeros(mjm.nactuator)
        c_efm_as[mjd.efm_aid[: mjd.nefmA]] = mjd.efm_as[: mjd.nefmA]
        _assert_eq(efm_as_np, c_efm_as, "efm_as")
        _assert_eq(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, "qacc_smooth")
        _assert_eq(d.qacc.numpy()[0], mjd.qacc, "qacc")
        derivs[disableflags] = efm_as_np

    # All 3 DOFs have non-zero clamped derivatives and change when CLAMPCTRL is disabled
    self.assertTrue(np.all(np.abs(derivs[0]) > 1e-4))
    self.assertTrue(np.all(np.abs(derivs[0] - derivs[mjw.DisableBit.CLAMPCTRL]) > 1e-4))

    if integrator == mujoco.mjtIntegrator.mjINT_DISCRETE:
      _, mjd_passive, m_passive, d_passive = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete"/>
          <worldbody>
            <body>
              <joint name="j0" type="slide" axis="1 0 0"/>
              <joint name="j1" type="slide" axis="0 1 0"/>
              <geom size="0.1"/>
            </body>
          </worldbody>
          <tendon>
            <fixed name="t0">
              <joint joint="j0" coef="1.5"/>
              <joint joint="j1" coef="-2.0"/>
            </fixed>
          </tendon>
          <actuator>
            <dcmotor tendon="t0" motorconst="4" resistance="0.5" input="none"/>
          </actuator>
          <keyframe>
            <key qpos="0.1 -0.2" qvel="0.5 -0.4"/>
          </keyframe>
        </mujoco>
        """,
        keyframe=0,
      )
      self.assertEqual(m_passive.nu, 0)
      self.assertTrue(m_passive.has_efm_actuator)
      for arr in (d_passive.efm_as, d_passive.qacc_smooth):
        arr.fill_(wp.inf)
      m_passive.opt.run_qacc_smooth = True
      mjw.forward(m_passive, d_passive)
      _assert_eq(d_passive.efm_as.numpy()[0], mjd_passive.efm_as, "passive_efm_as")
      _assert_eq(d_passive.qacc_smooth.numpy()[0], mjd_passive.qacc_smooth, "passive_qacc_smooth")

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    nworld=(1, 2),
  )
  def test_discrete_newton_articulated_rod_and_simple_flex(self, jacobian, nworld):
    """Tests articulated 1D twisting rod + simple 2D flex under discrete Newton and CG fallback."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="Newton" iterations="300" tolerance="1e-10" ls_tolerance="1e-6"/>
        <worldbody>
          <geom type="plane" size="2 2 0.05"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.1 0.1 0.1" pos="-0.4 0 0.2"
                    dim="2" radius="0.01" mass="0.4">
            <pin id="0"/>
            <contact selfcollide="none"/>
            <elasticity young="2e4" poisson="0.3" thickness="0.005" elastic2d="both" damping="0.02"/>
          </flexcomp>
          <body name="arm" pos="0 0 0.25">
            <joint type="ball" damping="0.1"/>
            <geom size="0.03" mass="0.3"/>
            <body name="mount" pos="0.08 0 0">
              <geom size="0.02" mass="0.1"/>
              <flexcomp name="cable" type="grid" count="5 1 1" spacing="0.06 0.06 0.06"
                        pos="0.02 0.01 -0.24" dim="1" radius="0.02" mass="0.5">
                <pin id="0 1"/>
                <edge equality="true"/>
                <contact selfcollide="none"/>
                <elasticity young="2e4" poisson="0.3" shear="8e3" damping="0.03"/>
              </flexcomp>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.jacobian": jacobian, "opt.run_qacc_smooth": True},
      nworld=nworld,
    )
    self.assertTrue(bool(m.flex_simple.numpy()[0]))
    self.assertFalse(bool(m.flex_simple.numpy()[1]))
    self.assertTrue(m.has_non_simple_flex)
    self.assertTrue(m.efm_general_csr)
    self.assertGreater(m.nefmK, 0)

    # deterministic per-DOF, per-world perturbations
    k = np.arange(mjm.nv)
    qpos_np = np.tile(mjm.qpos0.astype(np.float32), (nworld, 1))
    qvel_np = np.stack([0.3 * np.sin(1.7 * k + 0.9 * w + 0.3) for w in range(nworld)]).astype(np.float32)
    for w in range(nworld):
      q_w = mjm.qpos0.copy()
      dq_w = 0.02 * np.sin(2.3 * k + 1.1 * w + 0.7) * (1.0 + 0.5 * w)
      mujoco.mj_integratePos(mjm, q_w, dq_w, 1.0)
      qpos_np[w] = q_w.astype(np.float32)

    d.qpos.assign(qpos_np)
    d.qvel.assign(qvel_np)
    d.qacc_warmstart.zero_()
    for arr in (d.efm_K_val, d.qacc_smooth, d.qacc):
      arr.fill_(wp.inf)
    mjw.forward(m, d)

    efm_K_rownnz = m.efm_K_rownnz.numpy()
    efm_K_colind = m.efm_K_colind.numpy()
    efm_K_val = d.efm_K_val.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()
    nefc = d.nefc.numpy()

    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos_np[w]
      mjd_w.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      self.assertGreater(nefc[w], 0)
      np.testing.assert_array_equal(efm_K_rownnz, mjd_w.efm_K_rownnz)
      np.testing.assert_array_equal(efm_K_colind, mjd_w.efm_K_colind)
      _assert_eq(efm_K_val[w], mjd_w.efm_K_val, f"efm_K_val_w{w}")
      _assert_eq(qacc_smooth[w], mjd_w.qacc_smooth, f"qacc_smooth_w{w}")
      _assert_eq(qacc[w], mjd_w.qacc, f"qacc_w{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

    # Switching a Newton-built model to CG reuses the general CSR without double-counting.
    m.opt.solver = types.SolverType.CG
    d.qacc_warmstart.zero_()
    d.qacc_smooth.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    qacc_smooth_cg = d.qacc_smooth.numpy()
    qacc_cg = d.qacc.numpy()
    mjm_cg = copy.copy(mjm)
    mjm_cg.opt.solver = mujoco.mjtSolver.mjSOL_CG
    for w in range(nworld):
      mjd_cg = mujoco.MjData(mjm_cg)
      mjd_cg.qpos[:] = qpos_np[w]
      mjd_cg.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm_cg, mjd_cg)
      _assert_eq(qacc_smooth_cg[w], mjd_cg.qacc_smooth, f"qacc_smooth_cg_fallback_w{w}")
      np.testing.assert_allclose(qacc_cg[w], mjd_cg.qacc, err_msg=f"mismatch: qacc_cg_fallback_w{w}", atol=1e-2, rtol=1e-2)

    # Switching a CG-built non-simple flex model to Newton without put_model raises ValueError.
    if nworld == 1 and jacobian == mujoco.mjtJacobian.mjJAC_DENSE:
      m_cg_init = mjw.put_model(mjm_cg)
      m_cg_init.opt.solver = types.SolverType.NEWTON
      with self.assertRaisesRegex(ValueError, "re-running put_model"):
        forward.check_discrete(m_cg_init)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.1.1.dev0") or not hasattr(mujoco.MjModel, "nflexcagevert"),
    "Requires MuJoCo >= 4.1.1",
  )
  @parameterized.product(
    solver=(mujoco.mjtSolver.mjSOL_CG, mujoco.mjtSolver.mjSOL_NEWTON),
    nworld=(1, 2),
  )
  def test_discrete_newton_articulated_interp_and_free_gyro(self, solver, nworld):
    """Tests trilinear volume/shell flexes on hinged/welded bodies plus decoupled free gyro."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" iterations="300" tolerance="1e-10" ls_tolerance="1e-6"/>
        <worldbody>
          <geom type="plane" size="2 2 0.05"/>
          <body name="finger_l" pos="-0.15 0 0.25">
            <joint axis="0 1 0" damping="0.1"/>
            <geom size="0.03" mass="0.3"/>
            <body name="pad_mount" pos="0.04 0 -0.05">
              <geom size="0.02" mass="0.1"/>
              <flexcomp name="vol_pad" type="grid" count="2 2 2" spacing="0.08 0.08 0.08"
                        pos="0 0 -0.14" dim="3" dof="trilinear" radius="0.015" mass="0.4">
                <pin id="2 3 6 7"/>
                <contact selfcollide="none"/>
                <elasticity young="3e4" poisson="0.3" damping="0.03"/>
              </flexcomp>
            </body>
          </body>
          <body name="finger_r" pos="0.25 0 0.25">
            <joint axis="0 1 0" damping="0.1"/>
            <geom size="0.03" mass="0.3"/>
            <body name="shell_mount" pos="-0.04 0 -0.05">
              <geom size="0.02" mass="0.1"/>
              <flexcomp name="shell_pad" type="box" count="3 3 3" cellcount="1 1 1"
                        spacing="0.04 0.04 0.04" pos="0 0 -0.1" dim="2" dof="trilinear"
                        radius="0.01" mass="0.3">
                <pin id="0 1"/>
                <contact selfcollide="none"/>
                <elasticity young="2e4" poisson="0.3" thickness="0.005" elastic2d="both" damping="0.02"/>
              </flexcomp>
            </body>
          </body>
          <body name="spinner" pos="0 0.6 0.8">
            <freejoint/>
            <geom type="box" size="0.05 0.08 0.12" mass="0.5"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver, "opt.run_qacc_smooth": True},
      nworld=nworld,
    )
    self.assertFalse(m.flex_interp_assemblable)
    self.assertEqual(m.efm_general_csr, solver == mujoco.mjtSolver.mjSOL_NEWTON)
    if solver == mujoco.mjtSolver.mjSOL_CG:
      self.assertEqual(m.nefmK, 0)
    else:
      self.assertGreater(m.nefmK, 0)

    # deterministic per-DOF, per-world perturbations
    k = np.arange(mjm.nv)
    qpos_np = np.tile(mjm.qpos0.astype(np.float32), (nworld, 1))
    qvel_np = np.stack([0.4 * np.sin(1.3 * k + 0.7 * w + 0.5) for w in range(nworld)]).astype(np.float32)
    # Give the decoupled free body fast off-axis spin to exercise discrete free gyro.
    qvel_np[:, -3:] = np.array([3.5, -2.8, 4.1], dtype=np.float32)
    if nworld == 2:
      qvel_np[1, -3:] = np.array([-4.0, 3.1, -2.5], dtype=np.float32)
    for w in range(nworld):
      q_w = mjm.qpos0.copy()
      dq_w = 0.015 * np.sin(2.1 * k + 1.3 * w + 0.2) * (1.0 + 0.4 * w)
      dq_w[-6:] = 0.0
      mujoco.mj_integratePos(mjm, q_w, dq_w, 1.0)
      qpos_np[w] = q_w.astype(np.float32)

    d.qpos.assign(qpos_np)
    d.qvel.assign(qvel_np)
    d.qacc_warmstart.zero_()
    for arr in (d.efm_c, d.efm_K_val, d.qacc_smooth, d.qacc):
      arr.fill_(wp.inf)
    mjw.forward(m, d)

    efm_c = d.efm_c.numpy()
    efm_K_rownnz = m.efm_K_rownnz.numpy()
    efm_K_colind = m.efm_K_colind.numpy()
    efm_K_val = d.efm_K_val.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qacc = d.qacc.numpy()

    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos_np[w]
      mjd_w.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      if solver == mujoco.mjtSolver.mjSOL_NEWTON:
        np.testing.assert_array_equal(efm_K_rownnz, mjd_w.efm_K_rownnz)
        np.testing.assert_array_equal(efm_K_colind, mjd_w.efm_K_colind)
        _assert_eq(efm_K_val[w], mjd_w.efm_K_val, f"efm_K_val_interp_w{w}")
        _assert_eq(qacc[w], mjd_w.qacc, f"qacc_interp_w{w}")
      else:
        np.testing.assert_allclose(qacc[w], mjd_w.qacc, err_msg=f"mismatch: qacc_interp_w{w}", atol=1e-2, rtol=1e-2)
      _assert_eq(efm_c[w], mjd_w.efm_c, f"efm_c_interp_w{w}")
      _assert_eq(qacc_smooth[w], mjd_w.qacc_smooth, f"qacc_smooth_interp_w{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(
    nworld=[1, 2],
    jacobian=[mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE],
  )
  def test_eff_prec_fold_tree_blk_exact_and_symmetric(self, nworld, jacobian):
    """Uncovered tree blocks exactly invert M_t + S_t + J_t^T D J_t with sleep and fallback."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005" density="1.2" viscosity="0.05">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" condim="6"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="-0.6 0 0.4"
                    radius="0.005" dim="2" mass="0.09">
            <pin id="0"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5000" poisson="0.3" thickness="0.005" elastic2d="both" damping="0.01"/>
          </flexcomp>
          <body name="ball_contact" pos="0 0 0.045">
            <freejoint/>
            <geom size="0.05" mass="0.2" condim="6" friction="0.8 0.05 0.02" solref="0.004 1"/>
          </body>
          <body name="arm_root" pos="0.3 0 0.09">
            <joint name="h0" axis="0 1 0" stiffness="15" damping="0.4"/>
            <geom size="0.04" mass="0.15"/>
            <body name="arm_tip" pos="0.1 0 -0.05">
              <joint name="h1" axis="1 0 0" stiffness="12" damping="0.3"/>
              <geom size="0.045" mass="0.12" condim="6" solref="0.005 1"/>
            </body>
          </body>
          <body name="ball_air" pos="0 0.5 0.8">
            <freejoint/>
            <geom size="0.05" mass="0.2" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="arm_ten" stiffness="40" damping="1.5">
            <joint joint="h0" coef="1.2"/>
            <joint joint="h1" coef="-0.8"/>
          </fixed>
        </tendon>
        <actuator>
          <position tendon="arm_ten" kp="30" kv="1.0"/>
        </actuator>
      </mujoco>
      """,
      overrides={"opt.jacobian": jacobian},
      nworld=nworld,
    )
    self.assertGreater(m.nefmdof, 0)
    self.assertEqual(m.nefm_tree_blk, 3)
    self.assertGreater(m.nefm_tree_val, m.nefm_tree_blk)

    bid_ball = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "ball_contact")
    bid_arm = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "arm_root")
    bid_air = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "ball_air")
    t_ball = int(mjm.body_treeid[bid_ball])
    t_arm = int(mjm.body_treeid[bid_arm])
    t_air = int(mjm.body_treeid[bid_air])
    g_ball, n_ball = int(mjm.tree_dofadr[t_ball]), int(mjm.tree_dofnum[t_ball])
    g_arm, n_arm = int(mjm.tree_dofadr[t_arm]), int(mjm.tree_dofnum[t_arm])
    g_air, n_air = int(mjm.tree_dofadr[t_air]), int(mjm.tree_dofnum[t_air])
    self.assertGreater(g_ball, 0)
    self.assertGreater(g_arm, g_ball)

    k = np.arange(mjm.nv)
    qpos_np = np.tile(mjm.qpos0.astype(np.float32), (nworld, 1))
    qvel_np = np.stack([0.3 * np.sin(1.1 * k + 0.8 * w + 0.2) for w in range(nworld)]).astype(np.float32)
    ctrl_np = np.array([[0.15], [-0.25]][:nworld], dtype=np.float32)
    if nworld == 2:
      qpos_np[1, int(mjm.jnt_qposadr[mjm.body_jntadr[bid_ball]]) + 2] -= 0.004
      qpos_np[1, int(mjm.jnt_qposadr[mjm.body_jntadr[bid_arm]])] += 0.12
    d.qpos.assign(qpos_np)
    d.qvel.assign(qvel_np)
    d.ctrl.assign(ctrl_np)
    mjw.forward(m, d)

    tw_diag = wp.full((nworld, mjm.nv), wp.inf, dtype=float)
    blk_val = wp.full((nworld, m.nefm_tree_val), wp.inf, dtype=float)
    blk_act = wp.full((nworld, m.nefm_tree_blk), True, dtype=bool)
    derivative.eff_prec_fold(m, d, tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act)

    act_np = blk_act.numpy()
    tree_ids_np = list(m.efm_tree_id.numpy())
    bi_ball = tree_ids_np.index(t_ball)
    bi_arm = tree_ids_np.index(t_arm)
    bi_air = tree_ids_np.index(t_air)
    for w in range(nworld):
      self.assertTrue(act_np[w, bi_ball])
      self.assertTrue(act_np[w, bi_arm])
      self.assertFalse(act_np[w, bi_air])

    # Build exact principal blocks via eff_mul_m and J^T D J for each touched tree.
    nefc_np = d.nefc.numpy()
    efc_d_np = d.efc.D.numpy()
    if m.is_sparse:
      j_nnz = d.efc.J_rownnz.numpy()
      j_adr = d.efc.J_rowadr.numpy()
      j_col = d.efc.J_colind.numpy()
      j_val = d.efc.J.numpy()
    else:
      j_dense = d.efc.J.numpy()

    def _apply_prec(rhs_np):
      rhs_wp = wp.array(rhs_np.astype(np.float32), dtype=float)
      out_wp = wp.full((nworld, mjm.nv), wp.nan, dtype=float)
      derivative.eff_prec(m, d, out_wp, rhs_wp, tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act)
      return out_wp.numpy()

    for g0, bn in ((g_ball, n_ball), (g_arm, n_arm)):
      h_blk = np.zeros((nworld, bn, bn), dtype=np.float64)
      for c in range(bn):
        e_np = np.zeros((nworld, mjm.nv), dtype=np.float32)
        e_np[:, g0 + c] = 1.0
        col_wp = wp.zeros((nworld, mjm.nv), dtype=float)
        derivative.eff_mul_m(m, d, col_wp, wp.array(e_np, dtype=float))
        h_blk[:, :, c] = col_wp.numpy()[:, g0 : g0 + bn]
      for w in range(nworld):
        nf = int(min(nefc_np[w], efc_d_np.shape[1]))
        for r in range(nf):
          dv = float(efc_d_np[w, r])
          if dv <= 0.0:
            continue
          if m.is_sparse:
            adr = int(j_adr[w, r])
            nnz = int(j_nnz[w, r])
            cols = j_col[w, 0, adr : adr + nnz]
            vals = j_val[w, 0, adr : adr + nnz]
            mask = (cols >= g0) & (cols < g0 + bn)
            if np.any(mask):
              jr = np.zeros(bn, dtype=np.float64)
              jr[cols[mask] - g0] = vals[mask]
              h_blk[w] += dv * np.outer(jr, jr)
          else:
            jr = j_dense[w, r, g0 : g0 + bn].astype(np.float64)
            h_blk[w] += dv * np.outer(jr, jr)

      rhs_np = np.zeros((nworld, mjm.nv), dtype=np.float32)
      for w in range(nworld):
        rhs_np[w, g0 : g0 + bn] = np.cos(0.9 * np.arange(bn) + 1.1 * w + 0.3)
      sol_np = _apply_prec(rhs_np)
      for w in range(nworld):
        ref = np.linalg.solve(h_blk[w], rhs_np[w, g0 : g0 + bn].astype(np.float64))
        scale = max(1.0, float(np.abs(ref).max()))
        np.testing.assert_allclose(sol_np[w, g0 : g0 + bn], ref, rtol=2e-4, atol=2e-4 * scale)

    # Untouched airborne body falls back to qHLD solve, and symmetry / in-place aliasing hold.
    u_np = np.stack([np.sin(0.7 * k + 0.5 * w + 0.1) for w in range(nworld)]).astype(np.float32)
    v_np = np.stack([np.cos(1.3 * k - 0.4 * w + 0.6) for w in range(nworld)]).astype(np.float32)
    pu_np = _apply_prec(u_np)
    pv_np = _apply_prec(v_np)

    base_wp = wp.full((nworld, mjm.nv), wp.nan, dtype=float)
    derivative.eff_prec(m, d, base_wp, wp.array(u_np, dtype=float), tw_diag=tw_diag)
    base_np = base_wp.numpy()
    np.testing.assert_allclose(pu_np[:, g_air : g_air + n_air], base_np[:, g_air : g_air + n_air], rtol=1e-5, atol=1e-5)

    for w in range(nworld):
      uv = float(np.dot(u_np[w], pv_np[w]))
      vu = float(np.dot(v_np[w], pu_np[w]))
      self.assertAlmostEqual(uv, vu, delta=1e-4 * max(1.0, abs(uv), abs(vu)))
      self.assertGreater(float(np.dot(u_np[w], pu_np[w])), 0.0)

    inplace_wp = wp.array(u_np.copy(), dtype=float)
    derivative.eff_prec(m, d, inplace_wp, inplace_wp, tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act)
    np.testing.assert_allclose(inplace_wp.numpy(), pu_np, rtol=1e-6, atol=1e-6)

    if nworld == 2:
      self.assertFalse(np.allclose(pu_np[0], pu_np[1]))

    # Sleeping tree is marked inactive under EnableBit.SLEEP and zeroed in eff_prec
    # (for nworld == 2, sleep t_ball only in world 1 to verify per-world divergence).
    opt_sleep = dataclasses.replace(m.opt, enableflags=int(m.opt.enableflags) | int(types.EnableBit.SLEEP))
    m_sleep = dataclasses.replace(m, opt=opt_sleep)
    awake_np = np.ones((nworld, mjm.ntree), dtype=np.int32)
    sleep_world = nworld - 1
    awake_np[sleep_world, t_ball] = 0
    d.tree_awake.assign(awake_np)
    blk_act.fill_(True)
    derivative.eff_prec_fold(m_sleep, d, tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act)
    act_sleep = blk_act.numpy()
    sleep_out = wp.full((nworld, mjm.nv), wp.nan, dtype=float)
    derivative.eff_prec(
      m_sleep, d, sleep_out, wp.array(u_np, dtype=float), tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act
    )
    sleep_np = sleep_out.numpy()
    for w in range(nworld):
      self.assertTrue(act_sleep[w, bi_arm])
      if w == sleep_world:
        self.assertFalse(act_sleep[w, bi_ball])
        np.testing.assert_array_equal(sleep_np[w, g_ball : g_ball + n_ball], 0.0)
      else:
        self.assertTrue(act_sleep[w, bi_ball])
        np.testing.assert_allclose(
          sleep_np[w, g_ball : g_ball + n_ball], pu_np[w, g_ball : g_ball + n_ball], rtol=1e-6, atol=1e-6
        )

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_eff_prec_fold_tree_blk_bn1_only(self, nworld):
    """1-DOF-only uncovered trees use the diagonal-only factor path cleanly."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="-0.6 0 0.4"
                    radius="0.005" dim="2" mass="0.09">
            <pin id="0"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5000" poisson="0.3" thickness="0.005" elastic2d="both" damping="0.01"/>
          </flexcomp>
          <body name="slider_hit" pos="0 0 0.04">
            <joint name="s_hit" type="slide" damping="2.0" stiffness="10.0"/>
            <geom size="0.05" mass="0.3" solref="0.005 1"/>
          </body>
          <body name="slider_air" pos="0.4 0 0.6">
            <joint name="s_air" type="slide" damping="1.0"/>
            <geom size="0.05" mass="0.3" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertEqual(m.nefm_tree_blk, 2)
    self.assertEqual(m.nefm_tree_val, 2)

    dof_hit = int(mjm.jnt_dofadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "s_hit")])
    dof_air = int(mjm.jnt_dofadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "s_air")])
    if nworld == 2:
      qpos_np = d.qpos.numpy().copy()
      qpos_np[1, int(mjm.jnt_qposadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "s_hit")])] -= 0.015
      d.qpos.assign(qpos_np)
    mjw.forward(m, d)

    tw_diag = wp.full((nworld, mjm.nv), wp.inf, dtype=float)
    blk_val = wp.full((nworld, m.nefm_tree_val), wp.inf, dtype=float)
    blk_act = wp.full((nworld, m.nefm_tree_blk), True, dtype=bool)
    derivative.eff_prec_fold(m, d, tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act)

    act_np = blk_act.numpy()
    tw_np = tw_diag.numpy()
    qH_np = d.qH.numpy()
    m_diag_adr = int(mjm.M_rowadr[dof_hit] + mjm.M_rownnz[dof_hit] - 1)
    rhs_np = np.ones((nworld, mjm.nv), dtype=np.float32)
    if nworld == 2:
      rhs_np[1, dof_hit] = 2.5
    out_wp = wp.full((nworld, mjm.nv), wp.nan, dtype=float)
    derivative.eff_prec(
      m, d, out_wp, wp.array(rhs_np, dtype=float), tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act
    )
    out_np = out_wp.numpy()
    for w in range(nworld):
      self.assertTrue(act_np[w, 0])
      self.assertFalse(act_np[w, 1])
      expected = rhs_np[w, dof_hit] / (qH_np[w, m_diag_adr] + tw_np[w, dof_hit])
      self.assertAlmostEqual(float(out_np[w, dof_hit]), float(expected), delta=1e-5 * max(1.0, abs(expected)))
      air_adr = int(mjm.M_rowadr[dof_air] + mjm.M_rownnz[dof_air] - 1)
      self.assertAlmostEqual(float(out_np[w, dof_air]), float(rhs_np[w, dof_air] / qH_np[w, air_adr]), delta=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(out_np[0, dof_hit], out_np[1, dof_hit]))

  def test_eff_prec_fold_tree_blk_rod_twist_excluded(self):
    """1-DOF DER rod twist chains stay excluded from uncovered tree blocks."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" condim="6"/>
          <flexcomp name="strip" type="grid" count="5 1 1" spacing="0.08 0.08 0.08" pos="0 0 0.012"
                    radius="0.006" dim="1" mass="0.1">
            <pin id="0 1"/>
            <contact selfcollide="none"/>
            <elasticity young="2e6" damping="0.02" section="box" sectionsize="0.02 0.006"/>
          </flexcomp>
          <body name="ball" pos="0.5 0 0.045">
            <freejoint/>
            <geom size="0.05" mass="0.2" condim="6" solref="0.004 1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
    )
    jnt_tw = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "strip_twist")
    dof_tw = int(mjm.jnt_dofadr[jnt_tw])
    bid_ball = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "ball")
    t_ball = int(mjm.body_treeid[bid_ball])
    dof2blk_np = m.efm_dof2blk.numpy()
    self.assertEqual(dof2blk_np[dof_tw], -1)
    self.assertEqual(list(m.efm_tree_id.numpy()), [t_ball])

    qpos_np = d.qpos.numpy().copy()
    qpos_np[0, int(mjm.jnt_qposadr[jnt_tw])] = 0.4
    d.qpos.assign(qpos_np)
    mjw.forward(m, d)

    tw_diag = wp.full((1, mjm.nv), wp.inf, dtype=float)
    blk_val = wp.full((1, m.nefm_tree_val), wp.inf, dtype=float)
    blk_act = wp.full((1, m.nefm_tree_blk), False, dtype=bool)
    derivative.eff_prec_fold(m, d, tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act)
    self.assertTrue(bool(blk_act.numpy()[0, 0]))

    rhs_np = np.sin(np.arange(mjm.nv, dtype=np.float32) + 0.5)[None, :]
    rhs_wp = wp.array(rhs_np, dtype=float)
    out_blk = wp.full((1, mjm.nv), wp.nan, dtype=float)
    out_base = wp.full((1, mjm.nv), wp.nan, dtype=float)
    derivative.eff_prec(m, d, out_blk, rhs_wp, tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act)
    derivative.eff_prec(m, d, out_base, rhs_wp, tw_diag=tw_diag)
    np.testing.assert_allclose(out_blk.numpy()[0, dof_tw], out_base.numpy()[0, dof_tw], rtol=1e-6, atol=1e-6)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_eff_prec_fold_tree_blk_passive_contact_parity(self, nworld):
    """Aggregated B_pool and raw rank-1 passive flex contacts fold identical tree blocks."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1"/>
          <body name="box" pos="0 0 0.048">
            <freejoint/>
            <geom type="box" size="0.15 0.15 0.05" mass="0.5"/>
          </body>
          <flexcomp name="cloth" type="grid" count="4 4 1" spacing="0.07 0.07 0.07" pos="0 0 0.101"
                    radius="0.008" dim="2" mass="0.16">
            <contact selfcollide="none" passive="true" solref="0.004 1"/>
            <elasticity young="5000" poisson="0.3" thickness="0.005" elastic2d="both" damping="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertGreater(m.nefm_tree_blk, 0)
    self.assertGreater(m.nefm_tree_val, m.nefm_tree_blk)
    if nworld == 2:
      qpos_np = d.qpos.numpy().copy()
      qpos_np[1, 2] += 0.002
      d.qpos.assign(qpos_np)
    mjw.forward(m, d)

    efm_con_agg = passive.build_efm_con(m, d, aggregate=True)
    efm_con_raw = passive.build_efm_con(m, d, aggregate=False)
    tw_agg = wp.full((nworld, mjm.nv), wp.inf, dtype=float)
    tw_raw = wp.full((nworld, mjm.nv), wp.inf, dtype=float)
    bv_agg = wp.full((nworld, m.nefm_tree_val), wp.inf, dtype=float)
    bv_raw = wp.full((nworld, m.nefm_tree_val), wp.inf, dtype=float)
    ba_agg = wp.full((nworld, m.nefm_tree_blk), False, dtype=bool)
    ba_raw = wp.full((nworld, m.nefm_tree_blk), False, dtype=bool)
    derivative.eff_prec_fold(m, d, tw_diag=tw_agg, efm_con=efm_con_agg, tree_blk_val=bv_agg, tree_blk_active=ba_agg)
    derivative.eff_prec_fold(m, d, tw_diag=tw_raw, efm_con=efm_con_raw, tree_blk_val=bv_raw, tree_blk_active=ba_raw)

    self.assertTrue(np.all(ba_raw.numpy()))
    np.testing.assert_array_equal(ba_agg.numpy(), ba_raw.numpy())
    bv_raw_np = bv_raw.numpy()
    scale = max(1.0, float(np.abs(bv_raw_np).max()))
    np.testing.assert_allclose(bv_agg.numpy(), bv_raw_np, rtol=1e-4, atol=1e-5 * scale)

    rhs_np = np.stack([np.sin(0.5 * np.arange(mjm.nv) + 0.7 * w + 0.2) for w in range(nworld)]).astype(np.float32)
    rhs_wp = wp.array(rhs_np, dtype=float)
    out_agg = wp.full((nworld, mjm.nv), wp.nan, dtype=float)
    out_raw = wp.full((nworld, mjm.nv), wp.nan, dtype=float)
    derivative.eff_prec(m, d, out_agg, rhs_wp, tw_diag=tw_agg, tree_blk_val=bv_agg, tree_blk_active=ba_agg)
    derivative.eff_prec(m, d, out_raw, rhs_wp, tw_diag=tw_raw, tree_blk_val=bv_raw, tree_blk_active=ba_raw)
    out_raw_np = out_raw.numpy()
    out_scale = max(1.0, float(np.abs(out_raw_np).max()))
    np.testing.assert_allclose(out_agg.numpy(), out_raw_np, rtol=1e-4, atol=1e-5 * out_scale)
    if nworld == 2:
      self.assertFalse(np.allclose(out_raw_np[0], out_raw_np[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_eff_prec_fold_tree_blk_cg_matches_cpu_and_cuts_iters(self, nworld):
    """Discrete CG with uncovered tree blocks matches CPU and reduces solver iterations."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" tolerance="1e-6" iterations="200">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" condim="6"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="-0.6 0 0.5"
                    radius="0.005" dim="2" mass="0.09">
            <pin id="0"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5000" poisson="0.3" thickness="0.005" elastic2d="both" damping="0.01"/>
          </flexcomp>
          <body name="s0" pos="0 0 0.046">
            <freejoint/>
            <geom size="0.05" mass="0.15" condim="6" friction="1.0 0.05 0.02" solref="0.002 1"/>
          </body>
          <body name="s1" pos="0.25 0 0.046">
            <freejoint/>
            <geom size="0.05" mass="0.15" condim="6" friction="1.0 0.05 0.02" solref="0.002 1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE},
      nworld=nworld,
    )
    qpos_np = d.qpos.numpy().copy()
    qvel_np = np.zeros((nworld, mjm.nv), dtype=np.float32)
    bid_s0 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "s0")
    d0 = int(mjm.body_dofadr[bid_s0])
    qvel_np[:, d0 : d0 + 6] = np.array([0.4, -0.3, -0.5, 2.0, -1.5, 1.0], dtype=np.float32)
    if nworld == 2:
      qvel_np[1, d0 : d0 + 6] = np.array([-0.5, 0.4, -0.3, -1.8, 2.2, -1.2], dtype=np.float32)
    d.qpos.assign(qpos_np)
    d.qvel.assign(qvel_np)

    d.qacc.fill_(wp.inf)
    d.solver_niter.fill_(-1)
    mjw.forward(m, d)
    qacc_blk = d.qacc.numpy().copy()
    niter_blk = d.solver_niter.numpy().copy()

    m_noblk = dataclasses.replace(m, nefm_tree_blk=0, nefm_tree_val=0)
    d.qacc.fill_(wp.inf)
    d.solver_niter.fill_(-1)
    mjw.forward(m_noblk, d)
    niter_noblk = d.solver_niter.numpy().copy()

    mjm_nw = copy.copy(mjm)
    mjm_nw.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    mjm_nw.opt.tolerance = 1e-10
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm_nw)
      mjd_w.qpos[:] = qpos_np[w]
      mjd_w.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm_nw, mjd_w)
      scale = max(1.0, float(np.abs(mjd_w.qacc).max()))
      np.testing.assert_allclose(qacc_blk[w], mjd_w.qacc, rtol=1e-3, atol=1e-3 * scale)
      self.assertLess(int(niter_blk[w]), int(niter_noblk[w]))
    if nworld == 2:
      self.assertFalse(np.allclose(qacc_blk[0], qacc_blk[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_eff_prec_tree_blk_fallback_and_boundaries(self, nworld):
    """Tests Cholesky-failure fallback to qHLD and EFM_TREE_BLK_MAX/CAP/mixed eligibility."""
    # 1. Cholesky-failure fallback: make s0's diagonal indefinite in world 0 while s1 stays SPD.
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" timestep="0.005"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" condim="6"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="-0.6 0 0.5"
                    radius="0.005" dim="2" mass="0.09">
            <pin id="0"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5000" poisson="0.3" thickness="0.005" elastic2d="both" damping="0.01"/>
          </flexcomp>
          <body name="s0" pos="0 0 0.045">
            <freejoint/>
            <geom size="0.05" mass="0.3" condim="6"/>
          </body>
          <body name="s1" pos="0.3 0 0.045">
            <freejoint/>
            <geom size="0.05" mass="0.3" condim="6"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE},
      nworld=nworld,
    )
    mjw.forward(m, d)
    dof2blk = m.efm_dof2blk.numpy()
    t_s0 = int(mjm.body_treeid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "s0")])
    t_s1 = int(mjm.body_treeid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "s1")])
    g_s0, g_s1 = int(mjm.tree_dofadr[t_s0]), int(mjm.tree_dofadr[t_s1])
    bi_s0, bi_s1 = int(dof2blk[g_s0]), int(dof2blk[g_s1])
    self.assertGreaterEqual(bi_s0, 0)
    self.assertGreaterEqual(bi_s1, 0)

    tw_diag = wp.zeros((nworld, mjm.nv), dtype=float)
    blk_val = wp.zeros((nworld, m.nefm_tree_val), dtype=float)
    blk_act = wp.zeros((nworld, m.nefm_tree_blk), dtype=bool)
    derivative.eff_prec_fold(m, d, tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act)
    rhs = wp.array(
      np.stack([np.sin(0.7 * np.arange(mjm.nv) + 0.4 * w + 0.1) for w in range(nworld)]).astype(np.float32),
      dtype=float,
    )
    out_ok = wp.full((nworld, mjm.nv), wp.nan, dtype=float)
    derivative.eff_prec(m, d, out_ok, rhs, tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act)
    out_noblk = wp.full((nworld, mjm.nv), wp.nan, dtype=float)
    derivative.eff_prec(m, d, out_noblk, rhs, tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=wp.zeros_like(blk_act))

    # Corrupt s0's diagonal in d.qH (without touching d.qHLD/qHDiagInv) so _eff_tree_blk_factor
    # fails Cholesky on s0 and sets tree_blk_active[w, bi_s0] = False while s1 stays active.
    diag_s0 = int(mjm.M_rowadr[g_s0] + mjm.M_rownnz[g_s0] - 1)
    qH_np = d.qH.numpy().copy()
    qH_np[0, diag_s0] = -1e9
    d.qH.assign(qH_np)
    derivative.eff_prec_fold(m, d, tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act)
    act_fail = blk_act.numpy()
    self.assertFalse(act_fail[0, bi_s0])
    self.assertTrue(act_fail[0, bi_s1])
    if nworld == 2:
      self.assertTrue(act_fail[1, bi_s0])
      self.assertTrue(act_fail[1, bi_s1])

    out_fail = wp.full((nworld, mjm.nv), wp.nan, dtype=float)
    derivative.eff_prec(m, d, out_fail, rhs, tw_diag=tw_diag, tree_blk_val=blk_val, tree_blk_active=blk_act)
    fail_np, ok_np, noblk_np = out_fail.numpy(), out_ok.numpy(), out_noblk.numpy()
    np.testing.assert_allclose(fail_np[0, g_s0 : g_s0 + 6], noblk_np[0, g_s0 : g_s0 + 6], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(fail_np[0, g_s1 : g_s1 + 6], ok_np[0, g_s1 : g_s1 + 6], rtol=1e-6, atol=1e-6)
    if nworld == 2:
      np.testing.assert_allclose(fail_np[1, g_s0 : g_s0 + 6], ok_np[1, g_s0 : g_s0 + 6], rtol=1e-6, atol=1e-6)

    if nworld == 2:
      return

    # 2. Eligibility boundaries: >EFM_TREE_BLK_MAX (37-DOF chain) excluded, mixed covered+uncovered
    # tree excluded, EFM_TREE_BLK_CAP `continue` packs a smaller subsequent tree, and per-row
    # ATOMICS bound efm_tree_row_off stays tighter than whole-model off_cap.
    def _chain(prefix: str, ndof: int, x: float) -> str:
      s = f'<body name="{prefix}_0" pos="{x} 0 0.5"><inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>'
      s += '<joint type="hinge" axis="0 1 0"/>'
      for k in range(1, ndof):
        s += (
          f'<body name="{prefix}_{k}" pos="0 0 0.02">'
          '<inertial pos="0 0 0" mass="0.01" diaginertia="1e-4 1e-4 1e-4"/>'
          '<joint type="hinge" axis="0 1 0"/>'
        )
      return s + "</body>" * ndof

    # 24 chains of 36 DOFs use 24 * 666 = 15984 <= 16384; chain #25 (666) exceeds remaining 400
    # and is skipped via `continue`, while the trailing 1-DOF slider (ntri = 1) still fits.
    chains = "".join(_chain(f"c{i}", types.EFM_TREE_BLK_MAX, 0.2 * i) for i in range(25))
    big = _chain("big", types.EFM_TREE_BLK_MAX + 1, -2.0)
    xml_b = f"""
    <mujoco>
      <option integrator="discrete" solver="CG" timestep="0.005"/>
      <worldbody>
        <body name="v0" pos="0 0 0.3">
          <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
          <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          <body name="v0_child" pos="0 0 0.05">
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
            <joint type="hinge" axis="0 1 0"/>
          </body>
        </body>
        <body name="v1" pos="0.1 0 0.3">
          <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
          <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
        </body>
        <body name="v2" pos="0 0.1 0.3">
          <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
          <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
        </body>
        {big}
        {chains}
        <body name="small_tail" pos="6.0 0 0.5">
          <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
          <joint name="j_tail" type="slide" axis="0 0 1"/>
        </body>
      </worldbody>
      <deformable>
        <flex name="tri" dim="2" body="v0 v1 v2" vertex="0 0 0  0 0 0  0 0 0" element="0 1 2">
          <contact selfcollide="none" contype="0" conaffinity="0"/>
          <elasticity young="5000" poisson="0.3" thickness="0.005" elastic2d="stretch" damping="0.01"/>
        </flex>
      </deformable>
    </mujoco>
    """
    mjm_b = mujoco.MjModel.from_xml_string(xml_b)
    m_b = mjw.put_model(mjm_b)
    d2b = m_b.efm_dof2blk.numpy()
    t_mix = int(mjm_b.body_treeid[mujoco.mj_name2id(mjm_b, mujoco.mjtObj.mjOBJ_BODY, "v0")])
    t_big = int(mjm_b.body_treeid[mujoco.mj_name2id(mjm_b, mujoco.mjtObj.mjOBJ_BODY, "big_0")])
    t_c24 = int(mjm_b.body_treeid[mujoco.mj_name2id(mjm_b, mujoco.mjtObj.mjOBJ_BODY, "c24_0")])
    t_tail = int(mjm_b.body_treeid[mujoco.mj_name2id(mjm_b, mujoco.mjtObj.mjOBJ_BODY, "small_tail")])
    self.assertEqual(int(d2b[mjm_b.tree_dofadr[t_mix]]), -1)
    self.assertEqual(int(d2b[mjm_b.tree_dofadr[t_big]]), -1)
    self.assertEqual(int(d2b[mjm_b.tree_dofadr[t_c24]]), -1)
    self.assertGreaterEqual(int(d2b[mjm_b.tree_dofadr[t_tail]]), 0)
    self.assertEqual(m_b.nefm_tree_blk, 25)  # 24 chains + small_tail
    self.assertEqual(m_b.nefm_tree_val, 24 * 666 + 1)
    self.assertEqual(m_b.efm_tree_row_off, 8 * (36 * 35 // 2))
    self.assertLess(m_b.efm_tree_row_off, m_b.nefm_tree_val - m_b.nefm_tree_blk)

  @parameterized.product(has_actuator=(False, True), use_skip=(False, True))
  def test_eff_pcg_fused_tiled_parity(self, has_actuator, use_skip):
    """Fused per-world PCG kernel matches MuJoCo C with optional actuators and per-world skip."""
    act_xml = '<actuator><position joint="box_z" kp="50"/></actuator>' if has_actuator else ""
    xml = f"""
    <mujoco>
      <option integrator="discrete" solver="CG" timestep="0.005" tolerance="1e-10" iterations="200">
        <flag warmstart="disable"/>
      </option>
      <worldbody>
        <body pos="0.3 0 0.2">
          <joint name="box_z" type="slide" axis="0 0 1"/>
          <geom size="0.05"/>
        </body>
        <flexcomp name="cube" type="grid" dim="3" count="2 2 2" spacing="0.05 0.05 0.05"
                  pos="0 0 0.2" radius="0.01" mass="0.5">
          <elasticity young="1e3" damping="1e-2"/>
        </flexcomp>
      </worldbody>
      {act_xml}
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=2, qvel_noise=0.1)
    qvel_np = d.qvel.numpy().copy()
    qvel_np[1] *= 1.5
    d.qvel.assign(qvel_np)
    d.qacc_smooth.fill_(wp.inf)
    mjw.forward(m, d)

    out = wp.full((2, m.nv), 7.0, dtype=float)
    skip = wp.array([False, True], dtype=bool) if use_skip else None
    derivative.eff_solve(m, d, out, skip=skip)
    out_np = out.numpy()

    mjd0 = mujoco.MjData(mjm)
    mjd0.qpos[:] = d.qpos.numpy()[0]
    mjd0.qvel[:] = qvel_np[0]
    mujoco.mj_forward(mjm, mjd0)
    np.testing.assert_allclose(out_np[0], mjd0.qacc_smooth, atol=1e-3, rtol=1e-2)
    if use_skip:
      np.testing.assert_array_equal(out_np[1], 7.0)
    else:
      mjd1 = mujoco.MjData(mjm)
      mjd1.qpos[:] = d.qpos.numpy()[1]
      mjd1.qvel[:] = qvel_np[1]
      mujoco.mj_forward(mjm, mjd1)
      np.testing.assert_allclose(out_np[1], mjd1.qacc_smooth, atol=1e-3, rtol=1e-2)
      self.assertFalse(np.allclose(out_np[0], out_np[1]))

  def test_multi_component_rod_cholesky_parity(self):
    """Multi-component 1D rod Cholesky handles disjoint rods with distinct stiffness scales."""
    xml = """
    <mujoco>
      <option integrator="discrete" solver="Newton" timestep="0.005" tolerance="1e-10">
        <flag warmstart="disable"/>
      </option>
      <worldbody>
        <flexcomp name="rod_soft" type="grid" dim="1" count="6 1 1" spacing="0.05 0.05 0.05"
                  pos="0 0 0.2" radius="0.005" mass="0.2">
          <elasticity young="1e4" damping="1e-2"/>
        </flexcomp>
        <flexcomp name="rod_stiff" type="grid" dim="1" count="6 1 1" spacing="0.05 0.05 0.05"
                  pos="0 0.2 0.2" radius="0.005" mass="0.2">
          <elasticity young="1e6" damping="1e-2"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=2, qvel_noise=0.1)
    self.assertEqual(m.efm_L_comp_adr.size - 1, 2)
    qvel_np = d.qvel.numpy().copy()
    qvel_np[1] *= 1.3
    d.qvel.assign(qvel_np)
    d.qacc_smooth.fill_(wp.inf)
    mjw.forward(m, d)
    for w in range(2):
      mjd_w = mujoco.MjData(mjm)
      mujoco.mj_copyData(mjd_w, mjm, mjd)
      mjd_w.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      np.testing.assert_allclose(d.qacc_smooth.numpy()[w], mjd_w.qacc_smooth, atol=1e-3, rtol=1e-2)
    self.assertFalse(np.allclose(d.qacc_smooth.numpy()[0], d.qacc_smooth.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_deriv_smooth_vel_cross_branch_excluded(self, nworld):
    """Cross-branch tendon/actuator terms are excluded from qDeriv; single-chain & ground adhesion stay."""
    cases = [
      (
        "spatial_damping",
        """
          <mujoco>
            <option gravity="0 0 0" integrator="implicitfast"/>
            <worldbody>
              <body>
                <joint type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <site name="a"/>
              </body>
              <body pos="1 0 0">
                <joint type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <site name="b"/>
              </body>
            </worldbody>
            <tendon>
              <spatial damping="25">
                <site site="a"/>
                <site site="b"/>
              </spatial>
            </tendon>
          </mujoco>
        """,
        [0.0, 0.0],
      ),
      (
        "fixed_shared_parent",
        """
          <mujoco>
            <option gravity="0 0 0" integrator="implicitfast"/>
            <worldbody>
              <body>
                <joint name="p" type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <body pos="0 0.2 0">
                  <joint name="l" type="slide" axis="1 0 0"/>
                  <geom size=".05" mass="1"/>
                </body>
                <body pos="0 -0.2 0">
                  <joint name="r" type="slide" axis="1 0 0"/>
                  <geom size=".05" mass="1"/>
                </body>
              </body>
            </worldbody>
            <tendon>
              <fixed damping="40">
                <joint joint="p" coef="1"/>
                <joint joint="l" coef="1"/>
                <joint joint="r" coef="1"/>
              </fixed>
            </tendon>
          </mujoco>
        """,
        [0.0, 0.0, 0.0],
      ),
      (
        "dampingpoly",
        """
          <mujoco>
            <option gravity="0 0 0" integrator="implicitfast"/>
            <worldbody>
              <body>
                <joint type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <site name="a"/>
              </body>
              <body pos="1 0 0">
                <joint type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <site name="b"/>
              </body>
            </worldbody>
            <tendon>
              <spatial damping="0 10 5">
                <site site="a"/>
                <site site="b"/>
              </spatial>
            </tendon>
          </mujoco>
        """,
        [1.0, -0.7],
      ),
      (
        "folded_actuator_damping",
        """
          <mujoco>
            <option gravity="0 0 0" integrator="implicitfast"/>
            <worldbody>
              <body>
                <joint type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <site name="a"/>
              </body>
              <body pos="1 0 0">
                <joint type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <site name="b"/>
              </body>
            </worldbody>
            <tendon>
              <spatial name="t">
                <site site="a"/>
                <site site="b"/>
              </spatial>
            </tendon>
            <actuator>
              <motor tendon="t" damping="20"/>
            </actuator>
          </mujoco>
        """,
        [0.0, 0.0],
      ),
      (
        "cable_taut",
        """
          <mujoco>
            <option gravity="0 0 0" integrator="implicitfast"/>
            <worldbody>
              <body>
                <joint type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <site name="a"/>
              </body>
              <body pos="1 0 0">
                <joint type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <site name="b"/>
              </body>
            </worldbody>
            <tendon>
              <spatial stiffness="200" damping="30" springlength="0 0.5">
                <site site="a"/>
                <site site="b"/>
              </spatial>
            </tendon>
          </mujoco>
        """,
        [0.5, -0.3],
      ),
      (
        "affine_and_muscle_and_dcmotor",
        """
          <mujoco>
            <option gravity="0 0 0" integrator="implicitfast"/>
            <worldbody>
              <body>
                <joint type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <site name="a"/>
              </body>
              <body pos="1 0 0">
                <joint type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <site name="b"/>
              </body>
            </worldbody>
            <tendon>
              <spatial name="t">
                <site site="a"/>
                <site site="b"/>
              </spatial>
            </tendon>
            <actuator>
              <general tendon="t" biastype="affine" biasprm="0 0 -15"/>
              <general tendon="t" gaintype="affine" gainprm="0 0 -12"/>
              <muscle tendon="t" lengthrange="0.5 1.5" force="200"/>
              <dcmotor tendon="t" motorconst="2" resistance="0.5"/>
            </actuator>
          </mujoco>
        """,
        [0.2, -0.3],
      ),
      (
        "slidercrank",
        """
          <mujoco>
            <option gravity="0 0 0" integrator="implicitfast"/>
            <worldbody>
              <body>
                <joint type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <site name="crank"/>
              </body>
              <body pos="0 0 1">
                <joint type="slide" axis="0 0 1"/>
                <geom size=".05" mass="1"/>
                <site name="slider"/>
              </body>
            </worldbody>
            <actuator>
              <general cranksite="crank" slidersite="slider" cranklength="1.5" biastype="affine" biasprm="0 0 -15"/>
            </actuator>
          </mujoco>
        """,
        [0.2, -0.1],
      ),
      (
        "site_refsite",
        """
          <mujoco>
            <option gravity="0 0 0" integrator="implicitfast"/>
            <worldbody>
              <body>
                <joint type="slide" axis="1 0 0"/>
                <geom size=".05" mass="1"/>
                <site name="s0"/>
              </body>
              <body pos="1 0 0">
                <joint type="slide" axis="0 1 0"/>
                <geom size=".05" mass="1"/>
                <site name="s1"/>
              </body>
            </worldbody>
            <actuator>
              <general site="s0" refsite="s1" gear="1 0 0 0 0 0" biastype="affine" biasprm="0 0 -20"/>
            </actuator>
          </mujoco>
        """,
        [0.0, 0.0],
      ),
      (
        "body_adhesion_two_trees",
        """
          <mujoco>
            <option gravity="0 0 0" integrator="implicitfast"/>
            <worldbody>
              <body name="b0">
                <joint type="slide" axis="0 0 1"/>
                <geom size="0.1" mass="1"/>
              </body>
              <body name="b1" pos="0 0 0.19">
                <joint type="slide" axis="0 0 1"/>
                <geom size="0.1" mass="1"/>
              </body>
            </worldbody>
            <actuator>
              <general body="b0" biastype="affine" biasprm="0 0 -10"/>
            </actuator>
          </mujoco>
        """,
        [0.1, -0.1],
      ),
    ]
    for label, xml, qvel in cases:
      mjm, _, m, d = test_data.fixture(xml=xml, nworld=nworld)
      d.qvel.assign(np.broadcast_to(np.asarray(qvel, dtype=np.float32), (nworld, m.nv)).copy())
      if mjm.nu > 0:
        d.ctrl.fill_(0.5)
      if mjm.na > 0:
        d.act.fill_(0.5)
      mjw.forward(m, d)
      out = wp.full((nworld, m.nC), wp.inf, dtype=float)
      mjw.deriv_smooth_vel(m, d, out)
      out_np = out.numpy()
      M_np = d.M.numpy()
      for w in range(nworld):
        _assert_eq(out_np[w], M_np[w], f"{label} world {w} qDeriv == 0")

    # body adhesion touching ground stays included even with another tree present
    mjm, _, m, d = test_data.fixture(
      xml="""
        <mujoco>
          <option gravity="0 0 0" integrator="implicitfast"/>
          <worldbody>
            <geom type="plane" size="1 1 0.1"/>
            <body name="b0" pos="0 0 0.09">
              <joint type="slide" axis="0 0 1"/>
              <geom size="0.1" mass="1"/>
            </body>
            <body name="other" pos="5 0 1">
              <joint type="slide" axis="0 0 1"/>
              <geom size="0.1" mass="1"/>
            </body>
          </worldbody>
          <actuator>
            <general body="b0" biastype="affine" biasprm="0 0 -10"/>
          </actuator>
        </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      # Lift b0 out of ground contact in world 1 so only world 0 has adhesion.
      qpos = d.qpos.numpy()
      qpos[1, 0] = 0.5
      d.qpos.assign(qpos)
    mjw.forward(m, d)
    out = wp.full((nworld, m.nC), wp.inf, dtype=float)
    mjw.deriv_smooth_vel(m, d, out)
    out_np = out.numpy()
    M_np = d.M.numpy()
    expected0 = M_np[0].copy()
    expected0[0] += mjm.opt.timestep * 10.0
    _assert_eq(out_np[0], expected0, "body adhesion against world kept")
    if nworld == 2:
      _assert_eq(out_np[1], M_np[1], "world 1 out of contact: no adhesion deriv")
      self.assertFalse(np.allclose(out_np[0], out_np[1]))

    # single-chain serial tendon matches C (off-diagonal included)
    mjm, _, m, d = test_data.fixture(
      xml="""
        <mujoco>
          <option gravity="0 0 0" integrator="implicitfast"/>
          <worldbody>
            <site name="anchor"/>
            <body pos="0.2 0 0">
              <joint name="j0" axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 0.4 0 0" size=".03" mass="1"/>
              <site name="s0" pos="0.2 0 0"/>
              <body pos="0.4 0 0">
                <joint name="j1" axis="0 1 0"/>
                <geom type="capsule" fromto="0 0 0 0.4 0 0" size=".03" mass="1"/>
                <site name="s1" pos="0.3 0 0.1"/>
              </body>
            </body>
          </worldbody>
          <tendon>
            <fixed name="tfix" damping="3">
              <joint joint="j0" coef="0.5"/>
              <joint joint="j1" coef="-0.8"/>
            </fixed>
            <spatial name="tspat" damping="2">
              <site site="anchor"/>
              <site site="s0"/>
              <site site="s1"/>
            </spatial>
          </tendon>
          <actuator>
            <general tendon="tfix" biastype="affine" biasprm="0 0 -5"/>
            <general site="s1" refsite="s0" gear="1 0 0 0 0 0" biastype="affine" biasprm="0 0 -2"/>
          </actuator>
        </mujoco>
      """,
      nworld=nworld,
    )
    qpos_w = np.array([[0.0, 0.0], [0.6, -0.8]], dtype=np.float32)[:nworld]
    d.qpos.assign(qpos_w)
    mjw.forward(m, d)
    out = wp.full((nworld, m.nC), wp.inf, dtype=float)
    mjw.deriv_smooth_vel(m, d, out)
    out_np = out.numpy()
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos_w[w]
      mujoco.mj_step(mjm, mjd_w)
      mjw_dense = np.zeros((m.nv, m.nv))
      mujoco.mju_sym2dense(mjw_dense, out_np[w].astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
      mj_qd = np.zeros((mjm.nv, mjm.nv))
      mujoco.mju_sparse2dense(mj_qd, mjd_w.qDeriv, mjm.D_rownnz, mjm.D_rowadr, mjm.D_colind)
      mj_M = np.zeros((mjm.nv, mjm.nv))
      mujoco.mju_sym2dense(mj_M, mjd_w.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
      _assert_eq(mjw_dense, mj_M - mjm.opt.timestep * mj_qd, f"single-chain serial parity world {w}")
    if nworld == 2:
      self.assertFalse(np.allclose(out_np[0], out_np[1]))


if __name__ == "__main__":
  wp.init()
  absltest.main()
