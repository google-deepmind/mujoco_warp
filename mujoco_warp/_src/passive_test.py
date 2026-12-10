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

"""Tests for passive force functions."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import ConeType
from mujoco_warp import DisableBit
from mujoco_warp import test_data
from mujoco_warp._src import util_pkg

# tolerance for difference between MuJoCo and MJWarp passive force calculations - mostly
# due to float precision
_TOLERANCE = 5e-5


def _assert_eq(a, b, name):
  tol = _TOLERANCE * 10  # avoid test noise
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


class PassiveTest(parameterized.TestCase):
  @parameterized.product(nworld=(1, 2), damper=(0, DisableBit.DAMPER))
  def test_per_dof_damping(self, nworld, damper):
    """Tests independent damping coefficients for every DOF of free and ball joints."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint type="free"/>
            <geom size="0.1" contype="0" conaffinity="0"/>
          </body>
          <body pos="1 0 0">
            <joint type="ball"/>
            <geom size="0.1" contype="0" conaffinity="0"/>
          </body>
          <body pos="2 0 0">
            <joint type="hinge"/>
            <joint type="slide"/>
            <geom size="0.1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.disableflags": damper},
      batch_sizes={"dof_damping": nworld, "dof_dampingpoly": nworld},
    )
    damping = np.tile(np.arange(mjm.nv, dtype=np.float32), (nworld, 1))
    poly = np.zeros((nworld, mjm.nv, 2), dtype=np.float32)
    poly[:, 2::2, 0] = 0.3
    poly[:, 3::2, 1] = 0.2
    # Include zero damping on the first free DOF and polynomial-only damping on another.
    damping[:, 2] = 0.0
    velocity = np.tile(np.linspace(-0.5, 0.7, mjm.nv, dtype=np.float32), (nworld, 1))
    if nworld == 2:
      damping[1] *= 0.5
      poly[1] *= 2.0
      velocity[1] *= -1.5
    m.dof_damping.assign(damping)
    m.dof_dampingpoly.assign(poly)
    d.qvel.assign(velocity)
    d.qfrc_damper.fill_(wp.inf)
    d.qfrc_passive.fill_(wp.inf)

    mjw.passive(m, d)

    for world in range(nworld):
      mjm.dof_damping[:] = damping[world]
      mjm.dof_dampingpoly[:] = poly[world]
      mjd.qvel[:] = velocity[world]
      mujoco.mj_passive(mjm, mjd)
      _assert_eq(d.qfrc_damper.numpy()[world], mjd.qfrc_damper, f"qfrc_damper_world_{world}")
      _assert_eq(d.qfrc_passive.numpy()[world], mjd.qfrc_passive, f"qfrc_passive_world_{world}")
    if nworld == 2 and not damper:
      self.assertFalse(np.allclose(d.qfrc_damper.numpy()[0], d.qfrc_damper.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_actuator_damping(self, nworld):
    """Tests actuator damping contribution to joint and tendon damping."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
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
        </worldbody>
        <tendon>
          <fixed name="t0">
            <joint joint="j1" coef="1"/>
            <joint joint="j2" coef="-.5"/>
          </fixed>
        </tendon>
        <actuator>
          <general joint="j0" gear="2" damping=".3 .1 .05"/>
          <general joint="j0" gear="-3" damping=".1 0 0"/>
          <general jointinparent="j1" gear="1.5" damping=".2 0 .1"/>
          <general tendon="t0" gear="2" damping=".4 .2 0"/>
        </actuator>
        <keyframe>
          <key qpos=".1 .2 .05" qvel=".3 -.4 .5"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      batch_sizes={
        "actuator_damping": nworld,
        "actuator_dampingpoly": nworld,
        "actuator_gear": nworld,
      },
    )

    # actuator damping is not folded into joint and tendon damping
    _assert_eq(m.dof_damping.numpy()[0], mjm.dof_damping, "dof_damping")
    _assert_eq(m.dof_dampingpoly.numpy()[0], mjm.dof_dampingpoly, "dof_dampingpoly")
    _assert_eq(m.tendon_damping.numpy()[0], mjm.tendon_damping, "tendon_damping")
    _assert_eq(
      m.tendon_dampingpoly.numpy()[0],
      mjm.tendon_dampingpoly,
      "tendon_dampingpoly",
    )

    damping = np.tile(mjm.actuator_damping, (nworld, 1))
    poly = np.tile(mjm.actuator_dampingpoly, (nworld, 1, 1))
    gear = np.tile(mjm.actuator_gear, (nworld, 1, 1))
    if nworld == 2:
      damping[1] *= 2.0
      poly[1] *= 0.5
      gear[1] *= 1.5
    m.actuator_damping.assign(damping)
    m.actuator_dampingpoly.assign(poly)
    m.actuator_gear.assign(gear)
    d.qfrc_damper.fill_(wp.inf)
    d.qfrc_passive.fill_(wp.inf)

    mjw.passive(m, d)

    for world in range(nworld):
      mjm.actuator_damping[:] = damping[world]
      mjm.actuator_dampingpoly[:] = poly[world]
      mjm.actuator_gear[:] = gear[world]
      mujoco.mj_passive(mjm, mjd)
      _assert_eq(
        d.qfrc_damper.numpy()[world],
        mjd.qfrc_damper,
        f"qfrc_damper_world_{world}",
      )
      _assert_eq(
        d.qfrc_passive.numpy()[world],
        mjd.qfrc_passive,
        f"qfrc_passive_world_{world}",
      )
    if nworld == 2:
      self.assertFalse(np.allclose(d.qfrc_damper.numpy()[0], d.qfrc_damper.numpy()[1]))

  @parameterized.product(spring=(0, DisableBit.SPRING), damper=(0, DisableBit.DAMPER), gravity=(0, DisableBit.GRAVITY))
  def test_passive(self, spring, damper, gravity):
    """Tests passive."""
    _, mjd, m, d = test_data.fixture(
      "pendula.xml",
      qvel_noise=0.01,
      ctrl_noise=0.1,
      qfrc_noise=0.1,
      xfrc_noise=0.1,
      overrides={"opt.disableflags": DisableBit.CONTACT | spring | damper | gravity},
    )

    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_gravcomp, d.qfrc_passive):
      arr.zero_()

    mjw.passive(m, d)

    _assert_eq(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, "qfrc_spring")
    _assert_eq(d.qfrc_damper.numpy()[0], mjd.qfrc_damper, "qfrc_damper")
    _assert_eq(d.qfrc_gravcomp.numpy()[0], mjd.qfrc_gravcomp, "qfrc_gravcomp")
    _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, "qfrc_passive")

  @parameterized.parameters(
    (1, 0, 0, 0, 0),
    (0, 1, 0, 0, 0),
    (0, 0, 1, 0, 0),
    (0, 0, 0, 1, 0),
    (0, 0, 0, 0, 1),
    (1, 1, 1, 1, 1),
  )
  def test_fluid(self, density, viscosity, wind0, wind1, wind2):
    """Tests fluid model."""
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option density="{density}" viscosity="{viscosity}" wind="{wind0} {wind1} {wind2}"/>
        <worldbody>
          <body>
            <geom type="box" size=".1 .1 .1"/>
            <freejoint/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="1 1 1 1 1 1"/>
        </keyframe>
      </mujoco>
    """,
      keyframe=0,
    )

    for arr in (d.qfrc_passive, d.qfrc_fluid):
      arr.zero_()

    mjw.passive(m, d)

    _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, "qfrc_passive")
    _assert_eq(d.qfrc_fluid.numpy()[0], mjd.qfrc_fluid, "qfrc_fluid")

  @parameterized.parameters(
    "Euler",
    "implicitfast",
  )
  def test_ellipsoid_fluid(self, integrator):
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option density="1.3" viscosity="0.07" wind="0.1 0.2 -0.05" integrator="{integrator}"/>
        <worldbody>
          <body>
            <geom size="0.1 0.3 0.005" fluidshape="ellipsoid"/>
            <geom size="0.05" pos="0.15 -0.1 0.05" fluidshape="ellipsoid"/>
            <freejoint/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="0.7 -0.3 0.4 -0.6 0.8 -0.2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    max_err = 0.0
    for _ in range(20):
      d.qfrc_fluid.fill_(wp.inf)
      wp.capture_launch(capture.graph)
      mujoco.mj_step(mjm, mjd)

      warp_force = d.qfrc_fluid.numpy()[0]
      mj_force = mjd.qfrc_fluid
      diff = np.abs(warp_force - mj_force)
      max_err = max(max_err, float(np.max(diff)))

    self.assertLess(max_err, 5e-4)

  def test_fluid_zero_mass_body(self):
    """Tests fluid forces for zero mass body."""
    _, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option density="1.2" viscosity="0.1"/>
        <worldbody>
          <geom name="floor" type="plane" size="10 10 0.1"/>
          <!-- empty body with freejoint but child has the mass -->
          <body name="empty_root" pos="0 0 0.5">
            <freejoint/>
            <body name="child" pos="0.1 0 0">
              <geom type="sphere" size="0.1" mass="1"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
    """,
    )

    for arr in (d.qfrc_fluid, d.qfrc_passive):
      arr.fill_(wp.inf)

    mjw.passive(m, d)

    _assert_eq(d.qfrc_fluid.numpy()[0], mjd.qfrc_fluid, "qfrc_fluid")
    _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, "qfrc_passive")

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE), gravity=(0, DisableBit.GRAVITY)
  )
  def test_gravcomp(self, jacobian, gravity):
    """Tests gravity compensation."""
    _, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="1 2 3">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body gravcomp="1">
            <geom type="sphere" size=".1" pos="1 0 0"/>
            <joint name="joint0" type="hinge" axis="0 1 0" actuatorgravcomp="true"/>
          </body>
          <body gravcomp="1">
            <geom type="sphere" size=".1"/>
            <joint name="joint1" type="hinge" axis="1 0 0"/>
            <joint type="hinge" axis="0 1 0"/>
            <joint type="hinge" axis="0 0 1"/>
          </body>
          <body gravcomp="1">
            <geom type="sphere" size=".1"/>
            <joint type="hinge" axis="0 1 0"/>
          </body>
          <body gravcomp="0">
            <geom type="sphere" size=".1"/>
            <joint type="hinge" axis="0 1 0"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="joint0"/>
          <motor joint="joint1"/>
        </actuator>
      </mujoco>
    """,
      overrides={"opt.disableflags": DisableBit.CONTACT | gravity, "opt.jacobian": jacobian},
    )

    for arr in (d.qfrc_passive, d.qfrc_gravcomp, d.qfrc_actuator):
      arr.zero_()

    mjw.passive(m, d)
    mjw.fwd_actuation(m, d)

    _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, "qfrc_passive")
    _assert_eq(d.qfrc_gravcomp.numpy()[0], mjd.qfrc_gravcomp, "qfrc_gravcomp")
    _assert_eq(d.qfrc_actuator.numpy()[0], mjd.qfrc_actuator, "qfrc_actuator")

  def test_polynomial_stiffness(self):
    """Tests polynomial stiffness."""
    xml = """
    <mujoco model="Polynomial Stiffness">
      <default>
        <geom condim="3"/>
        <site rgba="0 .8 0 .5" size=".03"/>
        <tendon width=".01" rgba=".9 .9 .9 1" springlength="0 .3"/>
        <default class="box">
          <geom type="box" size=".2 .2 .2" mass="5"/>
        </default>
      </default>
      <worldbody>
        <geom type="plane" size="3 3 .01"/>
        <light directional="true" diffuse=".4 .4 .4" specular="0 0 0" pos="0 0 5" dir="0 0 -1" castshadow="false"/>
        <site name="anchor_linear"    pos="-1.5 0 2"/>
        <site name="anchor_quadratic" pos="-.5  0 2"/>
        <site name="anchor_cubic"     pos=".5   0 2"/>
        <site name="anchor_combi"     pos="1.5  0 2"/>
        <body name="linear" pos="-1.5 0 1.5">
          <freejoint/>
          <geom class="box" rgba=".2 .6 1 1"/>
          <site name="hook_linear" pos="0 0 .2"/>
        </body>
        <body name="quadratic" pos="-.5 0 1.5">
          <freejoint/>
          <geom class="box" rgba="1 .4 .1 1"/>
          <site name="hook_quadratic" pos="0 0 .2"/>
        </body>
        <body name="cubic" pos=".5 0 1.5">
          <freejoint/>
          <geom class="box" rgba=".2 .8 .2 1"/>
          <site name="hook_cubic" pos="0 0 .2"/>
        </body>
        <body name="combi" pos="1.5 0 1.5">
          <freejoint/>
          <geom class="box" rgba=".8 .2 .8 1"/>
          <site name="hook_combi" pos="0 0 .2"/>
        </body>
      </worldbody>
      <tendon>
        <spatial name="linear" stiffness="100">
          <site site="anchor_linear"/>
          <site site="hook_linear"/>
        </spatial>
        <spatial name="quadratic" stiffness="0 200">
          <site site="anchor_quadratic"/>
          <site site="hook_quadratic"/>
        </spatial>
        <spatial name="cubic" stiffness="0 0 300">
          <site site="anchor_cubic"/>
          <site site="hook_cubic"/>
        </spatial>
        <spatial name="combination" stiffness="100 -400 400">
          <site site="anchor_combi"/>
          <site site="hook_combi"/>
        </spatial>
      </tendon>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)

    mjw.passive(m, d)

    _assert_eq(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, "qfrc_spring")
    _assert_eq(d.qfrc_damper.numpy()[0], mjd.qfrc_damper, "qfrc_damper")
    _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, "qfrc_passive")

  def test_polynomial_stiffness_joint(self):
    """Tests polynomial stiffness for joints."""
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint type="slide" stiffness="2 3 4"/>
          <geom size="1" mass="1"/>
        </body>
      </worldbody>
      <keyframe>
        <key qpos="0.5"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)
    d.qfrc_spring.fill_(wp.inf)
    mjw.passive(m, d)
    _assert_eq(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, "qfrc_spring")

  def test_polynomial_damping_joint(self):
    """Tests polynomial damping for joints."""
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint type="slide" damping="2 3 4"/>
          <geom size="1" mass="1"/>
        </body>
      </worldbody>
      <keyframe>
        <key qvel="0.5"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)
    d.qfrc_damper.zero_()
    mjw.passive(m, d)
    _assert_eq(d.qfrc_damper.numpy()[0], mjd.qfrc_damper, "qfrc_damper")

  def test_polynomial_stiffness_fixed_tendon(self):
    """Tests polynomial stiffness for fixed tendons."""
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint type="slide" name="j"/>
          <geom size="1" mass="1"/>
        </body>
      </worldbody>
      <tendon>
        <fixed stiffness="10 5 1">
          <joint joint="j" coef="1"/>
        </fixed>
      </tendon>
      <keyframe>
        <key qpos="2"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)
    d.qfrc_spring.fill_(wp.inf)
    mjw.passive(m, d)
    _assert_eq(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, "qfrc_spring")

  def test_polynomial_damping_tendon(self):
    """Tests polynomial damping for tendons."""
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <joint type="slide" name="j"/>
          <geom size="1" mass="1"/>
        </body>
      </worldbody>
      <tendon>
        <fixed damping="10 5 1">
          <joint joint="j" coef="1"/>
        </fixed>
      </tendon>
      <keyframe>
        <key qvel="2"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)
    d.qfrc_damper.fill_(wp.inf)
    mjw.passive(m, d)
    _assert_eq(d.qfrc_damper.numpy()[0], mjd.qfrc_damper, "qfrc_damper")

  # TODO(team): remove version check once mujoco >= 4.0.2 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.0.2"), "Requires MuJoCo >= 4.0.2")
  @parameterized.product(nworld=(1, 2), disableflags=(0, DisableBit.SPRING, DisableBit.DAMPER))
  def test_tendon_cable(self, nworld, disableflags):
    """Tests the pull-only spring-damper of spatial tendons with springlength 0 L."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <site name="a0"/>
          <site name="a1" pos="0 1 0"/>
          <site name="a2" pos="0 2 0"/>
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
          <body pos="1 2 0">
            <joint name="j2" type="slide" axis="1 0 0"/>
            <geom size=".05"/>
            <site name="s2"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="100 300 0" damping="20 4 2" springlength="0 .9" springyield="0.05">
            <site site="a0"/>
            <site site="s0"/>
          </spatial>
          <spatial stiffness="100 -2000 0" damping="20" springlength="0 .9">
            <site site="a1"/>
            <site site="s1"/>
          </spatial>
          <spatial name="actuated" stiffness="50" springlength="0 .9">
            <site site="a2"/>
            <site site="s2"/>
          </spatial>
          <spatial stiffness="100" damping="20" springlength="0 0">
            <site site="a2"/>
            <site site="s2"/>
          </spatial>
          <fixed stiffness="100" damping="20" springlength="0 .9">
            <joint joint="j2" coef="1"/>
          </fixed>
        </tendon>
        <actuator>
          <general tendon="actuated" damping="5"/>
        </actuator>
        <keyframe>
          <key qpos=".02 .2 .05" qvel="-1 .5 2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      overrides={"opt.disableflags": disableflags},
    )

    # world 1: slack and lengthening at large velocity; plastic cable with nonzero plasticadr
    padr = mjm.tendon_plasticadr[0]
    self.assertGreater(padr, 0)
    qpos = np.tile(mjd.qpos, (nworld, 1))
    qvel = np.tile(mjd.qvel, (nworld, 1))
    plastic = np.tile(mjd.plastic, (nworld, 1))
    plastic[:, 0] = 0.2
    plastic[0, padr + 1] = 0.94
    if nworld == 2:
      qpos[1] = [-0.2, -0.07, 0.3]
      qvel[1] = [3.0, 1e6, -0.4]
      plastic[1, padr + 1] = 0.96
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.plastic.assign(plastic)
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)

    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)
    mjw.passive(m, d)

    qfrc_spring = d.qfrc_spring.numpy()
    qfrc_damper = d.qfrc_damper.numpy()
    qfrc_passive = d.qfrc_passive.numpy()
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mjd.qvel[:] = qvel[w]
      mjd.plastic[:] = plastic[w]
      mujoco.mj_forward(mjm, mjd)
      _assert_eq(qfrc_spring[w], mjd.qfrc_spring, f"qfrc_spring_world_{w}")
      _assert_eq(qfrc_damper[w], mjd.qfrc_damper, f"qfrc_damper_world_{w}")
      _assert_eq(qfrc_passive[w], mjd.qfrc_passive, f"qfrc_passive_world_{w}")
    if nworld == 2 and not disableflags & DisableBit.SPRING:
      self.assertFalse(np.allclose(qfrc_passive[0], qfrc_passive[1]))

  def test_tendon_cable_overflow(self):
    """Tests that extreme/overflowing cable spring and damper terms produce no NaNs."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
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
    inf = np.float32(np.inf)

    cases = [
      ("sat_dD_inf", 1.0, 1.0, (0.0, 0.0), 1.0, 0.0, (huge, 0.0), -1.0, -2.0),
      ("sat_D_inf", 1.0, 1.0, (0.0, 0.0), half_inf, 0.0, (0.0, 1.0), -1.0, -2.0),
      ("sat_neg_dS_inf", 1.0, 0.0, (huge, 0.0), -half_inf, 0.0, (0.0, 1.0), -huge, huge),
      ("S_inf_D_ninf", scale, gain, (0.0, 0.0), -scale, gain, (0.0, 0.0), -inf, inf),
      ("S_inf_D_inf", scale, gain, (0.0, 0.0), scale, gain, (0.0, 0.0), -inf, -inf),
      ("S_inf_D_zero", scale, gain, (0.0, 0.0), 0.0, 0.0, (0.0, 0.0), -inf, 0.0),
      ("S_inf_D_pos", scale, gain, (0.0, 0.0), 1.0, 10.0, (0.0, 0.0), -inf, -10.0),
      ("S_inf_D_neg", scale, gain, (0.0, 0.0), -1.0, 10.0, (0.0, 0.0), -inf, 10.0),
      ("cubic_S_inf_D_zero", half_inf, 0.0, (0.0, 1.0), 0.0, 0.0, (0.0, 0.0), -inf, 0.0),
      ("undamped_v_inf", 1.0, 10.0, (0.0, 0.0), inf, 0.0, (0.0, 0.0), -10.0, 0.0),
      ("undamped_v_ninf", 1.0, 10.0, (0.0, 0.0), -inf, 0.0, (0.0, 0.0), -10.0, 0.0),
      ("S_inf_undamped_v_inf", scale, gain, (0.0, 0.0), inf, 0.0, (0.0, 0.0), -inf, 0.0),
      ("small_D_pos", 1.0, 1.0, (0.0, 0.0), 1e-6, 1.0, (0.0, 0.0), -1.0, -1e-6),
      ("small_D_neg", 1.0, 1.0, (0.0, 0.0), -1e-6, 1.0, (0.0, 0.0), -1.0, 1e-6),
    ]
    for name, x, k, sp, v, b, dp, exp_fs, exp_fd in cases:
      d.ten_length.assign(np.array([[np.float32(1.0 + x)]], dtype=np.float32))
      d.ten_velocity.assign(np.array([[np.float32(v)]], dtype=np.float32))
      m.tendon_stiffness.assign(np.array([[np.float32(k)]], dtype=np.float32))
      m.tendon_stiffnesspoly.assign(np.array([[sp]], dtype=np.float32))
      m.tendon_damping.assign(np.array([[np.float32(b)]], dtype=np.float32))
      m.tendon_dampingpoly.assign(np.array([[dp]], dtype=np.float32))
      for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
        arr.fill_(wp.inf)
      mjw.passive(m, d)
      fs = d.qfrc_spring.numpy()[0, 0]
      fd = d.qfrc_damper.numpy()[0, 0]
      self.assertFalse(np.isnan(fs), name)
      self.assertFalse(np.isnan(fd), name)
      self.assertEqual(fs, np.float32(exp_fs), name)
      self.assertEqual(fd, np.float32(exp_fd), name)

    # Undamped taut cable with infinite velocity matches MuJoCo C mj_tendonCable
    for v in (np.inf, -np.inf):
      mjm.tendon_stiffness[0] = 10.0
      mjm.tendon_stiffnesspoly[0] = 0.0
      mjm.tendon_damping[0] = 0.0
      mjm.tendon_dampingpoly[0] = 0.0
      mjd.ten_length[0] = 2.0
      mjd.ten_velocity[0] = v
      mujoco.mj_passive(mjm, mjd)
      m.tendon_stiffness.assign(np.array([[10.0]], dtype=np.float32))
      m.tendon_stiffnesspoly.assign(np.array([[(0.0, 0.0)]], dtype=np.float32))
      m.tendon_damping.assign(np.array([[0.0]], dtype=np.float32))
      m.tendon_dampingpoly.assign(np.array([[(0.0, 0.0)]], dtype=np.float32))
      d.ten_length.assign(np.array([[2.0]], dtype=np.float32))
      d.ten_velocity.assign(np.array([[np.float32(v)]], dtype=np.float32))
      for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
        arr.fill_(wp.inf)
      mjw.passive(m, d)
      self.assertEqual(d.qfrc_spring.numpy()[0, 0], np.float32(mjd.qfrc_spring[0]))
      self.assertEqual(d.qfrc_damper.numpy()[0, 0], np.float32(mjd.qfrc_damper[0]))
      self.assertEqual(d.qfrc_passive.numpy()[0, 0], np.float32(mjd.qfrc_passive[0]))

  # TODO(team): remove version check once mujoco >= 4.0.2 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.0.2"), "cable tendons require mujoco>=4.0.2")
  def test_tendon_cable_runtime_lengthspring(self):
    """Runtime tendon_lengthspring edits dynamically toggle cable vs non-cable physics."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <site name="a0"/>
          <body pos="0.4 0 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size="0.05" mass="0.5"/>
            <site name="s0"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="200" damping="6" springlength="0.1 0.5">
            <site site="a0"/>
            <site site="s0"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=2,
      batch_sizes={"tendon_lengthspring": 2},
    )
    d.qpos.assign(np.array([[-0.1], [-0.1]], dtype=np.float32))
    d.qvel.assign(np.array([[-2.0], [-2.0]], dtype=np.float32))
    mjd.qpos[:] = [-0.1]
    mjd.qvel[:] = [-2.0]

    for w0_ls, w1_ls in (([0.0, 0.5], [0.4, 0.5]), ([0.4, 0.5], [0.0, 0.5])):
      m.tendon_lengthspring.assign(np.array([[w0_ls], [w1_ls]], dtype=np.float32))
      for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
        arr.fill_(wp.inf)
      mjw.forward(m, d)
      for w, ls in enumerate((w0_ls, w1_ls)):
        mjm.tendon_lengthspring[0] = ls
        mujoco.mj_forward(mjm, mjd)
        if ls[0] == 0.0:
          self.assertEqual(d.qfrc_spring.numpy()[w, 0], 0.0)
          self.assertEqual(d.qfrc_damper.numpy()[w, 0], 0.0)
        _assert_eq(d.qfrc_spring.numpy()[w], mjd.qfrc_spring, f"qfrc_spring_w{w}_{ls}")
        _assert_eq(d.qfrc_damper.numpy()[w], mjd.qfrc_damper, f"qfrc_damper_w{w}_{ls}")
        _assert_eq(d.qfrc_passive.numpy()[w], mjd.qfrc_passive, f"qfrc_passive_w{w}_{ls}")

  def test_polynomial_stiffness_energy(self):
    """Tests energy conservation with polynomial stiffness."""
    xml = """
    <mujoco>
      <option timestep="0.0001">
        <flag energy="enable"/>
      </option>
      <worldbody>
        <body>
          <joint type="slide" stiffness="10 5 1"/>
          <geom size="1" mass="1"/>
        </body>
      </worldbody>
      <keyframe>
        <key qpos="2"/>
      </keyframe>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)

    d.energy.fill_(wp.inf)
    mjw.forward(m, d)
    e0 = d.energy.numpy()[0]
    total_energy = e0[0] + e0[1]

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(10):
      wp.capture_launch(capture.graph)
      e = d.energy.numpy()[0]
      self.assertAlmostEqual(e[0] + e[1], total_energy, delta=0.005)

  def test_thin_ellipsoid_fluid(self):
    """Verify that thin ellipsoid geoms do not diverge due to underflow in proj_denom."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" density="1000" viscosity="0.0013"/>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="ellipsoid" size="0.0035 0.0005 0.03" mass="1" fluidshape="ellipsoid" fluidcoef="0.4 7.79 2.81 3.84 0.27"/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="2.0 1.0 0.5 0.0 0.0 0.0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    d.qfrc_fluid.fill_(wp.inf)
    mjw.forward(m, d)
    self.assertTrue(np.isfinite(d.qfrc_fluid.numpy()[0]).all())
    np.testing.assert_allclose(d.qfrc_fluid.numpy()[0], mjd.qfrc_fluid, atol=5e-4, rtol=5e-4)

  def test_kutta_lift_low_speed_scaling(self):
    """Verify exact v^2 scaling of Kutta lift at low speeds."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option density="1.225"/>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="ellipsoid" size=".025 .01 .001" euler="0 -30 0"
                  fluidshape="ellipsoid"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    # reference lift/v^2 at v = 10 m/s
    qvel = np.zeros(mjm.nv, dtype=float)
    qvel[0] = 10.0
    mjd.qvel[0] = 10.0
    wp.copy(d.qvel, wp.array([qvel], dtype=float))

    with wp.ScopedCapture() as capture:
      mjw.forward(m, d)

    mujoco.mj_forward(mjm, mjd)
    d.qfrc_fluid.fill_(wp.inf)
    wp.capture_launch(capture.graph)

    warp_force = d.qfrc_fluid.numpy()[0]
    np.testing.assert_allclose(warp_force, mjd.qfrc_fluid, atol=1e-6, rtol=1e-5)

    ref_lift_coeff = warp_force[2] / (10.0 * 10.0)
    self.assertGreater(ref_lift_coeff, 0.0)

    # verify exact v^2 scaling at low speeds (1 m/s, 0.1 m/s, 1 cm/s, 1 mm/s)
    for v in (1.0, 0.1, 0.01, 0.001):
      qvel[0] = v
      wp.copy(d.qvel, wp.array([qvel], dtype=float))
      d.qfrc_fluid.fill_(wp.inf)
      wp.capture_launch(capture.graph)
      lift_coeff = d.qfrc_fluid.numpy()[0, 2] / (v * v)
      np.testing.assert_allclose(lift_coeff, ref_lift_coeff, atol=1e-12 * ref_lift_coeff, rtol=1e-5)

  def test_adhesion_gap_force(self):
    """Test contact creation and passive attraction in the gap band without collision."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <geom type="sphere" size="0.1" pos="0 0 0"/>
          <body pos="0 0 0.22">
            <geom type="sphere" size="0.1" gap="0.05" adhesion="8.0"/>
            <joint type="free"/>
          </body>
        </worldbody>
      </mujoco>
      """,
    )
    d.nacon.fill_(-1)
    d.contact.dim.fill_(-1)
    d.contact.adhesion.fill_(wp.inf)
    d.qfrc_adhesion.fill_(wp.inf)

    mjw.collision(m, d)
    mjw.passive(m, d)

    self.assertGreater(d.nacon.numpy()[0], 0)
    self.assertEqual(d.contact.adhesion.numpy()[0], 8.0)
    self.assertEqual(d.contact.dim.numpy()[0], 1)
    self.assertGreater(np.linalg.norm(d.qfrc_adhesion.numpy()[0]), 0)

  def test_adhesion_capture_dynamics(self):
    """Test dynamic capture of a body released inside the adhesion gap band."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <geom type="sphere" size="0.1" pos="0 0 0"/>
          <body pos="0 0 0.22">
            <geom type="sphere" size="0.1" gap="0.05" adhesion="20.0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    d.nacon.fill_(-1)
    d.contact.dim.fill_(-1)
    d.contact.adhesion.fill_(wp.inf)
    d.qfrc_adhesion.fill_(wp.inf)

    mjw.collision(m, d)
    mjw.passive(m, d)

    self.assertEqual(d.nacon.numpy()[0], 1)
    self.assertEqual(d.contact.dim.numpy()[0], 1)
    self.assertEqual(d.contact.adhesion.numpy()[0], 20.0)
    self.assertGreater(np.linalg.norm(d.qfrc_adhesion.numpy()[0]), 0)

  def test_adhesion_resting_penetration_equivalence(self):
    """Verify resting penetration equilibrium and passive adhesion forces match MuJoCo."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 -9.81"/>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <body pos="0 0 0.1">
            <geom type="sphere" size="0.1" adhesion="15.0"/>
            <joint type="free"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    d.qfrc_adhesion.fill_(wp.inf)
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    np.testing.assert_allclose(d.qpos.numpy()[0], mjd.qpos, atol=1e-3)
    np.testing.assert_allclose(
      d.qfrc_adhesion.numpy()[0],
      mjd.qfrc_passive,
      atol=1e-3,
    )

  @parameterized.parameters(
    (0, True),
    (DisableBit.SPRING, True),
    (DisableBit.DAMPER, True),
    (DisableBit.CONSTRAINT, False),
    (DisableBit.CONTACT, False),
  )
  def test_adhesion_disableflags(self, disableflags, adhesion_expected):
    """Verify adhesion passive force logic respects DisableBit.CONTACT."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <geom type="sphere" size="0.1" adhesion="5.0"/>
          <body pos="0 0 0.15">
            <freejoint/>
            <geom type="sphere" size="0.1" adhesion="3.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
    )
    d.qfrc_adhesion.fill_(wp.inf)
    m.opt.disableflags |= disableflags
    mjw.collision(m, d)
    mjw.passive(m, d)

    if adhesion_expected:
      self.assertGreater(np.linalg.norm(d.qfrc_adhesion.numpy()[0]), 0)
    else:
      self.assertEqual(np.linalg.norm(d.qfrc_adhesion.numpy()[0]), 0)

  def test_adhesion_mutual_attraction_two_dynamic_bodies(self):
    """Verify mutual attraction and qfrc_passive parity between two free-floating bodies."""
    _, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <body name="b1" pos="0 0 0">
            <geom name="g1" type="sphere" size="0.1" adhesion="5.0"/>
            <joint name="j1" type="free"/>
          </body>
          <body name="b2" pos="0 0 0.15">
            <geom name="g2" type="sphere" size="0.1" adhesion="3.0"/>
            <joint name="j2" type="free"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    d.qfrc_adhesion.fill_(wp.inf)
    d.qfrc_passive.fill_(wp.inf)
    mjw.forward(m, d)

    # Lower sphere pulled +z towards upper sphere; upper sphere pulled -z towards lower sphere.
    _assert_eq(d.qfrc_adhesion.numpy()[0], mjd.qfrc_passive, "qfrc_adhesion")
    _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, "qfrc_passive")

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    condim=(1, 3, 4, 6),
  )
  def test_adhesion_pyramidal_aref(self, cone, condim):
    """Verify efc_aref for adhesive contacts across cone types and condim."""
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <body pos="0 0 0.09">
            <geom type="sphere" size="0.1" condim="{condim}" adhesion="12.0"/>
            <joint type="free"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.cone": cone},
    )
    d.nefc.fill_(-1)
    d.efc.aref.fill_(wp.inf)
    mjw.forward(m, d)

    nefc = mjd.nefc
    self.assertGreater(nefc, 0)
    _assert_eq(d.efc.aref.numpy()[0, :nefc], mjd.efc_aref[:nefc], "efc_aref")

  @parameterized.parameters("Euler", "RK4", "implicitfast", "discrete")
  def test_spring_plastic(self, integrator):
    """Verify plastic springs for joints and tendons match MuJoCo across integrators."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0" timestep="0.005" integrator="{integrator}">
          <flag energy="enable"/>
        </option>
        <worldbody>
          <site name="s0"/>
          <body name="b_slide">
            <joint name="j_slide" type="slide" axis="1 0 0" stiffness="20" springref="0.1" springyield="0.05" damping="0.5"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
            <site name="s1"/>
          </body>
          <body name="b_hinge" pos="0 1 0">
            <joint name="j_hinge" stiffness="15" springref="-0.1" springyield="0.08" damping="0.3"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
          <body name="b_ball" pos="0 2 0">
            <joint name="j_ball" type="ball" stiffness="12" springyield="0.06" damping="0.2"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t_fixed" stiffness="25" springlength="0 0.05" springyield="0.04" damping="0.2">
            <joint joint="j_slide" coef="1.0"/>
            <joint joint="j_hinge" coef="-0.5"/>
          </fixed>
          <spatial name="t_spatial" stiffness="30" springlength="0.05 0.1" springyield="0.03" damping="0.2">
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
        </tendon>
        <keyframe>
          <key qpos="0.25 -0.3 0.98 0.15 0.12 -0.05"
               qvel="0.4 -0.5 0.3 -0.2 0.1"
               plastic="0.12 -0.12 1 0 0 0 0 0.06 0.05 0.11"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    self.assertGreater(m.nplastic, 0)
    _assert_eq(d.plastic.numpy()[0], mjd.plastic, "initial_plastic")

    for step_idx in range(15):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)
      mujoco.mj_rnePostConstraint(mjm, mjd)
      mjw.rne_postconstraint(m, d)
      mujoco.mj_energyPos(mjm, mjd)
      mjw.energy_pos(m, d)

      _assert_eq(d.plastic.numpy()[0], mjd.plastic, f"plastic_step_{step_idx}")
      _assert_eq(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, f"qfrc_spring_step_{step_idx}")
      _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, f"qfrc_passive_step_{step_idx}")
      _assert_eq(d.qpos.numpy()[0], mjd.qpos, f"qpos_step_{step_idx}")
      _assert_eq(d.qvel.numpy()[0], mjd.qvel, f"qvel_step_{step_idx}")
      _assert_eq(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, f"cfrc_ext_step_{step_idx}")
      _assert_eq(d.energy.numpy()[0, 0], mjd.energy[0], f"energy_pos_step_{step_idx}")

    # Verify State.PLASTIC get_state / set_state and reset_data
    size = mujoco.mj_stateSize(mjm, mujoco.mjtState.mjSTATE_PLASTIC)
    mj_state = np.zeros(size)
    mujoco.mj_getState(mjm, mjd, mj_state, mujoco.mjtState.mjSTATE_PLASTIC)
    mjw_state = wp.zeros((d.nworld, size), dtype=float)
    mjw.get_state(m, d, mjw_state, mjw.State.PLASTIC)
    _assert_eq(mjw_state.numpy()[0], mj_state, "get_state_plastic")

    mujoco.mj_resetData(mjm, mjd)
    mjw.reset_data(m, d)
    _assert_eq(d.plastic.numpy()[0], mjd.plastic, "reset_plastic")

    mujoco.mj_setState(mjm, mjd, mj_state, mujoco.mjtState.mjSTATE_PLASTIC)
    mjw.set_state(m, d, mjw_state, mjw.State.PLASTIC)
    _assert_eq(d.plastic.numpy()[0], mjd.plastic, "set_state_plastic")

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters("Euler", "RK4", "discrete")
  def test_flex_plastic(self, integrator):
    """Verify plastic 2D and 3D non-interpolated flexes match MuJoCo across integrators."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0" timestep="0.005" integrator="{integrator}"/>
        <worldbody>
          <flexcomp name="tet" type="direct" dim="3" mass="1"
                    point="0 0 0  1 0 0  0 1 0  0 0 1" element="0 1 2 3">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="500" poisson="0.25" damping="0.05" yield="0.04"/>
            <pin id="0 1 2"/>
          </flexcomp>
          <flexcomp name="shell" type="direct" dim="2" mass="1"
                    point="2 0 0  3 0 0  2.5 0.5 0  2.5 -0.5 0"
                    element="0 1 2  0 3 1">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="500" poisson="0.3" thickness="0.02" elastic2d="both" damping="0.05" yield="0.002"/>
            <pin id="0 1 2"/>
          </flexcomp>
          <flexcomp name="shell_bend" type="direct" dim="2" mass="1"
                    point="4 0 0  5 0 0  4.5 0.5 0  4.5 -0.5 0"
                    element="0 1 2  0 3 1">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="500" poisson="0.3" thickness="0.02" elastic2d="bend" damping="0.05" yield="0.002"/>
            <pin id="0 1 2"/>
          </flexcomp>
        </worldbody>
        <keyframe>
          <key qpos="0.1 -0.15 0.25  0.05 -0.2 0.35  0.0 0.0 0.25"
               qvel="0.2 -0.3 0.4  -0.1 0.25 0.5  0.0 0.0 0.3"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    self.assertEqual(m.nplastic, 22)  # 6 (tet) + 11 (shell stretch+bend) + 5 (shell_bend)
    for step_idx in range(10):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)

      _assert_eq(d.plastic.numpy()[0], mjd.plastic, f"plastic_step_{step_idx}")
      _assert_eq(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, f"qfrc_spring_step_{step_idx}")
      _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, f"qfrc_passive_step_{step_idx}")
      _assert_eq(d.qpos.numpy()[0], mjd.qpos, f"qpos_step_{step_idx}")
      _assert_eq(d.qvel.numpy()[0], mjd.qvel, f"qvel_step_{step_idx}")

    mujoco.mj_resetData(mjm, mjd)
    mjw.reset_data(m, d)
    _assert_eq(d.plastic.numpy()[0], mjd.plastic, "reset_flex_plastic")

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  def test_flex3d_plastic_yield_onset(self):
    """3D full-DOF yield onset on small tets stays finite in float32."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" integrator="Euler" timestep="0"/>
        <worldbody>
          <flexcomp name="tet" type="direct" dim="3" mass="1"
                    point="0 0 0  0.01 0 0  0 0.01 0  0 0 0.01" element="0 1 2 3">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="1e5" poisson="0.0" damping="0.01" yield="0.003"/>
            <pin id="0 1 2"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )
    yielded = False
    for i in range(20):
      dz = 0.01 * (0.004488 + 5e-7 * i)
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[2] = dz
      mujoco.mj_step(mjm, mjd)

      mjw.reset_data(m, d)
      qpos = d.qpos.numpy()
      qpos[0, 2] = dz
      d.qpos.assign(qpos)
      mjw.step(m, d)

      plastic = d.plastic.numpy()[0]
      self.assertTrue(np.all(np.isfinite(plastic)), f"non-finite plastic at i={i}")
      self.assertTrue(np.all(np.isfinite(d.qacc.numpy()[0])), f"non-finite qacc at i={i}")
      _assert_eq(plastic, mjd.plastic, f"plastic_i_{i}")
      if np.any(plastic != 0):
        yielded = True
    self.assertTrue(yielded)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1.dev0"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters("Euler", "discrete")
  def test_flex_plastic_stretch_bend_yield(self, integrator):
    """Verify separate stretching and bending yield strains of 2D flexes match MuJoCo."""
    yields = ("1 0.002", "0.002 1", "0 0.002", "0.002 0", "1 1")
    shells = ""
    for i, yield_ in enumerate(yields):
      x = 2 * i
      shells += f"""
          <flexcomp name="shell{i}" type="direct" dim="2" mass="1"
                    point="{x} 0 0  {x + 1} 0 0  {x + 0.5} 0.5 0  {x + 0.5} -0.5 0"
                    element="0 1 2  0 3 1">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="500" poisson="0.3" thickness="0.02" elastic2d="both" damping="0.05" yield="{yield_}"/>
            <pin id="0 1 2"/>
          </flexcomp>"""
    qpos = "  ".join(["0 -0.15 0.25"] * len(yields))
    qvel = "  ".join(["0 -0.3 0.4"] * len(yields))
    mjm, mjd, _, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0" timestep="0.005" integrator="{integrator}"/>
        <worldbody>{shells}
        </worldbody>
        <keyframe>
          <key qpos="{qpos}" qvel="{qvel}"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    # only modes with positive yield strain have plastic state; zero yield strains of plastic modes
    # of the last shell at runtime are full plastic flow
    np.testing.assert_array_equal(mjm.flex_plasticmode, [3, 3, 1, 2, 3])
    self.assertEqual(mjm.nplastic, 44)  # 11 + 11 + 5 + 6 + 11
    mjm.flex_yield[4] = 0.0
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd)

    for step_idx in range(10):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)

      _assert_eq(d.plastic.numpy()[0], mjd.plastic, f"plastic_step_{step_idx}")
      _assert_eq(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, f"qfrc_spring_step_{step_idx}")
      _assert_eq(d.qpos.numpy()[0], mjd.qpos, f"qpos_step_{step_idx}")
      _assert_eq(d.qvel.numpy()[0], mjd.qvel, f"qvel_step_{step_idx}")

    # each shell yields only in the modes with a small threshold
    plastic = d.plastic.numpy()[0]
    stretch_yields = []
    bend_yields = []
    for f in range(mjm.nflex):
      adr = mjm.flex_plasticadr[f]
      mode = mjm.flex_plasticmode[f]
      nstretch = 6 if mode & 2 else 0
      nbend = 5 if mode & 1 else 0
      stretch_yields.append(bool(np.any(plastic[adr : adr + nstretch] != 0)))
      bend_yields.append(bool(np.any(plastic[adr + nstretch : adr + nstretch + nbend] != 0)))
    self.assertEqual(stretch_yields, [False, True, False, True, True])
    self.assertEqual(bend_yields, [True, False, True, False, True])

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.1.1.dev0") or not hasattr(mujoco.MjModel, "nflexcagevert"),
    "Requires MuJoCo >= 4.1.1",
  )
  @parameterized.parameters("Euler", "RK4")
  def test_flex_interp_plastic(self, integrator):
    """Verify plastic 2D and 3D non-cubic interpolated flexes match MuJoCo across integrators."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0" timestep="0.005" integrator="{integrator}"/>
        <worldbody>
          <flexcomp name="box" type="grid" dim="3" dof="trilinear"
                    count="2 2 2" cellcount="1 1 1" spacing="2 1 0.5" mass="1">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="500" poisson="0.25" damping="0.05" yield="0.04"/>
            <pin id="0 1 2 3"/>
          </flexcomp>
          <flexcomp name="shell" type="grid" dim="3" pos="3 0 0" dof="trilinear"
                    count="2 2 2" cellcount="1 1 1" spacing="2 1 0.5" mass="1">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="500" poisson="0.3" thickness="0.02" elastic2d="both" damping="0.05" yield="0.04"/>
            <pin id="0 1 2 3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )

    self.assertEqual(m.nplastic, 60)  # 6 (3D cell) + 36 (12 cage tris * 3) + 18 (18 cage edges)
    rng = np.random.default_rng(42)
    mjd.qpos[:] = rng.uniform(-0.25, 0.25, size=mjm.nq)
    mjd.qvel[:] = rng.uniform(-0.3, 0.3, size=mjm.nv)
    mujoco.mj_forward(mjm, mjd)
    d = mjw.put_data(mjm, mjd)

    for step_idx in range(10):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)

      _assert_eq(d.plastic.numpy()[0], mjd.plastic, f"interp_plastic_step_{step_idx}")
      _assert_eq(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, f"interp_qfrc_spring_step_{step_idx}")
      _assert_eq(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, f"interp_qfrc_passive_step_{step_idx}")
      _assert_eq(d.qpos.numpy()[0], mjd.qpos, f"interp_qpos_step_{step_idx}")
      _assert_eq(d.qvel.numpy()[0], mjd.qvel, f"interp_qvel_step_{step_idx}")

  @parameterized.parameters(1, 2)
  def test_gravcomp_runtime_update(self, nworld):
    """Tests runtime updates to body_gravcomp and gravity inside a captured graph."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="1 2 -3">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body>
            <joint name="j0" axis="0 1 0" actuatorgravcomp="true"/>
            <geom size=".1" pos=".2 0 0"/>
            <body pos=".3 0 0">
              <joint type="ball"/>
              <joint type="slide" axis="1 0 0"/>
              <geom size=".1" pos=".1 .1 0"/>
            </body>
          </body>
        </worldbody>
        <actuator>
          <motor joint="j0"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      batch_sizes={"body_gravcomp": nworld},
    )

    with wp.ScopedCapture() as capture:
      mjw.set_const(m, d)
      mjw.passive(m, d)
      mjw.fwd_actuation(m, d)

    for arr in (d.qfrc_gravcomp, d.qfrc_passive, d.qfrc_actuator):
      arr.fill_(wp.inf)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(d.qfrc_gravcomp.numpy(), 0.0)

    gravcomp = np.tile(np.array([0.0, 0.5, 1.0], dtype=np.float32), (nworld, 1))
    if nworld == 2:
      gravcomp[1] = [0.0, 1.0, 0.25]
    gravity = np.array([[-2.0, 1.0, -4.0]], dtype=np.float32)
    m.body_gravcomp.assign(gravcomp)
    m.opt.gravity.assign(gravity)

    for arr in (d.qfrc_gravcomp, d.qfrc_passive, d.qfrc_actuator):
      arr.fill_(wp.inf)
    wp.capture_launch(capture.graph)

    qfrc_gravcomp = d.qfrc_gravcomp.numpy()
    qfrc_passive = d.qfrc_passive.numpy()
    qfrc_actuator = d.qfrc_actuator.numpy()
    mjm.opt.gravity[:] = gravity[0]
    for w in range(nworld):
      mjm.body_gravcomp[:] = gravcomp[w]
      mujoco.mj_setConst(mjm, mjd)
      mujoco.mj_passive(mjm, mjd)
      mujoco.mj_fwdActuation(mjm, mjd)
      _assert_eq(qfrc_gravcomp[w], mjd.qfrc_gravcomp, f"qfrc_gravcomp_world_{w}")
      _assert_eq(qfrc_passive[w], mjd.qfrc_passive, f"qfrc_passive_world_{w}")
      _assert_eq(qfrc_actuator[w], mjd.qfrc_actuator, f"qfrc_actuator_world_{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_gravcomp[0], qfrc_gravcomp[1]))

  # TODO(team): remove version check once mujoco >= 4.0.2 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.0.2.dev0"), "Requires MuJoCo >= 4.0.2")
  @parameterized.product(
    mode=("pinned", "carrier", "reordered_slides", "hinge_vert"),
    nworld=(1, 2),
  )
  def test_flex_passive_pinned_carrier_jacobian(self, mode, nworld):
    """Verify passive flex contact on pinned, carrier, reordered-slide, and hinge vertices."""
    if mode == "pinned":
      mjm, _, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" solver="CG" jacobian="sparse" timestep="0.001"/>
          <worldbody>
            <geom pos="0.01 -0.02 -0.03" size="0.05"/>
            <body name="v0" pos="0 -0.05 0.015">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            </body>
            <body name="v1" pos="0.05 0.05 0.002">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
            </body>
            <body name="v2" pos="-0.05 0.05 0.008">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
            </body>
          </worldbody>
          <deformable>
            <flex name="cloth" body="v0 v1 v2" element="0 1 2" radius="0.01">
              <contact passive="true" selfcollide="none"/>
              <elasticity young="500" thickness="0.005" elastic2d="stretch" damping="0.05"/>
            </flex>
          </deformable>
        </mujoco>
        """,
        nworld=nworld,
      )
    elif mode == "carrier":
      mjm, _, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" solver="CG" jacobian="sparse" timestep="0.001"/>
          <worldbody>
            <geom pos="0.01 -0.02 -0.03" size="0.05"/>
            <body name="carrier" pos="0 0 0.05">
              <inertial pos="0 0 0" mass="0.2" diaginertia="1e-3 1e-3 1e-3"/>
              <joint name="hinge" axis="0 1 0"/>
              <body name="v0" pos="0 -0.05 -0.035">
                <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
                <joint type="slide" axis="1 0 0"/>
                <joint type="slide" axis="0 1 0"/>
                <joint type="slide" axis="0 0 1"/>
              </body>
            </body>
            <body name="v1" pos="0.05 0.05 0.002">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
            </body>
            <body name="v2" pos="-0.05 0.05 0.008">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
            </body>
          </worldbody>
          <deformable>
            <flex name="cloth" body="v0 v1 v2" element="0 1 2" radius="0.01">
              <contact passive="true" selfcollide="none"/>
              <elasticity young="500" thickness="0.005" elastic2d="stretch" damping="0.05"/>
            </flex>
          </deformable>
        </mujoco>
        """,
        nworld=nworld,
      )
    elif mode == "reordered_slides":
      mjm, _, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" solver="CG" jacobian="sparse" timestep="0.001"/>
          <worldbody>
            <geom pos="0.01 -0.02 -0.03" size="0.05"/>
            <body name="v0" pos="0 -0.05 0.015">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="-1 0 0"/>
              <joint type="slide" axis="0 0 1"/>
            </body>
            <body name="v1" pos="0.05 0.05 0.002">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
            </body>
            <body name="v2" pos="-0.05 0.05 0.008">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
            </body>
          </worldbody>
          <deformable>
            <flex name="cloth" body="v0 v1 v2" element="0 1 2" radius="0.01">
              <contact passive="true" selfcollide="none"/>
              <elasticity young="500" thickness="0.005" elastic2d="stretch" damping="0.05"/>
            </flex>
          </deformable>
        </mujoco>
        """,
        nworld=nworld,
      )
    else:
      mjm, _, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" solver="CG" jacobian="sparse" timestep="0.001"/>
          <worldbody>
            <geom pos="0.01 -0.02 -0.03" size="0.05"/>
            <body name="v0" pos="0 -0.05 0.015">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint pos="0.03 0 0" axis="1 1 0"/>
            </body>
            <body name="v1" pos="0.05 0.05 0.002">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
            </body>
            <body name="v2" pos="-0.05 0.05 0.008">
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
            </body>
          </worldbody>
          <deformable>
            <flex name="cloth" body="v0 v1 v2" element="0 1 2" radius="0.01">
              <contact passive="true" selfcollide="none"/>
              <elasticity young="500" thickness="0.005" elastic2d="stretch" damping="0.05"/>
            </flex>
          </deformable>
        </mujoco>
        """,
        nworld=nworld,
      )
    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    qvel[0, :] = -0.2
    if nworld == 2:
      qpos[1, 0] = -0.002
      qvel[1, :] = -0.4
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    d.qfrc_spring.fill_(wp.inf)
    d.qfrc_damper.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)

    qfrc_spring = d.qfrc_spring.numpy()
    qfrc_damper = d.qfrc_damper.numpy()
    qacc = d.qacc.numpy()
    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    for w in range(nworld):
      mjds[w].qpos[:] = qpos[w]
      mjds[w].qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjds[w])
      self.assertGreater(abs(float(mjds[w].qfrc_spring[0])), 0.1)
      _assert_eq(qfrc_spring[w], mjds[w].qfrc_spring, f"qfrc_spring_{mode}_{w}")
      _assert_eq(qfrc_damper[w], mjds[w].qfrc_damper, f"qfrc_damper_{mode}_{w}")
      _assert_eq(qacc[w], mjds[w].qacc, f"qacc_{mode}_{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_spring[0], qfrc_spring[1]))

  @parameterized.parameters(1, 2)
  def test_tendon_passive_runtime_mutation(self, nworld):
    """Tests runtime mutation of tendon stiffness/damping from zero without set_const."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 -10" integrator="implicitfast">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <site name="s0" pos="0 0 .5"/>
          <body>
            <joint name="j0" axis="0 1 0"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
            <site name="s1" pos=".2 0 .05"/>
            <body pos=".3 0 0">
              <joint name="j1" axis="0 1 0"/>
              <geom size=".05" pos=".2 0 0"/>
              <site name="s2" pos=".1 .05 0"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <spatial name="t0">
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
          <spatial name="t1">
            <site site="s0"/>
            <site site="s2"/>
          </spatial>
        </tendon>
        <actuator>
          <motor tendon="t0" gear="2"/>
          <motor tendon="t1" gear="0" damping="0.5"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos_np = np.array([[0.3, -0.4], [-0.5, 0.7]][:nworld], dtype=np.float32)
    qvel_np = np.array([[0.8, -0.5], [-0.6, 0.9]][:nworld], dtype=np.float32)
    d.qpos.assign(qpos_np)
    d.qvel.assign(qvel_np)

    # Capture step once (exercises passive and deriv_smooth_vel); mutate without set_const
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    def run_and_check(label):
      d.qpos.assign(qpos_np)
      d.qvel.assign(qvel_np)
      for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive, d.qacc):
        arr.fill_(wp.inf)
      wp.capture_launch(capture.graph)
      qfrc_spring = d.qfrc_spring.numpy().copy()
      qfrc_damper = d.qfrc_damper.numpy().copy()
      qfrc_passive = d.qfrc_passive.numpy().copy()
      qacc = d.qacc.numpy().copy()
      qvel = d.qvel.numpy().copy()
      for w in range(nworld):
        mjd.qpos[:] = qpos_np[w]
        mjd.qvel[:] = qvel_np[w]
        mujoco.mj_step(mjm, mjd)
        _assert_eq(qfrc_spring[w], mjd.qfrc_spring, f"qfrc_spring_{label}_w{w}")
        _assert_eq(qfrc_damper[w], mjd.qfrc_damper, f"qfrc_damper_{label}_w{w}")
        _assert_eq(qfrc_passive[w], mjd.qfrc_passive, f"qfrc_passive_{label}_w{w}")
        _assert_eq(qacc[w], mjd.qacc, f"qacc_{label}_w{w}")
        _assert_eq(qvel[w], mjd.qvel, f"qvel_{label}_w{w}")
      return qfrc_spring, qfrc_damper, qacc, qvel

    # Zero stiffness and damping
    qfrc_spring_zero, qfrc_damper_zero, qacc_zero, qvel_zero = run_and_check("zero")
    np.testing.assert_allclose(qfrc_spring_zero, 0.0, atol=1e-6)
    np.testing.assert_allclose(qfrc_damper_zero, 0.0, atol=1e-6)

    # Mutate to non-zero without calling set_const
    m.tendon_stiffness.fill_(10.0)
    m.tendon_damping.fill_(2.0)
    m.actuator_damping.assign(np.array([[0.3, 0.5]], dtype=np.float32))
    gear_active = m.actuator_gear.numpy().copy()
    gear_active[0, 1, 0] = 1.5
    m.actuator_gear.assign(gear_active)
    mjm.tendon_stiffness[:] = 10.0
    mjm.tendon_damping[:] = 2.0
    mjm.actuator_damping[:] = [0.3, 0.5]
    mjm.actuator_gear[1, 0] = 1.5

    qfrc_spring_nz, qfrc_damper_nz, qacc_nz, qvel_nz = run_and_check("nonzero")
    self.assertGreater(np.max(np.abs(qfrc_spring_nz)), 1e-2)
    self.assertGreater(np.max(np.abs(qfrc_damper_nz)), 1e-2)
    self.assertFalse(np.allclose(qacc_nz, qacc_zero))
    self.assertFalse(np.allclose(qvel_nz, qvel_zero))

    # Mutate back to zero without calling set_const
    m.tendon_stiffness.zero_()
    m.tendon_damping.zero_()
    m.actuator_damping.assign(np.array([[0.0, 0.5]], dtype=np.float32))
    gear_zero = gear_active.copy()
    gear_zero[0, 1, 0] = 0.0
    m.actuator_gear.assign(gear_zero)
    mjm.tendon_stiffness[:] = 0.0
    mjm.tendon_damping[:] = 0.0
    mjm.actuator_damping[:] = [0.0, 0.5]
    mjm.actuator_gear[1, 0] = 0.0

    qfrc_spring_reset, qfrc_damper_reset, qacc_reset, qvel_reset = run_and_check("reset")
    np.testing.assert_allclose(qfrc_spring_reset, 0.0, atol=1e-6)
    np.testing.assert_allclose(qfrc_damper_reset, 0.0, atol=1e-6)
    _assert_eq(qacc_reset, qacc_zero, "qacc_reset")
    _assert_eq(qvel_reset, qvel_zero, "qvel_reset")

    if nworld == 2:
      self.assertFalse(np.allclose(qacc_nz[0], qacc_nz[1]))

  @parameterized.parameters(1, 2)
  def test_batched_geom_fluid(self, nworld):
    """Tests batched geom_fluid parameters across worlds."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option density="1.3" viscosity="0.07" wind="0.1 0.2 -0.05"/>
        <worldbody>
          <body>
            <geom size="0.1 0.3 0.005" fluidshape="ellipsoid"/>
            <freejoint/>
          </body>
        </worldbody>
        <keyframe>
          <key qvel="0.7 -0.3 0.4 -0.6 0.8 -0.2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      batch_sizes={"geom_fluid": nworld},
    )

    # Scale ellipsoid semi-axes in world 1 so fluid forces diverge across worlds.
    geom_fluid = np.tile(mjm.geom_fluid, (nworld, 1, 1))
    if nworld == 2:
      geom_fluid[1, 0, 1:4] *= 1.5
    m.geom_fluid.assign(geom_fluid)

    d.qfrc_fluid.fill_(wp.inf)
    mjw.passive(m, d)
    qfrc_fluid = d.qfrc_fluid.numpy()

    for w in range(nworld):
      mjm.geom_fluid[:] = geom_fluid[w]
      mujoco.mj_forward(mjm, mjd)
      _assert_eq(qfrc_fluid[w], mjd.qfrc_fluid, f"geom_fluid_world_{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_fluid[0], qfrc_fluid[1]))


if __name__ == "__main__":
  wp.init()
  absltest.main()
