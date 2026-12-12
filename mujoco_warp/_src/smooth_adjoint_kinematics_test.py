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

"""Tests for pose, CDOF and center-of-mass adjoint projection."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import adjoint
from mujoco_warp._src import diff
from mujoco_warp._src import smooth_kinematics_adjoint


class SmoothAdjointKinematicsTest(parameterized.TestCase):
  """Kinematic VJPs preserve quaternion tangents and accumulate into qpos."""

  def setUp(self):
    super().setUp()
    saved_rules = diff.RULES.copy()
    self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

  @parameterized.product(nworld=(1, 2), source=("inertia", "geom", "contact_jacobian"), fixed_bodies=(0, 129))
  def test_pose_projection(self, nworld, source, fixed_bodies):
    contact = source != "inertia"
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body pos=".2 -.1 1" euler="15 -20 10">
            <freejoint/>
            <geom type="box" pos=".1 -.05 .04" size=".08 .12 .1" mass="2" contype="0" conaffinity="0"/>
            <body pos=".2 .1 0">
              <joint axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 .2 .1 0" size=".03" mass=".7" contype="0" conaffinity="0"/>
              {'<body pos=".1 -.03 .02"><geom size=".01" mass=".002" contype="0" conaffinity="0"/></body>' * fixed_bodies}
            </body>
          </body>
          <body pos="-.8 .2 .5">
            <joint axis="1 1 0"/>
            <geom size=".06" pos=".1 .03 .02" mass="1.1" contype="0" conaffinity="0"/>
            <body pos=".2 .1 0"/>
          </body>
          <body pos="0 .2 .1">
            <body><joint/><geom size=".04" mass=".7" contype="0" conaffinity="0"/></body>
            <body pos="0 .2 0"><joint axis="0 1 0"/><geom size=".04" mass=".5" contype="0" conaffinity="0"/></body>
            <body pos=".1 .1 0"/>
          </body>
          <body pos="1 0 0">
            <freejoint/>
            <inertial pos="0 0 0" mass="1" diaginertia=".1 .2 .2"/>
            <body pos=".2 .1 0"><geom size=".03" mass=".1" contype="0" conaffinity="0"/></body>
            <body pos=".1 .2 0"/>
          </body>
          <body pos="2 0 0"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia=".1 .2 .2"/></body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    rng = np.random.default_rng(7)
    qpos = d.qpos.numpy()
    for world in range(nworld):
      position = qpos[world].astype(float)
      mujoco.mj_integratePos(mjm, position, rng.normal(size=m.nv), 0.2 * (world + 1))
      qpos[world] = position
    d.qpos.assign(qpos)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    bc = adjoint.create_backward_context(m, d)
    count = m.ngeom if contact else m.nbody
    pos = rng.normal(size=(nworld, count, 3)).astype(np.float32)
    quat = rng.normal(size=(nworld, count, 4)).astype(np.float32)
    cdof = rng.normal(size=(nworld, m.nv, 6)).astype(np.float32)
    com = np.zeros((nworld, m.nbody, 3), np.float32)
    if source == "contact_jacobian":
      # Translating the reference COM shifts the linear part of each motion axis.
      # Seed equal and opposite contributions as in a Jacobian at a contact point.
      axes = d.cdof.numpy()
      for dof, root in enumerate(mjm.body_rootid[mjm.dof_bodyid]):
        com[:, root] += np.cross(axes[:, dof, :3], cdof[:, dof, 3:])
    else:
      roots = np.flatnonzero(m.body_rootid.numpy() == np.arange(m.nbody))[1:]
      com[:, roots] = rng.normal(size=(nworld, len(roots), 3))
    result = wp.full_like(d.qpos, 0.25)
    bc.ceff.fill_(wp.inf)
    bc.kinematic_res_dof.fill_(wp.inf)
    smooth_kinematics_adjoint.kinematics_qpos_vjp(
      m,
      d,
      d.qpos,
      wp.array(pos, dtype=wp.vec3),
      wp.array(quat, dtype=wp.quat),
      wp.array(cdof, dtype=wp.spatial_vector),
      wp.array(com, dtype=wp.vec3),
      None if source == "contact_jacobian" else bc.ceff,
      bc.kinematic_res_dof,
      result,
      contact=contact,
    )
    actual = result.numpy() - 0.25
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      for direction in np.eye(m.nv):
        values, positions = [], []
        for sign in (-1, 1):
          position = qpos[world].astype(float)
          mujoco.mj_integratePos(mjm, position, direction, sign * 1e-6)
          positions.append(position)
          native.qpos[:] = position
          mujoco.mj_forward(mjm, native)
          rotations = np.zeros((count, 4))
          for item in range(count):
            body = mjm.geom_bodyid[item] if contact else item
            local = mjm.geom_quat[item] if contact else mjm.body_iquat[item]
            mujoco.mju_mulQuat(rotations[item], native.xquat[body], local)
          points = native.geom_xpos if contact else native.xipos
          values.append(
            np.sum(pos[world] * points)
            + np.sum(quat[world] * rotations)
            + np.sum(cdof[world] * native.cdof)
            + np.sum(com[world] * native.subtree_com)
          )
        tangent = (positions[1] - positions[0]) / 2e-6
        np.testing.assert_allclose(actual[world] @ tangent, (values[1] - values[0]) / 2e-6, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))

  @parameterized.product(nworld=(1, 2), contact=(False, True))
  def test_mocap_subtree_projection(self, nworld, contact):
    """Mocap VJPs use only their own subtree, including bodies with empty geom/DOF ranges."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <default><geom size=".06" mass="1" contype="0" conaffinity="0"/></default>
        <worldbody>
          <body mocap="true" pos=".3 -.2 .8" euler="10 -15 20">
            <body pos=".1 .2 -.1">
              <geom type="box" size=".03 .05 .07" euler="5 -10 15"/>
            </body>
            <body pos=".2 -.1 .1">
              <joint axis="0 1 1"/>
              <geom pos=".1 .03 -.02"/>
            </body>
            <body/>
          </body>
          <body pos="-.8 .1 .5">
            <joint axis="1 0 0"/>
            <geom pos=".1 0 .03"/>
            <body/>
          </body>
          <body mocap="true" pos=".5 .6 .2" euler="-20 5 10">
            <body pos="0 -.1 .1"><geom/></body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    rng = np.random.default_rng(31)
    qpos = rng.normal(size=d.qpos.shape).astype(np.float32) * 0.25
    mocap_pos, mocap_quat = d.mocap_pos.numpy(), d.mocap_quat.numpy()
    if nworld == 2:
      mocap_pos[1] += [0.07, -0.05, 0.03]
      for index in range(m.nmocap):
        quat = mocap_quat[1, index].astype(float)
        mujoco.mju_quatIntegrate(quat, np.array([-0.2, 0.1, 0.3]), 0.2)
        mocap_quat[1, index] = quat
    d.qpos.assign(qpos)
    d.mocap_pos.assign(mocap_pos)
    d.mocap_quat.assign(mocap_quat)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    bc = adjoint.create_backward_context(m, d)
    count = m.ngeom if contact else m.nbody
    pos_bar = rng.normal(size=(nworld, count, 3)).astype(np.float32)
    quat_bar = rng.normal(size=(nworld, count, 4)).astype(np.float32)
    cdof_bar = rng.normal(size=(nworld, m.nv, 6)).astype(np.float32)
    com_bar = np.zeros((nworld, m.nbody, 3), np.float32)
    roots = np.flatnonzero(m.body_rootid.numpy() == np.arange(m.nbody))[1:]
    com_bar[:, roots] = rng.normal(size=(nworld, len(roots), 3))
    (bc.res_geom_xpos if contact else bc.adj_xipos).assign(pos_bar)
    (bc.res_geom_xquat if contact else bc.adj_xiquat).assign(quat_bar)
    bc.adj_cdof.assign(cdof_bar)
    bc.adj_subtree_com.assign(com_bar)
    bc.adj_mocap_pos.fill_(wp.vec3(0.125))
    bc.adj_mocap_quat.fill_(wp.quat(-0.125, -0.125, -0.125, -0.125))
    smooth_kinematics_adjoint.kinematics_mocap_backward(m, d, bc, contact=contact, scale=1.0)
    position_grad = bc.adj_mocap_pos.numpy() - 0.125
    rotation_grad = bc.adj_mocap_quat.numpy() + 0.125
    for world in range(nworld):
      native = mujoco.MjData(mjm)

      def evaluate(position, quaternion):
        native.qpos[:] = qpos[world]
        native.mocap_pos[:], native.mocap_quat[:] = position, quaternion
        mujoco.mj_forward(mjm, native)
        rotations = np.empty((count, 4))
        for item in range(count):
          body = mjm.geom_bodyid[item] if contact else item
          local = mjm.geom_quat[item] if contact else mjm.body_iquat[item]
          mujoco.mju_mulQuat(rotations[item], native.xquat[body], local)
        points = native.geom_xpos if contact else native.xipos
        return (
          np.sum(pos_bar[world] * points)
          + np.sum(quat_bar[world] * rotations)
          + np.sum(cdof_bar[world] * native.cdof)
          + np.sum(com_bar[world] * native.subtree_com)
        )

      for mocap in range(m.nmocap):
        for axis, direction in enumerate(np.eye(3)):
          position_values, rotation_values, quaternions = [], [], []
          for sign in (-1, 1):
            position = mocap_pos[world].astype(float)
            position[mocap, axis] += sign * 1e-6
            position_values.append(evaluate(position, mocap_quat[world]))
            quaternion = mocap_quat[world].astype(float)
            mujoco.mju_quatIntegrate(quaternion[mocap], direction, sign * 1e-6)
            quaternions.append(quaternion[mocap].copy())
            rotation_values.append(evaluate(mocap_pos[world], quaternion))
          tangent = (quaternions[1] - quaternions[0]) / 2e-6
          np.testing.assert_allclose(
            position_grad[world, mocap, axis], (position_values[1] - position_values[0]) / 2e-6, rtol=1e-5, atol=1e-5
          )
          np.testing.assert_allclose(
            rotation_grad[world, mocap] @ tangent, (rotation_values[1] - rotation_values[0]) / 2e-6, rtol=1e-5, atol=1e-5
          )
    if nworld == 2:
      self.assertFalse(np.allclose(*position_grad))
      self.assertFalse(np.allclose(*rotation_grad))


if __name__ == "__main__":
  wp.init()
  absltest.main()
