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
from mujoco_warp._src import diff
from mujoco_warp._src import smooth_kinematics_adjoint


class SmoothAdjointKinematicsTest(parameterized.TestCase):
  """Kinematic VJPs preserve quaternion tangents and accumulate into qpos."""

  def setUp(self):
    super().setUp()
    self.addCleanup(diff.RULES.update, diff.RULES.copy())
    self.addCleanup(setattr, wp, "sqrt", wp.sqrt)

  @parameterized.product(nworld=(1, 2), contact=(False, True))
  def test_pose_projection(self, nworld, contact):
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body pos=".2 -.1 1" euler="15 -20 10">
            <freejoint/>
            <geom type="box" pos=".1 -.05 .04" size=".08 .12 .1" mass="2" contype="0" conaffinity="0"/>
            <body pos=".2 .1 0">
              <joint axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 .2 .1 0" size=".03" mass=".7" contype="0" conaffinity="0"/>
            </body>
          </body>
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
    bc = mjw.create_backward_context(m, d)
    count = m.ngeom if contact else m.nbody
    pos = rng.normal(size=(nworld, count, 3)).astype(np.float32)
    quat = rng.normal(size=(nworld, count, 4)).astype(np.float32)
    cdof = rng.normal(size=(nworld, m.nv, 6)).astype(np.float32)
    com = np.zeros((nworld, m.nbody, 3), np.float32)
    com[:, 1] = rng.normal(size=(nworld, 3))
    result = wp.full_like(d.qpos, 0.25)
    bc.smooth_ceff.fill_(wp.inf)
    bc.smooth_res_dof.fill_(wp.inf)
    smooth_kinematics_adjoint.kinematics_qpos_vjp(
      m,
      d,
      d.qpos,
      wp.array(pos, dtype=wp.vec3),
      wp.array(quat, dtype=wp.quat),
      wp.array(cdof, dtype=wp.spatial_vector),
      wp.array(com, dtype=wp.vec3),
      bc.smooth_ceff,
      bc.smooth_res_dof,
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


if __name__ == "__main__":
  wp.init()
  absltest.main()
