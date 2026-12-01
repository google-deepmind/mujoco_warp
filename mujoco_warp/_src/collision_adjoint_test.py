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

"""Tests for primitive contact-geometry adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import collision_adjoint
from mujoco_warp._src import diff


class CollisionAdjointTest(parameterized.TestCase):
  """Contact distance, position and frame gradients match native geometry."""

  def setUp(self):
    super().setUp()
    self.addCleanup(diff.RULES.update, diff.RULES.copy())
    self.addCleanup(setattr, wp, "sqrt", wp.sqrt)

  @parameterized.product(nworld=(1, 2), first=("plane", "sphere"))
  def test_contact_geometry(self, nworld, first):
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton" iterations="100" tolerance="1e-12"/>
        <default>
          <geom condim="1"/>
        </default>
        <worldbody>
          <geom type="{first}" size=".3 .3 .1"/>
          <body pos=".12 .04 {".16" if first == "plane" else ".42"}">
            <freejoint/>
            <geom type="sphere" size=".2" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=2,
      njmax=2,
    )
    qpos = d.qpos.numpy()
    if nworld == 2:
      qpos[1, :3] += [0.02, -0.01, -0.015]
    d.qpos.assign(qpos)
    mjw.forward(m, d)
    bc = mjw.create_backward_context(m, d)
    count = int(d.nacon.numpy()[0])
    self.assertEqual(count, nworld)
    position_seed = np.array([0.3, -0.2, 0.1], np.float32)
    frame_seed = np.linspace(-0.2, 0.3, 9, dtype=np.float32).reshape(3, 3)
    positions = np.zeros(d.contact.pos.shape + (3,), np.float32)
    frames = np.zeros(d.contact.frame.shape + (3, 3), np.float32)
    distances = np.zeros(d.efc.pos.shape, np.float32)
    worlds = d.contact.worldid.numpy()[:count]
    addresses = d.contact.efc_address.numpy()[:count, 0]
    for cid, world in enumerate(worlds):
      self.assertGreaterEqual(addresses[cid], 0)
      positions[cid] = (world + 1) * position_seed
      frames[cid] = (world + 1) * frame_seed
      distances[world, addresses[cid]] = 0.7 * (world + 1)
    result = wp.full_like(d.qpos, 0.25)
    bc.contact_ceff.fill_(wp.inf)
    bc.contact_res_dof.fill_(wp.inf)
    collision_adjoint.contact_qpos_vjp(
      m,
      d,
      d.qpos,
      wp.array(positions, dtype=wp.vec3),
      wp.array(frames, dtype=wp.mat33),
      wp.array(distances),
      bc.adj_subtree_com,
      bc.adj_cdof,
      result,
      bc,
    )
    actual = result.numpy() - 0.25
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      native.qpos[:] = qpos[world]
      mujoco.mj_forward(mjm, native)
      cid = int(np.flatnonzero(worlds == world)[0])
      self.assertEqual(native.ncon, 1)
      np.testing.assert_allclose(d.contact.pos.numpy()[cid], native.contact[0].pos, rtol=1e-5, atol=1e-5)
      for direction in np.eye(mjm.nv):
        values, positions_fd = [], []
        for sign in (-1, 1):
          position = qpos[world].astype(float)
          mujoco.mj_integratePos(mjm, position, direction, sign * 1e-6)
          positions_fd.append(position)
          native.qpos[:] = position
          mujoco.mj_forward(mjm, native)
          self.assertEqual(native.ncon, 1)
          contact = native.contact[0]
          values.append(
            (world + 1) * (0.7 * contact.dist + position_seed @ contact.pos + np.sum(frame_seed * contact.frame.reshape(3, 3)))
          )
        tangent = (positions_fd[1] - positions_fd[0]) / 2e-6
        np.testing.assert_allclose(actual[world] @ tangent, (values[1] - values[0]) / 2e-6, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))


if __name__ == "__main__":
  wp.init()
  absltest.main()
