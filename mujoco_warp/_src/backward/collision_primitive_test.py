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
"""Tests for primitive collision backward pass."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src.backward import collision_primitive as collision_primitive_bwd
from mujoco_warp._src.backward import forward as forward_bwd


class CollisionPrimitiveTest(parameterized.TestCase):
  """Contact distance, position and frame gradients match native geometry."""

  def _check_contact_qpos_fd(self, mjm, d, actual, qpos, worlds, addresses, positions, frames, distances, msg=""):
    """Compare analytical contact pose qpos gradients against central FD of mj_forward."""
    for world in range(d.nworld):
      native = mujoco.MjData(mjm)
      native.qpos[:] = qpos[world]
      mujoco.mj_forward(mjm, native)
      ids = np.flatnonzero(worlds == world)
      points = d.contact.pos.numpy()[ids]

      def contacts():
        self.assertEqual(native.ncon, len(ids), msg=msg)
        order = np.argmin(np.linalg.norm(points[:, None] - native.contact.pos[None], axis=-1), axis=1)
        self.assertLen(set(order), len(ids))
        return [native.contact[index] for index in order]

      for cid, contact in zip(ids, contacts()):
        np.testing.assert_allclose(d.contact.pos.numpy()[cid], contact.pos, rtol=1e-5, atol=1e-5, err_msg=msg)
        np.testing.assert_allclose(d.contact.dist.numpy()[cid], contact.dist, rtol=1e-5, atol=1e-5, err_msg=msg)
        np.testing.assert_allclose(d.contact.frame.numpy()[cid], contact.frame.reshape(3, 3), rtol=1e-5, atol=1e-5, err_msg=msg)
      for direction in np.eye(mjm.nv):
        values, positions_fd = [], []
        for sign in (-1, 1):
          position = qpos[world].astype(float)
          mujoco.mj_integratePos(mjm, position, direction, sign * 1e-6)
          positions_fd.append(position)
          native.qpos[:] = position
          mujoco.mj_forward(mjm, native)
          values.append(
            sum(
              float(distances[world, addresses[cid]]) * contact.dist
              + positions[cid] @ contact.pos
              + np.sum(frames[cid] * contact.frame.reshape(3, 3))
              for cid, contact in zip(ids, contacts())
            )
          )
        tangent = (positions_fd[1] - positions_fd[0]) / 2e-6
        np.testing.assert_allclose(actual[world] @ tangent, (values[1] - values[0]) / 2e-6, rtol=2e-4, atol=2e-5, err_msg=msg)

  @parameterized.product(
    nworld=(1, 2),
    case=(
      ("plane_sphere", "plane", "sphere", "0 0 0", ".1 -.07 .38", "11 7 5", "13 17 7", "1 1 .1", ".5 .5 .5"),
      ("plane_capsule", "plane", "capsule", "0 0 0", ".1 -.1 .13", "0 0 0", "80 12 23", "1 1 .1", ".3 .6 .3"),
      ("plane_ellipsoid", "plane", "ellipsoid", "0 0 0", ".12 -.08 .5", "8 12 3", "20 -13 9", "1 1 .1", ".7 .4 .6"),
      ("plane_cylinder", "plane", "cylinder", "0 0 0", ".1 -.1 .15", "9 -6 7", "30 10 17", "1 1 .1", ".3 .5 .3"),
      ("plane_box", "plane", "box", "0 0 0", ".1 .08 .3", "12 -4 7", "9 -5 15", "1 1 .1", ".6 .4 .5"),
      ("sphere_sphere", "sphere", "sphere", "-.3 .1 -.1", ".25 .25 .32", "0 0 0", "0 0 0", ".6 .6 .6", ".4 .4 .4"),
      ("sphere_capsule", "sphere", "capsule", ".33 .12 .1", "0 0 0", "0 0 0", "15 -10 7", ".25 .25 .25", ".18 .7 .18"),
      ("sphere_cylinder", "sphere", "cylinder", ".55 .12 .8", "0 0 0", "0 0 0", "0 0 0", ".2 .2 .2", ".5 .7 .5"),
      ("sphere_box", "sphere", "box", ".56 .46 .67", "0 0 0", "0 0 0", "0 0 0", ".2 .2 .2", ".5 .4 .6"),
      ("capsule_capsule", "capsule", "capsule", "0 0 0", "0 .18 .1", "0 0 0", "0 90 0", ".1 .7 .1", ".1 .5 .1"),
    ),
  )
  def test_contact_geometry(self, nworld, case):
    """Primitive contact pose gradients match native finite differences."""
    name, first, second, pos0, pos1, euler0, euler1, size0, size1 = case
    first_geom = f'<geom type="{first}" size="{size0}"/>'
    if first == "plane":
      first_geom = f'<geom type="plane" pos="{pos0}" euler="{euler0}" size="{size0}"/>'
    else:
      first_geom = f'<body pos="{pos0}" euler="{euler0}"><freejoint/>{first_geom}</body>'
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton" iterations="100" tolerance="1e-12"><flag nativeccd="disable"/></option>
        <default>
          <geom condim="1"/>
        </default>
        <worldbody>
          {first_geom}
          <body pos="{pos1}" euler="{euler1}">
            <freejoint/>
            <geom type="{second}" size="{size1}" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=8,
      njmax=8,
      batch_sizes={"geom_size": nworld},
    )
    qpos = d.qpos.numpy()
    if nworld == 2:
      position = qpos[1].astype(float)
      mujoco.mj_integratePos(mjm, position, np.linspace(-0.3, 0.4, m.nv), 0.001)
      qpos[1] = position
    d.qpos.assign(qpos)
    d.contact.pos.fill_(wp.vec3(wp.inf))
    d.contact.frame.fill_(wp.mat33(wp.inf))
    d.contact.dist.fill_(wp.inf)
    mjw.forward(m, d)
    bc = forward_bwd._create_backward_context(m, d)
    count = int(d.nacon.numpy()[0])
    self.assertGreaterEqual(count, nworld)
    position_seed = np.array([0.3, -0.2, 0.1], np.float32)
    frame_seed = np.linspace(-0.2, 0.3, 9, dtype=np.float32).reshape(3, 3)
    positions = np.zeros(d.contact.pos.shape + (3,), np.float32)
    frames = np.zeros(d.contact.frame.shape + (3, 3), np.float32)
    distances = np.zeros(d.efc.pos.shape, np.float32)
    worlds = d.contact.worldid.numpy()[:count]
    addresses = d.contact.efc_address.numpy()[:count, 0]
    for cid, world in enumerate(worlds):
      self.assertGreaterEqual(addresses[cid], 0)
      scale = (world + 1) * (1 + 0.1 * cid)
      positions[cid] = scale * position_seed
      frames[cid] = scale * frame_seed
      distances[world, addresses[cid]] = 0.7 * scale
    bc.res_qpos.fill_(0.25)
    # Pose residuals must not write an unregistered model-parameter gradient.
    m.geom_size.requires_grad = True
    m.geom_size.grad.fill_(wp.vec3(0.25))
    adj_cdof = wp.zeros_like(d.cdof, requires_grad=False)
    adj_subtree_com = wp.zeros_like(d.subtree_com, requires_grad=False)
    collision_primitive_bwd.contact_qpos_vjp(
      m,
      d,
      wp.array(positions, dtype=wp.vec3),
      wp.array(frames, dtype=wp.mat33),
      wp.array(distances),
      adj_cdof,
      adj_subtree_com,
      bc.res_qpos,
    )
    actual = bc.res_qpos.numpy() - 0.25
    self._check_contact_qpos_fd(mjm, d, actual, qpos, worlds, addresses, positions, frames, distances, msg=name)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))
    np.testing.assert_array_equal(m.geom_size.grad.numpy(), 0.25)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=8)
    with self.assertRaisesRegex(NotImplementedError, "geom_size"), wp.Tape():
      mjw.step(m, d, out)
    np.testing.assert_array_equal(m.geom_size.grad.numpy(), 0.25)

  def test_multi_pair_contact_geometry(self):
    """Models with multiple primitive pair types compile and match finite differences."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="Newton" iterations="100" tolerance="1e-12"><flag nativeccd="disable"/></option>
        <default>
          <geom condim="1"/>
        </default>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body pos="-.6 0 .18">
            <freejoint/>
            <geom type="sphere" size=".2" mass="1"/>
          </body>
          <body pos=".05 0 .14" euler="8 -6 12">
            <freejoint/>
            <geom type="box" size=".16 .14 .15" mass="1"/>
          </body>
          <body pos=".7 0 .13" euler="75 10 15">
            <freejoint/>
            <geom type="capsule" size=".12 .22" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nconmax=16,
      njmax=32,
    )
    mjw.forward(m, d)
    count = int(d.nacon.numpy()[0])
    self.assertGreaterEqual(count, 3)
    bc = forward_bwd._create_backward_context(m, d)
    worlds = d.contact.worldid.numpy()[:count]
    addresses = d.contact.efc_address.numpy()[:count, 0]
    pos_seed = np.zeros(d.contact.pos.shape + (3,), np.float32)
    frame_seed = np.zeros(d.contact.frame.shape + (3, 3), np.float32)
    dist_seed = np.zeros(d.efc.pos.shape, np.float32)
    pos_seed[:count] = np.linspace(-0.2, 0.3, 3 * count, dtype=np.float32).reshape(count, 3)
    frame_seed[:count] = np.linspace(0.1, -0.25, 9 * count, dtype=np.float32).reshape(count, 3, 3)
    for cid in range(count):
      dist_seed[0, addresses[cid]] = 0.5 + 0.1 * cid
    collision_primitive_bwd.contact_qpos_vjp(
      m,
      d,
      wp.array(pos_seed, dtype=wp.vec3),
      wp.array(frame_seed, dtype=wp.mat33),
      wp.array(dist_seed),
      wp.zeros_like(d.cdof, requires_grad=False),
      wp.zeros_like(d.subtree_com, requires_grad=False),
      bc.res_qpos,
    )
    self._check_contact_qpos_fd(mjm, d, bc.res_qpos.numpy(), d.qpos.numpy(), worlds, addresses, pos_seed, frame_seed, dist_seed)

  @parameterized.parameters(
    ("capsule", "mesh", "capsule-mesh"),
    ("capsule", "box", "capsule-box"),
    ("box", "box", "box-box"),
  )
  def test_collision_support(self, first_type, second_type, message):
    """Rejects unsupported collision pairs before recording."""
    geoms = {
      "capsule": '<geom type="capsule" size=".1 .2"/>',
      "box": '<geom type="box" size=".1 .2 .3"/>',
      "mesh": '<geom type="mesh" mesh="tetrahedron"/>',
    }
    _, _, m, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="tetrahedron" vertex="0 0 0 .2 0 0 0 .2 0 0 0 .2"/>
        </asset>
        <worldbody>
          {geoms[first_type]}
          <body pos="0 0 .3">
            <freejoint/>
            {geoms[second_type]}
          </body>
        </worldbody>
      </mujoco>
      """,
      nconmax=8,
      njmax=32,
    )
    reasons = collision_primitive_bwd.unsupported_collisions(m)
    self.assertRegex(", ".join(reasons), message)


if __name__ == "__main__":
  wp.init()
  absltest.main()
