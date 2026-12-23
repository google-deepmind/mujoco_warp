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

"""Tests for broadphase functions."""

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import BroadphaseFilter
from mujoco_warp import BroadphaseType
from mujoco_warp import DisableBit
from mujoco_warp import test_data
from mujoco_warp._src import collision_driver


def broadphase_caller(m, d):
  """Run broadphase and return the CollisionContext with results."""
  ctx = collision_driver.create_collision_context(d.naconmax)
  d.ncollision.zero_()
  if m.opt.broadphase == BroadphaseType.NXN:
    collision_driver.nxn_broadphase(m, d, ctx)
  else:
    collision_driver.sap_broadphase(m, d, ctx)
  return ctx


class BroadphaseTest(parameterized.TestCase):
  # filter combinations
  plane_sphere = BroadphaseFilter.PLANE | BroadphaseFilter.SPHERE
  plane_aabb = BroadphaseFilter.PLANE | BroadphaseFilter.AABB
  plane_obb = BroadphaseFilter.PLANE | BroadphaseFilter.OBB
  plane_sphere_aabb = plane_sphere | BroadphaseFilter.AABB
  plane_sphere_obb = plane_sphere | BroadphaseFilter.OBB
  plane_sphere_aabb_obb = plane_sphere_aabb | BroadphaseFilter.OBB

  @parameterized.product(
    broadphase=list(BroadphaseType),
    filter=[plane_sphere, plane_aabb, plane_obb, plane_sphere_aabb, plane_sphere_obb, plane_sphere_aabb_obb],
  )
  def test_broadphase(self, broadphase, filter):
    """Tests collision broadphase algorithms."""
    _XML = """
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="sphere" size="0.1"/>
          </body>
          <body>
            <freejoint/>
            <geom type="sphere" size="0.1"/>
          </body>
          <body>
            <freejoint/>
            <geom type="capsule" size="0.1 0.1"/>
          </body>
          <body>
            <freejoint/>
            <geom type="sphere" size="0.1"/>
          </body>
          <body>
            <freejoint/>
            <!-- self collision -->
            <geom type="sphere" size="0.1"/>
            <geom type="sphere" size="0.1"/>
            <!-- parent-child self collision -->
            <body>
              <geom type="sphere" size="0.1"/>
              <joint type="hinge"/>
            </body>
          </body>
        </worldbody>
        <keyframe>
          <key qpos='0 0 0 1 0 0 0
                    1 0 0 1 0 0 0
                    2 0 0 1 0 0 0
                    3 0 0 1 0 0 0
                    4 0 0 1 0 0 0
                    0'/>
          <key qpos='0 0 0 1 0 0 0
                    .05 0 0 1 0 0 0
                    2 0 0 1 0 0 0
                    3 0 0 1 0 0 0
                    4 0 0 1 0 0 0
                    0'/>
          <key qpos='0 0 0 1 0 0 0
                    .01 0 0 1 0 0 0
                    .02 0 0 1 0 0 0
                    3 0 0 1 0 0 0
                    4 0 0 1 0 0 0
                    0'/>
          <key qpos='0 0 0 1 0 0 0
                    1 0 0 1 0 0 0
                    2 0 0 1 0 0 0
                    2 0 0 1 0 0 0
                    4 0 0 1 0 0 0
                    0'/>
        </keyframe>
      </mujoco>
    """

    # one world and zero collisions
    mjm, _, m, d0 = test_data.fixture(xml=_XML, keyframe=0)

    m.opt.broadphase = broadphase
    m.opt.broadphase_filter = filter

    ctx0 = broadphase_caller(m, d0)
    np.testing.assert_allclose(d0.ncollision.numpy()[0], 0)

    # one world and one collision
    _, mjd1, _, d1 = test_data.fixture(xml=_XML, keyframe=1)
    ctx1 = broadphase_caller(m, d1)

    np.testing.assert_allclose(d1.ncollision.numpy()[0], 1)
    np.testing.assert_allclose(ctx1.collision_pair.numpy()[0][0], 0)
    np.testing.assert_allclose(ctx1.collision_pair.numpy()[0][1], 1)

    # one world and three collisions
    _, mjd2, _, d2 = test_data.fixture(xml=_XML, keyframe=2)
    ctx2 = broadphase_caller(m, d2)

    ncollision = d2.ncollision.numpy()[0]
    np.testing.assert_allclose(ncollision, 3)

    collision_pairs = [[0, 1], [0, 2], [1, 2]]
    for i in range(ncollision):
      self.assertTrue([ctx2.collision_pair.numpy()[i][0], ctx2.collision_pair.numpy()[i][1]] in collision_pairs)

    # two worlds and four collisions
    d3 = mjw.make_data(mjm, nworld=2, nconmax=512, njmax=512)
    d3.geom_xpos = wp.array(
      np.vstack([np.expand_dims(mjd1.geom_xpos, axis=0), np.expand_dims(mjd2.geom_xpos, axis=0)]),
      dtype=wp.vec3,
    )
    d3.geom_xquat = wp.array(
      np.vstack(
        [
          np.expand_dims(test_data.mat_to_quat(mjd1.geom_xmat), axis=0),
          np.expand_dims(test_data.mat_to_quat(mjd2.geom_xmat), axis=0),
        ]
      ),
      dtype=wp.quat,
    )
    ctx3 = broadphase_caller(m, d3)

    ncollision = d3.ncollision.numpy()[0]
    np.testing.assert_allclose(ncollision, 4)

    collision_pairs = [[[0, 1]], [[0, 1], [0, 2], [1, 2]]]
    worldids = [0, 1, 1, 1]
    for i in range(ncollision):
      worldid = ctx3.collision_worldid.numpy()[i]
      self.assertTrue(worldid == worldids[i])
      self.assertTrue([ctx3.collision_pair.numpy()[i][0], ctx3.collision_pair.numpy()[i][1]] in collision_pairs[worldid])

    # one world and zero collisions: contype and conaffinity incompatibility
    mjm4, _, m4, d4 = test_data.fixture(xml=_XML, keyframe=1)
    mjm4.geom_contype[:3] = 0
    m4 = mjw.put_model(mjm4)

    ctx4 = broadphase_caller(m4, d4)
    np.testing.assert_allclose(d4.ncollision.numpy()[0], 0)

    # one world and one collision: geomtype ordering
    _, _, _, d5 = test_data.fixture(xml=_XML, keyframe=3)
    ctx5 = broadphase_caller(m, d5)
    np.testing.assert_allclose(d5.ncollision.numpy()[0], 1)
    np.testing.assert_allclose(ctx5.collision_pair.numpy()[0][0], 3)
    np.testing.assert_allclose(ctx5.collision_pair.numpy()[0][1], 2)

  @parameterized.parameters(
    (0, 0, 0),
    (0, 0.011, 1),
    (0.011, 0, 1),
    (0.00999, 0, 0),
    (0, 0.00999, 0),
    (0.00999, 0.00999, 1),
  )
  def test_broadphase_margin(self, margin1, margin2, ncollision):
    _MJCF = f"""
      <mujoco>
        <worldbody>
          <body>
            <geom type="sphere" size=".1" margin="{margin1}"/>
            <joint type="slide" axis="1 0 0"/>
          </body>
          <body>
            <geom type="sphere" size=".1" margin="{margin2}"/>
            <joint type="slide" axis="1 0 0"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0 .21"/>
        </keyframe>
      </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=_MJCF, keyframe=0)
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], ncollision)

  @parameterized.parameters((0, 0), (DisableBit.FILTERPARENT, 1))
  def test_broadphase_filterparent(self, disablebit, expected_collisions):
    _MJCF = """
      <mujoco>
        <worldbody>
          <body>
            <geom type="sphere" size=".1"/>
            <joint type="slide"/>
            <body>
              <geom type="sphere" size=".1"/>
              <joint type="slide"/>
            </body>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0 0"/>
        </keyframe>
      </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=_MJCF, keyframe=0, overrides={"opt.disableflags": disablebit})

    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], expected_collisions)

  def test_broadphase_filter(self):
    plane = BroadphaseFilter.PLANE
    sphere = BroadphaseFilter.SPHERE
    aabb = BroadphaseFilter.AABB
    obb = BroadphaseFilter.OBB
    plane_sphere = plane | sphere
    plane_aabb = plane | aabb
    plane_obb = plane | obb

    _PLANE_CAPSULE_CAPSULE = """
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <light type="directional" pos="0 0 1"/>
          <geom name="floor" size="10 10 .001" type="plane"/>
          <body>
            <geom type="capsule" size=".05 .1" rgba="0 1 0 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 0 1"/>
            <joint type="hinge" axis="0 1 0"/>
          </body>
          <body>
            <geom type="capsule" size=".05 .1" rgba="1 0 0 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 0 1"/>
            <joint type="hinge" axis="0 1 0"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="-.5 .25 0 .5 .25 0"/>
          <key qpos="-.5 .075 1.57 .5 .25 0"/>
          <key qpos="-.075 .25 0 .075 .25 0"/>
          <key qpos="0 .25 .7853 0 .45 .7853"/>
        </keyframe>
      </mujoco>
    """

    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=0)
    m.opt.broadphase_filter = plane_sphere
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 0)

    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=0)
    m.opt.broadphase_filter = plane_aabb
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 0)

    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=0)
    m.opt.broadphase_filter = plane_obb
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 0)

    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=1)
    m.opt.broadphase_filter = plane_sphere
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 1)

    # note: collision_driver._plane_filter checks bounding sphere
    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=1)
    m.opt.broadphase_filter = plane
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 2)

    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=1)
    m.opt.broadphase_filter = plane_sphere
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 1)

    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=1)
    m.opt.broadphase_filter = plane_obb
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 1)

    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=2)
    m.opt.broadphase_filter = plane_sphere
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 1)

    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=2)
    m.opt.broadphase_filter = plane_aabb
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 0)

    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=2)
    m.opt.broadphase_filter = plane_obb
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 0)

    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=3)
    m.opt.broadphase_filter = plane_sphere
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 1)

    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=3)
    m.opt.broadphase_filter = plane_aabb
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 1)

    _, _, m, d = test_data.fixture(xml=_PLANE_CAPSULE_CAPSULE, keyframe=3)
    m.opt.broadphase_filter = plane_obb
    ctx = broadphase_caller(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 0)

  @parameterized.product(broadphase=list(BroadphaseType), nworld=[1, 2])
  def test_broadphase_missing_mesh(self, broadphase, nworld):
    """A mesh geom whose batched geom_dataid is -1 takes no pair, even below a plane."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="tetrahedron" vertex="0 0 0  .1 0 0  0 .1 0  0 0 .1"/>
        </asset>
        <worldbody>
          <geom type="plane" size="1 1 .01"/>
          <body pos="0 0 -1">
            <freejoint/>
            <geom type="mesh" mesh="tetrahedron"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    m.opt.broadphase = broadphase

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] = -2.0
      d.qpos.assign(qpos)
      mjw.kinematics(m, d)

      dataid = np.tile(m.geom_dataid.numpy(), (2, 1))
      dataid[0, 1] = -1  # absent in world 0, present in world 1
      m.geom_dataid = wp.array(dataid, dtype=int)

    ctx = collision_driver.create_collision_context(d.naconmax)
    ctx.collision_pair.fill_(wp.vec2i(-1, -1))
    ctx.collision_worldid.fill_(-1)
    d.ncollision.zero_()

    if m.opt.broadphase == BroadphaseType.NXN:
      collision_driver.nxn_broadphase(m, d, ctx)
    else:
      collision_driver.sap_broadphase(m, d, ctx)

    self.assertEqual(d.ncollision.numpy()[0], 1)
    self.assertEqual(ctx.collision_worldid.numpy()[0], 1 if nworld == 2 else 0)
    np.testing.assert_array_equal(ctx.collision_pair.numpy()[0], [0, 1])

  def test_box_filter_parity_and_edge_cases(self):
    """Tests closed-form _aabb_filter and _obb_filter parity against reference corner/dot tests."""
    rng = np.random.default_rng(0)
    n = 8192

    def _rand_rot(count: int) -> np.ndarray:
      mats = []
      for _ in range(count):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
          q[:, 0] *= -1
        mats.append(q)
      return np.array(mats, dtype=np.float64)

    c1 = rng.uniform(-0.2, 0.2, (n, 3))
    c2 = rng.uniform(-0.2, 0.2, (n, 3))
    s1 = rng.uniform(0.02, 0.4, (n, 3))
    s2 = rng.uniform(0.02, 0.4, (n, 3))
    m1 = rng.uniform(-0.03, 0.05, n)
    m2 = rng.uniform(-0.03, 0.05, n)
    p1 = rng.uniform(-0.8, 0.8, (n, 3))
    p2 = rng.uniform(-0.8, 0.8, (n, 3))
    r1 = _rand_rot(n)
    r2 = _rand_rot(n)

    # Half of the fuzz batch tests extreme aspect ratios (thin plates vs large walls).
    s1[4096:, 0] = 1.0e-4
    s1[4096:, 1:] = rng.uniform(0.5, 5.0, (n - 4096, 2))
    s2[4096:, 2] = 1.0e-4
    s2[4096:, :2] = rng.uniform(0.5, 5.0, (n - 4096, 2))

    # Inject edge cases: touching, zero-size, negative margin, large offset, 45/90 deg.
    c1[:7], c2[:7] = 0.0, 0.0
    r1[:7], r2[:7] = np.eye(3), np.eye(3)
    s1[0], s2[0], p1[0], p2[0], m1[0], m2[0] = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0, 0, 0], [1.0, 0, 0], 0.0, 0.0
    s1[1], s2[1], p1[1], p2[1], m1[1], m2[1] = [0.0, 0.0, 0.0], [0.2, 0.2, 0.2], [0, 0, 0], [0.1, 0, 0], 0.0, 0.0
    s1[2], s2[2], p1[2], p2[2], m1[2], m2[2] = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0, 0, 0], [0.5, 0, 0], -0.4, -0.4
    s1[3], s2[3], p1[3], p2[3], m1[3], m2[3] = (
      [0.1, 0.2, 0.3],
      [0.1, 0.2, 0.3],
      [1e4, -1e4, 1e4],
      [1e4 + 0.15, -1e4, 1e4],
      0.0,
      0.0,
    )
    # 45-degree rotated box whose world AABB overlaps box 2 even though OBBs are separated.
    ca = np.sqrt(0.5)
    r1[4] = np.array([[ca, -ca, 0.0], [ca, ca, 0.0], [0.0, 0.0, 1.0]])
    s1[4], s2[4], p1[4], p2[4], m1[4], m2[4] = [0.5, 0.1, 0.1], [0.5, 0.1, 0.1], [0, 0, 0], [0.65, -0.45, 0.0], 0.0, 0.0
    # 90-degree rotated thin plate overlapping along swapped axis.
    r1[5] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    s1[5], s2[5], p1[5], p2[5], m1[5], m2[5] = [0.5, 0.01, 0.1], [0.01, 0.5, 0.1], [0, 0, 0], [0.0, 0.0, 0.0], 0.0, 0.0
    # Parallel separated by 1e-3 (must miss both filters).
    s1[6], s2[6], p1[6], p2[6], m1[6], m2[6] = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0, 0, 0], [1.001, 0, 0], 0.0, 0.0

    @wp.kernel(enable_backward=False)
    def check_kernel(
      c1_in: wp.array[wp.vec3],
      c2_in: wp.array[wp.vec3],
      s1_in: wp.array[wp.vec3],
      s2_in: wp.array[wp.vec3],
      m1_in: wp.array[float],
      m2_in: wp.array[float],
      p1_in: wp.array[wp.vec3],
      p2_in: wp.array[wp.vec3],
      r1_in: wp.array[wp.mat33],
      r2_in: wp.array[wp.mat33],
      aabb_out: wp.array[int],
      obb_out: wp.array[int],
    ):
      i = wp.tid()
      aabb_out[i] = wp.where(
        collision_driver._aabb_filter(
          c1_in[i], c2_in[i], s1_in[i], s2_in[i], m1_in[i], m2_in[i], p1_in[i], p2_in[i], r1_in[i], r2_in[i]
        ),
        1,
        0,
      )
      obb_out[i] = wp.where(
        collision_driver._obb_filter(
          c1_in[i], c2_in[i], s1_in[i], s2_in[i], m1_in[i], m2_in[i], p1_in[i], p2_in[i], r1_in[i], r2_in[i]
        ),
        1,
        0,
      )

    aabb_out = wp.zeros(n, dtype=int)
    obb_out = wp.zeros(n, dtype=int)
    wp.launch(
      check_kernel,
      dim=n,
      inputs=[
        wp.array(c1.astype(np.float32), dtype=wp.vec3),
        wp.array(c2.astype(np.float32), dtype=wp.vec3),
        wp.array(s1.astype(np.float32), dtype=wp.vec3),
        wp.array(s2.astype(np.float32), dtype=wp.vec3),
        wp.array(m1.astype(np.float32), dtype=float),
        wp.array(m2.astype(np.float32), dtype=float),
        wp.array(p1.astype(np.float32), dtype=wp.vec3),
        wp.array(p2.astype(np.float32), dtype=wp.vec3),
        wp.array(r1.astype(np.float32), dtype=wp.mat33),
        wp.array(r2.astype(np.float32), dtype=wp.mat33),
      ],
      outputs=[aabb_out, obb_out],
    )

    corners = np.array([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])
    ref_aabb = np.zeros(n, dtype=np.int32)
    ref_obb = np.zeros(n, dtype=np.int32)
    for i in range(n):
      wc1 = r1[i] @ c1[i] + p1[i]
      wc2 = r2[i] @ c2[i] + p2[i]
      margin = m1[i] + m2[i]
      pts1 = (corners * s1[i]) @ r1[i].T
      pts2 = (corners * s2[i]) @ r2[i].T
      mn1, mx1 = pts1.min(axis=0), pts1.max(axis=0)
      mn2, mx2 = pts2.min(axis=0), pts2.max(axis=0)
      ref_aabb[i] = int(np.all(wc1 + mx1 + margin >= wc2 + mn2) and np.all(wc2 + mx2 + margin >= wc1 + mn1))

      ok = True
      for axis in list(r1[i].T) + list(r2[i].T):
        rad1 = np.sum(s1[i] * np.abs(r1[i].T @ axis))
        rad2 = np.sum(s2[i] * np.abs(r2[i].T @ axis))
        if rad1 + rad2 + margin < abs(np.dot(wc2 - wc1, axis)):
          ok = False
          break
      ref_obb[i] = int(ok)

    # Check exact agreement on edge cases (0..6) and overall float32 parity.
    got_aabb = aabb_out.numpy()
    got_obb = obb_out.numpy()
    np.testing.assert_array_equal(got_aabb[:7], ref_aabb[:7])
    np.testing.assert_array_equal(got_obb[:7], ref_obb[:7])
    self.assertEqual(int(got_aabb[2]), 0)
    self.assertEqual(int(got_obb[2]), 0)
    self.assertEqual(int(got_aabb[3]), 1)
    self.assertEqual(int(got_obb[3]), 1)
    self.assertEqual(int(got_aabb[4]), 1)
    self.assertEqual(int(got_obb[4]), 0)
    self.assertEqual(int(got_aabb[5]), 1)
    self.assertEqual(int(got_obb[5]), 1)
    self.assertEqual(int(got_aabb[6]), 0)
    self.assertEqual(int(got_obb[6]), 0)
    self.assertEqual(int(np.sum(got_aabb != ref_aabb)), 0)
    self.assertEqual(int(np.sum(got_obb != ref_obb)), 0)

  @parameterized.product(
    broadphase=list(BroadphaseType),
    flt=[
      BroadphaseFilter.AABB,
      BroadphaseFilter.OBB,
      BroadphaseFilter.SPHERE | BroadphaseFilter.AABB | BroadphaseFilter.OBB,
    ],
  )
  def test_broadphase_box_filter_differential(self, broadphase, flt):
    """Differential test of nxn/sap broadphase box filters against float64 reference."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body pos="0 0 0" euler="0 0 45">
            <freejoint/>
            <geom type="box" size="0.5 0.08 0.1" margin="0.01"/>
          </body>
          <body pos="0.58 -0.58 0">
            <freejoint/>
            <geom type="box" size="0.5 0.08 0.1" margin="0.01"/>
          </body>
          <body pos="0.0 0.0 0.0" euler="25 -35 60">
            <freejoint/>
            <geom type="box" size="0.3 0.002 0.2" pos="0.05 -0.04 0.02"/>
          </body>
          <body pos="2.0 0.0 0.0" euler="10 20 30">
            <freejoint/>
            <geom type="box" size="0.15 0.15 0.15"/>
          </body>
          <body pos="0.2 0.1 0.15" euler="-40 15 80">
            <freejoint/>
            <geom type="box" size="0.25 0.12 0.05" margin="-0.02"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
    )
    m.opt.broadphase = broadphase
    m.opt.broadphase_filter = flt

    # Shift body 3 into contact region in world 1 so both worlds produce distinct pair sets.
    qpos = d.qpos.numpy()
    qpos[1, 21:24] = [0.1, 0.0, 0.0]
    d.qpos.assign(qpos)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)

    ctx = broadphase_caller(m, d)
    ncoll = int(d.ncollision.numpy()[0])
    pairs_got = set()
    raw_pairs = ctx.collision_pair.numpy()[:ncoll]
    raw_wids = ctx.collision_worldid.numpy()[:ncoll]
    for w, (g0, g1) in zip(raw_wids, raw_pairs):
      pairs_got.add((int(w), min(int(g0), int(g1)), max(int(g0), int(g1))))

    # Reference float64 filter check over all geom pairs in both worlds.
    corners = np.array([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])
    xpos_all = d.geom_xpos.numpy().astype(np.float64)
    xquat_all = d.geom_xquat.numpy().astype(np.float64)
    aabb = m.geom_aabb.numpy()[0].astype(np.float64)
    rbound = m.geom_rbound.numpy()[0].astype(np.float64)
    gmargin = m.geom_margin.numpy()[0].astype(np.float64)

    def _q2m(q: np.ndarray) -> np.ndarray:
      w, x, y, z = q
      return np.array(
        [
          [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
      )

    pairs_ref = set()
    for w in range(2):
      for i in range(mjm.ngeom):
        for j in range(i + 1, mjm.ngeom):
          margin = gmargin[i] + gmargin[j]
          p1, p2 = xpos_all[w, i], xpos_all[w, j]
          if flt & BroadphaseFilter.SPHERE:
            if np.linalg.norm(p2 - p1) > rbound[i] + rbound[j] + margin:
              continue
          rm1, rm2 = _q2m(xquat_all[w, i]), _q2m(xquat_all[w, j])
          c1, s1 = aabb[i, 0], aabb[i, 1]
          c2, s2 = aabb[j, 0], aabb[j, 1]
          wc1, wc2 = rm1 @ c1 + p1, rm2 @ c2 + p2
          if flt & BroadphaseFilter.AABB:
            pts1 = (corners * s1) @ rm1.T
            pts2 = (corners * s2) @ rm2.T
            if not (
              np.all(wc1 + pts1.max(axis=0) + margin >= wc2 + pts2.min(axis=0))
              and np.all(wc2 + pts2.max(axis=0) + margin >= wc1 + pts1.min(axis=0))
            ):
              continue
          if flt & BroadphaseFilter.OBB:
            ok = True
            for axis in list(rm1.T) + list(rm2.T):
              rad1 = np.sum(s1 * np.abs(rm1.T @ axis))
              rad2 = np.sum(s2 * np.abs(rm2.T @ axis))
              if rad1 + rad2 + margin < abs(np.dot(wc2 - wc1, axis)):
                ok = False
                break
            if not ok:
              continue
          pairs_ref.add((w, i, j))

    self.assertEqual(pairs_got, pairs_ref)


if __name__ == "__main__":
  wp.init()
  absltest.main()
