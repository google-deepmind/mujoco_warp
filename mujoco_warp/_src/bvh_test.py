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
"""Tests for BVH functions."""

import dataclasses

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import bvh
from mujoco_warp._src import ray


def _assert_eq(a, b, name):
  tol = 5e-4
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


@dataclasses.dataclass
class MinimalRenderContext:
  bvh_ngeom: int
  bvh_nflexgeom: int
  enabled_geom_ids: wp.array
  mesh_bounds_size: wp.array
  hfield_bounds_size: wp.array
  hfield_bounds_zcenter: wp.array
  flex_geom_flexid: wp.array
  flex_geom_edgeid: wp.array
  lower: wp.array
  upper: wp.array
  group: wp.array
  group_root: wp.array
  bvh: wp.Bvh = None
  bvh_id: wp.uint64 = None


def _create_minimal_context(mjm, nworld, enabled_geom_groups=None):
  if enabled_geom_groups is None:
    enabled_geom_groups = [0, 1, 2]

  geom_enabled_idx = [i for i in range(mjm.ngeom) if mjm.geom_group[i] in enabled_geom_groups]
  bvh_ngeom = len(geom_enabled_idx)

  return MinimalRenderContext(
    bvh_ngeom=bvh_ngeom,
    bvh_nflexgeom=0,
    enabled_geom_ids=wp.array(geom_enabled_idx, dtype=int),
    mesh_bounds_size=wp.zeros(max(mjm.nmesh, 1), dtype=wp.vec3),
    hfield_bounds_size=wp.zeros(max(mjm.nhfield, 1), dtype=wp.vec3),
    hfield_bounds_zcenter=wp.zeros(max(mjm.nhfield, 1), dtype=float),
    flex_geom_flexid=wp.zeros(max(mjm.nflex, 1), dtype=int),
    flex_geom_edgeid=wp.zeros(max(mjm.nflex, 1), dtype=int),
    lower=wp.zeros(nworld * bvh_ngeom, dtype=wp.vec3),
    upper=wp.zeros(nworld * bvh_ngeom, dtype=wp.vec3),
    group=wp.zeros(nworld * bvh_ngeom, dtype=int),
    group_root=wp.zeros(nworld, dtype=int),
  )


class BvhTest(parameterized.TestCase):
  def test_compute_bvh_bounds(self):
    """Tests that _compute_bvh_bounds kernel computes valid bounds."""
    mjm, mjd, m, d = test_data.fixture("primitives.xml")
    rc = _create_minimal_context(mjm, d.nworld)

    wp.launch(
      kernel=bvh._compute_bvh_bounds,
      dim=(d.nworld, rc.bvh_ngeom),
      inputs=[
        m.geom_type,
        m.geom_dataid,
        m.geom_size,
        d.geom_xpos,
        d.geom_xquat,
        rc.bvh_ngeom,
        rc.enabled_geom_ids,
        rc.mesh_bounds_size,
        rc.hfield_bounds_size,
        rc.hfield_bounds_zcenter,
        rc.lower,
        rc.upper,
        rc.group,
      ],
    )

    lower = rc.lower.numpy()
    upper = rc.upper.numpy()

    np.testing.assert_allclose(lower < upper, True, err_msg="lower < upper")

  def test_compute_bvh_bounds_multiworld(self):
    """Tests bounds computation with multiple worlds."""
    mjm, mjd, m, d = test_data.fixture("primitives.xml", nworld=4)
    rc = _create_minimal_context(mjm, d.nworld)

    wp.launch(
      kernel=bvh._compute_bvh_bounds,
      dim=(d.nworld, rc.bvh_ngeom),
      inputs=[
        m.geom_type,
        m.geom_dataid,
        m.geom_size,
        d.geom_xpos,
        d.geom_xquat,
        rc.bvh_ngeom,
        rc.enabled_geom_ids,
        rc.mesh_bounds_size,
        rc.hfield_bounds_size,
        rc.hfield_bounds_zcenter,
        rc.lower,
        rc.upper,
        rc.group,
      ],
    )

    self.assertEqual(rc.lower.shape[0], 4 * rc.bvh_ngeom, "lower")
    _assert_eq(rc.group.numpy(), np.repeat(np.arange(4), rc.bvh_ngeom), "group")

  def test_build_scene_bvh(self):
    """Tests that build_scene_bvh creates a valid BVH."""
    mjm, mjd, m, d = test_data.fixture("primitives.xml")
    rc = _create_minimal_context(mjm, 1)

    bvh.build_scene_bvh(mjm, mjd, rc, 1)

    self.assertIsNotNone(rc.bvh, "bvh")
    self.assertIsNotNone(rc.bvh_id, "bvh_id")

  def test_build_scene_bvh_multiworld(self):
    """Tests BVH construction with multiple worlds."""
    mjm, mjd, m, d = test_data.fixture("primitives.xml", nworld=8)
    rc = _create_minimal_context(mjm, 8)

    bvh.build_scene_bvh(mjm, mjd, rc, 8)

    self.assertEqual(rc.lower.shape, (8 * rc.bvh_ngeom,), "lower")
    self.assertEqual(rc.group_root.shape, (8,), "group_root")

  def test_refit_scene_bvh(self):
    """Tests that refit_scene_bvh updates bounds correctly."""
    mjm, mjd, m, d = test_data.fixture("primitives.xml")
    rc = _create_minimal_context(mjm, 1)

    bvh.build_scene_bvh(mjm, mjd, rc, 1)

    lower_before = rc.lower.numpy().copy()

    geom_xpos = d.geom_xpos.numpy()
    geom_xpos[:, :, 2] += 1.0
    d.geom_xpos = wp.array(geom_xpos, dtype=wp.vec3)

    bvh.refit_scene_bvh(m, d, rc)

    lower_after = rc.lower.numpy()
    self.assertFalse(np.array_equal(lower_before, lower_after), "lower_before != lower_after")

  def test_compute_bvh_group_roots(self):
    """Tests that group roots are computed for each world."""
    mjm, mjd, m, d = test_data.fixture("primitives.xml")
    rc = _create_minimal_context(mjm, 1)

    bvh.build_scene_bvh(mjm, mjd, rc, 1)

    group_root = rc.group_root.numpy()
    self.assertEqual(len(group_root), 1, "group_root")

  def test_compute_bvh_group_roots_multiworld(self):
    """Tests that each world has a unique group root."""
    mjm, mjd, m, d = test_data.fixture("primitives.xml", nworld=16)
    rc = _create_minimal_context(mjm, 16)

    bvh.build_scene_bvh(mjm, mjd, rc, 16)

    group_root = rc.group_root.numpy()
    self.assertEqual(rc.group_root.shape[0], 16, "group_root")
    self.assertEqual(len(set(group_root)), 16, "group_root")

  def test_build_mesh_bvh(self):
    """Tests that build_mesh_bvh creates a valid BVH and reframes tilted-inertia meshes."""
    mjm, mjd, m, d = test_data.fixture("ray.xml")

    mesh, half, bvh_rot, reframed = bvh.build_mesh_bvh(mjm, 0)

    self.assertNotEqual(mesh.id, wp.uint64(0), "mesh id")
    self.assertFalse(np.array_equal(np.array(half), np.array([0.0, 0.0, 0.0])), "mesh half size")
    self.assertFalse(reframed)
    np.testing.assert_allclose(np.array(bvh_rot).reshape(3, 3), np.eye(3))

    mjm_l, _, _, _ = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="l_shape"
                vertex="0 0 0  0.6 0 0  0.6 0.15 0  0.15 0.15 0  0.15 0.5 0  0 0.5 0
                        0 0 0.12  0.6 0 0.12  0.6 0.15 0.12  0.15 0.15 0.12  0.15 0.5 0.12  0 0.5 0.12"
                face="0 2 1  0 3 2  0 4 3  0 5 4
                      6 7 8  6 8 9  6 9 10  6 10 11
                      0 1 7  0 7 6  1 2 8  1 8 7  2 3 9  2 9 8
                      3 4 10  3 10 9  4 5 11  4 11 10  5 0 6  5 6 11"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="l_shape"/>
        </worldbody>
      </mujoco>
      """
    )
    mesh_l, _, bvh_rot_l, reframed_l = bvh.build_mesh_bvh(mjm_l, 0)
    self.assertNotEqual(mesh_l.id, wp.uint64(0))
    self.assertTrue(reframed_l)
    self.assertFalse(np.allclose(np.array(bvh_rot_l).reshape(3, 3), np.eye(3)))

  def test_build_hfield_bvh(self):
    """Tests that build_hfield_bvh creates a valid BVH."""
    mjm, mjd, m, d = test_data.fixture("ray.xml")

    hmesh, half, _ = bvh.build_hfield_bvh(mjm, 0)

    self.assertNotEqual(hmesh.id, wp.uint64(0), "hfield id")
    self.assertFalse(np.array_equal(np.array(half), np.array([0.0, 0.0, 0.0])), "hfield half size")

  def test_build_hfield_bvh_closed_prism(self):
    """Tests that the hfield mesh is a closed prism with outward winding and no T-junctions."""
    # flat border rows and columns are merged by _optimize_hfield_mesh, the bump is not
    mjm, _, _, _ = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <hfield name="hf" nrow="5" ncol="6" size="1 0.8 0.5 0.2"
                elevation="0 0 0 0 0 0  0 0 0 0 0 0  0 0 1 .5 0 0  0 0 0 0 0 0  .2 .2 .2 .2 .2 .2"/>
      </asset>
      <worldbody>
        <geom type="hfield" hfield="hf"/>
      </worldbody>
    </mujoco>
    """
    )
    hmesh, _, _ = bvh.build_hfield_bvh(mjm, 0)
    points = hmesh.points.numpy().astype(np.float64)
    tris = hmesh.indices.numpy().reshape(-1, 3)

    nr, nc = mjm.hfield_nrow[0], mjm.hfield_ncol[0]
    data = mjm.hfield_data.reshape((nr, nc))
    sz = mjm.hfield_size[0]
    _, top_indices, _ = bvh._optimize_hfield_mesh(data, nr, nc, sz[0], sz[1], sz[2], 0.5 * (nc - 1), 0.5 * (nr - 1))
    ntop = top_indices.shape[0] // 3
    self.assertGreater(tris.shape[0], ntop)

    # every wall and base edge is shared with exactly one other triangle in the opposite
    # direction, so the seams with the top surface and the bottom are watertight (no T-junctions)
    directed = {}
    for a, b, c in tris:
      for e in ((a, b), (b, c), (c, a)):
        directed[e] = directed.get(e, 0) + 1
    for a, b, c in tris[ntop:]:
      for e in ((a, b), (b, c), (c, a)):
        self.assertEqual(directed[e], 1, f"duplicate edge {e}")
        self.assertEqual(directed.get((e[1], e[0]), 0), 1, f"open seam edge {e}")

    # outward winding: wall and base normals point away from the prism axis or down
    p0, p1, p2 = points[tris[ntop:, 0]], points[tris[ntop:, 1]], points[tris[ntop:, 2]]
    normal = np.cross(p1 - p0, p2 - p0)
    centroid = (p0 + p1 + p2) / 3.0
    on_base = np.isclose(centroid[:, 2], -sz[3])
    self.assertTrue(np.all(normal[on_base, 2] < 0.0), "base winding")
    wall = ~on_base
    self.assertTrue(np.all(np.einsum("ij,ij->i", normal[wall, :2], centroid[wall, :2]) > 0.0), "wall winding")

  def test_compute_bvh_bounds_hfield_tight_z(self):
    """Tests that hfield scene bounds stay tight in z when the base is thicker than the relief."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <hfield name="hf" nrow="3" ncol="3" size="1 0.5 0.2 1" elevation="0 0 0 0 1 0 0 0 0"/>
      </asset>
      <worldbody>
        <geom type="hfield" hfield="hf" pos="0.3 -0.1 0.5"/>
      </worldbody>
    </mujoco>
    """
    )
    rc = _create_minimal_context(mjm, d.nworld)
    _, half, z_center = bvh.build_hfield_bvh(mjm, 0)
    rc.hfield_bounds_size = wp.array([half], dtype=wp.vec3)
    rc.hfield_bounds_zcenter = wp.array([z_center], dtype=float)

    wp.launch(
      kernel=bvh._compute_bvh_bounds,
      dim=(d.nworld, rc.bvh_ngeom),
      inputs=[
        m.geom_type,
        m.geom_dataid,
        m.geom_size,
        d.geom_xpos,
        d.geom_xquat,
        rc.bvh_ngeom,
        rc.enabled_geom_ids,
        rc.mesh_bounds_size,
        rc.hfield_bounds_size,
        rc.hfield_bounds_zcenter,
        rc.lower,
        rc.upper,
        rc.group,
      ],
    )

    # the prism spans z in [-size[3], size[2]] = [-1, 0.2] around the geom position
    _assert_eq(rc.lower.numpy()[0], [-0.7, -0.6, -0.5], "hfield lower")
    _assert_eq(rc.upper.numpy()[0], [1.3, 0.4, 0.7], "hfield upper")

  def test_aabb_range(self):
    """Tests ray-AABB intersection across hit, miss, interior, axis-aligned, and empty cases."""

    @wp.kernel(module="unique")
    def _eval_aabb_range(
      # In:
      pnt: wp.array[wp.vec3],
      vec: wp.array[wp.vec3],
      max_dist: wp.array[float],
      lower: wp.array[wp.vec3],
      upper: wp.array[wp.vec3],
      # Out:
      hit_out: wp.array[int],
      tmin_out: wp.array[float],
      tmax_out: wp.array[float],
    ):
      i = wp.tid()
      hit, tmin, tmax = ray.aabb_range(pnt[i], vec[i], max_dist[i], lower[i], upper[i])
      hit_out[i] = 1 if hit else 0
      tmin_out[i] = tmin
      tmax_out[i] = tmax

    pnts = wp.array(
      [
        [0.0, 0.0, 3.0],  # 0: axis-aligned hit from outside
        [2.0, 0.0, 3.0],  # 1: axis-aligned miss
        [0.0, 0.0, 0.0],  # 2: ray origin inside box
        [0.0, 0.0, 3.0],  # 3: subnormal x component (no NaN)
        [0.0, 0.0, 3.0],  # 4: inverted/empty box
        [0.0, 0.0, 3.0],  # 5: negative max_dist
        [0.0, 0.0, 3.0],  # 6: max_dist clamps tmax
        [0.0, 0.0, 3.0],  # 7: max_dist stops before box entry
      ],
      dtype=wp.vec3,
    )
    vecs = wp.array(
      [
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [1.0e-30, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
      ],
      dtype=wp.vec3,
    )
    max_dists = wp.array([10.0, 10.0, 10.0, 10.0, 10.0, -1.0, 2.5, 1.5], dtype=float)
    lowers = wp.array(
      [
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
      ],
      dtype=wp.vec3,
    )
    uppers = wp.array(
      [
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
      ],
      dtype=wp.vec3,
    )
    hit_out = wp.full(8, -1, dtype=int)
    tmin_out = wp.full(8, wp.inf, dtype=float)
    tmax_out = wp.full(8, wp.inf, dtype=float)

    wp.launch(
      _eval_aabb_range,
      dim=8,
      inputs=[pnts, vecs, max_dists, lowers, uppers],
      outputs=[hit_out, tmin_out, tmax_out],
    )

    np.testing.assert_array_equal(hit_out.numpy(), [1, 0, 1, 1, 0, 0, 1, 0])
    tmin_np = tmin_out.numpy()
    tmax_np = tmax_out.numpy()
    self.assertTrue(np.all(np.isfinite(tmin_np)) and np.all(np.isfinite(tmax_np)))
    _assert_eq(tmin_np[[0, 2, 3, 6]], [2.0, 0.0, 2.0, 2.0], "tmin")
    _assert_eq(tmax_np[[0, 2, 3, 6]], [4.0, 1.0, 4.0, 2.5], "tmax")

  @parameterized.parameters(1, 2)
  def test_world_bounds_exclude_planes_and_refit(self, nworld: int):
    """Planes are excluded from the BVH and compute_world_bounds tracks moved geoms."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <camera pos="0 -3 1" xyaxes="1 0 0 0 0 1"/>
          <geom name="floor" type="plane" size="20 20 0.1"/>
          <body name="ball" pos="0 0 1">
            <freejoint/>
            <geom type="sphere" size="0.2"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    rc = mjw.create_render_context(mjm, nworld=nworld, cam_res=(16, 16))
    self.assertEqual(rc.planes, (0,))
    self.assertEqual(rc.bvh_ngeom, 1)

    pad = bvh._WORLD_AABB_PAD
    world_lower = wp.full(nworld, wp.vec3(wp.inf, wp.inf, wp.inf), dtype=wp.vec3)
    world_upper = wp.full(nworld, wp.vec3(-wp.inf, -wp.inf, -wp.inf), dtype=wp.vec3)
    bvh.compute_world_bounds(
      m.geom_type,
      m.geom_dataid,
      m.geom_size,
      d.geom_xpos,
      d.geom_xquat,
      rc,
      nworld,
      world_lower,
      world_upper,
      extent=10.0,
    )
    _assert_eq(world_lower.numpy()[0], [-0.2 - pad, -0.2 - pad, 0.8 - pad], "initial world_lower")
    _assert_eq(world_upper.numpy()[0], [0.2 + pad, 0.2 + pad, 1.2 + pad], "initial world_upper")

    qpos = d.qpos.numpy()
    qpos[0, :3] = [1.5, -0.5, 2.0]
    if nworld == 2:
      qpos[1, :3] = [-1.0, 0.75, 0.5]
    d.qpos.assign(qpos)
    mjw.kinematics(m, d)

    world_lower.fill_(wp.vec3(wp.inf, wp.inf, wp.inf))
    world_upper.fill_(wp.vec3(-wp.inf, -wp.inf, -wp.inf))
    bvh.compute_world_bounds(
      m.geom_type,
      m.geom_dataid,
      m.geom_size,
      d.geom_xpos,
      d.geom_xquat,
      rc,
      nworld,
      world_lower,
      world_upper,
      extent=2.1,
    )

    lower = world_lower.numpy()
    upper = world_upper.numpy()
    _assert_eq(lower[0], [1.3 - pad, -0.7 - pad, 1.8 - pad], "refit world 0 lower")
    # z upper = 2.2 + pad is clamped to extent = 2.1
    _assert_eq(upper[0], [1.7 + pad, -0.3 + pad, 2.1], "refit world 0 upper")
    if nworld == 2:
      _assert_eq(lower[1], [-1.2 - pad, 0.55 - pad, 0.3 - pad], "refit world 1 lower")
      _assert_eq(upper[1], [-0.8 + pad, 0.95 + pad, 0.7 + pad], "refit world 1 upper")
      self.assertFalse(np.allclose(lower[0], lower[1]))


if __name__ == "__main__":
  wp.init()
  absltest.main()
