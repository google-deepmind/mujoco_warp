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

"""Tests for SDF collisions, gradient evaluation, and dynamic stability."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import collision_sdf
from mujoco_warp._src.types import MJ_MAXCONPAIR
from mujoco_warp._src.types import vec8
from mujoco_warp._src.types import vec8i

_CUBE_VERTS = "1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"
_UNIT_CUBE_VERTS = (
  "-0.5 -0.5 -0.5  0.5 -0.5 -0.5  -0.5 0.5 -0.5  0.5 0.5 -0.5  -0.5 -0.5 0.5  0.5 -0.5 0.5  -0.5 0.5 0.5  0.5 0.5 0.5"
)


def _cube_pair_xml(
  geom1: str = 'type="mesh" mesh="cube_mesh"',
  pos: str = "0 0 1.95",
  euler: str = "",
  scale: str = "",
  sdf_mesh: str = "cube_sdf",
  geom_attrs: str = "",
  verts: str = _CUBE_VERTS,
  sensor_cutoff: float | None = None,
) -> str:
  scale_attr = f' scale="{scale}"' if scale else ""
  euler_attr = f' euler="{euler}"' if euler else ""
  extra_attr = f" {geom_attrs}" if geom_attrs else ""
  sensor = f'<sensor><distance geom1="g1" geom2="g2" cutoff="{sensor_cutoff}"/></sensor>' if sensor_cutoff is not None else ""
  return f"""
  <mujoco>
    <asset>
      <mesh name="cube_mesh"{scale_attr} vertex="{verts}"/>
      <mesh name="cube_sdf"{scale_attr} vertex="{verts}"/>
    </asset>
    <worldbody>
      <body>
        <geom name="g1" {geom1}{extra_attr}/>
      </body>
      <body pos="{pos}"{euler_attr}>
        <freejoint/>
        <geom name="g2" type="sdf" mesh="{sdf_mesh}"{extra_attr}/>
      </body>
    </worldbody>
    {sensor}
  </mujoco>
  """


@wp.func
def _make_volume(
  # Model:
  oct_child: wp.array[vec8i],
  oct_aabb: wp.array2d[wp.vec3],
  oct_coeff: wp.array[vec8],
) -> collision_sdf.VolumeData:
  vd = collision_sdf.VolumeData()
  vd.oct_child = oct_child
  vd.oct_aabb = oct_aabb
  vd.oct_coeff = oct_coeff
  vd.root = 0
  vd.center = oct_aabb[0, 0]
  vd.half_size = oct_aabb[0, 1]
  vd.valid = True
  return vd


def _plate_mesh(half: float, ncell: int) -> tuple[str, str]:
  """Returns vertices and faces of a box with an ncell x ncell tessellated top face at z = 0.1."""
  xs = np.linspace(-half, half, ncell + 1)
  top = [[x, y, 0.1] for y in xs for x in xs]
  bottom = [[-half, -half, -0.1], [half, -half, -0.1], [half, half, -0.1], [-half, half, -0.1]]
  faces = []
  for j in range(ncell):
    for i in range(ncell):
      v = j * (ncell + 1) + i
      faces += [[v, v + 1, v + ncell + 2], [v, v + ncell + 2, v + ncell + 1]]
  b = len(top)
  faces += [[b, b + 2, b + 1], [b, b + 3, b + 2]]
  corner = [0, ncell, (ncell + 1) ** 2 - 1, ncell * (ncell + 1)]
  for k in range(4):
    faces += [[corner[k], b + k, b + (k + 1) % 4], [corner[k], b + (k + 1) % 4, corner[(k + 1) % 4]]]
  vert = " ".join(f"{x:.6g}" for x in np.ravel(top + bottom))
  return vert, " ".join(str(i) for i in np.ravel(faces))


@wp.kernel
def _frank_wolfe_kernel(
  # Model:
  oct_child: wp.array[vec8i],
  oct_aabb: wp.array2d[wp.vec3],
  oct_coeff: wp.array[vec8],
  # In:
  vert_in: wp.array[wp.vec3],
  niter: int,
  # Out:
  point_out: wp.array[wp.vec3],
  dist_out: wp.array[float],
):
  volume = _make_volume(oct_child, oct_aabb, oct_coeff)
  x0 = (vert_in[0] + vert_in[1] + vert_in[2]) / 3.0
  dist, x = collision_sdf._frank_wolfe_triangle(
    vert_in[0], vert_in[1], vert_in[2], x0, volume, -1, collision_sdf.vec_pluginattr(), niter
  )
  point_out[0] = x
  dist_out[0] = dist


def _run_collision(m, d, w1_dz: float | None = None, w1_z: float | None = None):
  """Optionally perturbs world 1 z-position, poisons contact outputs, and runs collision."""
  if d.nworld == 2 and (w1_dz is not None or w1_z is not None):
    qpos = d.qpos.numpy()
    qpos[1, 2] = qpos[1, 2] + w1_dz if w1_dz is not None else w1_z
    d.qpos.assign(qpos)
    mjw.kinematics(m, d)

  d.contact.dist.fill_(wp.inf)
  d.contact.pos.fill_(wp.inf)
  d.contact.frame.fill_(wp.inf)
  d.contact.includemargin.fill_(wp.inf)
  d.contact.worldid.fill_(-1)
  d.nacon.fill_(-1)

  mjw.collision(m, d)
  nacon = int(d.nacon.numpy()[0])
  return (
    nacon,
    d.contact.dist.numpy()[:nacon],
    d.contact.pos.numpy()[:nacon],
    d.contact.frame.numpy()[:nacon, 0],
    d.contact.worldid.numpy()[:nacon],
  )


class CollisionSdfTest(parameterized.TestCase):
  def test_sample_volume_sdf_values(self):
    """Tests sample_volume_sdf on a cube octree SDF."""
    _, _, m, _ = test_data.fixture(
      xml=f'<mujoco><asset><mesh name="cube" vertex="{_CUBE_VERTS}"/></asset>'
      '<worldbody><geom type="sdf" mesh="cube"/></worldbody></mujoco>'
    )

    @wp.kernel
    def eval_sdf(
      oct_child: wp.array[collision_sdf.vec8i],
      oct_aabb: wp.array2d[wp.vec3],
      oct_coeff: wp.array[collision_sdf.vec8],
      points: wp.array[wp.vec3],
      out_sdf: wp.array[float],
    ):
      tid = wp.tid()
      out_sdf[tid] = collision_sdf.sample_volume_sdf(points[tid], _make_volume(oct_child, oct_aabb, oct_coeff))

    test_pts = [
      wp.vec3(0.0, 0.0, 0.0),  # center
      wp.vec3(1.0, 0.0, 0.0),  # surface
      wp.vec3(0.0, 1.0, 0.0),  # surface
      wp.vec3(0.0, 0.0, 1.0),  # surface
      wp.vec3(1.5, 0.0, 0.0),  # exterior
    ]
    pts_wp = wp.array(test_pts, dtype=wp.vec3)
    out_wp = wp.zeros(len(test_pts), dtype=float)
    wp.launch(eval_sdf, dim=len(test_pts), inputs=[m.oct_child, m.oct_aabb, m.oct_coeff, pts_wp, out_wp])

    vals = out_wp.numpy()
    self.assertLess(vals[0], -0.5)
    for v in vals[1:4]:
      self.assertAlmostEqual(v, 0.0, delta=0.08)
    self.assertGreater(vals[4], 0.3)

  @parameterized.product(
    geomtype=["mesh", "sdf", "box"],
    case=[('margin="0.1"', 0.2), ('gap="0.05"', 0.0)],
  )
  def test_sdf_margin_gap(self, geomtype, case):
    """Tests that only penetrating pairs generate contacts with margin or gap, as in MuJoCo C."""
    geom_attrs, includemargin = case
    geom = {"mesh": 'type="mesh" mesh="cube_mesh"', "sdf": 'type="sdf" mesh="cube_mesh"', "box": 'type="box" size="1 1 1"'}[
      geomtype
    ]
    # world 0 is separated by 0.04 (within margin or gap), world 1 penetrates by 0.05
    _, mjd, m, d = test_data.fixture(xml=_cube_pair_xml(geom1=geom, pos="0 0 2.04", geom_attrs=geom_attrs), nworld=2)
    self.assertEqual(mjd.ncon, 0)

    nacon, dists, _, _, worldids = _run_collision(m, d, w1_z=1.95)
    # the broadphase admits the pair in both worlds
    self.assertEqual(d.ncollision.numpy()[0], 2)
    self.assertGreater(nacon, 0)
    np.testing.assert_array_equal(worldids, 1)
    self.assertTrue(np.all(dists < 0.0), dists)
    np.testing.assert_allclose(d.contact.includemargin.numpy()[:nacon], includemargin, atol=1e-6)

  @parameterized.product(geomtype=["mesh", "sdf"], offset=[1.9, 2.1])
  def test_sdf_overlapping_bounds_no_contact(self, geomtype, offset):
    """Tests that separated geoms with overlapping bounding boxes generate no contacts."""
    # the rotated SDF cube's bounding box overlaps g1's but the geoms are 0.27 or 0.56 apart;
    # at the larger offset the SDF is also outside the bounding sphere of the mesh
    _, mjd, m, d = test_data.fixture(
      xml=_cube_pair_xml(
        geom1=f'type="{geomtype}" mesh="cube_mesh"', pos=f"{offset} {offset} 0", euler="0 0 45", geom_attrs='margin="0.3"'
      )
    )
    self.assertEqual(mjd.ncon, 0)

    nacon, _, _, _, _ = _run_collision(m, d)
    self.assertEqual(d.ncollision.numpy()[0], 1)
    self.assertEqual(nacon, 0)

  @parameterized.parameters(
    # triangle outside the cube: stays on the triangle, distance to the +x face
    ([[1.5, -0.5, -0.5], [1.5, 0.5, -0.5], [1.5, 0.0, 0.5]], 30, None, 0.5),
    # the deepest vertex is selected regardless of vertex order
    ([[0.5, 0.0, 0.0], [0.9, 0.3, 0.0], [0.9, 0.0, 0.3]], 30, [0.5, 0.0, 0.0], -0.5),
    ([[0.9, 0.3, 0.0], [0.5, 0.0, 0.0], [0.9, 0.0, 0.3]], 30, [0.5, 0.0, 0.0], -0.5),
    ([[0.9, 0.3, 0.0], [0.9, 0.0, 0.3], [0.5, 0.0, 0.0]], 30, [0.5, 0.0, 0.0], -0.5),
  )
  def test_frank_wolfe_triangle(self, vert, niter, expected_point, expected_dist):
    """Tests Frank-Wolfe minimization of a cube SDF over a triangle."""
    _, _, m, _ = test_data.fixture(
      xml=f'<mujoco><asset><mesh name="cube" vertex="{_CUBE_VERTS}"/></asset>'
      '<worldbody><geom type="sdf" mesh="cube"/></worldbody></mujoco>'
    )

    out_pt = wp.full(1, wp.inf, dtype=wp.vec3)
    out_dist = wp.full(1, wp.inf, dtype=float)
    wp.launch(
      _frank_wolfe_kernel,
      dim=1,
      inputs=[m.oct_child, m.oct_aabb, m.oct_coeff, wp.array(vert, dtype=wp.vec3), niter],
      outputs=[out_pt, out_dist],
    )

    pt, dist = out_pt.numpy()[0], out_dist.numpy()[0]
    if expected_point is None:
      self.assertAlmostEqual(pt[0], vert[0][0], delta=1e-3)
    else:
      np.testing.assert_allclose(pt, expected_point, atol=1e-5)
    self.assertAlmostEqual(dist, expected_dist, delta=0.05)

  @parameterized.parameters(1, 2)
  def test_mesh_sdf_dynamic_stability(self, nworld):
    """Tests dynamic stability over 10 timesteps of a freejoint SDF mesh cube."""
    _, _, m, d = test_data.fixture(xml=_cube_pair_xml(pos="0 0 2.2", euler="30 0 0"), nworld=nworld)

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 0] += 0.1  # offset world 1 horizontally
      d.qpos.assign(qpos)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(10):
      wp.capture_launch(capture.graph)
      self.assertGreater(d.nacon.numpy()[0], 0, "Expected collisions during dynamic step")

    pos, vel = d.qpos.numpy(), d.qvel.numpy()
    self.assertFalse(np.isnan(pos).any(), "NaN found in qpos")
    self.assertFalse(np.isnan(vel).any(), "NaN found in qvel")

    for w in range(nworld):
      self.assertGreater(pos[w, 2], 2.0, f"Cube fell through bottom in world {w}: z={pos[w, 2]}")
      self.assertLess(pos[w, 2], 2.5, f"Cube launched upward in world {w}: z={pos[w, 2]}")
      self.assertLess(np.linalg.norm(vel[w, :3]), 5.0, f"Velocity exploded in world {w}: {vel[w, :3]}")

    if nworld == 2:
      self.assertFalse(np.allclose(pos[0], pos[1]))

  @parameterized.parameters("cube_mesh", "cube_sdf")
  def test_mesh_sdf_octree_mesh(self, mesh):
    """Tests that mesh geoms collide via BVH triangles even if the mesh has an octree."""
    _, mjd, m, d = test_data.fixture(xml=_cube_pair_xml(sdf_mesh=mesh))

    nacon, dist, pos, normal, _ = _run_collision(m, d)
    self.assertEqual(nacon, mjd.ncon)
    self.assertGreater(nacon, 0)
    np.testing.assert_allclose(dist, mjd.contact.dist[: mjd.ncon], atol=1e-4)
    np.testing.assert_allclose(pos, mjd.contact.pos[: mjd.ncon], atol=1e-4)
    np.testing.assert_allclose(normal, mjd.contact.frame[: mjd.ncon, :3], atol=1e-4)

  @parameterized.parameters(1, 2)
  def test_mesh_sdf_small_scale(self, nworld):
    """Tests SDF collision on sub-centimeter scale geometry (10mm cube)."""
    mjm, mjd, m, d = test_data.fixture(xml=_cube_pair_xml(pos="0 0 0.0095", scale="0.005 0.005 0.005"), nworld=nworld)

    nacon, dists, _, _, worldids = _run_collision(m, d, w1_dz=0.0002)
    self.assertGreater(nacon, 0, "Expected contacts for small-scale geometry")
    self.assertTrue(np.all(dists <= 1e-6), f"Expected non-positive distances: {dists}")
    for w, z in enumerate([0.0095, 0.0097][:nworld]):
      mjd.qpos[2] = z
      mujoco.mj_forward(mjm, mjd)
      self.assertEqual(np.any(worldids == w), mjd.ncon > 0)

  @parameterized.parameters(1, 2)
  def test_sdf_sdf_contact_position_midpoint(self, nworld):
    """Tests that SDF-SDF contact position offset has the correct sign along normal."""
    _, _, m, d = test_data.fixture(xml=_cube_pair_xml(geom1='type="sdf" mesh="cube_mesh"', pos="0 0 1.9"), nworld=nworld)

    nacon, dists, positions, normals, worldids = _run_collision(m, d, w1_dz=-0.05)
    self.assertGreater(nacon, 0, "Expected contacts between colliding SDF cubes")
    self.assertTrue(np.all(dists < 0.0), f"Expected penetration dist < 0, got {dists}")
    self.assertTrue(np.all(normals[:, 2] > 0.9), f"Expected normals along +Z, got {normals}")

    # contact position offset must follow: pos + normal * (0.5 * dist)
    mean_z = float(np.mean(positions[:, 2]))
    self.assertLessEqual(mean_z, 0.95, f"Contact pos Z shifted in wrong direction: {mean_z} > 0.95")

    if nworld == 2:
      self.assertFalse(np.allclose(np.mean(positions[worldids == 0, 2]), np.mean(positions[worldids == 1, 2])))

  @parameterized.parameters(
    (1, "0 0 1.95", 0.0, 5.0),
    (2, "0 0 1.95", 0.02, 5.0),
    (1, "0 0 3", 0.0, 10.0),
  )
  def test_sdf_collision_sensor(self, nworld, pos, w1_dz, cutoff):
    """Tests collision distance sensor parity with MuJoCo C for mesh-SDF pairs."""
    mjm, mjd, m, d = test_data.fixture(xml=_cube_pair_xml(pos=pos, sensor_cutoff=cutoff), nworld=nworld)

    if nworld == 2 and w1_dz != 0.0:
      qpos = d.qpos.numpy()
      qpos[1, 2] += w1_dz
      d.qpos.assign(qpos)

    d.sensordata.fill_(wp.inf)
    d.nacon.fill_(-1)
    mjw.forward(m, d)

    sensordata = d.sensordata.numpy()
    for w in range(nworld):
      if w == 1:
        mjd.qpos[2] += w1_dz
        mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(sensordata[w, 0], mjd.sensordata[0], atol=1e-3)

  @parameterized.parameters(1, 2)
  def test_mesh_sdf_large_triangle_interior(self, nworld):
    """Tests Mesh-SDF contact when a large mesh triangle's vertices lie outside the SDF AABB."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
          <mesh name="plate" vertex="-5 -5 -0.1  5 -5 -0.1  5 5 -0.1  -5 5 -0.1  -5 -5 0.1  5 -5 0.1  5 5 0.1  -5 5 0.1"/>
        </asset>
        <worldbody>
          <body pos="0 0 -0.05"><geom type="mesh" mesh="plate"/></body>
          <body pos="0 0 0.5"><freejoint/><geom type="sdf" mesh="cube"/></body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    nacon, dists, _, _, worldids = _run_collision(m, d, w1_z=0.48)
    self.assertGreater(nacon, 0)

    for w, z in enumerate([0.5, 0.48][:nworld]):
      mjd.qpos[2] = z
      mujoco.mj_forward(mjm, mjd)
      w_mask = worldids == w
      self.assertTrue(np.any(w_mask))
      np.testing.assert_allclose(np.min(dists[w_mask]), mjd.contact.dist[: mjd.ncon].min(), atol=1e-2)

    if nworld == 2:
      self.assertFalse(np.allclose(np.min(dists[worldids == 0]), np.min(dists[worldids == 1])))

  def test_mesh_sdf_c_parity_tessellated(self):
    """Tests Mesh-SDF contact count, depth, and cap parity with MuJoCo C on a tessellated plate."""
    vert, face = _plate_mesh(0.5, 20)
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="plate" vertex="{vert}" face="{face}" inertia="shell"/>
          <mesh name="cube" vertex="{_CUBE_VERTS}"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="plate"/>
          <body pos="0 0 1.07" euler="0 3 0">
            <freejoint/>
            <geom type="sdf" mesh="cube"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nconmax=128,
    )

    nacon, dists, _, _, _ = _run_collision(m, d)
    self.assertGreater(nacon, 0)
    self.assertLessEqual(nacon, MJ_MAXCONPAIR)
    np.testing.assert_allclose(dists.min(), mjd.contact.dist[: mjd.ncon].min(), atol=1e-4)

  def test_sdf_sdf_coincident(self):
    """Tests coincident SDF geoms, where the midsurface normal is degenerate."""
    _, mjd, m, d = test_data.fixture(xml=_cube_pair_xml(geom1='type="sdf" mesh="cube_mesh"', pos="0 0 0"))

    nacon, dists, _, normals, _ = _run_collision(m, d)
    self.assertEqual(nacon, mjd.ncon)
    self.assertGreater(nacon, 0)
    # float32 line search ends at a different depth for a few initial points
    np.testing.assert_allclose(np.mean(dists), np.mean(mjd.contact.dist), atol=5e-3)
    np.testing.assert_allclose(normals, mjd.contact.frame[:, :3], atol=1e-5)

  def test_mesh_sdf_and_sdf_sdf(self):
    """Tests a model with both Mesh-SDF and SDF-SDF pairs."""
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="cube_mesh" vertex="{_CUBE_VERTS}"/>
          <mesh name="cube_sdf" vertex="{_CUBE_VERTS}"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="cube_mesh"/>
          <geom type="sdf" mesh="cube_sdf" pos="5 0 0"/>
          <body pos="0 0 1.95">
            <freejoint/>
            <geom type="sdf" mesh="cube_sdf"/>
          </body>
          <body pos="5 0 1.95">
            <freejoint/>
            <geom type="sdf" mesh="cube_sdf"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    nacon, dists, _, _, _ = _run_collision(m, d)
    geoms = d.contact.geom.numpy()[:nacon]
    mesh_sdf = np.all(geoms == [0, 2], axis=1)
    sdf_sdf = np.all(geoms == [1, 3], axis=1)
    self.assertTrue(np.all(mesh_sdf | sdf_sdf), geoms)

    # Mesh-SDF: matches MuJoCo C contacts
    mj_mesh_sdf = np.all(mjd.contact.geom == [0, 2], axis=1)
    self.assertEqual(mesh_sdf.sum(), mj_mesh_sdf.sum())
    np.testing.assert_allclose(dists[mesh_sdf], mjd.contact.dist[mj_mesh_sdf], atol=1e-4)

    # SDF-SDF: same contacts as MuJoCo C
    mj_sdf_sdf = np.all(mjd.contact.geom == [1, 3], axis=1)
    self.assertEqual(sdf_sdf.sum(), mj_sdf_sdf.sum())
    np.testing.assert_allclose(np.sort(dists[sdf_sdf]), np.sort(mjd.contact.dist[mj_sdf_sdf]), atol=1e-4)

  @parameterized.parameters(False, True)
  def test_hfield_sdf(self, sdf_pair):
    """Tests that hfield-SDF pairs are skipped, as in MuJoCo C."""
    # optionally add a second SDF geom that penetrates the first one
    sdf_body = '<body pos="0 0 3.45"><freejoint/><geom type="sdf" mesh="cube"/></body>' if sdf_pair else ""
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="cube" vertex="{_CUBE_VERTS}"/>
          <hfield name="hfield" nrow="2" ncol="2" size="3 3 1 1" elevation="1 1 1 1"/>
        </asset>
        <worldbody>
          <geom type="hfield" hfield="hfield"/>
          <body pos="0 0 1.5">
            <freejoint/>
            <geom type="sdf" mesh="cube"/>
          </body>
          {sdf_body}
        </worldbody>
      </mujoco>
      """
    )

    nacon, _, _, _, _ = _run_collision(m, d)
    self.assertEqual(nacon, mjd.ncon)
    self.assertEqual(nacon > 0, sdf_pair)
    # no contact involves the hfield (geom 0)
    self.assertTrue(np.all(d.contact.geom.numpy()[:nacon] != 0))

  def test_mesh_sdf_reversed_geom_order(self):
    """Tests Mesh-SDF collision when the SDF geom precedes the mesh geom."""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="cube_sdf" vertex="{_CUBE_VERTS}"/>
          <mesh name="cube_mesh" vertex="{_CUBE_VERTS}"/>
        </asset>
        <worldbody>
          <body>
            <geom name="g_sdf" type="sdf" mesh="cube_sdf"/>
          </body>
          <body pos="0 0 1.95">
            <freejoint/>
            <geom name="g_mesh" type="mesh" mesh="cube_mesh"/>
          </body>
        </worldbody>
        <contact>
          <pair geom1="g_sdf" geom2="g_mesh"/>
        </contact>
      </mujoco>
      """
    )

    nacon, dist, _, normal, _ = _run_collision(m, d)
    self.assertGreater(nacon, 0)
    deepest = np.argmin(dist)
    np.testing.assert_array_equal(d.contact.geom.numpy()[deepest], [1, 0])
    np.testing.assert_allclose(dist[deepest], -0.05, atol=1e-3)
    np.testing.assert_allclose(normal[deepest], [0.0, 0.0, -1.0], atol=1e-3)


if __name__ == "__main__":
  absltest.main()
