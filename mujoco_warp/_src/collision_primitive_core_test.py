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
"""Tests for collision primitives and their witnesses."""

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

from mujoco_warp._src import collision_primitive_core
from mujoco_warp._src.collision_primitive_core import sphere_triangle
from mujoco_warp._src.types import mat23
from mujoco_warp._src.types import mat83
from mujoco_warp._src.types import vec8
from mujoco_warp._src.types import vec8i


@wp.kernel
def sphere_triangle_kernel(
  # In:
  sphere_pos: wp.vec3,
  sphere_radius: float,
  t1: wp.vec3,
  t2: wp.vec3,
  t3: wp.vec3,
  tri_radius: float,
  margin: float,
  # Out:
  dist_out: wp.array[float],
  pos_out: wp.array[wp.vec3],
  normal_out: wp.array[wp.vec3],
):
  dist, pos, normal = sphere_triangle(sphere_pos, sphere_radius, t1, t2, t3, tri_radius, margin)
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal


class SphereTriangleTest(parameterized.TestCase):
  """Tests for sphere_triangle collision."""

  def _run_sphere_triangle(
    self,
    sphere_pos: np.ndarray,
    sphere_radius: float,
    t1: np.ndarray,
    t2: np.ndarray,
    t3: np.ndarray,
    tri_radius: float,
    margin: float = 1.0,
  ):
    """Helper to run the sphere_triangle kernel and return results."""
    dist = wp.zeros(1, dtype=float)
    pos = wp.zeros(1, dtype=wp.vec3)
    normal = wp.zeros(1, dtype=wp.vec3)

    wp.launch(
      sphere_triangle_kernel,
      dim=1,
      inputs=[
        wp.vec3(sphere_pos),
        sphere_radius,
        wp.vec3(t1),
        wp.vec3(t2),
        wp.vec3(t3),
        tri_radius,
        margin,
      ],
      outputs=[dist, pos, normal],
    )

    return dist.numpy()[0], pos.numpy()[0], normal.numpy()[0]

  def test_sphere_above_triangle_center(self):
    """Sphere directly above triangle center."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    sphere_pos = np.array([0.5, 0.33, 0.5])
    sphere_radius = 0.2
    tri_radius = 0.0

    dist, pos, normal = self._run_sphere_triangle(sphere_pos, sphere_radius, t1, t2, t3, tri_radius)

    expected_dist = 0.5 - sphere_radius
    np.testing.assert_allclose(dist, expected_dist, atol=1e-5)
    np.testing.assert_allclose(normal, [0, 0, -1], atol=1e-5)

  def test_sphere_penetrating_triangle(self):
    """Sphere penetrating the triangle plane."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    sphere_pos = np.array([0.5, 0.33, 0.1])
    sphere_radius = 0.2
    tri_radius = 0.0

    dist, pos, normal = self._run_sphere_triangle(sphere_pos, sphere_radius, t1, t2, t3, tri_radius)

    expected_dist = 0.1 - sphere_radius
    self.assertLess(dist, 0)
    np.testing.assert_allclose(dist, expected_dist, atol=1e-5)
    np.testing.assert_allclose(normal, [0, 0, -1], atol=1e-5)

  def test_sphere_near_edge(self):
    """Sphere center projects outside triangle, nearest point is on edge."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    sphere_pos = np.array([0.5, -0.3, 0.3])
    sphere_radius = 0.2
    tri_radius = 0.0

    dist, pos, normal = self._run_sphere_triangle(sphere_pos, sphere_radius, t1, t2, t3, tri_radius)

    self.assertGreater(dist, 0)

  def test_sphere_near_vertex(self):
    """Sphere center nearest to a vertex of the triangle."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    sphere_pos = np.array([-0.3, -0.3, 0.0])
    sphere_radius = 0.2
    tri_radius = 0.0

    dist, pos, normal = self._run_sphere_triangle(sphere_pos, sphere_radius, t1, t2, t3, tri_radius)

    expected_vec = sphere_pos - t1
    expected_length = np.linalg.norm(expected_vec)
    expected_dist = expected_length - sphere_radius
    np.testing.assert_allclose(dist, expected_dist, atol=1e-5)

  def test_with_triangle_radius(self):
    """Triangle with non-zero radius (flex element)."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    sphere_pos = np.array([0.5, 0.33, 0.5])
    sphere_radius = 0.2
    tri_radius = 0.1

    dist, pos, normal = self._run_sphere_triangle(sphere_pos, sphere_radius, t1, t2, t3, tri_radius)

    expected_dist = 0.5 - sphere_radius - tri_radius
    np.testing.assert_allclose(dist, expected_dist, atol=1e-5)

  def test_sphere_center_on_triangle(self):
    """Zero center-to-triangle distance uses the mju_normalize3 fallback normal (1, 0, 0)."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    sphere_pos = np.array([0.5, 0.33, 0.0])

    dist, pos, normal = self._run_sphere_triangle(sphere_pos, 0.1, t1, t2, t3, 0.0)

    np.testing.assert_allclose(dist, -0.1, atol=1e-6)
    np.testing.assert_allclose(normal, [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pos, [0.55, 0.33, 0.0], atol=1e-6)

  def test_sphere_center_near_triangle(self):
    """A tiny nonzero center-to-triangle distance keeps the triangle normal, as in MuJoCo C."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    sphere_pos = np.array([0.5, 0.33, 5.0e-8])

    dist, pos, normal = self._run_sphere_triangle(sphere_pos, 0.1, t1, t2, t3, 0.0)

    np.testing.assert_allclose(dist, -0.1, atol=1e-6)
    np.testing.assert_allclose(normal, [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(pos, [0.5, 0.33, -0.05], atol=1e-6)

  @parameterized.parameters(
    (np.array([0.5, 0.33, 0.5]),),  # rejected by the plane-distance test
    (np.array([0.5, -0.5, 0.0]),),  # in-plane, rejected by the nearest-point test
  )
  def test_sphere_beyond_margin(self, sphere_pos):
    """Beyond margin + radii there is no contact, as in MuJoCo."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])

    dist, _, _ = self._run_sphere_triangle(sphere_pos, 0.2, t1, t2, t3, 0.0, margin=0.01)

    self.assertEqual(dist, collision_primitive_core.MJ_MAXVAL)

  def test_sphere_degenerate_triangle(self):
    """Degenerate (collinear and coincident) triangles return exact distance, no NaNs."""
    # collinear triangle along x in [0, 1]
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([0.5, 0.0, 0.0])
    t3 = np.array([1.0, 0.0, 0.0])

    # far sphere: must not produce a phantom contact
    dist, _, _ = self._run_sphere_triangle(np.array([0.5, 0.5, 0.0]), 0.1, t1, t2, t3, 0.0, margin=0.01)
    self.assertEqual(dist, collision_primitive_core.MJ_MAXVAL)

    # near sphere: distance to segment [0, 1] on x-axis
    dist, pos, normal = self._run_sphere_triangle(np.array([0.5, 0.08, 0.0]), 0.1, t1, t2, t3, 0.0, margin=0.01)
    np.testing.assert_allclose(dist, -0.02, atol=1e-6)
    np.testing.assert_allclose(normal, [0.0, -1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pos, [0.5, -0.01, 0.0], atol=1e-6)

    # coincident first two vertices (t1 == t2): tri_weights must not divide 0/0
    dist, pos, normal = self._run_sphere_triangle(np.array([0.5, 0.08, 0.0]), 0.1, t1, t1, t3, 0.0, margin=0.01)
    self.assertTrue(np.isfinite(dist))
    np.testing.assert_allclose(dist, -0.02, atol=1e-6)
    np.testing.assert_allclose(normal, [0.0, -1.0, 0.0], atol=1e-6)


@wp.kernel
def box_triangle_kernel(
  # In:
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
  t1: wp.vec3,
  t2: wp.vec3,
  t3: wp.vec3,
  tri_radius: float,
  margin: float,
  # Out:
  dist_out: wp.array[collision_primitive_core.vec11],
  pos_out: wp.array[collision_primitive_core.mat113],
  normal_out: wp.array[collision_primitive_core.mat113],
):
  dist, pos, normal = collision_primitive_core.box_triangle(box_pos, box_rot, box_size, t1, t2, t3, tri_radius, margin)
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal


class BoxTriangleTest(parameterized.TestCase):
  """Tests for box_triangle collision."""

  def _run_box_triangle(
    self,
    box_pos: np.ndarray,
    box_rot: np.ndarray,
    box_size: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    t3: np.ndarray,
    tri_radius: float,
    margin: float = 1.0,
  ):
    """Helper to run the box_triangle kernel and return results."""
    dist = wp.zeros(1, dtype=collision_primitive_core.vec11)
    pos = wp.zeros(1, dtype=collision_primitive_core.mat113)
    normal = wp.zeros(1, dtype=collision_primitive_core.mat113)

    wp.launch(
      box_triangle_kernel,
      dim=1,
      inputs=[
        wp.vec3(box_pos),
        wp.mat33(
          box_rot[0, 0],
          box_rot[0, 1],
          box_rot[0, 2],
          box_rot[1, 0],
          box_rot[1, 1],
          box_rot[1, 2],
          box_rot[2, 0],
          box_rot[2, 1],
          box_rot[2, 2],
        ),
        wp.vec3(box_size),
        wp.vec3(t1),
        wp.vec3(t2),
        wp.vec3(t3),
        tri_radius,
        margin,
      ],
      outputs=[dist, pos, normal],
    )

    return dist.numpy()[0], pos.numpy()[0], normal.numpy()[0]

  def test_box_above_triangle(self):
    """Box positioned above a triangle."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    box_pos = np.array([0.5, 0.33, 0.3])
    box_rot = np.eye(3)
    box_size = np.array([0.1, 0.1, 0.1])
    tri_radius = 0.0

    dist, pos, normal = self._run_box_triangle(box_pos, box_rot, box_size, t1, t2, t3, tri_radius)

    self.assertLess(dist[0], collision_primitive_core.MJ_MAXVAL)

  def test_box_penetrating_triangle(self):
    """Box with corner penetrating the triangle."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    # Position box so triangle vertex t1 is inside the box
    box_pos = np.array([0.0, 0.0, 0.05])
    box_rot = np.eye(3)
    box_size = np.array([0.2, 0.2, 0.2])
    tri_radius = 0.0

    dist, pos, normal = self._run_box_triangle(box_pos, box_rot, box_size, t1, t2, t3, tri_radius)

    # Vertex t1 is inside the box, so we should get a contact
    self.assertLess(dist[0], collision_primitive_core.MJ_MAXVAL)

  def test_with_triangle_radius(self):
    """Triangle with non-zero radius (flex element)."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    box_pos = np.array([0.5, 0.33, 0.3])
    box_rot = np.eye(3)
    box_size = np.array([0.1, 0.1, 0.1])
    tri_radius = 0.05

    dist, pos, normal = self._run_box_triangle(box_pos, box_rot, box_size, t1, t2, t3, tri_radius)

    self.assertLess(dist[0], collision_primitive_core.MJ_MAXVAL)

  @parameterized.parameters(
    (np.eye(3),),
    (np.diag([1.0, -1.0, -1.0]),),  # 180 deg about x: bottom face becomes local +z
    (np.diag([-1.0, -1.0, 1.0]),),  # 180 deg about z
  )
  def test_box_contacts_invariant_to_box_symmetry(self, box_rot):
    """Rotations that map the box onto itself must yield the same contacts."""
    t1 = np.array([-1.0, -1.0, 0.0])
    t2 = np.array([1.0, -1.0, 0.0])
    t3 = np.array([0.0, 1.5, 0.0])
    box_pos = np.array([0.0, 0.0, 0.1005])  # bottom face 0.5 mm above the triangle
    box_size = np.array([0.1, 0.1, 0.1])

    dist, pos, normal = self._run_box_triangle(box_pos, box_rot, box_size, t1, t2, t3, 0.0, margin=0.002)

    # the four bottom corners, as in MuJoCo
    hit = dist < collision_primitive_core.MJ_MAXVAL
    self.assertEqual(hit.sum(), 4)
    self.assertFalse(hit[:3].any())  # no triangle vertex is near the box
    np.testing.assert_allclose(dist[hit], [0.0005] * 4, atol=1e-6)
    np.testing.assert_allclose(normal[hit, 2], [-1.0] * 4, atol=1e-6)
    np.testing.assert_allclose(pos[hit, 2], [0.00025] * 4, atol=1e-6)

  def test_box_beyond_margin(self):
    """Candidates farther than margin are discarded."""
    t1 = np.array([-1.0, -1.0, 0.0])
    t2 = np.array([1.0, -1.0, 0.0])
    t3 = np.array([0.0, 1.5, 0.0])
    box_pos = np.array([0.0, 0.0, 0.3])  # bottom face 0.2 above the triangle
    box_size = np.array([0.1, 0.1, 0.1])

    dist, _, _ = self._run_box_triangle(box_pos, np.eye(3), box_size, t1, t2, t3, 0.0, margin=0.01)

    np.testing.assert_equal(dist, [collision_primitive_core.MJ_MAXVAL] * 11)

  def test_box_returns_all_corners_within_margin(self):
    """Every corner within margin is returned, in its MuJoCo corner slot."""
    t1 = np.array([-1.0, -1.0, 0.0])
    t2 = np.array([1.0, -1.0, 0.0])
    t3 = np.array([0.0, 1.5, 0.0])
    cx, sx = np.cos(0.1), np.sin(0.1)
    cy, sy = np.cos(0.05), np.sin(0.05)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    box_rot = rot_x @ rot_y @ np.diag([1.0, -1.0, -1.0])
    box_size = np.array([0.1, 0.2, 0.05])
    signs = np.array([[kx, ky, kz] for kz in (-1, 1) for ky in (-1, 1) for kx in (-1, 1)])
    corner_offset_z = ((signs * box_size) @ box_rot.T)[:, 2]
    box_pos = np.array([0.0, 0.0, 0.001 - corner_offset_z.min()])  # lowest corner 1 mm above

    dist, _, normal = self._run_box_triangle(box_pos, box_rot, box_size, t1, t2, t3, 0.0, margin=0.1)

    corner_z = box_pos[2] + corner_offset_z  # corner i has signs[i], i.e. MuJoCo's bit order
    near = corner_z <= 0.1
    self.assertBetween(near.sum(), 3, 7, "test setup: need more than two, but not all, corners")
    np.testing.assert_equal(dist[:3], [collision_primitive_core.MJ_MAXVAL] * 3)  # triangle vertices are far away
    np.testing.assert_allclose(dist[3:], np.where(near, corner_z, collision_primitive_core.MJ_MAXVAL), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(normal[3:][near, 2], [-1.0] * near.sum(), atol=1e-6)

  def test_box_triangle_vertex_within_margin(self):
    """A triangle vertex just outside a box face but within margin yields a face contact."""
    t1 = np.array([0.0, 0.0, 0.101])  # 1 mm above the top face
    t2 = np.array([0.05, 0.0, 0.2])
    t3 = np.array([0.0, 0.05, 0.2])

    dist, pos, normal = self._run_box_triangle(np.zeros(3), np.eye(3), np.array([0.1, 0.1, 0.1]), t1, t2, t3, 0.0, margin=0.002)

    np.testing.assert_allclose(dist[0], 0.001, atol=1e-6)
    np.testing.assert_allclose(normal[0], [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(pos[0], [0.0, 0.0, 0.1005], atol=1e-6)
    np.testing.assert_equal(dist[1:], [collision_primitive_core.MJ_MAXVAL] * 10)

  def test_box_triangle_vertex_at_box_center(self):
    """A triangle vertex at the box center uses MuJoCo's face normal sign (-1 for zero)."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([0.0, 1.0, 2.0])  # triangle in the x = 0 plane, box corners at |x| = 0.1
    t3 = np.array([0.0, -1.0, 2.0])

    dist, pos, normal = self._run_box_triangle(np.zeros(3), np.eye(3), np.array([0.1, 0.1, 0.1]), t1, t2, t3, 0.0, margin=0.01)

    np.testing.assert_allclose(dist[0], -0.1, atol=1e-6)
    np.testing.assert_allclose(normal[0], [-1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pos[0], [-0.05, 0.0, 0.0], atol=1e-6)
    np.testing.assert_equal(dist[1:], [collision_primitive_core.MJ_MAXVAL] * 10)


@wp.kernel
def capsule_triangle_kernel(
  # In:
  capsule_pos: wp.vec3,
  capsule_axis: wp.vec3,
  capsule_radius: float,
  capsule_half_length: float,
  t1: wp.vec3,
  t2: wp.vec3,
  t3: wp.vec3,
  tri_radius: float,
  margin: float,
  nbr_mask: int,
  nbr0: wp.vec3,
  nbr1: wp.vec3,
  nbr2: wp.vec3,
  # Out:
  ncon_out: wp.array[int],
  dist_out: wp.array[vec8],
  pos_out: wp.array[mat83],
  normal_out: wp.array[mat83],
):
  ncon, dist, pos, normal = collision_primitive_core.capsule_triangle(
    capsule_pos,
    capsule_axis,
    capsule_radius,
    capsule_half_length,
    t1,
    t2,
    t3,
    tri_radius,
    margin,
    nbr_mask,
    nbr0,
    nbr1,
    nbr2,
  )
  ncon_out[0] = ncon
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal


class CapsuleTriangleTest(parameterized.TestCase):
  """Tests for capsule_triangle collision."""

  def _run_capsule_triangle(
    self,
    capsule_pos: np.ndarray,
    capsule_axis: np.ndarray,
    capsule_radius: float,
    capsule_half_length: float,
    t1: np.ndarray,
    t2: np.ndarray,
    t3: np.ndarray,
    tri_radius: float,
    margin: float = 1.0,
    nbr_mask: int = 0,
    nbr0: np.ndarray | None = None,
    nbr1: np.ndarray | None = None,
    nbr2: np.ndarray | None = None,
  ):
    """Helper to run the capsule_triangle kernel and return active contacts."""
    ncon = wp.zeros(1, dtype=int)
    dist = wp.zeros(1, dtype=vec8)
    pos = wp.zeros(1, dtype=mat83)
    normal = wp.zeros(1, dtype=mat83)

    z = np.zeros(3)
    wp.launch(
      capsule_triangle_kernel,
      dim=1,
      inputs=[
        wp.vec3(capsule_pos),
        wp.vec3(capsule_axis),
        capsule_radius,
        capsule_half_length,
        wp.vec3(t1),
        wp.vec3(t2),
        wp.vec3(t3),
        tri_radius,
        margin,
        nbr_mask,
        wp.vec3(z if nbr0 is None else nbr0),
        wp.vec3(z if nbr1 is None else nbr1),
        wp.vec3(z if nbr2 is None else nbr2),
      ],
      outputs=[ncon, dist, pos, normal],
    )

    n = int(ncon.numpy()[0])
    return dist.numpy()[0][:n], pos.numpy()[0][:n], normal.numpy()[0][:n]

  def test_capsule_above_triangle_center(self):
    """Capsule directly above triangle center."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    capsule_pos = np.array([0.5, 0.33, 0.5])
    capsule_axis = np.array([0.0, 0.0, 1.0])
    capsule_radius = 0.1
    capsule_half_length = 0.2
    tri_radius = 0.0

    dist, pos, normal = self._run_capsule_triangle(
      capsule_pos, capsule_axis, capsule_radius, capsule_half_length, t1, t2, t3, tri_radius
    )

    expected_dist = 0.5 - capsule_half_length - capsule_radius
    self.assertGreaterEqual(len(dist), 1)
    np.testing.assert_allclose(dist[0], expected_dist, atol=1e-5)

  def test_capsule_penetrating_triangle(self):
    """Capsule penetrating the triangle plane."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    capsule_pos = np.array([0.5, 0.33, 0.2])
    capsule_axis = np.array([0.0, 0.0, 1.0])
    capsule_radius = 0.1
    capsule_half_length = 0.15
    tri_radius = 0.0

    dist, pos, normal = self._run_capsule_triangle(
      capsule_pos, capsule_axis, capsule_radius, capsule_half_length, t1, t2, t3, tri_radius
    )

    self.assertGreaterEqual(len(dist), 1)
    self.assertLess(dist[0], 0)

  def test_horizontal_capsule(self):
    """Capsule lying horizontally above the triangle."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    capsule_pos = np.array([0.5, 0.33, 0.2])
    capsule_axis = np.array([1.0, 0.0, 0.0])
    capsule_radius = 0.1
    capsule_half_length = 0.3
    tri_radius = 0.0

    dist, pos, normal = self._run_capsule_triangle(
      capsule_pos, capsule_axis, capsule_radius, capsule_half_length, t1, t2, t3, tri_radius
    )

    expected_dist = 0.2 - capsule_radius
    self.assertGreaterEqual(len(dist), 1)
    np.testing.assert_allclose(dist[0], expected_dist, atol=1e-5)

  def test_with_triangle_radius(self):
    """Triangle with non-zero radius (flex element)."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    capsule_pos = np.array([0.5, 0.33, 0.5])
    capsule_axis = np.array([0.0, 0.0, 1.0])
    capsule_radius = 0.1
    capsule_half_length = 0.2
    tri_radius = 0.05

    dist, pos, normal = self._run_capsule_triangle(
      capsule_pos, capsule_axis, capsule_radius, capsule_half_length, t1, t2, t3, tri_radius
    )

    expected_dist = 0.5 - capsule_half_length - capsule_radius - tri_radius
    self.assertGreaterEqual(len(dist), 1)
    np.testing.assert_allclose(dist[0], expected_dist, atol=1e-5)

  def test_triangle_vertex_against_capsule_side(self):
    """A vertex touching the capsule side is found even when both end caps are far."""
    t1 = np.array([0.0, 0.0, 0.06])  # 1 cm into the capsule side
    t2 = np.array([-0.05, 0.0, -0.2])
    t3 = np.array([0.05, 0.0, -0.2])
    capsule_pos = np.array([0.0, 0.0, 0.1])
    capsule_axis = np.array([1.0, 0.0, 0.0])

    dist, pos, normal = self._run_capsule_triangle(capsule_pos, capsule_axis, 0.05, 0.5, t1, t2, t3, 0.0, margin=0.01)

    self.assertEqual(len(dist), 1)
    np.testing.assert_allclose(dist[0], -0.01, atol=1e-6)
    np.testing.assert_allclose(normal[0], [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(pos[0], [0.0, 0.0, 0.055], atol=1e-6)

  def test_triangle_vertex_on_capsule_axis(self):
    """A vertex on the capsule axis resolves cleanly with depth -r and outward normal."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.0, 1.0, 0.0])

    dist, pos, normal = self._run_capsule_triangle(
      np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.05, 0.5, t1, t2, t3, 0.0, margin=0.01
    )

    self.assertEqual(len(dist), 1)
    np.testing.assert_allclose(dist[0], -0.05, atol=1e-6)
    np.testing.assert_allclose(normal[0], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pos[0], [0.025, 0.0, 0.0], atol=1e-6)

  def test_capsule_beyond_margin(self):
    """Candidates farther than margin are discarded."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])

    dist, _, _ = self._run_capsule_triangle(
      np.array([0.5, 0.33, 0.5]), np.array([0.0, 0.0, 1.0]), 0.1, 0.2, t1, t2, t3, 0.0, margin=0.01
    )

    self.assertEqual(len(dist), 0)

  def test_capsule_shaft_against_triangle_edge(self):
    """Capsule shaft pressing against a triangle edge produces an edge contact."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.0, 1.0, 0.0])
    # vertical shaft at (0.5, -0.03, 0) crosses edge (t1, t2) with both end caps far away
    dist, pos, normal = self._run_capsule_triangle(
      np.array([0.5, -0.03, 0.0]), np.array([0.0, 0.0, 1.0]), 0.05, 0.5, t1, t2, t3, 0.0, margin=0.01
    )

    self.assertEqual(len(dist), 1)
    np.testing.assert_allclose(dist[0], -0.02, atol=1e-6)
    np.testing.assert_allclose(normal[0], [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pos[0], [0.5, 0.01, 0.0], atol=1e-6)

  def test_capsule_shaft_piercing_triangle_interior(self):
    """Shaft piercing the triangle interior exits along +-N and ignores interior edges."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.0, 1.0, 0.0])
    # capsule axis from z=-0.02 to z=+0.18 at (0.2, 0.2): shallower exit is -N (-z), depth 0.02
    dist, pos, normal = self._run_capsule_triangle(
      np.array([0.2, 0.2, 0.08]),
      np.array([0.0, 0.0, 1.0]),
      0.05,
      0.10,
      t1,
      t2,
      t3,
      0.0,
      margin=0.01,
      nbr_mask=0b111,
      nbr0=np.array([1.0, 1.0, 0.0]),
      nbr1=np.array([-1.0, 0.0, 0.0]),
      nbr2=np.array([0.0, -1.0, 0.0]),
    )

    self.assertEqual(len(dist), 1)
    np.testing.assert_allclose(dist[0], -0.07, atol=1e-6)
    np.testing.assert_allclose(normal[0], [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(pos[0], [0.2, 0.2, -0.035], atol=1e-6)

  def test_capsule_coplanar_shaft_on_triangle(self):
    """Horizontal capsule lying directly in the triangle plane emits two clean -N contacts."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    dist, _, normal = self._run_capsule_triangle(
      np.array([0.5, 0.3, 0.0]), np.array([1.0, 0.0, 0.0]), 0.05, 0.15, t1, t2, t3, 0.0, margin=0.01
    )

    self.assertEqual(len(dist), 2)
    np.testing.assert_allclose(dist, [-0.05, -0.05], atol=1e-6)
    np.testing.assert_allclose(normal, [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], atol=1e-6)

  def test_capsule_coplanar_rotated(self):
    """Rounding never lets a boundary edge axis replace the end caps of a coplanar capsule."""
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    center = np.array([0.25, 0.25, 0.0])
    shift = np.array([100.0, -100.0, 50.0])
    for i in range(100):
      rot = _rot(0, 37.0 * i + 11.0) @ _rot(1, 53.0 * i + 23.0) @ _rot(2, 71.0 * i + 5.0)
      # odd rotations are far from the origin, where float32 rounds the geometry out of the plane
      offset = shift * (i % 2)
      atol = 1e-2 if i % 2 else 1e-5
      t = points @ rot.T + offset
      dist, pos, normal = self._run_capsule_triangle(
        rot @ center + offset, rot[:, 0], 0.05, 0.1, t[0], t[1], t[2], 0.0, margin=0.01
      )

      self.assertEqual(len(dist), 2, f"rotation {i}")
      np.testing.assert_allclose(dist, [-0.05, -0.05], atol=atol, err_msg=f"rotation {i}")
      np.testing.assert_allclose(np.abs(normal @ rot[:, 2]), [1.0, 1.0], atol=atol, err_msg=f"rotation {i}")
      np.testing.assert_allclose(normal[0] @ normal[1], 1.0, atol=atol, err_msg=f"rotation {i}")
      np.testing.assert_allclose(np.linalg.norm(pos[0] - pos[1]), 0.2, atol=atol, err_msg=f"rotation {i}")

  def test_capsule_coplanar_crossing_interior_triangle(self):
    """Coplanar capsule crossing two interior edges with both end caps outside is not missed."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([0.0, 0.0, 1.0])
    t3 = np.array([-1.0, 0.0, 0.5])
    dist, pos, normal = self._run_capsule_triangle(
      np.array([-0.3, 0.0, 0.5]),
      np.array([0.0, 0.0, 1.0]),
      0.05,
      1.0,
      t1,
      t2,
      t3,
      0.0,
      margin=0.01,
      nbr_mask=0b111,
      nbr0=np.array([-1.0, 0.0, 1.5]),
      nbr1=np.array([-1.0, 0.0, -0.5]),
      nbr2=np.array([1.0, 0.0, 0.5]),
    )

    self.assertEqual(len(dist), 1)
    np.testing.assert_allclose(dist[0], -0.05, atol=1e-6)
    np.testing.assert_allclose(normal[0], [0.0, 1.0, 0.0], atol=1e-6)
    # the witness is on the first Stencil2D edge that the axis crosses, here (t2, t3)
    np.testing.assert_allclose(pos[0], [-0.3, 0.025, 0.85], atol=1e-6)

  def test_capsule_far_from_origin(self):
    """Precision is preserved when both capsule and triangle are shifted by 1000 m."""
    shift = np.array([1000.0, -1000.0, 500.0])
    t1 = shift + np.array([0.0, 0.0, 0.0])
    t2 = shift + np.array([1.0, 0.0, 0.0])
    t3 = shift + np.array([0.0, 1.0, 0.0])
    dist, pos, normal = self._run_capsule_triangle(
      shift + np.array([0.5, -0.03, 0.0]), np.array([0.0, 0.0, 1.0]), 0.05, 0.5, t1, t2, t3, 0.0, margin=0.01
    )

    self.assertEqual(len(dist), 1)
    np.testing.assert_allclose(dist[0], -0.02, atol=1e-4)
    np.testing.assert_allclose(normal[0], [0.0, 1.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(pos[0] - shift, [0.5, 0.01, 0.0], atol=1e-4)

  def test_capsule_zero_length_and_degenerate_triangle(self):
    """Zero-length capsule and degenerate triangle produce a single contact without NaNs."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([0.0, 0.0, 0.0])
    t3 = np.array([1.0, 0.0, 0.0])
    dist, pos, normal = self._run_capsule_triangle(
      np.array([0.5, 0.03, 0.0]), np.array([0.0, 0.0, 1.0]), 0.05, 0.0, t1, t2, t3, 0.0, margin=0.01
    )

    self.assertEqual(len(dist), 1)
    self.assertTrue(np.all(np.isfinite(dist)))
    self.assertTrue(np.all(np.isfinite(pos)))
    self.assertTrue(np.all(np.isfinite(normal)))
    np.testing.assert_allclose(dist[0], -0.02, atol=1e-6)


@wp.kernel
def box_box_witness_kernel(
  # In:
  box1_pos: wp.vec3,
  box1_rot: wp.mat33,
  box1_size: wp.vec3,
  box2_pos: wp.vec3,
  box2_rot: wp.mat33,
  box2_size: wp.vec3,
  margin: float,
  # Out:
  ncon_out: wp.array[int],
  dist_out: wp.array[vec8],
  pos_out: wp.array[mat83],
  normal_out: wp.array[wp.vec3],
  candidates_out: wp.array[vec8i],
  feature_out: wp.array[wp.vec3i],
):
  ncon, dist, pos, normal, candidates, feature = collision_primitive_core.box_box_witness(
    box1_pos, box1_rot, box1_size, box2_pos, box2_rot, box2_size, margin
  )
  ncon_out[0] = ncon
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal
  candidates_out[0] = candidates
  feature_out[0] = feature


def _rot(axis: int, angle_deg: float) -> np.ndarray:
  """Returns the rotation matrix for angle_deg about coordinate axis."""
  c, s = np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))
  i, j = (axis + 1) % 3, (axis + 2) % 3
  rot = np.eye(3)
  rot[i, i], rot[i, j], rot[j, i], rot[j, j] = c, -s, s, c
  return rot


class BoxBoxTest(parameterized.TestCase):
  """Tests for box_box contact geometry and witness encodings."""

  def _run_box_box(
    self,
    box1_pos: np.ndarray,
    box1_rot: np.ndarray,
    box1_size: np.ndarray,
    box2_pos: np.ndarray,
    box2_rot: np.ndarray,
    box2_size: np.ndarray,
    margin: float = 0.0,
  ):
    """Run box_box_witness and return the populated contacts and their witnesses."""
    ncon = wp.zeros(1, dtype=int)
    dist = wp.zeros(1, dtype=vec8)
    pos = wp.zeros(1, dtype=mat83)
    normal = wp.zeros(1, dtype=wp.vec3)
    candidates = wp.full(1, -1, dtype=vec8i)
    feature = wp.full(1, -1, dtype=wp.vec3i)

    wp.launch(
      box_box_witness_kernel,
      dim=1,
      inputs=[
        wp.vec3(box1_pos),
        wp.mat33(np.asarray(box1_rot, dtype=np.float32)),
        wp.vec3(box1_size),
        wp.vec3(box2_pos),
        wp.mat33(np.asarray(box2_rot, dtype=np.float32)),
        wp.vec3(box2_size),
        margin,
      ],
      outputs=[ncon, dist, pos, normal, candidates, feature],
    )

    n = ncon.numpy()[0]
    np.testing.assert_array_equal(candidates.numpy()[0][n:], -1)
    return dist.numpy()[0][:n], pos.numpy()[0][:n], normal.numpy()[0], candidates.numpy()[0][:n], feature.numpy()[0]

  def _assert_same_points(self, actual: np.ndarray, expected: np.ndarray):
    """Asserts two point sets are equal up to ordering."""
    self.assertEqual(len(actual), len(expected))
    for p in expected:
      self.assertTrue(np.any(np.all(np.isclose(actual, p, atol=1e-6), axis=1)), f"{p} not found in {actual}")

  def test_box_box_separated(self):
    """Boxes separated by more than margin have no contacts."""
    size = np.array([0.1, 0.1, 0.1])
    dist, _, _, candidates, feature = self._run_box_box(
      np.zeros(3), np.eye(3), size, np.array([0.0, 0.0, 0.3]), np.eye(3), size, margin=0.05
    )
    self.assertEmpty(dist)
    self.assertEmpty(candidates)
    np.testing.assert_array_equal(feature, [-1, 0, 0])

  def test_box_box_face_face(self):
    """Aligned stacked boxes have one contact per incident face corner."""
    size = np.array([0.1, 0.1, 0.1])
    dist, pos, normal, candidates, feature = self._run_box_box(
      np.zeros(3), np.eye(3), size, np.array([0.0, 0.0, 0.19]), np.eye(3), size
    )

    np.testing.assert_allclose(dist, [-0.01] * 4, atol=1e-6)
    np.testing.assert_allclose(normal, [0.0, 0.0, 1.0], atol=1e-6)
    # midway between the reference face (z = 0.1) and the incident face (z = 0.09)
    corners = [[sx * 0.1, sy * 0.1, 0.095] for sx in (-1, 1) for sy in (-1, 1)]
    self._assert_same_points(pos, np.array(corners))
    # Box1's +z face and box2's -z face; each corner lies on two incident edges.
    np.testing.assert_array_equal(feature, [2, 1, 4])
    np.testing.assert_array_equal(candidates, [0b1001, 0b0011, 0b0110, 0b1100])

  def test_box_box_face_face_rotated(self):
    """An incident face rotated by 45 degrees is clipped to an octagon."""
    size = np.array([0.1, 0.1, 0.1])
    dist, pos, normal, candidates, feature = self._run_box_box(
      np.zeros(3), np.eye(3), size, np.array([0.0, 0.0, 0.19]), _rot(2, 45.0), size
    )

    np.testing.assert_allclose(dist, [-0.01] * 8, atol=1e-6)
    np.testing.assert_allclose(normal, [0.0, 0.0, 1.0], atol=1e-6)
    # the rotated square's edges cross the reference face sides at |x| or |y| = 0.1,
    # 0.1 * (sqrt(2) - 1) from the side centers
    t = 0.1 * (np.sqrt(2.0) - 1.0)
    octagon = [[a * 0.1, b * t, 0.095] for a in (-1, 1) for b in (-1, 1)]
    octagon += [[b * t, a * 0.1, 0.095] for a in (-1, 1) for b in (-1, 1)]
    self._assert_same_points(pos, np.array(octagon))
    np.testing.assert_array_equal(feature, [2, 1, 4])
    # Each clipped vertex combines one incident edge (bits 0-3) and one reference edge.
    self.assertCountEqual(candidates, [1 | 32, 1 | 64, 2 | 32, 2 | 128, 4 | 16, 4 | 128, 8 | 16, 8 | 64])

  def test_box_box_vertex_on_clip_plane(self):
    """Perpendicular clips retain both boundary bits when an input vertex is on a plane."""
    # The incident square has vertices at (+/-.25, -/+1.75) and (+/-1.75, +/-.25).
    # Two vertices lie exactly on x = +/-.25, next to vertices outside those clip planes.
    rot2 = np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
    dist, pos, normal, candidates, feature = self._run_box_box(
      np.zeros(3), np.eye(3), np.array([0.25, 1.0, 0.1]), np.array([0.0, 0.0, 0.19]), rot2, np.array([1.25, 1.25, 0.1])
    )

    np.testing.assert_allclose(dist, [-0.01] * 4, atol=1e-6)
    np.testing.assert_allclose(normal, [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_array_equal(feature, [2, 1, 4])
    order = np.lexsort((pos[:, 1], pos[:, 0]))
    np.testing.assert_allclose(pos[order], [[x, y, 0.095] for x in (-0.25, 0.25) for y in (-1.0, 1.0)], atol=1e-6)
    # Each point is now at the intersection of two reference boundaries.
    np.testing.assert_array_equal(candidates[order], [32 | 128, 32 | 64, 16 | 128, 16 | 64])

  @parameterized.parameters(-1, 1)
  def test_box_box_edge_edge(self, side):
    """Crossed edges have a single contact at the midpoint of the closest points."""
    size = np.array([0.2, 0.2, 0.2])
    z = side * (0.4 * np.sqrt(2.0) - 0.001)
    dist, pos, normal, candidates, feature = self._run_box_box(
      np.zeros(3), _rot(0, 45.0), size, np.array([0.01, 0.02, z]), _rot(1, 45.0), size, margin=0.002
    )

    np.testing.assert_allclose(dist, [-0.001], atol=1e-6)
    np.testing.assert_allclose(normal, [0.0, 0.0, side], atol=1e-6)
    # the box1 edge runs along x at z = side * 0.2 * sqrt(2), the box2 edge along y at x = 0.01
    np.testing.assert_allclose(pos, [[0.01, 0.0, 0.5 * z]], atol=1e-6)
    # Axis code 6 + 3 * 0 + 1 identifies the x edge of box1 and y edge of box2.
    np.testing.assert_array_equal(feature, [7, 6, 1] if side > 0 else [7, 0, 4])
    np.testing.assert_array_equal(candidates, [side])

  def test_box_box_vertex_face(self):
    """A box vertex penetrating a face has a single contact."""
    size = np.array([0.1, 0.1, 0.1])
    # rotate box2 so that its corner (1, 1, 1) points down
    axis = np.cross([1.0, 1.0, 1.0], [0.0, 0.0, -1.0])
    axis /= np.linalg.norm(axis)
    angle = np.arccos(-1.0 / np.sqrt(3.0))
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    rot2 = np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k
    z = 0.1 + 0.1 * np.sqrt(3.0) - 0.005
    dist, pos, normal, candidates, feature = self._run_box_box(
      np.zeros(3), np.eye(3), size, np.array([0.0, 0.0, z]), rot2, size
    )

    np.testing.assert_allclose(dist, [-0.005], atol=1e-6)
    np.testing.assert_allclose(normal, [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(pos, [[0.0, 0.0, 0.0975]], atol=1e-6)
    np.testing.assert_array_equal(feature, [2, 1, 1])
    np.testing.assert_array_equal(candidates, [0b1001])

  @parameterized.parameters((0.01, 4), (0.004, 0))
  def test_box_box_margin(self, margin, ncon):
    """Separated faces produce contacts only within margin."""
    size = np.array([0.1, 0.1, 0.1])
    dist, _, _, _, _ = self._run_box_box(
      np.zeros(3), np.eye(3), size, np.array([0.0, 0.0, 0.205]), np.eye(3), size, margin=margin
    )

    np.testing.assert_allclose(dist, [0.005] * ncon, atol=1e-6)

  @parameterized.parameters(
    (np.diag([1.0, -1.0, -1.0]),),  # 180 deg about x
    (np.diag([-1.0, -1.0, 1.0]),),  # 180 deg about z
  )
  def test_box_box_invariant_to_box_symmetry(self, sym):
    """Rotations that map a box onto itself must yield the same contacts."""
    size1 = np.array([0.3, 0.2, 0.05])
    size2 = np.array([0.08, 0.12, 0.1])
    pos2 = np.array([0.05, -0.03, 0.148])
    rot2 = _rot(2, 20.0) @ _rot(0, 3.0)
    dist, pos, normal, _, _ = self._run_box_box(np.zeros(3), np.eye(3), size1, pos2, rot2, size2, margin=0.002)
    dist_sym, pos_sym, normal_sym, _, _ = self._run_box_box(np.zeros(3), sym, size1, pos2, rot2 @ sym, size2, margin=0.002)

    self.assertNotEmpty(dist)
    np.testing.assert_allclose(np.sort(dist_sym), np.sort(dist), atol=1e-6)
    np.testing.assert_allclose(normal_sym, normal, atol=1e-6)
    self._assert_same_points(pos_sym, pos)


@wp.kernel
def capsule_box_witness_kernel(
  # In:
  capsule_pos: wp.vec3,
  capsule_axis: wp.vec3,
  capsule_radius: float,
  capsule_half_length: float,
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
  # Out:
  shifted_pos_out: wp.array[wp.vec3],
  shift_out: wp.array[float],
  back_out: wp.array[wp.vec3],
  segment_out: wp.array[wp.vec2],
  feature_out: wp.array[wp.vec3i],
):
  shifted_pos, shift, back = collision_primitive_core.capsule_box_shift(
    capsule_pos, capsule_axis, capsule_radius, capsule_half_length, box_pos, box_rot, box_size
  )
  segment, feature = collision_primitive_core.capsule_box_witness(
    shifted_pos, capsule_axis, capsule_half_length, box_pos, box_rot, box_size
  )
  shifted_pos_out[0] = shifted_pos
  shift_out[0] = shift
  back_out[0] = back
  segment_out[0] = segment
  feature_out[0] = feature


class CapsuleBoxWitnessTest(parameterized.TestCase):
  """Tests for capsule-box shifts, segment coordinates, and feature encodings."""

  def _run_capsule_box_witness(
    self, capsule_pos, capsule_axis, capsule_radius, capsule_half_length, box_pos, box_rot, box_size
  ):
    shifted_pos = wp.full(1, wp.inf, dtype=wp.vec3)
    shift = wp.full(1, wp.inf, dtype=float)
    back = wp.full(1, wp.inf, dtype=wp.vec3)
    segment = wp.full(1, wp.inf, dtype=wp.vec2)
    feature = wp.full(1, -1, dtype=wp.vec3i)
    wp.launch(
      capsule_box_witness_kernel,
      dim=1,
      inputs=[
        wp.vec3(capsule_pos),
        wp.vec3(capsule_axis),
        capsule_radius,
        capsule_half_length,
        wp.vec3(box_pos),
        wp.mat33(np.asarray(box_rot, dtype=np.float32)),
        wp.vec3(box_size),
      ],
      outputs=[shifted_pos, shift, back, segment, feature],
    )
    return shifted_pos.numpy()[0], shift.numpy()[0], back.numpy()[0], segment.numpy()[0], feature.numpy()[0]

  @parameterized.product(x=(0.25, -0.25, 0.5, 0.625), transformed=(False, True))
  def test_centerline_shift(self, x, transformed):
    """Only intersecting centerlines shift, with world-space displacement and half-offset."""
    box_pos = np.array([0.25, -0.5, 1.0]) if transformed else np.zeros(3)
    box_rot = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) if transformed else np.eye(3)
    capsule_pos = box_pos + box_rot @ np.array([x, 0.0, 0.0])
    # Both tips lie beyond the box; the segment itself intersects when |x| < .5.
    shifted_pos, shift, back, _, _ = self._run_capsule_box_witness(
      capsule_pos, box_rot[:, 2], 0.125, 1.5, box_pos, box_rot, np.array([0.5, 0.75, 1.0])
    )

    expected_shift = 0.375 if abs(x) < 0.5 else 0.0
    offset = box_rot @ np.array([np.sign(x) * expected_shift, 0.0, 0.0])
    np.testing.assert_allclose(shift, expected_shift, atol=1e-6)
    np.testing.assert_allclose(shifted_pos, capsule_pos + offset, atol=1e-6)
    np.testing.assert_allclose(back, 0.5 * offset, atol=1e-6)

  @parameterized.named_parameters(
    ("face_parallel", [1.125, 0.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 2.0], [-3, 0, 0]),
    ("face_lower_tip", [0.0, 0.0, 1.75], [0.0, 0.0, 1.0], [-1.0, 2.0], [-3, 2, 0]),
    ("face_upper_tip", [0.0, 0.0, -1.75], [0.0, 0.0, 1.0], [1.0, -2.0], [-1, 2, 0]),
    ("edge_interior", [1.2, 1.15, 0.0], [0.6, -0.8, 0.0], [0.0, 1.0], [4, 3, 2]),
    ("corner_upper", [1.5, 1.5, 1.5], np.ones(3) / np.sqrt(3.0), [-1.0, -4.0], [6, 7, None]),
    ("corner_lower", [-1.5, -1.5, -1.5], np.ones(3) / np.sqrt(3.0), [1.0, -4.0], [2, 0, None]),
  )
  def test_segment_and_feature(self, capsule_pos, capsule_axis, expected_segment, expected_feature):
    """Witnesses encode capsule endpoints or interiors and box faces, edges, or corners."""
    shifted_pos, shift, back, segment, feature = self._run_capsule_box_witness(
      capsule_pos, capsule_axis, 0.25, 0.5, np.zeros(3), np.eye(3), np.ones(3)
    )

    np.testing.assert_allclose(shifted_pos, capsule_pos, atol=1e-6)
    self.assertEqual(shift, 0.0)
    np.testing.assert_array_equal(back, np.zeros(3))
    np.testing.assert_allclose(segment, expected_segment, atol=1e-6)
    np.testing.assert_array_equal(feature[:2], expected_feature[:2])
    if expected_feature[2] is None:
      # At a corner, any of its three adjacent edges can supply the witness.
      self.assertIn(feature[2], (0, 1, 2))
    else:
      self.assertEqual(feature[2], expected_feature[2])


@wp.kernel
def capsule_box_kernel(
  # In:
  capsule_pos: wp.vec3,
  capsule_axis: wp.vec3,
  capsule_radius: float,
  capsule_half_length: float,
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
  # Out:
  dist_out: wp.array[wp.vec2],
  pos_out: wp.array[mat23],
  normal_out: wp.array[mat23],
):
  dist, pos, normal = collision_primitive_core.capsule_box(
    capsule_pos, capsule_axis, capsule_radius, capsule_half_length, box_pos, box_rot, box_size
  )
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal


class CapsuleBoxTest(parameterized.TestCase):
  """Tests for capsule-box contact geometry."""

  @parameterized.named_parameters(("origin", [0.0, 0.0, 0.0]), ("far", [1024.0, -512.0, 1024.0]))
  def test_tip_on_edge(self, offset):
    """A capsule tip pressed into a box edge gives the same contact anywhere in the world."""
    offset = np.array(offset)
    box_rot = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    dist = wp.full(1, wp.inf, dtype=wp.vec2)
    pos = wp.full(1, wp.inf, dtype=mat23)
    normal = wp.full(1, wp.inf, dtype=mat23)
    # In the box frame the tip is 0.125 from the edge x = 0.5, y = 0.75, along (0.6, 0.8, 0).
    wp.launch(
      capsule_box_kernel,
      dim=1,
      inputs=[
        wp.vec3(offset + box_rot @ np.array([0.875, 1.25, 0.0])),
        wp.vec3(box_rot @ np.array([0.6, 0.8, 0.0])),
        0.15625,
        0.5,
        wp.vec3(offset),
        wp.mat33(box_rot.astype(np.float32)),
        wp.vec3(0.5, 0.75, 1.0),
      ],
      outputs=[dist, pos, normal],
    )

    np.testing.assert_allclose(dist.numpy()[0, 0], -0.03125, atol=1e-6)
    np.testing.assert_allclose(normal.numpy()[0, 0], box_rot @ np.array([-0.6, -0.8, 0.0]), atol=1e-6)
    # float32 positions are about 1e-4 apart this far from the origin
    np.testing.assert_allclose(pos.numpy()[0, 0] - offset, box_rot @ np.array([0.490625, 0.7375, 0.0]), atol=1e-4)


@wp.kernel
def capsule_capsule_kernel(
  # In:
  cap1_pos: wp.vec3,
  cap1_axis: wp.vec3,
  cap1_radius: float,
  cap1_half_length: float,
  cap2_pos: wp.vec3,
  cap2_axis: wp.vec3,
  cap2_radius: float,
  cap2_half_length: float,
  # Out:
  dist_out: wp.array[wp.vec2],
  pos_out: wp.array[mat23],
  normal_out: wp.array[mat23],
):
  dist, pos, normal = collision_primitive_core.capsule_capsule(
    cap1_pos, cap1_axis, cap1_radius, cap1_half_length, cap2_pos, cap2_axis, cap2_radius, cap2_half_length
  )
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal


class CapsuleCapsuleTest(parameterized.TestCase):
  """Tests for capsule_capsule collision."""

  @parameterized.product(long_first=[True, False], half_lengths=[(0.3, 0.2), (0.5, 0.25)])
  def test_parallel_overhang(self, long_first, half_lengths):
    """Parallel capsules where one overhangs the other: two contacts over the overlap.

    Both contacts at distance 0.07. With half-lengths (0.5, 0.25), ma * mc - mb^2 is exactly
    0 in float32; with (0.3, 0.2) it is not, so a determinant-based parallel test can miss the
    parallel case.
    """
    axis = wp.vec3(0.0, 0.0, 1.0)
    long_cap = (wp.vec3(0.0, 0.0, 0.0), axis, 0.05, half_lengths[0])
    short_cap = (wp.vec3(0.2, 0.0, 0.0), axis, 0.08, half_lengths[1])
    cap1, cap2 = (long_cap, short_cap) if long_first else (short_cap, long_cap)

    dist = wp.zeros(1, dtype=wp.vec2)
    pos = wp.zeros(1, dtype=mat23)
    normal = wp.zeros(1, dtype=mat23)
    wp.launch(capsule_capsule_kernel, dim=1, inputs=[*cap1, *cap2], outputs=[dist, pos, normal])

    # surface distance: 0.2 - (0.05 + 0.08) = 0.07; contacts at both ends of the shorter capsule
    h = half_lengths[1]
    nx = 1.0 if long_first else -1.0
    np.testing.assert_allclose(dist.numpy()[0], [0.07, 0.07], atol=1e-5)
    np.testing.assert_allclose(pos.numpy()[0], [[0.085, 0.0, -h], [0.085, 0.0, h]], atol=1e-5)
    np.testing.assert_allclose(normal.numpy()[0], [[nx, 0.0, 0.0], [nx, 0.0, 0.0]], atol=1e-5)


@wp.kernel
def capsule_tetrahedron_kernel(
  # In:
  a: wp.vec3,
  b: wp.vec3,
  radius: float,
  v0: wp.vec3,
  v1: wp.vec3,
  v2: wp.vec3,
  v3: wp.vec3,
  tet_radius: float,
  # Out:
  valid_out: wp.array[bool],
  dist_out: wp.array[float],
  pos_out: wp.array[wp.vec3],
  normal_out: wp.array[wp.vec3],
):
  valid, dist, pos, normal = collision_primitive_core.capsule_tetrahedron(a, b, radius, v0, v1, v2, v3, tet_radius)
  valid_out[0] = valid
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal


class CapsuleTetrahedronTest(parameterized.TestCase):
  """Tests for capsule_tetrahedron collision with the unit tetrahedron."""

  _SQRT1_2 = np.sqrt(0.5)
  _SQRT1_3 = np.sqrt(1.0 / 3.0)

  @parameterized.named_parameters(
    # sphere center inside, closest to face z = 0 (depth 0.05)
    ("sphere_inside", [0.2, 0.2, 0.05], [0.2, 0.2, 0.05], 0.1, -0.15, [0.2, 0.2, 0.075], [0.0, 0.0, 1.0]),
    # sphere center outside, closest to vertex (0, 0, 0)
    (
      "sphere_vertex",
      [-0.1, -0.1, -0.1],
      [-0.1, -0.1, -0.1],
      0.2,
      np.sqrt(0.03) - 0.2,
      np.array([-0.1, -0.1, -0.1]) + _SQRT1_3 * (0.2 + 0.5 * (np.sqrt(0.03) - 0.2)),
      [_SQRT1_3, _SQRT1_3, _SQRT1_3],
    ),
    # segment outside, closest to edge x
    (
      "capsule_edge_outside",
      [0.5, -0.1, 0.05],
      [0.5, 0.05, -0.1],
      0.05,
      0.05 * _SQRT1_2 - 0.05,
      [
        0.5,
        -0.025 + _SQRT1_2 * (0.05 + 0.5 * (0.05 * _SQRT1_2 - 0.05)),
        -0.025 + _SQRT1_2 * (0.05 + 0.5 * (0.05 * _SQRT1_2 - 0.05)),
      ],
      [0.0, _SQRT1_2, _SQRT1_2],
    ),
    # segment crossing the tetrahedron near edge x, minimum translation along an edge cross product
    (
      "capsule_edge_inside",
      [0.5, -0.1, 0.12],
      [0.5, 0.12, -0.1],
      0.05,
      -0.02 * _SQRT1_2 - 0.05,
      [
        0.5,
        0.01 + _SQRT1_2 * (0.05 + 0.5 * (-0.02 * _SQRT1_2 - 0.05)),
        0.01 + _SQRT1_2 * (0.05 + 0.5 * (-0.02 * _SQRT1_2 - 0.05)),
      ],
      [0.0, _SQRT1_2, _SQRT1_2],
    ),
    # segment inside, closest to face z = 0: contact at the deepest endpoint
    ("capsule_face", [0.1, 0.1, 0.02], [0.3, 0.1, 0.04], 0.01, -0.05, [0.3, 0.1, 0.025], [0.0, 0.0, 1.0]),
    # same segments with reversed endpoints: translation along the opposite edge axis, deepest
    # endpoint first
    (
      "capsule_edge_inside_reversed",
      [0.5, 0.12, -0.1],
      [0.5, -0.1, 0.12],
      0.05,
      -0.02 * _SQRT1_2 - 0.05,
      [
        0.5,
        0.01 + _SQRT1_2 * (0.05 + 0.5 * (-0.02 * _SQRT1_2 - 0.05)),
        0.01 + _SQRT1_2 * (0.05 + 0.5 * (-0.02 * _SQRT1_2 - 0.05)),
      ],
      [0.0, _SQRT1_2, _SQRT1_2],
    ),
    ("capsule_face_reversed", [0.3, 0.1, 0.04], [0.1, 0.1, 0.02], 0.01, -0.05, [0.3, 0.1, 0.025], [0.0, 0.0, 1.0]),
    # segment inside and parallel to face z = 0: contact at the middle of the segment
    ("capsule_face_parallel", [0.1, 0.1, 0.02], [0.3, 0.1, 0.02], 0.01, -0.03, [0.2, 0.1, 0.015], [0.0, 0.0, 1.0]),
    # sphere inside with tetrahedron radius 0.01: midpoint of the sphere point (z = 0.15) and the
    # inflated face (z = -0.01)
    ("sphere_inside_radius", [0.2, 0.2, 0.05], [0.2, 0.2, 0.05], 0.1, -0.16, [0.2, 0.2, 0.07], [0.0, 0.0, 1.0], 0.01),
  )
  def test_capsule_tetrahedron(self, a, b, radius, expected_dist, expected_pos, expected_normal, tet_radius=0.0):
    valid = wp.zeros(1, dtype=bool)
    dist = wp.full(1, wp.inf, dtype=float)
    pos = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    normal = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    tet = [wp.vec3(0.0, 0.0, 0.0), wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0, 0.0, 1.0)]
    wp.launch(
      capsule_tetrahedron_kernel,
      dim=1,
      inputs=[wp.vec3(a), wp.vec3(b), radius, *tet, tet_radius],
      outputs=[valid, dist, pos, normal],
    )
    self.assertTrue(valid.numpy()[0])
    np.testing.assert_allclose(dist.numpy()[0], expected_dist, atol=1e-6)
    np.testing.assert_allclose(pos.numpy()[0], expected_pos, atol=1e-6)
    np.testing.assert_allclose(normal.numpy()[0], expected_normal, atol=1e-6)

  @parameterized.named_parameters(("origin", [0.0, 0.0, 0.0]), ("far", [100.0, -50.0, 30.0]))
  def test_sphere_center_on_face(self, offset):
    # sphere centers on the face x + y + z = 1, which are on either side of it within rounding:
    # the normal is the face normal and the depth is the radius, also far from the origin
    offset = np.array(offset)
    tet = [wp.vec3(offset + v) for v in ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])]
    for w in ([0.2, 0.3, 0.5], [0.6, 0.2, 0.2], [0.25, 0.5, 0.25], [1 / 3, 1 / 3, 1 / 3], [0.45, 0.1, 0.45]):
      center = wp.vec3(offset + np.array(w))
      valid = wp.zeros(1, dtype=bool)
      dist = wp.full(1, wp.inf, dtype=float)
      pos = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
      normal = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
      wp.launch(
        capsule_tetrahedron_kernel,
        dim=1,
        inputs=[center, center, 0.1, *tet, 0.0],
        outputs=[valid, dist, pos, normal],
      )
      self.assertTrue(valid.numpy()[0])
      np.testing.assert_allclose(dist.numpy()[0], -0.1, atol=1e-4)
      np.testing.assert_allclose(normal.numpy()[0], -np.full(3, self._SQRT1_3), atol=1e-4)

  def test_degenerate_tetrahedron(self):
    valid = wp.ones(1, dtype=bool)
    dist = wp.full(1, wp.inf, dtype=float)
    pos = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    normal = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    # flat tetrahedron in the plane x + 2 y + 3 z = 0, not axis aligned
    tet = [wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.3, 0.0, -0.1), wp.vec3(0.0, 0.3, -0.2), wp.vec3(0.3, 0.3, -0.3)]
    wp.launch(
      capsule_tetrahedron_kernel,
      dim=1,
      inputs=[wp.vec3(0.2, 0.2, 0.0), wp.vec3(0.2, 0.2, 0.0), 0.1, *tet, 0.0],
      outputs=[valid, dist, pos, normal],
    )
    self.assertFalse(valid.numpy()[0])
    np.testing.assert_allclose(dist.numpy()[0], collision_primitive_core.MJ_MAXVAL, atol=1e-6)
    np.testing.assert_allclose(pos.numpy()[0], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(normal.numpy()[0], [0.0, 0.0, 0.0], atol=1e-6)

  @parameterized.named_parameters(
    # sphere center just outside vertex (0, 0, 0)
    ("sphere_vertex", [-5e-6, -5e-6, -5e-6], [-5e-6, -5e-6, -5e-6], 0.01, 5e-6 * np.sqrt(3.0), [_SQRT1_3] * 3),
    # segment crossing just outside edge x, perpendicular to it
    (
      "capsule_edge",
      [0.5, -0.100005, 0.099995],
      [0.5, 0.099995, -0.100005],
      0.05,
      5e-6 * np.sqrt(2.0),
      [0.0, _SQRT1_2, _SQRT1_2],
    ),
    # segment just below face z = 0, overhanging the tetrahedron on both sides
    ("capsule_face_overhang", [-5.0, 0.5, -1e-7], [5.0, 0.5, -1e-7], 0.01, 1e-7, [0.0, 0.0, 1.0]),
  )
  def test_near_touching(self, a, b, radius, separation, expected_normal):
    # sphere center or capsule axis within 1e-5 of the tetrahedron: the normal is exact
    valid = wp.zeros(1, dtype=bool)
    dist = wp.full(1, wp.inf, dtype=float)
    pos = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    normal = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    tet = [wp.vec3(0.0, 0.0, 0.0), wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0, 0.0, 1.0)]
    wp.launch(
      capsule_tetrahedron_kernel,
      dim=1,
      inputs=[wp.vec3(a), wp.vec3(b), radius, *tet, 0.0],
      outputs=[valid, dist, pos, normal],
    )
    self.assertTrue(valid.numpy()[0])
    np.testing.assert_allclose(dist.numpy()[0], separation - radius, atol=1e-6)
    np.testing.assert_allclose(normal.numpy()[0], expected_normal, atol=1e-5)

    # the closest point on the tetrahedron is on the plane through the origin normal to the contact
    # normal, and the contact is at half the depth from it
    np.testing.assert_allclose(np.dot(pos.numpy()[0], expected_normal), 0.5 * (radius - separation), atol=1e-6)


if __name__ == "__main__":
  absltest.main()
