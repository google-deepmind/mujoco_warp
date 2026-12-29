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
from mujoco_warp._src.types import MJ_MAXVAL
from mujoco_warp._src.types import mat23
from mujoco_warp._src.types import mat83
from mujoco_warp._src.types import vec8
from mujoco_warp._src.types import vec8i


def _rot(axis: int, angle_deg: float) -> np.ndarray:
  """Returns the rotation matrix for angle_deg about coordinate axis."""
  c, s = np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))
  i, j = (axis + 1) % 3, (axis + 2) % 3
  rot = np.eye(3)
  rot[i, i], rot[i, j], rot[j, i], rot[j, j] = c, -s, s, c
  return rot


@wp.kernel(enable_backward=False)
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

  def test_tri_weights_collapsed(self):
    """Collapsed, nearly-collinear, and needle triangles project onto the longest edge."""

    @wp.kernel(module="unique", enable_backward=False)
    def _kernel(
      # In:
      p: wp.array[wp.vec3],
      a: wp.array[wp.vec3],
      b: wp.array[wp.vec3],
      c: wp.array[wp.vec3],
      # Out:
      w_out: wp.array[wp.vec3],
    ):
      i = wp.tid()
      w_out[i] = collision_primitive_core.tri_weights(p[i], a[i], b[i], c[i])

    def _seg_dist(q, v0, v1):
      d = v1 - v0
      den = np.sum(d * d, axis=1)
      t = np.where(den > 0, np.clip(np.sum((q - v0) * d, axis=1) / np.where(den > 0, den, 1.0), 0.0, 1.0), 0.0)
      return np.linalg.norm(q - (v0 + t[:, None] * d), axis=1)

    def _run_batch(p, a, b, c, atol):
      # cast to float32 so exact reference matches Warp's float32 inputs
      p32, a32, b32, c32 = (x.astype(np.float32) for x in (p, a, b, c))
      m = len(p32)
      w_out = wp.zeros(m, dtype=wp.vec3)
      wp.launch(
        _kernel,
        dim=m,
        inputs=[
          wp.array(p32, dtype=wp.vec3),
          wp.array(a32, dtype=wp.vec3),
          wp.array(b32, dtype=wp.vec3),
          wp.array(c32, dtype=wp.vec3),
        ],
        outputs=[w_out],
      )
      w = w_out.numpy()
      np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-6)
      self.assertTrue(np.all(w >= -1e-6))
      closest = w[:, 0:1] * a32 + w[:, 1:2] * b32 + w[:, 2:3] * c32
      got_dist = np.linalg.norm(p32 - closest, axis=1)
      exact_dist = np.minimum(_seg_dist(p32, a32, b32), np.minimum(_seg_dist(p32, a32, c32), _seg_dist(p32, b32, c32)))
      np.testing.assert_allclose(got_dist, exact_dist, atol=atol)

    rng = np.random.default_rng(12345)
    n = 300

    # Exact collinear batch (C between A and B, C beyond B, C before A).
    a = 0.3 * rng.uniform(-1.0, 1.0, size=(3 * n, 3))
    b = a + 0.4 * rng.uniform(-1.0, 1.0, size=(3 * n, 3))
    s = np.concatenate(
      [
        0.5 + 0.45 * rng.uniform(-1.0, 1.0, size=n),
        1.5 + 0.45 * rng.uniform(-1.0, 1.0, size=n),
        -0.5 + 0.45 * rng.uniform(-1.0, 1.0, size=n),
      ]
    )
    c = a + s[:, None] * (b - a)
    u = 0.5 + 0.7 * rng.uniform(-1.0, 1.0, size=3 * n)
    p = a + u[:, None] * (b - a) + 0.09 * rng.uniform(-1.0, 1.0, size=(3 * n, 3))
    _run_batch(p, a, b, c, atol=1e-5)

    # Nearly-collinear batch (h/L = 5e-4, just above _BOXBOX_PAREPS=1e-7).
    a2 = 0.3 * rng.uniform(-1.0, 1.0, size=(n, 3))
    ab2 = 0.4 * rng.uniform(-1.0, 1.0, size=(n, 3))
    ab2_len = np.linalg.norm(ab2, axis=1, keepdims=True)
    ab2 = np.where(ab2_len < 0.05, np.array([0.3, 0.0, 0.0]), ab2)
    ab2_len = np.linalg.norm(ab2, axis=1, keepdims=True)
    b2 = a2 + ab2
    axis = np.where(np.abs(ab2[:, :1]) <= np.abs(ab2[:, 1:2]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    perp = np.cross(ab2, axis)
    perp /= np.linalg.norm(perp, axis=1, keepdims=True)
    s2 = 0.5 + 0.45 * rng.uniform(-1.0, 1.0, size=(n, 1))
    c2 = a2 + s2 * ab2 + 5e-4 * ab2_len * perp
    u2 = 0.5 + 0.7 * rng.uniform(-1.0, 1.0, size=(n, 1))
    p2 = a2 + u2 * ab2 + 0.09 * rng.uniform(-1.0, 1.0, size=(n, 3))
    _run_batch(p2, a2, b2, c2, atol=1e-3)

    # Short-edge needle batch (|AC| = 1e-7 and 1e-4 at 45 deg, so sin^2(angle A) = 0.5)
    # plus an all-coincident degenerate triangle exercising safe_div(dot1, ab2).
    u_dir = ab2 / ab2_len
    a3 = np.zeros((n, 3))
    b3 = u_dir
    c3 = 1e-7 * (u_dir + perp)
    p3 = u2 * u_dir + 0.09 * rng.uniform(-1.0, 1.0, size=(n, 3))
    _run_batch(p3, a3, b3, c3, atol=1e-5)

    c4 = a2 + 1e-4 * ab2 + 1e-4 * ab2_len * perp
    _run_batch(p2, a2, b2, c4, atol=2e-4)

    z = np.zeros((1, 3))
    _run_batch(np.array([[0.2, -0.3, 0.4]]), z, z, z, atol=1e-5)


@wp.kernel(enable_backward=False)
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
  nbr_mask: int,
  nbr0: wp.vec3,
  nbr1: wp.vec3,
  nbr2: wp.vec3,
  # Out:
  ncon_out: wp.array[int],
  dist_out: wp.array[float],
  pos_out: wp.array[wp.vec3],
  normal_out: wp.array[wp.vec3],
):
  # same sequence as collision_flex: SAT, then the regime 2 manifold or every candidate of the
  # separated regime (3 vertices, 8 corners, 9 edge pairs with up to 2 contacts each)
  box_rot_t = wp.transpose(box_rot)
  v0 = box_rot_t @ (t1 - box_pos)
  v1 = box_rot_t @ (t2 - box_pos)
  v2 = box_rot_t @ (t3 - box_pos)

  separated, regime2, valid_tri, plane_straddles, touch, best_gap, best_axis, best_kind, best_idx = (
    collision_primitive_core.box_triangle_sat(v0, v1, v2, box_size, tri_radius, margin, nbr_mask)
  )
  cnt = int(0)
  if separated:
    ncon_out[0] = cnt
    return

  if regime2:
    ncon, r2_d, r2_p, r2_n = collision_primitive_core.box_triangle_regime2(
      v0, v1, v2, t1, t2, t3, box_pos, box_rot, box_size, tri_radius, margin, touch, best_gap, best_axis, best_kind, best_idx
    )
    for i in range(ncon):
      dist_out[cnt] = r2_d[i]
      pos_out[cnt] = r2_p[i]
      normal_out[cnt] = r2_n
      cnt += 1
    ncon_out[0] = cnt
    return

  rbound = tri_radius + margin
  for i in range(3):
    v_i = v0 if i == 0 else (v1 if i == 1 else v2)
    t_i = t1 if i == 0 else (t2 if i == 1 else t3)
    d, p, n = collision_primitive_core.box_triangle_vertex(v_i, t_i, box_rot, box_size, tri_radius, rbound)
    if d < MJ_MAXVAL:
      dist_out[cnt] = d
      pos_out[cnt] = p
      normal_out[cnt] = n
      cnt += 1

  for i in range(8):
    d, p, n = collision_primitive_core.box_triangle_corner(i, box_pos, box_rot, box_size, v0, v1, v2, tri_radius, rbound)
    if d < MJ_MAXVAL:
      dist_out[cnt] = d
      pos_out[cnt] = p
      normal_out[cnt] = n
      cnt += 1

  for ak in range(9):
    a = ak // 3
    k = ak % 3
    has_nbr = (nbr_mask & (1 << k)) != 0
    nbr_k = nbr0 if k == 0 else (nbr1 if k == 1 else nbr2)
    n_e, ed, ep, en = collision_primitive_core.box_triangle_edge_pair(
      a,
      k,
      box_pos,
      box_rot,
      box_rot_t,
      box_size,
      v0,
      v1,
      v2,
      tri_radius,
      rbound,
      touch,
      valid_tri,
      plane_straddles,
      has_nbr,
      nbr_k,
    )
    for m in range(n_e):
      dist_out[cnt] = ed[m]
      pos_out[cnt] = ep[m]
      normal_out[cnt] = en[m]
      cnt += 1

  ncon_out[0] = cnt


# most candidates of the separated regime: 3 vertices, 8 corners and 9 edge pairs with 2 contacts
_BOX_TRIANGLE_MAXCON = 29

_SQRT2 = np.sqrt(2.0)
_COS20, _SIN20 = np.cos(np.deg2rad(20.0)), np.sin(np.deg2rad(20.0))

# large triangle in the plane z = 0
_TRI_GROUND = [[-3.0, -3.0, 0.0], [3.0, -3.0, 0.0], [0.0, 3.0, 0.0]]

# triangle in the plane x + y = 0.22: the edge (0.4, 0.2, z) of a box of size (0.4, 0.2, 0.3)
# pierces it 0.38 / sqrt(2) deep, the deepest corner (0.4, 0.2, 0.3) is not under the triangle,
# and the only corner that is, (0.4, -0.2, 0.3), is 0.02 / sqrt(2) on the near side; the part
# of the piercing edge under the triangle is centered at z = _Z_PIERCED
_TRI_PIERCED_BY_EDGE = np.array([[0.16, 0.06, -0.2], [-0.09, 0.31, 0.15], [0.56, -0.34, 0.38]])
_Z_PIERCED = 0.5 * (-0.1275 + 0.15 + 0.23 * 0.6 / 1.3)

# triangle perpendicular to the +z face of a box of size (1, 1, 0.5), with two of its vertices
# above each other, 0.05 and 0.5 below the face
_TRI_UPRIGHT = np.array([[0.0, 0.0, 0.45], [0.0, 0.0, 0.0], [0.5, 0.0, 0.2]])


class BoxTriangleTest(parameterized.TestCase):
  """Tests for box_triangle collision."""

  def _run_box_triangle(
    self,
    tri,
    tri_radius: float,
    margin: float = 1.0,
    box_pos=(0.0, 0.0, 0.0),
    box_rot=None,
    box_size=(1.0, 1.0, 1.0),
    nbr_mask: int = 0,
    nbrs=None,
  ):
    """Runs the box_triangle_* functions on triangle tri and returns every contact.

    nbrs are the opposite vertices of the triangles across the edges set in nbr_mask.
    """
    ncon = wp.full(1, -1, dtype=int)
    dist = wp.full(_BOX_TRIANGLE_MAXCON, wp.inf, dtype=float)
    pos = wp.full(_BOX_TRIANGLE_MAXCON, wp.vec3(wp.inf), dtype=wp.vec3)
    normal = wp.full(_BOX_TRIANGLE_MAXCON, wp.vec3(wp.inf), dtype=wp.vec3)

    box_rot = np.eye(3) if box_rot is None else box_rot
    nbrs = np.zeros((3, 3)) if nbrs is None else nbrs
    wp.launch(
      box_triangle_kernel,
      dim=1,
      inputs=[
        wp.vec3(box_pos),
        wp.mat33(np.asarray(box_rot, dtype=np.float32)),
        wp.vec3(box_size),
        wp.vec3(tri[0]),
        wp.vec3(tri[1]),
        wp.vec3(tri[2]),
        tri_radius,
        margin,
        nbr_mask,
        wp.vec3(nbrs[0]),
        wp.vec3(nbrs[1]),
        wp.vec3(nbrs[2]),
      ],
      outputs=[ncon, dist, pos, normal],
    )

    n = int(ncon.numpy()[0])
    return dist.numpy()[:n], pos.numpy()[:n], normal.numpy()[:n]

  def test_box_above_triangle(self):
    """Box positioned above a triangle."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    box_pos = np.array([0.5, 0.33, 0.3])
    box_rot = np.eye(3)
    box_size = np.array([0.1, 0.1, 0.1])
    tri_radius = 0.0

    dist, pos, normal = self._run_box_triangle([t1, t2, t3], tri_radius, box_pos=box_pos, box_rot=box_rot, box_size=box_size)

    self.assertGreaterEqual(len(dist), 1)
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

    dist, pos, normal = self._run_box_triangle([t1, t2, t3], tri_radius, box_pos=box_pos, box_rot=box_rot, box_size=box_size)

    self.assertGreaterEqual(len(dist), 1)
    self.assertLess(dist[0], 0.0)

  def test_with_triangle_radius(self):
    """Triangle with non-zero radius (flex element)."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([1.0, 0.0, 0.0])
    t3 = np.array([0.5, 1.0, 0.0])
    box_pos = np.array([0.5, 0.33, 0.3])
    box_rot = np.eye(3)
    box_size = np.array([0.1, 0.1, 0.1])
    tri_radius = 0.05

    dist, pos, normal = self._run_box_triangle([t1, t2, t3], tri_radius, box_pos=box_pos, box_rot=box_rot, box_size=box_size)

    self.assertGreaterEqual(len(dist), 1)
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

    dist, pos, normal = self._run_box_triangle([t1, t2, t3], 0.0, 0.002, box_pos=box_pos, box_rot=box_rot, box_size=box_size)

    self.assertEqual(len(dist), 4)
    np.testing.assert_allclose(dist, [0.0005] * 4, atol=1e-6)
    np.testing.assert_allclose(normal[:, 2], [-1.0] * 4, atol=1e-6)
    np.testing.assert_allclose(pos[:, 2], [0.00025] * 4, atol=1e-6)

  def test_box_beyond_margin(self):
    """Candidates farther than margin are discarded."""
    t1 = np.array([-1.0, -1.0, 0.0])
    t2 = np.array([1.0, -1.0, 0.0])
    t3 = np.array([0.0, 1.5, 0.0])
    box_pos = np.array([0.0, 0.0, 0.3])  # bottom face 0.2 above the triangle
    box_size = np.array([0.1, 0.1, 0.1])

    dist, _, _ = self._run_box_triangle([t1, t2, t3], 0.0, 0.01, box_pos=box_pos, box_size=box_size)

    self.assertEqual(len(dist), 0)

  def test_box_returns_all_corners_within_margin(self):
    """Every corner within margin is returned."""
    t1 = np.array([-1.0, -1.0, 0.0])
    t2 = np.array([1.0, -1.0, 0.0])
    t3 = np.array([0.0, 1.5, 0.0])
    box_rot = _rot(0, np.rad2deg(0.1)) @ _rot(1, np.rad2deg(0.05)) @ np.diag([1.0, -1.0, -1.0])
    box_size = np.array([0.1, 0.2, 0.05])
    signs = np.array([[kx, ky, kz] for kz in (-1, 1) for ky in (-1, 1) for kx in (-1, 1)])
    corner_offset_z = ((signs * box_size) @ box_rot.T)[:, 2]
    box_pos = np.array([0.0, 0.0, 0.001 - corner_offset_z.min()])  # lowest corner 1 mm above

    dist, _, normal = self._run_box_triangle([t1, t2, t3], 0.0, 0.1, box_pos=box_pos, box_rot=box_rot, box_size=box_size)

    corner_z = box_pos[2] + corner_offset_z
    near = corner_z <= 0.1
    self.assertBetween(near.sum(), 3, 7, "test setup: need more than two, but not all, corners")
    self.assertEqual(len(dist), int(near.sum()))
    np.testing.assert_allclose(np.sort(dist), np.sort(corner_z[near]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(normal[:, 2], [-1.0] * len(dist), atol=1e-6)

  def test_box_triangle_vertex_within_margin(self):
    """A triangle vertex just outside a box face but within margin yields a face contact."""
    t1 = np.array([0.0, 0.0, 0.101])  # 1 mm above the top face
    t2 = np.array([0.05, 0.0, 0.2])
    t3 = np.array([0.0, 0.05, 0.2])

    dist, pos, normal = self._run_box_triangle([t1, t2, t3], 0.0, 0.002, box_size=[0.1, 0.1, 0.1])

    self.assertEqual(len(dist), 1)
    np.testing.assert_allclose(dist[0], 0.001, atol=1e-6)
    np.testing.assert_allclose(normal[0], [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(pos[0], [0.0, 0.0, 0.1005], atol=1e-6)

  def test_box_triangle_vertex_at_box_center(self):
    """A triangle vertex at the box center uses MuJoCo's face normal sign (-1 for zero)."""
    t1 = np.array([0.0, 0.0, 0.0])
    t2 = np.array([0.0, 1.0, 2.0])  # triangle in the x = 0 plane, box corners at |x| = 0.1
    t3 = np.array([0.0, -1.0, 2.0])

    dist, pos, normal = self._run_box_triangle([t1, t2, t3], 0.0, 0.01, box_size=[0.1, 0.1, 0.1])

    self.assertEqual(len(dist), 3)
    np.testing.assert_allclose(dist, [-0.1] * 3, atol=1e-6)
    np.testing.assert_allclose(normal, [[-1.0, 0.0, 0.0]] * 3, atol=1e-6)
    np.testing.assert_allclose(pos[0], [-0.05, 0.0, 0.0], atol=1e-6)

  @parameterized.named_parameters(
    # box edge crossing a triangle edge with vertices and corners far away: one edge contact
    dict(
      testcase_name="edge_crossing_triangle_edge",
      tri=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
      tri_radius=0.03,
      box_pos=[0.5, -0.1 * _SQRT2 - 0.02, 0.0],
      box_rot=_rot(2, 45.0),
      box_size=[0.1, 0.1, 0.5],
      expected_dist=[-0.01],
      expected_normal=[0.0, 1.0, 0.0],
      expected_pos=[[0.5, -0.025, 0.0]],
      atol=1e-5,
    ),
    # box piercing the interior of a triangle with three neighbours: exits along -z, not flipped
    dict(
      testcase_name="piercing_triangle_interior_no_flip",
      tri=[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.5, 0.0]],
      tri_radius=0.005,
      box_pos=[-0.2, 0.5, 0.08],
      box_size=[0.05, 0.05, 0.1],
      nbr_mask=0b111,
      nbrs=[[-1.0, 1.5, 0.0], [-1.0, -0.5, 0.0], [1.0, 0.5, 0.0]],
      expected_dist=[-0.025] * 4,
      expected_normal=[0.0, 0.0, -1.0],
      expected_pos=[[-0.25, 0.45, -0.0075], [-0.15, 0.45, -0.0075], [-0.15, 0.55, -0.0075], [-0.25, 0.55, -0.0075]],
      atol=1e-5,
    ),
    # thin box pushed deeper than its thickness: exits along -z, not through its thin faces
    dict(
      testcase_name="thin_piercing_triangle",
      tri=_TRI_GROUND,
      tri_radius=0.005,
      box_pos=[0.0, 0.0, 0.08],
      box_size=[0.005, 0.1, 0.1],
      expected_dist=[-0.025] * 4,
      expected_normal=[0.0, 0.0, -1.0],
      expected_pos=[[-0.005, -0.1, -0.0075], [0.005, -0.1, -0.0075], [0.005, 0.1, -0.0075], [-0.005, 0.1, -0.0075]],
    ),
    # thin plate tilted by 20 degrees, its lowest edge 0.03 below the plane: exits along the
    # triangle normal with the four corners of its lowest side face, which all penetrate
    dict(
      testcase_name="tilted_plate_piercing_triangle",
      tri=_TRI_GROUND,
      tri_radius=0.005,
      box_pos=[0.0, 0.0, 0.5 * _SIN20 + 0.01 * _COS20 - 0.03],
      box_rot=_rot(1, 20.0),
      box_size=[0.5, 0.5, 0.01],
      expected_dist=[-0.035] * 2 + [-0.035 + 0.02 * _COS20] * 2,
      expected_normal=[0.0, 0.0, -1.0],
      expected_pos=[
        [0.5 * _COS20 - 0.01 * _SIN20, -0.5, -0.0125],
        [0.5 * _COS20 - 0.01 * _SIN20, 0.5, -0.0125],
        [0.5 * _COS20 + 0.01 * _SIN20, -0.5, 0.01 * _COS20 - 0.0125],
        [0.5 * _COS20 + 0.01 * _SIN20, 0.5, 0.01 * _COS20 - 0.0125],
      ],
    ),
    # the edge axis (0.3658 deep) beats the +x face of the SAT (0.5 deep), but not the +x face
    # refined to its lateral prism (0.3667 deep) by more than 5%: two-point patch on +x
    dict(
      testcase_name="prefers_refined_face_over_parallel_edge",
      tri=[[0.5, -3.0, 0.0], [0.9, 3.0, 0.0], [3.0, 0.0, 0.0]],
      expected_dist=[-11.0 / 30.0 - 0.001, -7.0 / 30.0 - 0.001],
      expected_normal=[1.0, 0.0, 0.0],
      expected_pos=[[49.0 / 60.0 - 0.0005, -1.0, 0.0], [53.0 / 60.0 - 0.0005, 1.0, 0.0]],
      atol=1e-5,
    ),
    # the boundary edge axis (0, -0.6, -0.8) is 1.05 deep; the best face axis is the triangle
    # normal, 1.0912 deep and within 8 degrees of the opposite direction: no substitute
    dict(
      testcase_name="opposite_face_does_not_replace_edge",
      tri=[[1.75, -0.25, 0.0], [-1.0, 1.75, -1.25], [0.25, -1.25, 1.0]],
      box_size=[1.0, 1.0, 0.5],
      expected_dist=[-1.051],
      expected_normal=[0.0, -0.6, -0.8],
      atol=1e-5,
    ),
    # vertices above each other on the winning face +z are one contact, the deeper one, for
    # every order of the vertices
    *(
      dict(
        testcase_name=f"perpendicular_triangle_keeps_deepest_vertex_{shift}",
        tri=np.roll(_TRI_UPRIGHT, -shift, axis=0),
        box_size=[1.0, 1.0, 0.5],
        expected_dist=[-0.501, -0.301],
        expected_normal=[0.0, 0.0, 1.0],
        expected_pos=[[0.0, 0.0, 0.2495], [0.5, 0.0, 0.3495]],
      )
      for shift in range(3)
    ),
    # the edge axis within 8 degrees of +x is 0.10166 deep, the refined +x face 0.1020 and the
    # refined +y face 0.1018: +x is preferred to the edge axis, which +y does not beat
    dict(
      testcase_name="refined_face_x_not_replaced_by_y",
      tri=[[2.0, 0.95, 0.0], [0.9063, 0.8982, 0.0], [0.898, 1.0, 0.0]],
      expected_dist=[-0.103, -0.0947],
      expected_normal=[1.0, 0.0, 0.0],
    ),
    # same triangle mirrored about x = y: +y is preferred in the same way
    dict(
      testcase_name="refined_face_y_not_replaced_by_x",
      tri=[[0.95, 2.0, 0.0], [0.8982, 0.9063, 0.0], [1.0, 0.898, 0.0]],
      expected_dist=[-0.103, -0.0947],
      expected_normal=[0.0, 1.0, 0.0],
    ),
    # sliver in a vertical plane, 2000 long: its clipped vertices above each other are rounded
    # relative to its size, not to the size of the box, and are still one contact
    dict(
      testcase_name="large_triangle_stacked_clip_vertices",
      tri=[[-800.0, -600.0, 0.9], [800.0, 600.0, 0.9], [800.0, 600.0, 1.0]],
      expected_dist=[-0.101] * 2,
      expected_normal=[0.0, 0.0, 1.0],
      expected_pos=[[-1.0, -0.75, 0.9495], [1.0, 0.75, 0.9495]],
      pos_atol=1e-3,
    ),
    # vertex outside two box faces, farther than the radius from the box edge: no contact
    dict(
      testcase_name="no_phantom_vertex_near_edge",
      tri=[[0.1045, 0.1045, 0.0], [0.5, 0.5, 0.0], [0.5, 0.1045, 0.0]],
      tri_radius=0.005,
      box_size=[0.1, 0.1, 0.1],
      expected_dist=[],
    ),
    # triangle normal exit with a box edge deeper than the only corner under the triangle: the
    # corner, here within the margin, and the middle of the edge part under the triangle
    dict(
      testcase_name="normal_exit_edge_deeper_than_corner_in_margin",
      tri=_TRI_PIERCED_BY_EDGE,
      tri_radius=0.0,
      margin=0.05,
      box_size=[0.4, 0.2, 0.3],
      expected_dist=[-0.38 / _SQRT2, 0.02 / _SQRT2],
      expected_normal=[1.0 / _SQRT2, 1.0 / _SQRT2, 0.0],
      expected_pos=[[0.305, 0.105, _Z_PIERCED], [0.405, -0.195, 0.3]],
      atol=1e-5,
    ),
    # same with a triangle radius that brings the corner into contact
    dict(
      testcase_name="normal_exit_edge_deeper_than_corner_in_radius",
      tri=_TRI_PIERCED_BY_EDGE,
      tri_radius=0.02,
      box_size=[0.4, 0.2, 0.3],
      expected_dist=[-0.38 / _SQRT2 - 0.02, 0.02 / _SQRT2 - 0.02],
      expected_normal=[1.0 / _SQRT2, 1.0 / _SQRT2, 0.0],
      expected_pos=[
        [0.305 - 0.01 / _SQRT2, 0.105 - 0.01 / _SQRT2, _Z_PIERCED],
        [0.405 - 0.01 / _SQRT2, -0.195 - 0.01 / _SQRT2, 0.3],
      ],
      atol=1e-5,
    ),
    # same in the plane x + y = 0.18, where the corner penetrates
    dict(
      testcase_name="normal_exit_edge_deeper_than_penetrating_corner",
      tri=_TRI_PIERCED_BY_EDGE - np.array([0.02, 0.02, 0.0]),
      tri_radius=0.0,
      box_size=[0.4, 0.2, 0.3],
      expected_dist=[-0.42 / _SQRT2, -0.02 / _SQRT2],
      expected_normal=[1.0 / _SQRT2, 1.0 / _SQRT2, 0.0],
      expected_pos=[[0.295, 0.095, _Z_PIERCED], [0.395, -0.205, 0.3]],
      atol=1e-5,
    ),
    # triangle normal exit in the plane 10 x + 9 y + 9 z = 25, the deepest box corner (1, 1, 1)
    # being across the interior edge x = 0.88: the deepest box point under the triangle,
    # (0.88 + 1 / 9, 1, 1), is on the faces +y and +z, and nothing of the face +x, which the
    # normal is most aligned with, is under the triangle
    dict(
      testcase_name="normal_exit_deepest_on_less_aligned_face",
      tri=[[0.88, 0.6, 1.2], [0.88, 1.2, 0.6], [0.25, 1.25, 1.25]],
      tri_radius=0.0,
      nbr_mask=0b100,
      nbrs=[[0.0] * 3, [0.0] * 3, [1.6, 0.5, 0.5]],
      expected_dist=[-0.1 * np.sqrt(262.0) / 9.0],
      expected_normal=np.array([10.0, 9.0, 9.0]) / np.sqrt(262.0),
      expected_pos=[[0.88 + 1.0 / 18.0, 0.95, 0.95]],
      atol=1e-5,
    ),
  )
  def test_box_triangle_cases(
    self,
    tri,
    expected_dist,
    expected_normal=None,
    expected_pos=None,
    tri_radius=0.001,
    margin=0.0,
    box_pos=(0.0, 0.0, 0.0),
    box_rot=None,
    box_size=(1.0, 1.0, 1.0),
    nbr_mask=0,
    nbrs=None,
    atol=1e-6,
    pos_atol=None,
  ):
    """Contacts of a box and a triangle in one configuration, in any order."""
    dist, pos, normal = self._run_box_triangle(tri, tri_radius, margin, box_pos, box_rot, box_size, nbr_mask, nbrs)

    self.assertEqual(len(dist), len(expected_dist))
    if not expected_dist:
      return
    np.testing.assert_allclose(np.sort(dist), np.sort(expected_dist), atol=atol)
    np.testing.assert_allclose(normal, np.broadcast_to(expected_normal, normal.shape), atol=atol)
    if expected_pos is not None:
      # expected_pos[i] goes with expected_dist[i]: pair every expected contact with the closest
      gap = np.linalg.norm(pos[:, None] - np.asarray(expected_pos)[None], axis=2)
      gap += np.abs(dist[:, None] - np.asarray(expected_dist)[None])
      match = gap.argmin(axis=0)
      self.assertCountEqual(match, range(len(dist)))
      np.testing.assert_allclose(dist[match], expected_dist, atol=atol)
      np.testing.assert_allclose(pos[match], expected_pos, atol=atol if pos_atol is None else pos_atol)

  def test_box_grazing_triangle_keeps_contact(self):
    """Cores within the touching tolerance: a prism part clear of its face is not an exit."""
    # triangle leaning over the box edge x = z = 1, its core eps away from the edge; the part
    # above the +z face clears that face by 0.005 > radius
    eps = 1e-6
    slope = 200.0 * eps
    tri = [[1.0 + slope + eps, -0.5, 0.0], [1.0 + slope + eps, 0.5, 0.0], [1.0 - slope + eps, 0.0, 2.0]]

    dist, _, normal = self._run_box_triangle(tri, 0.001, 0.0)

    self.assertGreaterEqual(len(dist), 1)
    np.testing.assert_allclose(dist, [-0.001] * len(dist), atol=2 * slope + 1e-5)
    np.testing.assert_allclose(normal, [[1.0, 0.0, 0.0]] * len(dist), atol=2 * slope + 1e-5)

  def test_box_interior_edge_separating_cores(self):
    """An interior edge that separates the cores is the contact, although it is not an exit."""
    # ridge passing the box edge x = z = 1 at delta / sqrt(2), around the touching tolerance:
    # the exits of the triangle are deep (0.34 along its normal), but the cores do not intersect
    touch = 3e-6
    for delta in np.linspace(0.8, 1.6, 17) * touch:
      tri = [[0.5, -1.0, 1.5 + delta], [1.5 + delta, 1.0, 0.5], [3.0, 0.0, 0.5]]

      dist, _, _ = self._run_box_triangle(tri, 0.001, 0.0, nbr_mask=0b100, nbrs=[[0.0] * 3, [0.0] * 3, [0.5, 0.0, 3.0]])

      with self.subTest(delta=float(delta)):
        self.assertEqual(len(dist), 1)
        np.testing.assert_allclose(dist, [-0.001], atol=1e-5)


@wp.kernel(enable_backward=False)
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
  edge_own: int,
  nbr_active: int,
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
    edge_own,
    nbr_active,
    nbr0,
    nbr1,
    nbr2,
  )
  ncon_out[0] = ncon
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal


@wp.kernel(enable_backward=False)
def seg_touches_triangle_kernel(
  # In:
  a: wp.vec3,
  b: wp.vec3,
  c: wp.vec3,
  e: wp.vec3,
  v: wp.vec3,
  edge_dst: float,
  # Out:
  out: wp.array[int],
):
  out[0] = int(collision_primitive_core._seg_touches_triangle(a, b, b - a, c, e, v, edge_dst))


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
    edge_own: int = 7,
    nbr_active: int | None = None,
  ):
    """Helper to run the capsule_triangle kernel and return active contacts."""
    ncon = wp.zeros(1, dtype=int)
    dist = wp.zeros(1, dtype=vec8)
    pos = wp.zeros(1, dtype=mat83)
    normal = wp.zeros(1, dtype=mat83)

    z = np.zeros(3)
    active = nbr_mask if nbr_active is None else nbr_active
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
        edge_own,
        active,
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

  @parameterized.named_parameters(
    dict(
      testcase_name="owner_ridge",
      pos=(0.0, 0.5, 0.03),
      ab=(1.0, 0.0, 0.0),
      t3=(-1.0, 0.5, -0.5),
      nbr2=(1.0, 0.5, -0.5),
      expected_ncon=1,
      expected_dist=-0.02,
      expected_normal=(0.0, 0.0, -1.0),
    ),
    dict(
      testcase_name="non_owner_ridge",
      pos=(0.0, 0.5, 0.03),
      ab=(1.0, 0.0, 0.0),
      t3=(-1.0, 0.5, -0.5),
      nbr2=(1.0, 0.5, -0.5),
      edge_own=0,
      expected_ncon=0,
    ),
    dict(
      testcase_name="piercing_flat",
      pos=(0.02, 0.5, 0.4),
      ab=(0.0, 0.0, 1.0),
      t3=(-1.0, 0.5, 0.0),
      nbr2=(1.0, 0.5, 0.0),
      expected_ncon=0,
    ),
    dict(
      testcase_name="inactive_non_owner",
      pos=(0.0, 0.5, 0.03),
      ab=(1.0, 0.0, 0.0),
      t3=(-1.0, 0.5, -0.5),
      nbr2=(1.0, 0.5, -0.5),
      edge_own=0,
      nbr_active=0,
      expected_ncon=1,
      expected_dist=-0.02,
    ),
    dict(
      testcase_name="concave_fold",
      pos=(0.0, 0.25, 0.03),
      ab=(3.0, 0.0, 0.0),
      t3=(-1.0, 0.5, 0.03),
      nbr2=(1.0, 0.5, 0.03),
      interior_only=True,
      expected_ncon=1,
      expected_dist=-0.02,
      expected_normal=(0.0, 0.0, -1.0),
    ),
    dict(
      testcase_name="folded_pierce",
      pos=(0.02, 0.5, 0.4),
      ab=(0.0, 0.0, 1.0),
      t3=(-0.1, 0.5, 1.0),
      nbr2=(1.0, 0.5, 0.0),
      expected_ncon=0,
    ),
    dict(
      testcase_name="pinned_non_owner",
      pos=(0.02, 0.5, 0.4),
      ab=(0.0, 0.0, 1.0),
      t3=(-1.0, 0.5, 0.0),
      nbr2=(1.0, 0.5, 0.0),
      nbr_active=0,
      expected_ncon=1,
      expected_dist=-0.03,
      expected_normal=(-1.0, 0.0, 0.0),
    ),
    dict(
      testcase_name="endpoint_on_plane_active",
      pos=(0.0, 0.5, 0.04),
      ab=(-0.4, 0.0, 0.08),
      t3=(-1.0, 0.5, 0.0),
      nbr2=(1.0, 0.5, 0.0),
      expected_ncon=0,
    ),
    dict(
      testcase_name="endpoint_on_plane_inactive",
      pos=(0.0, 0.5, 0.04),
      ab=(-0.4, 0.0, 0.08),
      t3=(-1.0, 0.5, 0.0),
      nbr2=(1.0, 0.5, 0.0),
      nbr_active=0,
      expected_ncon=1,
    ),
    dict(
      testcase_name="degenerate_neighbor",
      pos=(0.02, 0.5, 0.4),
      ab=(0.0, 0.0, 1.0),
      t3=(-1.0, 0.5, 0.0),
      nbr2=(0.0, 0.5, 0.0),
      expected_ncon=1,
      expected_dist=-0.03,
      expected_normal=(-1.0, 0.0, 0.0),
    ),
  )
  def test_capsule_interior_edge_ownership_and_piercing(
    self,
    pos,
    ab,
    t3,
    nbr2,
    expected_ncon,
    edge_own=0b100,
    nbr_active=0b100,
    interior_only=False,
    expected_dist=None,
    expected_normal=None,
  ):
    """Interior edge emitted only by owner, skipped when shaft touches active neighbor."""
    ab_arr = np.asarray(ab, dtype=float)
    length = float(np.linalg.norm(ab_arr))
    dist, cpos, normal = self._run_capsule_triangle(
      np.asarray(pos),
      ab_arr / length,
      0.05,
      0.5 * length,
      np.array([0.0, 0.0, 0.0]),
      np.array([0.0, 1.0, 0.0]),
      np.asarray(t3),
      0.0,
      margin=0.0,
      nbr_mask=0b100,
      nbr2=np.asarray(nbr2),
      edge_own=edge_own,
      nbr_active=nbr_active,
    )
    if interior_only:
      idx = [i for i in range(len(dist)) if abs(cpos[i][0]) < 0.1]
      dist, normal = dist[idx], normal[idx]
    self.assertEqual(len(dist), expected_ncon)
    if expected_dist is not None:
      np.testing.assert_allclose(dist[0], expected_dist, atol=1e-6)
    if expected_normal is not None:
      np.testing.assert_allclose(normal[0], expected_normal, atol=1e-6)

  @parameterized.parameters((0.5, 1), (1.5, 0))
  def test_seg_touches_triangle_coplanar(self, x, expected):
    """Coplanar crossing with endpoints outside T1 exercises _segment_weights branch."""
    touch_out = wp.full(1, -1, dtype=int)
    wp.launch(
      seg_touches_triangle_kernel,
      dim=1,
      inputs=[
        wp.vec3(x, -0.5, 0.0),
        wp.vec3(x, 1.5, 0.0),
        wp.vec3(0.0, 0.0, 0.0),
        wp.vec3(0.0, 1.0, 0.0),
        wp.vec3(1.0, 0.5, 0.0),
        x,
      ],
      outputs=[touch_out],
    )
    self.assertEqual(touch_out.numpy()[0], expected)


@wp.kernel(enable_backward=False)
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


@wp.kernel(enable_backward=False)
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


@wp.kernel(enable_backward=False)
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


@wp.kernel(enable_backward=False)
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

  @parameterized.product(sign=[-1, 1], axis_sign=[-1, 1], swapped=[False, True])
  def test_endpoint_at_large_offset(self, sign, axis_sign, swapped):
    """A common translation preserves a small gap or overlap at a capsule tip."""
    # All inputs are exact in float32. World endpoints round to 1024.25.
    # Flipping axis_sign exercises both +1 (s_hi) and -1 (s_lo) endpoints.
    d = sign * 2**-16
    cap1 = (wp.vec3(1024.0, 0.0, 0.0), wp.vec3(axis_sign, 0.0, 0.0), 0.125, 0.25 - 2 * d)
    cap2 = (wp.vec3(1024.5, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0), 0.125 + d, 0.25)
    c1, c2 = (cap2, cap1) if swapped else (cap1, cap2)
    nx = -1.0 if swapped else 1.0

    dist = wp.zeros(1, dtype=wp.vec2)
    pos = wp.zeros(1, dtype=mat23)
    normal = wp.zeros(1, dtype=mat23)
    wp.launch(capsule_capsule_kernel, dim=1, inputs=[*c1, *c2], outputs=[dist, pos, normal])

    # Exact signed distance is 0.5 - (0.25 - 2*d) - 0.125 - (0.125 + d) = d.
    np.testing.assert_allclose(dist.numpy()[0], [d, np.inf], atol=1e-6)
    np.testing.assert_allclose(normal.numpy()[0, 0], [nx, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pos.numpy()[0, 0], [1024.375, 0.0, 0.0], atol=1e-6, rtol=0)

  @parameterized.parameters(False, True)
  def test_parallel_large_offset(self, long_first):
    """Tilted parallel capsules far from the origin preserve both contacts and world positions."""
    # World-frame endpoints round ab and cd off-parallel past the sin^2 = 1e-8 threshold.
    d = 2**-16
    axis = wp.vec3(0.6, 0.8, 0.0)
    long_cap = (wp.vec3(1024.0, 1024.0, 0.0), axis, 0.125, 0.5)
    short_cap = (wp.vec3(1024.25, 1023.8125, 0.0), axis, 0.1875 + d, 0.25)
    c1, c2 = (long_cap, short_cap) if long_first else (short_cap, long_cap)
    n = [0.8, -0.6, 0.0] if long_first else [-0.8, 0.6, 0.0]

    dist = wp.zeros(1, dtype=wp.vec2)
    pos = wp.zeros(1, dtype=mat23)
    normal = wp.zeros(1, dtype=mat23)
    wp.launch(capsule_capsule_kernel, dim=1, inputs=[*c1, *c2], outputs=[dist, pos, normal])

    np.testing.assert_allclose(dist.numpy()[0], [-d, -d], atol=1e-6)
    np.testing.assert_allclose(pos.numpy()[0], [[1023.95, 1023.725, 0.0], [1024.25, 1024.125, 0.0]], atol=2e-4, rtol=0)
    np.testing.assert_allclose(normal.numpy()[0], [n, n], atol=1e-6)


@wp.kernel(enable_backward=False)
def sphere_capsule_kernel(
  # In:
  sphere_pos: wp.vec3,
  sphere_axis: wp.vec3,
  sphere_radius: float,
  capsule_pos: wp.vec3,
  capsule_axis: wp.vec3,
  capsule_radius: float,
  capsule_half_length: float,
  # Out:
  dist_out: wp.array[float],
  pos_out: wp.array[wp.vec3],
  normal_out: wp.array[wp.vec3],
):
  dist, pos, normal = collision_primitive_core.sphere_capsule(
    sphere_pos, sphere_axis, sphere_radius, capsule_pos, capsule_axis, capsule_radius, capsule_half_length
  )
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal


class SphereCapsuleTest(parameterized.TestCase):
  """Tests for sphere_capsule collision."""

  @parameterized.product(sign=[-1, 1], axis_sign=[-1, 1])
  def test_endpoint_at_large_offset(self, sign, axis_sign):
    """A common translation preserves a small gap or overlap at a capsule tip."""
    d = sign * 2**-16
    dist = wp.zeros(1, dtype=float)
    pos = wp.zeros(1, dtype=wp.vec3)
    normal = wp.zeros(1, dtype=wp.vec3)
    wp.launch(
      sphere_capsule_kernel,
      dim=1,
      inputs=[
        wp.vec3(1024.5, 0.0, 0.0),
        wp.vec3(0.0, 0.0, 1.0),
        0.125 + d,
        wp.vec3(1024.0, 0.0, 0.0),
        wp.vec3(axis_sign, 0.0, 0.0),
        0.125,
        0.25 - 2 * d,
      ],
      outputs=[dist, pos, normal],
    )

    np.testing.assert_allclose(dist.numpy()[0], d, atol=1e-6)
    np.testing.assert_allclose(normal.numpy()[0], [-1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(pos.numpy()[0], [1024.375, 0.0, 0.0], atol=1e-6, rtol=0)


@wp.kernel(enable_backward=False)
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

  def test_large_scale_distances(self):
    """Core separations beyond sqrt(MJ_MAXVAL) are not clamped to 1e5."""
    tet = [wp.vec3(0.0, 0.0, 0.0), wp.vec3(1e5, 0.0, 0.0), wp.vec3(0.0, 1e5, 0.0), wp.vec3(0.0, 0.0, 1e5)]
    cases = (
      ([0.0, 0.0, -2.5e5], [0.0, 0.0, -2.5e5], 2e5, 5e4, [0.0, 0.0, 1.0]),
      ([-1.2e5, -1.2e5, -1.2e5], [-1.2e5, -1.2e5, -1.2e5], 2e5, 1.2e5 * np.sqrt(3.0) - 2e5, [self._SQRT1_3] * 3),
      ([0.0, 0.0, -2.5e5], [0.0, 0.0, -2.5e5], 3e5, -5e4, [0.0, 0.0, 1.0]),
      ([0.0, 0.0, -3.0e5], [0.0, 0.0, -2.5e5], 3e5, -5e4, [0.0, 0.0, 1.0]),
    )
    for a, b, radius, expected_dist, expected_normal in cases:
      valid = wp.zeros(1, dtype=bool)
      dist = wp.full(1, wp.inf, dtype=float)
      pos = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
      normal = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
      wp.launch(
        capsule_tetrahedron_kernel,
        dim=1,
        inputs=[wp.vec3(a), wp.vec3(b), radius, *tet, 0.0],
        outputs=[valid, dist, pos, normal],
      )
      self.assertTrue(valid.numpy()[0])
      np.testing.assert_allclose(dist.numpy()[0], expected_dist, rtol=1e-6, atol=1e-2)
      nrm = normal.numpy()[0]
      np.testing.assert_allclose(nrm, expected_normal, atol=1e-6)
      np.testing.assert_allclose(np.linalg.norm(nrm), 1.0, atol=1e-6)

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


@wp.kernel(enable_backward=False)
def box_tetrahedron_kernel(
  # In:
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
  v0: wp.vec3,
  v1: wp.vec3,
  v2: wp.vec3,
  v3: wp.vec3,
  tet_radius: float,
  margin: float,
  # Out:
  valid_out: wp.array[bool],
  dist_out: wp.array[float],
  pos_out: wp.array[wp.vec3],
  normal_out: wp.array[wp.vec3],
):
  valid, dist, pos, normal = collision_primitive_core.box_tetrahedron(
    box_pos, box_rot, box_size, v0, v1, v2, v3, tet_radius, margin
  )
  valid_out[0] = valid
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal


class BoxTetrahedronTest(parameterized.TestCase):
  """Tests for box_tetrahedron collision with the unit tetrahedron."""

  _SQRT1_3 = np.sqrt(1.0 / 3.0)

  def test_large_scale_distances(self):
    """Box-tet KKT and _segment_triangle paths stay accurate beyond sqrt(MJ_MAXVAL)."""

    def run(pts, tet_radius):
      valid = wp.zeros(1, dtype=bool)
      dist = wp.full(1, wp.inf, dtype=float)
      pos = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
      normal = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
      wp.launch(
        box_tetrahedron_kernel,
        dim=1,
        inputs=[
          wp.vec3(0.0, 0.0, 0.0),
          wp.mat33(np.eye(3)),
          wp.vec3(1e6, 1e6, 1e6),
          *[wp.vec3(v) for v in pts],
          tet_radius,
          0.0,
        ],
        outputs=[valid, dist, pos, normal],
      )
      return bool(valid.numpy()[0]), float(dist.numpy()[0]), pos.numpy()[0], normal.numpy()[0]

    # Vertex KKT path with core distance 2e5 * sqrt(2).
    s2 = np.sqrt(2.0)
    kkt_pts = ([0.0, 1.2e6, 1.2e6], [1e6, 2.2e6, 1.2e6], [0.0, 1.2e6, 2.2e6], [0.0, 2.2e6, 2.2e6])
    ok, d, _, nrm = run(kkt_pts, 5e5)
    self.assertTrue(ok)
    np.testing.assert_allclose(d, 2e5 * s2 - 5e5, rtol=1e-6)
    np.testing.assert_allclose(nrm, [0.0, 1.0 / s2, 1.0 / s2], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(nrm), 1.0, atol=1e-6)

    # Asymmetric skewed box-edge vs tet-edge pair entering _segment_triangle fallback.
    s5 = np.sqrt(5.0)
    edge_pts = ([0.8e6, 2e6, 0.2e6], [1.8e6, 0.0, 0.2e6], [2.2e6, 1.8e6, 0.8e6], [2e6, 2.2e6, -0.4e6])
    ok, d, _, _ = run(edge_pts, 2e5)
    self.assertTrue(ok)
    self.assertEqual(d, collision_primitive_core.MJ_MAXVAL)

    ok, d, p, nrm = run(edge_pts, 5e5)
    self.assertTrue(ok)
    np.testing.assert_allclose(d, 1.2e5 * s5 - 5e5, rtol=1e-6)
    np.testing.assert_allclose(nrm, [2.0 / s5, 1.0 / s5, 0.0], atol=5e-6)
    np.testing.assert_allclose(p[2], 2e5, rtol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(nrm), 1.0, atol=1e-6)

  @parameterized.named_parameters(
    # box face pressing into bottom tet face z = 0 by 0.02
    ("box_face_penetrating", [0.25, 0.25, -0.08], [0.1, 0.1, 0.1], 0.0, -0.02, [0.0, 0.0, 1.0]),
    # box corner (-0.1,-0.1,-0.1) poking into diagonal face x + y + z = 1
    ("box_corner_tet_face", [0.4, 0.4, 0.45], [0.1, 0.1, 0.1], 0.0, -0.05 * _SQRT1_3, [-_SQRT1_3] * 3),
    # separated tet vertex (0,0,0) within tet_radius of box corner (0.1,0.1,0.1)
    ("separated_kkt_vertex", [-0.11, -0.11, -0.11], [0.1, 0.1, 0.1], 0.03, np.sqrt(3.0) * 0.01 - 0.03, [_SQRT1_3] * 3),
    # box flat face separated by 0.01 below bottom tet face z = 0, within tet_radius = 0.02
    ("separated_parallel_face", [0.25, 0.25, -0.11], [0.1, 0.1, 0.1], 0.02, -0.01, [0.0, 0.0, 1.0]),
  )
  def test_box_tetrahedron(self, box_pos, box_size, tet_radius, expected_dist, expected_normal):
    valid = wp.zeros(1, dtype=bool)
    dist = wp.full(1, wp.inf, dtype=float)
    pos = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    normal = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    tet = [wp.vec3(0.0, 0.0, 0.0), wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0, 0.0, 1.0)]
    wp.launch(
      box_tetrahedron_kernel,
      dim=1,
      inputs=[wp.vec3(box_pos), wp.mat33(np.eye(3)), wp.vec3(box_size), *tet, tet_radius, 0.05],
      outputs=[valid, dist, pos, normal],
    )
    self.assertTrue(valid.numpy()[0])
    np.testing.assert_allclose(dist.numpy()[0], expected_dist, atol=1e-5)
    np.testing.assert_allclose(normal.numpy()[0], expected_normal, atol=1e-5)

  def test_degenerate_tetrahedron(self):
    valid = wp.ones(1, dtype=bool)
    dist = wp.full(1, wp.inf, dtype=float)
    pos = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    normal = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    tet = [wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.3, 0.0, -0.1), wp.vec3(0.0, 0.3, -0.2), wp.vec3(0.3, 0.3, -0.3)]
    wp.launch(
      box_tetrahedron_kernel,
      dim=1,
      inputs=[wp.vec3(0.15, 0.15, -0.15), wp.mat33(np.eye(3)), wp.vec3(0.1, 0.1, 0.1), *tet, 0.0, 0.01],
      outputs=[valid, dist, pos, normal],
    )
    self.assertFalse(valid.numpy()[0])
    np.testing.assert_allclose(dist.numpy()[0], collision_primitive_core.MJ_MAXVAL, atol=1e-6)


@wp.kernel(enable_backward=False)
def triangle_triangle_kernel(
  # In:
  a0: wp.vec3,
  a1: wp.vec3,
  a2: wp.vec3,
  r1: float,
  b0: wp.vec3,
  b1: wp.vec3,
  b2: wp.vec3,
  r2: float,
  margin: float,
  # Out:
  valid_out: wp.array[bool],
  dist_out: wp.array[float],
  pos_out: wp.array[wp.vec3],
  normal_out: wp.array[wp.vec3],
):
  valid, dist, pos, normal = collision_primitive_core.triangle_triangle(a0, a1, a2, r1, b0, b1, b2, r2, margin)
  valid_out[0] = valid
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal


@wp.kernel
def tri_closest_with_normal_kernel(
  # In:
  queries: wp.array[wp.vec3],
  v0: wp.vec3,
  v1: wp.vec3,
  v2: wp.vec3,
  nu: wp.vec3,
  # Out:
  pts_out: wp.array[wp.vec3],
):
  i = wp.tid()
  v = wp.mat33()
  v[0] = v0
  v[1] = v1
  v[2] = v2
  e = wp.mat33()
  e[0] = v1 - v0
  e[1] = v2 - v1
  e[2] = v0 - v2
  e2 = wp.vec3(wp.dot(e[0], e[0]), wp.dot(e[1], e[1]), wp.dot(e[2], e[2]))
  x = queries[i]
  h = wp.dot(x - v0, nu)
  pts_out[i] = collision_primitive_core._tri_closest_with_normal(x, v, e, e2, nu, h)


class TriangleTriangleTest(parameterized.TestCase):
  """Tests for analytic triangle_triangle narrowphase."""

  def _run_tri_tri(self, a, r1, b, r2, margin=0.0):
    valid = wp.zeros(1, dtype=bool)
    dist = wp.full(1, wp.inf, dtype=float)
    pos = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    normal = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    wp.launch(
      triangle_triangle_kernel,
      dim=1,
      inputs=[
        wp.vec3(a[0]),
        wp.vec3(a[1]),
        wp.vec3(a[2]),
        float(r1),
        wp.vec3(b[0]),
        wp.vec3(b[1]),
        wp.vec3(b[2]),
        float(r2),
        float(margin),
      ],
      outputs=[valid, dist, pos, normal],
    )
    return bool(valid.numpy()[0]), float(dist.numpy()[0]), pos.numpy()[0], normal.numpy()[0]

  @staticmethod
  def _dist_point_tri(pt, tri):
    a, b, c = [np.asarray(v, dtype=np.float64) for v in tri]
    p = np.asarray(pt, dtype=np.float64)
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.dot(ab, ap), np.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
      return float(np.linalg.norm(p - a))
    bp = p - b
    d3, d4 = np.dot(ab, bp), np.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
      return float(np.linalg.norm(p - b))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
      v = d1 / (d1 - d3)
      return float(np.linalg.norm(p - (a + v * ab)))
    cp = p - c
    d5, d6 = np.dot(ab, cp), np.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
      return float(np.linalg.norm(p - c))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
      w = d2 / (d2 - d6)
      return float(np.linalg.norm(p - (a + w * ac)))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
      w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
      return float(np.linalg.norm(p - (b + w * (c - b))))
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return float(np.linalg.norm(p - (a + ab * v + ac * w)))

  def _assert_witness_and_mtv(self, a, r1, b, r2, dist, pos, nrm, tol=5e-4):
    np.testing.assert_allclose(np.linalg.norm(nrm), 1.0, atol=1e-4)
    p1 = pos - (r1 + 0.5 * dist) * nrm
    p2 = pos + (r2 + 0.5 * dist) * nrm
    self.assertLessEqual(self._dist_point_tri(p1, a), tol)
    self.assertLessEqual(self._dist_point_tri(p2, b), tol)
    max_t1 = max(float(np.dot(v, nrm)) for v in a)
    min_t2 = min(float(np.dot(v, nrm)) for v in b)
    np.testing.assert_allclose(min_t2 - max_t1, dist + r1 + r2, atol=tol)

  @parameterized.named_parameters(
    (
      "vertex_face_separated",
      [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
      0.003,
      [[0.25, 0.25, 0.004], [0.25, 0.75, 0.5], [0.75, 0.25, 0.5]],
      0.005,
      0.0,
      -0.004,
      [0.25, 0.25, 0.001],
      [0.0, 0.0, 1.0],
    ),
    (
      "vertex_face_penetrating",
      [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
      0.003,
      [[0.25, 0.25, -0.02], [0.25, 0.75, 0.5], [0.75, 0.25, 0.5]],
      0.005,
      0.0,
      -0.028,
      [0.25, 0.25, -0.011],
      [0.0, 0.0, 1.0],
    ),
    (
      "skew_edge_edge",
      [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
      0.004,
      [[0.0, -1.0, 0.003], [0.0, 1.0, 0.003], [0.0, 0.0, 1.003]],
      0.004,
      0.0,
      -0.005,
      [0.0, 0.0, 0.0015],
      [0.0, 0.0, 1.0],
    ),
    (
      "coplanar_separated",
      [[-0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.05, 0.1, 0.0]],
      0.004,
      [[0.003, -0.05, 0.0], [0.003, 0.05, 0.0], [0.1, 0.0, 0.0]],
      0.004,
      0.0,
      -0.005,
      [0.0015, 0.0, 0.0],
      [1.0, 0.0, 0.0],
    ),
    (
      "parallel_stacked_centroid",
      [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0]],
      0.005,
      [[0.0, 0.0, 0.008], [0.1, 0.0, 0.008], [0.1, 0.1, 0.008]],
      0.005,
      0.0,
      -0.002,
      [2.0 / 30.0, 1.0 / 30.0, 0.004],
      [0.0, 0.0, 1.0],
    ),
    # Canonical T2 face normal winning (best_kind == 1): a0 < b0 avoids swap,
    # and T1 pokes into horizontal T2.
    (
      "t2_face_normal_penetrating",
      [[0.9, 0.25, 0.5], [1.25, 0.25, -0.02], [1.25, 0.75, 0.5]],
      0.005,
      [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
      0.003,
      0.0,
      -0.028,
      [1.25, 0.25, -0.011],
      [0.0, 0.0, -1.0],
    ),
    # Regime 2 intersecting edge-edge cross axis (best_kind == 2).
    (
      "edge_edge_penetrating",
      [[-1.0, 0.0, 0.01], [1.0, 0.0, 0.01], [0.0, 0.0, -1.0]],
      0.004,
      [[0.0, -1.0, -0.01], [0.0, 1.0, -0.01], [0.0, 0.0, 1.0]],
      0.004,
      0.0,
      -0.028,
      [0.0, 0.0, 0.0],
      [0.0, 0.0, 1.0],
    ),
    # Parallel edge over face (ntie == 2, exercises _clip_seg_tri_prism).
    (
      "parallel_edge_segment_clip",
      [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
      0.005,
      [[-0.2, 0.2, 0.004], [1.2, 0.2, 0.004], [0.2, 0.2, 0.5]],
      0.005,
      0.0,
      -0.006,
      [0.4, 0.2, 0.002],
      [0.0, 0.0, 1.0],
    ),
    # Coplanar intersecting overlap (Regime 2 ntie == 3, exercises _clip_tri_tri_prism).
    (
      "coplanar_intersecting_overlap",
      [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]],
      0.004,
      [[0.05, 0.05, 0.0], [0.15, 0.05, 0.0], [0.05, 0.15, 0.0]],
      0.004,
      0.0,
      -0.008,
      [0.05 + 0.1 / 3.0, 0.05 + 0.1 / 3.0, 0.0],
      [0.0, 0.0, 1.0],
    ),
  )
  def test_triangle_triangle(self, a, r1, b, r2, margin, expected_dist, expected_pos, expected_normal):
    valid, dist, pos, normal = self._run_tri_tri(a, r1, b, r2, margin)
    self.assertTrue(valid)
    np.testing.assert_allclose(dist, expected_dist, atol=1e-5)
    np.testing.assert_allclose(pos, expected_pos, atol=1e-5)
    np.testing.assert_allclose(normal, expected_normal, atol=1e-5)
    self._assert_witness_and_mtv(a, r1, b, r2, dist, pos, normal, tol=1e-4)

    # Bit-exact antisymmetry under T1 <-> T2 swap.
    valid_s, dist_s, pos_s, normal_s = self._run_tri_tri(b, r2, a, r1, margin)
    self.assertTrue(valid_s)
    self.assertEqual(dist, dist_s)
    np.testing.assert_array_equal(pos, pos_s)
    np.testing.assert_array_equal(normal, -normal_s)

  def test_rotated_edge_cases_and_invariants(self):
    """Covers rotated SO(3) poses, misses, near-touch, edgebias, clips, and extreme scales."""
    rot = _rot(0, 37.0) @ _rot(1, 53.0) @ _rot(2, 71.0)
    off = np.array([0.37, -0.61, 1.19])

    def xf(pts, r=rot, o=off):
      return (np.asarray(pts) @ r.T + o).tolist()

    # Miss with margin=0 and hit with margin>0.
    a_sep = xf([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b_sep = xf([[0.25, 0.25, 0.015], [0.25, 0.75, 0.5], [0.75, 0.25, 0.5]])
    v0, d0, _, _ = self._run_tri_tri(a_sep, 0.005, b_sep, 0.005, margin=0.0)
    self.assertTrue(v0)
    self.assertGreaterEqual(d0, 0.0)
    v1, d1, p1, n1 = self._run_tri_tri(a_sep, 0.005, b_sep, 0.005, margin=0.01)
    self.assertTrue(v1)
    np.testing.assert_allclose(d1, 0.005, atol=1e-4)
    self._assert_witness_and_mtv(a_sep, 0.005, b_sep, 0.005, d1, p1, n1)

    # Rotated orthogonal skew edges near z ~ touch (no Regime-2 stale best_gap).
    for z in (2e-7, 9e-7, 1e-6, 1.5e-6, 5e-6):
      a = xf([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, -0.5]])
      b = xf([[0.0, -0.5, z], [0.0, 0.5, z], [0.0, 0.0, 0.5]])
      ok, dist, pos, nrm = self._run_tri_tri(a, 0.005, b, 0.005)
      self.assertTrue(ok)
      np.testing.assert_allclose(dist, z - 0.01, atol=1e-4)
      self.assertGreater(float(np.dot(nrm, rot[:, 2])), 0.999)
      self._assert_witness_and_mtv(a, 0.005, b, 0.005, dist, pos, nrm)

    # Rotated coplanar inner-in-outer and 6-gon Star-of-David overlap.
    outer = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    inner = [[0.2, 0.2, 0.0], [0.3, 0.2, 0.0], [0.2, 0.3, 0.0]]
    inner_cen = np.array([0.7 / 3.0, 0.7 / 3.0, 0.0])
    for i in range(10):
      ri = _rot(0, 29.0 * i + 7.0) @ _rot(1, 47.0 * i + 13.0) @ _rot(2, 83.0 * i + 3.0)
      a, b = xf(outer, ri, off), xf(inner, ri, off)
      ok, dist, pos, nrm = self._run_tri_tri(a, 0.005, b, 0.005)
      self.assertTrue(ok)
      np.testing.assert_allclose(dist, -0.01, atol=1e-4)
      np.testing.assert_allclose(pos, ri @ inner_cen + off, atol=1e-4)

    s3 = np.sqrt(3.0)
    up = [[0.0, 1.0, 0.0], [-0.5 * s3, -0.5, 0.0], [0.5 * s3, -0.5, 0.0]]
    dn = [[0.0, -1.0, 0.0], [0.5 * s3, 0.5, 0.0], [-0.5 * s3, 0.5, 0.0]]
    ok, dist, pos, nrm = self._run_tri_tri(xf(up), 0.005, xf(dn), 0.005)
    self.assertTrue(ok)
    np.testing.assert_allclose(pos, off, atol=1e-4)

    # Edgebias-band tilted incident edge stays inside T1.
    a_eb = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    for dz in (1e-5, 5e-5, 2e-4):
      b_eb = [[-0.5, 0.3, -0.1], [0.3, 0.3, -0.1 + dz], [0.3, 0.3, 1.0]]
      ok, dist, pos, nrm = self._run_tri_tri(a_eb, 0.005, b_eb, 0.005)
      self.assertTrue(ok)
      self.assertGreaterEqual(pos[0], -1e-3)
      self._assert_witness_and_mtv(a_eb, 0.005, b_eb, 0.005, dist, pos, nrm, tol=1e-3)

    # Small-angle skew EE (Binet-Cauchy + r=0 reversed-e2 & disjoint).
    th = 3e-3
    ct, st = np.cos(th), np.sin(th)
    a_sk = xf([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, -0.5]])
    b_sk = xf([[0.1 - 0.5 * ct, -0.5 * st, 1e-5], [0.1 + 0.5 * ct, 0.5 * st, 1e-5], [0.1, 0.0, 0.5]])
    ok, dist, pos, nrm = self._run_tri_tri(a_sk, 0.005, b_sk, 0.005)
    self.assertTrue(ok)
    self.assertGreater(float(np.dot(nrm, rot[:, 2])), 0.999)

    th_r0 = 2e-4
    c0, s0 = np.cos(th_r0), np.sin(th_r0)
    a_r0 = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, -0.5]]
    b_r0_sep = [[0.5 - 0.5 * c0, -0.5 * s0, 1e-5], [0.5 + 0.5 * c0, 0.5 * s0, 1e-5], [0.5, 0.0, 0.5]]
    b_r0_hit = [[0.5 + 0.5 * c0, 0.5 * s0, -1e-5], [0.5 - 0.5 * c0, -0.5 * s0, -1e-5], [0.5, 0.0, 0.5]]
    ok_s, d_s, _, _ = self._run_tri_tri(a_r0, 0.0, b_r0_sep, 0.0)
    self.assertTrue(ok_s)
    self.assertGreaterEqual(d_s, 0.0)
    ok_h, d_h, _, _ = self._run_tri_tri(a_r0, 0.0, b_r0_hit, 0.0)
    self.assertTrue(ok_h)
    self.assertLess(d_h, 0.0)

    # Rotated grazing V-on-E on a 20 m edge at g = 0 stays at midpoint.
    a_gr = xf([[0.0, 0.0, 0.0], [-0.5, -0.5, -1.0], [0.5, -0.5, -1.0]])
    b_gr = xf([[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    ok, dist, pos, nrm = self._run_tri_tri(a_gr, 0.005, b_gr, 0.005)
    self.assertTrue(ok)
    self.assertLess(float(np.linalg.norm(pos - off)), 5e-3)

    # Rotated segment lying on T1's edge + extreme float32 scales (1e-7, 1e7).
    for scale in (1e-7, 1.0, 1e7):
      a_sc = xf(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) * scale, rot, off * scale)
      b_sc = xf(np.array([[0.2, 0.2, 0.004], [0.2, 0.6, 0.5], [0.6, 0.2, 0.5]]) * scale, rot, off * scale)
      ok, dist, _, _ = self._run_tri_tri(a_sc, 0.005 * scale, b_sc, 0.005 * scale)
      self.assertTrue(ok)
      np.testing.assert_allclose(dist, -0.006 * scale, rtol=1e-3, atol=1e-6 * scale)

    a_eo = xf([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b_eo = xf([[-0.2, 0.0, 0.004], [1.2, 0.0, 0.004], [0.5, 0.0, 1.0]])
    ok, dist, pos, _ = self._run_tri_tri(a_eo, 0.005, b_eo, 0.005)
    self.assertTrue(ok)
    np.testing.assert_allclose(pos, rot @ np.array([0.5, 0.0, 0.002]) + off, atol=1e-3)

    # Cyclic needle permutation invariance & NaN fallback.
    needle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1e-3, 0.0]]
    b_nd = [[0.5, 0.0005, 0.004], [0.5, 0.5, 0.5], [0.9, 0.0005, 0.5]]
    ok_ref, d_ref, p_ref, n_ref = self._run_tri_tri(needle, 0.005, b_nd, 0.005)
    self.assertTrue(ok_ref)
    for perm in ((1, 2, 0), (2, 0, 1), (0, 2, 1)):
      ok_p, d_p, p_p, n_p = self._run_tri_tri([needle[k] for k in perm], 0.005, b_nd, 0.005)
      self.assertEqual(ok_p, ok_ref)
      np.testing.assert_allclose(d_p, d_ref, atol=1e-5)
      np.testing.assert_allclose(p_p, p_ref, atol=1e-5)
      np.testing.assert_allclose(n_p, n_ref, atol=1e-5)
    # Needle with n^2/lmax^4 = 1e-6 in (1e-7, 1e-5] (tri_weights collapses to longest edge):
    # verify _tri_closest_with_normal projects interior queries onto the face + edge/vertex.
    h = 1e-3
    q_pts = wp.array(
      [
        wp.vec3(0.2, 0.4 * h, 0.2 * h),  # face interior
        wp.vec3(0.2, 1.5 * h, 0.2 * h),  # outside hypotenuse
        wp.vec3(-0.1, -0.1, 0.2 * h),  # outside vertex 0
      ],
      dtype=wp.vec3,
    )
    pts_out = wp.full(3, wp.vec3(wp.inf), dtype=wp.vec3)
    wp.launch(
      tri_closest_with_normal_kernel,
      dim=3,
      inputs=[q_pts, wp.vec3(0.0, 0.0, 0.0), wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, h, 0.0), wp.vec3(0.0, 0.0, 1.0)],
      outputs=[pts_out],
    )
    pts_np = pts_out.numpy()
    np.testing.assert_allclose(pts_np[0], [0.2, 0.4 * h, 0.0], atol=1e-7)
    np.testing.assert_allclose(pts_np[1], [0.2, 0.8 * h, 0.0], atol=1e-5)
    np.testing.assert_allclose(pts_np[2], [0.0, 0.0, 0.0], atol=1e-7)
    # Separated needle in Regime 1 (bypassing faceSupportWitness into _tri_tri_closest_pair).
    b_nd_sep = [[0.2, 0.4 * h, 0.2 * h], [0.2, 0.4 * h + 0.1, -0.01], [0.3, 0.4 * h + 0.1, -0.01]]
    ok_ns, d_ns, p_ns, n_ns = self._run_tri_tri(needle, 0.1 * h, b_nd_sep, 0.1 * h, margin=0.1 * h)
    self.assertTrue(ok_ns)
    self._assert_witness_and_mtv(needle, 0.1 * h, b_nd_sep, 0.1 * h, d_ns, p_ns, n_ns, tol=1e-5)
    ok_nan, _, _, _ = self._run_tri_tri([[np.nan, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 0.005, b_nd, 0.005)
    self.assertFalse(ok_nan)

  def test_degenerate_triangle(self):
    valid = wp.ones(1, dtype=bool)
    dist = wp.full(1, wp.inf, dtype=float)
    pos = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    normal = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    wp.launch(
      triangle_triangle_kernel,
      dim=1,
      inputs=[
        wp.vec3(0.0, 0.0, 0.0),
        wp.vec3(0.1, 0.0, 0.0),
        wp.vec3(0.05, 0.0, 0.0),
        0.005,
        wp.vec3(0.0, -0.05, 0.004),
        wp.vec3(0.1, -0.05, 0.004),
        wp.vec3(0.05, 0.05, 0.004),
        0.005,
        0.0,
      ],
      outputs=[valid, dist, pos, normal],
    )
    self.assertFalse(valid.numpy()[0])
    np.testing.assert_allclose(dist.numpy()[0], collision_primitive_core.MJ_MAXVAL, atol=1e-6)


if __name__ == "__main__":
  absltest.main()
