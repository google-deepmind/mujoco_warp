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

from typing import Any, Tuple

import warp as wp

from mujoco_warp._src import collision_primitive_core
from mujoco_warp._src import ray
from mujoco_warp._src.collision_core import CollisionContext
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_core import allocate_multiccd_scratch
from mujoco_warp._src.collision_core import contact_margin_gap
from mujoco_warp._src.collision_core import contact_material_params
from mujoco_warp._src.collision_core import epa_horizon_size
from mujoco_warp._src.collision_core import geom_collision_pair_from_types
from mujoco_warp._src.collision_core import make_gjk_geom
from mujoco_warp._src.collision_core import multiccd_scratch_dims
from mujoco_warp._src.collision_core import sap_binary_search
from mujoco_warp._src.collision_core import write_contact
from mujoco_warp._src.collision_gjk import GJKResult
from mujoco_warp._src.collision_gjk import _cap_features
from mujoco_warp._src.collision_gjk import _contact_geometry
from mujoco_warp._src.collision_gjk import _epa_ray_coord
from mujoco_warp._src.collision_gjk import _feature_axes
from mujoco_warp._src.collision_gjk import _feature_projection
from mujoco_warp._src.collision_gjk import _get_face_verts
from mujoco_warp._src.collision_gjk import _gjk_simplex_to_epa
from mujoco_warp._src.collision_gjk import _on_support
from mujoco_warp._src.collision_gjk import _prism_feature
from mujoco_warp._src.collision_gjk import _refine_normal
from mujoco_warp._src.collision_gjk import _simplex_feature
from mujoco_warp._src.collision_gjk import _tri_affine_coord
from mujoco_warp._src.collision_gjk import epa_phase
from mujoco_warp._src.collision_gjk import gjk_phase
from mujoco_warp._src.collision_gjk import multicontact
from mujoco_warp._src.collision_gjk import support
from mujoco_warp._src.collision_primitive import plane_convex
from mujoco_warp._src.math import make_frame
from mujoco_warp._src.math import quat_to_mat
from mujoco_warp._src.math import upper_trid_index
from mujoco_warp._src.types import MJ_MAX_EPAFACES
from mujoco_warp._src.types import MJ_MAXCONPAIR
from mujoco_warp._src.types import MJ_MAXVAL
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import GeomType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.types import mat43
from mujoco_warp._src.types import mat63
from mujoco_warp._src.types import mat83
from mujoco_warp._src.types import vec5
from mujoco_warp._src.types import vec6i
from mujoco_warp._src.types import vec8
from mujoco_warp._src.types import vec12
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

# TODO(team): improve compile time to enable backward pass
wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

vec_maxconpair = wp.types.vector(length=MJ_MAXCONPAIR, dtype=float)
mat_maxconpair = wp.types.matrix(shape=(MJ_MAXCONPAIR, 3), dtype=float)


@wp.func
def _hfield_face_normal(face: wp.mat33) -> wp.vec3:
  """Unit normal of a triangle given by its rows."""
  return wp.normalize(wp.cross(face[1] - face[0], face[2] - face[0]))


@wp.func
def _hfield_top_face(prism: mat63) -> wp.mat33:
  """Top triangle of a prism, ordered so that its normal points up."""
  if wp.cross(prism[4] - prism[3], prism[5] - prism[3])[2] < 0.0:
    return wp.matrix_from_rows(prism[3], prism[5], prism[4])
  return wp.matrix_from_rows(prism[3], prism[4], prism[5])


@wp.func
def _hfield_plane_contacts(
  # In:
  geom: Geom,
  geomtype: int,
  face: wp.mat33,
  cutoff: float,
  tolerance: float,
) -> Tuple[vec8, mat83, wp.vec3]:
  """Reuse the primitive plane contact geometry; the caller bounds the physical surface."""
  normal = _hfield_face_normal(face)
  distances, positions = vec8(MJ_MAXVAL), mat83()
  if geomtype == GeomType.SPHERE:
    distance, point = collision_primitive_core.plane_sphere(normal, face[0], geom.pos, geom.size[0])
    distances[0] = distance
    positions[0] = point
  elif geomtype == GeomType.CAPSULE:
    cap_dist, cap_pos, _frame = collision_primitive_core.plane_capsule(
      normal, face[0], geom.pos, geom.rot[:, 2], geom.size[0], geom.size[1]
    )
    for i in range(2):
      # The opposite cap's spherical support can lie inside the capsule. Retain
      # both endpoints only when their support depths agree within CCD accuracy.
      axial = (1.0 if i == 0 else -1.0) * 2.0 * geom.size[1] * wp.dot(normal, geom.rot[:, 2])
      if axial <= tolerance:
        distances[i] = cap_dist[i]
        positions[i] = cap_pos[i]
  elif geomtype == GeomType.ELLIPSOID:
    distance, point, _normal = collision_primitive_core.plane_ellipsoid(normal, face[0], geom.pos, geom.rot, geom.size)
    distances[0] = distance
    positions[0] = point
  elif geomtype == GeomType.CYLINDER:
    cyl_dist, cyl_pos, _normal = collision_primitive_core.plane_cylinder(
      normal, face[0], geom.pos, geom.rot, geom.size[0], geom.size[1]
    )
    for i in range(4):
      distances[i] = cyl_dist[i]
      positions[i] = cyl_pos[i]
  elif geomtype == GeomType.BOX:
    distances, positions, _normal = collision_primitive_core.plane_box(normal, face[0], geom.pos, geom.rot, geom.size)
  elif geomtype == GeomType.MESH:
    mesh_dist, mesh_pos, _normal = plane_convex(normal, face[0], geom, cutoff)
    for i in range(4):
      distances[i] = mesh_dist[i]
      positions[i] = mesh_pos[i]
  return distances, positions, normal


@wp.func
def _hfield_capsule_feature(
  # In:
  geom: Geom,
  edge_start: wp.vec3,
  edge_end: wp.vec3,
  sign: int,
) -> Tuple[bool, float, wp.vec3, wp.vec3]:
  """Exact capsule contact with a terrain vertex or edge; equal endpoints encode a vertex."""
  # Adjacent triangles name a shared edge in opposite orders. Use one ordering
  # so projecting a cap onto that edge gives the same float32 normal in both.
  reverse = edge_end[0] < edge_start[0] or (
    edge_end[0] == edge_start[0]
    and (edge_end[1] < edge_start[1] or (edge_end[1] == edge_start[1] and edge_end[2] < edge_start[2]))
  )
  start, end = wp.where(reverse, edge_end, edge_start), wp.where(reverse, edge_start, edge_end)
  axis, edge = geom.rot[:, 2], end - start
  if wp.length_sq(edge) == 0.0:
    delta = geom.pos - start
    coordinate = wp.clamp(-wp.dot(delta, axis), -geom.size[1], geom.size[1])
    delta += coordinate * axis
    length = wp.length(delta)
    if length == 0.0:
      return False, MJ_MAXVAL, wp.vec3(), wp.vec3()
    normal = delta / length
    distance = length - geom.size[0]
    return True, distance, start + 0.5 * distance * normal, normal
  cross = wp.cross(axis, edge)
  denominator = wp.length_sq(cross)
  if denominator == 0.0 or geom.size[1] == 0.0:
    return False, MJ_MAXVAL, wp.vec3(), wp.vec3()
  delta = start - geom.pos
  s = wp.dot(wp.cross(delta, edge), cross) / denominator
  t = wp.dot(wp.cross(delta, axis), cross) / denominator
  if s < -geom.size[1] or s > geom.size[1]:
    if sign != 1:
      return False, MJ_MAXVAL, wp.vec3(), wp.vec3()
    cap = -delta + wp.clamp(s, -geom.size[1], geom.size[1]) * axis
    t = wp.dot(cap, edge) / wp.length_sq(edge)
    offset = cap - t * edge
    length = wp.length(offset)
    if t < 0.0 or t > 1.0 or length == 0.0:
      return False, MJ_MAXVAL, wp.vec3(), wp.vec3()
    normal = offset / length
    distance = length - geom.size[0]
    return True, distance, start + t * edge + 0.5 * distance * normal, normal
  if t < 0.0 or t > 1.0:
    return False, MJ_MAXVAL, wp.vec3(), wp.vec3()
  normal = float(sign) * cross / wp.sqrt(denominator)
  distance = wp.dot(geom.pos - start, normal) - geom.size[0]
  position = start + 0.5 * (geom.pos - start + s * axis + t * edge - geom.size[0] * normal)
  return True, distance, position, normal


@wp.func
def _hfield_capsule_surface_overlap(
  # In:
  geom: Geom,
  prism: mat63,
  distance: float,
  position: wp.vec3,
  normal: wp.vec3,
  cutoff: float,
) -> bool:
  """Require actual overlap, including a shaft buried below a terrain ridge."""
  point = position + 0.5 * distance * normal
  a, b, c = prism[3], prism[4], prism[5]
  face_normal = wp.cross(b - a, c - a)
  if face_normal[2] < 0.0:
    face_normal = -face_normal
  if point[2] >= prism[0, 2] and wp.dot(face_normal, point - a) <= 0.0 and _hfield_face_feature(prism, point) != 0:
    return True

  start = geom.pos - geom.size[1] * geom.rot[:, 2]
  end = geom.pos + geom.size[1] * geom.rot[:, 2]
  d0, d1 = wp.dot(face_normal, start - a), wp.dot(face_normal, end - a)
  if ((d0 <= 0.0 and d1 >= 0.0) or (d0 >= 0.0 and d1 <= 0.0)) and d0 != d1:
    intersection = start + (d0 / (d0 - d1)) * (end - start)
    if _hfield_face_feature(prism, intersection) != 0:
      return True
  separation2, _segment_point, _triangle_point, _feature = collision_primitive_core._segment_triangle(start, end, a, b, c)
  radius = geom.size[0] + wp.max(cutoff, 0.0)
  return separation2 <= radius * radius


@wp.func
def _hfield_clipped_capsule(
  # In:
  geom: Geom,
  face: wp.mat33,
  slot: int,
) -> Tuple[bool, float, wp.vec3, wp.vec3]:
  """Lowest capsule surface point whose normal projection lies on a finite face feature."""
  normal = _hfield_face_normal(face)
  if slot >= 3:
    ground = face[slot - 3]
    ray_offset = wp.dot(normal, geom.pos - ground) - geom.size[1] - 2.0 * geom.size[0]
    origin = ground + ray_offset * normal
    distance, _body_normal = ray.ray_capsule(geom.pos, geom.rot, geom.size, origin, normal)
    if distance < 0.0:
      return False, MJ_MAXVAL, wp.vec3(), normal
    distance += ray_offset
    return True, distance, ground + 0.5 * distance * normal, normal

  a, b = face[slot], face[(slot + 1) % 3]
  edge = b - a
  across = wp.normalize(wp.cross(normal, edge))
  axis = geom.rot[:, 2]
  offset = geom.pos - a
  k0, ka = wp.dot(across, offset), wp.dot(across, axis)
  na = wp.dot(normal, axis)
  radius = geom.size[0]
  low, high = -geom.size[1], geom.size[1]
  if ka == 0.0:
    if wp.abs(k0) >= radius:
      return False, MJ_MAXVAL, wp.vec3(), normal
    coordinate = low if na >= 0.0 else high
  else:
    first, second = (-radius - k0) / ka, (radius - k0) / ka
    low = wp.max(low, wp.min(first, second))
    high = wp.min(high, wp.max(first, second))
    if low > high:
      return False, MJ_MAXVAL, wp.vec3(), normal
    target = -radius * na * wp.sign(ka) / wp.sqrt(na * na + ka * ka)
    coordinate = wp.clamp((target - k0) / ka, low, high)
  core = offset + coordinate * axis
  across_distance = wp.dot(across, core)
  radius2 = radius * radius - across_distance * across_distance
  if radius2 <= 0.0:
    return False, MJ_MAXVAL, wp.vec3(), normal
  depth = wp.sqrt(radius2)
  body = a + core - across_distance * across - depth * normal
  distance = wp.dot(normal, core) - depth
  parameter = wp.dot(edge, body - a) / wp.length_sq(edge)
  if parameter < 0.0 or parameter > 1.0:
    return False, MJ_MAXVAL, wp.vec3(), normal
  ground = a + parameter * edge
  return True, distance, 0.5 * (ground + body), normal


@wp.func
def _hfield_contains(
  # Model:
  hfield_data: wp.array[float],
  # In:
  adr: int,
  nrow: int,
  ncol: int,
  size: wp.vec4,
  point: wp.vec3,
) -> bool:
  """Whether a point lies in the finite heightfield solid."""
  if wp.abs(point[0]) > size[0] or wp.abs(point[1]) > size[1] or point[2] < -size[3]:
    return False
  x = (point[0] + size[0]) * (0.5 * float(ncol - 1) / size[0])
  y = (point[1] + size[1]) * (0.5 * float(nrow - 1) / size[1])
  c, r = wp.min(int(wp.floor(x)), ncol - 2), wp.min(int(wp.floor(y)), nrow - 2)
  u, v = x - float(c), y - float(r)
  h00, h10 = hfield_data[adr + r * ncol + c], hfield_data[adr + r * ncol + c + 1]
  h01, h11 = hfield_data[adr + (r + 1) * ncol + c], hfield_data[adr + (r + 1) * ncol + c + 1]
  height = h00 + u * (h10 - h00) + v * (h11 - h10)
  if u < v:
    height = h00 + u * (h11 - h01) + v * (h01 - h00)
  return point[2] <= size[2] * height


@wp.func
def _hfield_edge_vertices(edge: int) -> wp.vec2i:
  """Prism vertices of an edge: 0-2 bottom, 3-5 top, and 6-8 vertical."""
  if edge < 6:
    base = 3 * (edge // 3)
    return wp.vec2i(base + edge % 3, base + (edge + 1) % 3)
  return wp.vec2i(edge - 6, edge - 3)


@wp.func
def _hfield_face_feature(prism: mat63, point: wp.vec3) -> int:
  """Triangle containment using local orientation predicates."""
  a, b, c = wp.vec3d(prism[3]), wp.vec3d(prism[4]), wp.vec3d(prism[5])
  ab, ac = b - a, c - a
  denominator = ab[0] * ac[1] - ab[1] * ac[0]
  ap, bp, cp = a - wp.vec3d(point), b - wp.vec3d(point), c - wp.vec3d(point)
  orientation = wp.sign(denominator)
  u = orientation * (bp[0] * cp[1] - bp[1] * cp[0])
  v = orientation * (cp[0] * ap[1] - cp[1] * ap[0])
  w = orientation * (ap[0] * bp[1] - ap[1] * bp[0])
  if u < wp.float64(0.0) or v < wp.float64(0.0) or w < wp.float64(0.0):
    return 0
  return wp.where(u > wp.float64(0.0), 8, 0) | wp.where(v > wp.float64(0.0), 16, 0) | wp.where(w > wp.float64(0.0), 32, 0)


@wp.func
def _hfield_vertex(hfield_data: wp.array[float], adr: int, nrow: int, ncol: int, size: wp.vec4, index: int) -> wp.vec3:
  row, col = index // ncol, index % ncol
  dx, dy = 2.0 * size[0] / float(ncol - 1), 2.0 * size[1] / float(nrow - 1)
  return wp.vec3(dx * float(col) - size[0], dy * float(row) - size[1], size[2] * hfield_data[adr + index])


@wp.func
def _hfield_uniform(hfield_data: wp.array[float], adr: int, ncol: int, rmin: int, rmax: int, cmin: int, cmax: int) -> bool:
  """Whether every sample in the rows and columns equals the first elevation sample."""
  elevation = hfield_data[adr]
  for row in range(rmin, rmax + 1):
    for col in range(cmin, cmax + 1):
      if hfield_data[adr + row * ncol + col] != elevation:
        return False
  return True


@wp.func
def _hfield_subgrid(
  nrow: int, ncol: int, size: wp.vec4, xmin: float, xmax: float, ymin: float, ymax: float
) -> Tuple[int, int, int, int]:
  """Grid columns and rows spanned by the bounds."""
  x_scale = 0.5 * float(ncol - 1) / size[0]
  y_scale = 0.5 * float(nrow - 1) / size[1]
  cmin = wp.max(0, int(wp.floor((xmin + size[0]) * x_scale)))
  cmax = wp.min(ncol - 1, int(wp.ceil((xmax + size[0]) * x_scale)))
  rmin = wp.max(0, int(wp.floor((ymin + size[1]) * y_scale)))
  rmax = wp.min(nrow - 1, int(wp.ceil((ymax + size[1]) * y_scale)))
  return cmin, cmax, rmin, rmax


@wp.func
def _hfield_next_prism(
  # Model:
  hfield_data: wp.array[float],
  # In:
  adr: int,
  ncol: int,
  size: wp.vec4,
  dx: float,
  dy: float,
  prism: mat63,
  grid: wp.vec3i,
  row: int,
  col: int,
) -> Tuple[mat63, wp.vec3i]:
  """Shift a grid vertex into the triangular prism and its sample indices."""
  shifted = prism
  shifted[0] = prism[1]
  shifted[1] = prism[2]
  shifted[3] = prism[4]
  shifted[4] = prism[5]
  x, y = dx * float(col) - size[0], dy * float(row) - size[1]
  shifted[2] = wp.vec3(x, y, -size[3])
  shifted[5] = wp.vec3(x, y, hfield_data[adr + row * ncol + col] * size[2])
  return shifted, wp.vec3i(grid[1], grid[2], row * ncol + col)


@wp.func
def _hfield_box_surface(geom: Geom, feature: int, normal: wp.vec3) -> Tuple[wp.vec3, wp.mat33]:
  """Outward normal and plane of the single box face shared by the vertex IDs in feature."""
  common = int(63)
  for vertex in range(8):
    if (feature & (1 << vertex)) != 0:
      faces = (1 << (vertex & 1)) | (1 << (2 + ((vertex >> 1) & 1))) | (1 << (4 + ((vertex >> 2) & 1)))
      common &= faces
  if feature == 0 or common == 0 or (common & (common - 1)) != 0:
    return normal, wp.mat33()
  for i in range(6):
    if common == (1 << i):
      axis = i // 2
      direction, tangent = wp.vec3(), wp.vec3()
      direction[axis] = 1.0 if (i & 1) != 0 else -1.0
      tangent[(axis + 1) % 3] = 1.0
      origin = geom.pos + geom.size[axis] * direction
      face = wp.matrix_from_rows(origin, origin + tangent, origin + wp.cross(direction, tangent))
      return direction, face
  return normal, wp.mat33()


@wp.func
def _hfield_plane_intersects(geom: Geom, geomtype: int, face: wp.mat33, cutoff: float) -> bool:
  """A top-plane correction must not create a contact on the opposite side of the solid."""
  normal = _hfield_face_normal(face)
  return wp.dot(support(geom, geomtype, normal).point - face[0], normal) >= -cutoff


@wp.func
def _hfield_shared_tangents(prism: Geom, geom: Geom, geomtype: int, feature: int) -> Tuple[wp.mat33, wp.mat33, int]:
  """Free-coordinate projections of a prism and a support feature, and their shared dimension."""
  projection0, dimension0 = _feature_projection(prism, GeomType.HFIELD.value, 0)
  projection1, dimension1 = _feature_projection(geom, geomtype, feature)
  _axis0, _axis1, dimension = _feature_axes(projection0, dimension0, projection1, dimension1, 0)
  return projection0, projection1, dimension0 + dimension1 - dimension


@wp.func
def _hfield_refine_contact(
  # In:
  geom1: Geom,
  geom2: Geom,
  geomtype2: int,
  points: wp.mat33,
  indices: wp.vec4i,
  dim: int,
  distance: float,
  point1: wp.vec3,
  point2: wp.vec3,
  normal: wp.vec3,
  tolerance: float,
  iterations: int,
) -> Tuple[float, wp.vec3, wp.vec3, wp.vec3]:
  """Resolve a curved witness on its retained feature after GJK/EPA converges in distance."""
  prism = _prism_feature(points)
  feature = wp.vec4i()
  margin = 0.5 * geom2.margin
  position = 0.5 * (point1 + point2 + margin * normal)
  if geomtype2 == GeomType.CYLINDER:
    feature[1] = _simplex_feature(geom2, geomtype2, mat43(), indices, dim)
    feature = _cap_features(
      prism, geom2, GeomType.HFIELD.value, geomtype2, feature, normal, distance + margin, position, tolerance
    )
  projection0, projection1, shared = _hfield_shared_tangents(prism, geom2, geomtype2, feature[1])
  feature[2] = shared
  query0, query1 = prism, geom2
  query0.pos += projection0 @ (position - prism.pos)
  query1.pos += projection1 @ (position - geom2.pos)
  refined = _refine_normal(query0, query1, GeomType.HFIELD.value, geomtype2, feature, normal, iterations)
  dist, p1, p2, refined = _contact_geometry(query0, query1, GeomType.HFIELD.value, geomtype2, feature, refined)
  query = geom2
  query.margin = 0.0
  lower = wp.dot(support(query, geomtype2, -normal).point - support(geom1, GeomType.HFIELD.value, normal).point, normal)
  # Bracket the refined distance by the support plane and GJK/EPA witnesses.
  # Their computed gap can exceed tolerance slightly through float32 rounding.
  if (
    dist >= lower - tolerance
    and dist <= distance + margin + tolerance
    and wp.length(p2 - p1 - dist * refined) <= tolerance
    and _on_support(prism, GeomType.HFIELD.value, p1, refined, tolerance)
    and _on_support(geom2, geomtype2, p2, -refined, tolerance)
    and wp.dot(support(geom1, GeomType.HFIELD.value, refined).point - p1, refined) <= tolerance
  ):
    return dist - margin, p1, p2 - margin * refined, refined
  return distance, point1, point2, normal


@wp.func
def _hfield_ccd(
  # In:
  tolerance: float,
  cutoff: float,
  gjk_iterations: int,
  epa_iterations: int,
  geom1: Geom,
  geom2: Geom,
  geomtype2: int,
  center: wp.vec3,
  vert: wp.array[wp.vec3],
  vert_index: wp.array[int],
  face: wp.array[int],
  face_normal: wp.array[wp.vec3],
  face_dist: wp.array[float],
  horizon: wp.array[int],
  warn_overflow: bool,
  worldid: int,
  # Data out:
  overflow_out: wp.array[int],
) -> Tuple[float, int, wp.vec3, wp.vec3, wp.vec3, int]:
  """Return contact geometry and a bitmask of contributing prism vertices."""
  needs_epa, dist, ncontact, point1, point2, result, geom1, geom2 = gjk_phase(
    tolerance, cutoff, gjk_iterations, geom1, geom2, GeomType.HFIELD.value, geomtype2, center, geom2.pos, True
  )
  if not needs_epa and dist >= cutoff:
    return dist, ncontact, point1, point2, wp.vec3(), 0
  weights = wp.vec3(1.0, 0.0, 0.0)
  vertices = wp.vec3i(-1)
  points = wp.mat33()
  indices = wp.vec4i()
  normal = wp.normalize(result.x2 - result.x1)
  if not needs_epa:
    if result.dim > 0:
      vertices = wp.vec3i(result.simplex_index1[0], result.simplex_index1[1], result.simplex_index1[2])
      for i in range(3):
        points[i] = result.simplex1[i]
        indices[i] = result.simplex_index2[i]
      if result.dim == 2:
        edge = result.simplex[1] - result.simplex[0]
        t = wp.dot(result.x1 - result.x2 - result.simplex[0], edge) / wp.length_sq(edge)
        weights = wp.vec3(1.0 - t, t, 0.0)
      elif result.dim == 3:
        weights = _tri_affine_coord(result.simplex[0], result.simplex[1], result.simplex[2], result.x1 - result.x2)
  else:
    dist, ncontact, point1, point2, closest, witness = epa_phase(
      tolerance,
      epa_iterations,
      result,
      geom1,
      geom2,
      GeomType.HFIELD.value,
      geomtype2,
      vert,
      vert_index,
      face,
      face_normal,
      face_dist,
      horizon,
      warn_overflow,
      True,
      worldid,
      overflow_out,
    )
    if closest >= 0 and witness >= 0:
      face_vertices = _get_face_verts(face[witness])
      vertices = wp.vec3i(vert_index[2 * face_vertices[0]], vert_index[2 * face_vertices[1]], vert_index[2 * face_vertices[2]])
      for i in range(3):
        points[i] = vert[2 * face_vertices[i]]
        indices[i] = vert_index[2 * face_vertices[i] + 1]
      a = vert[2 * face_vertices[0]] - vert[2 * face_vertices[0] + 1]
      b = vert[2 * face_vertices[1]] - vert[2 * face_vertices[1] + 1]
      c = vert[2 * face_vertices[2]] - vert[2 * face_vertices[2] + 1]
      normal = face_normal[closest]
      if closest != witness:
        weights, _hit = _epa_ray_coord(a, b, c, normal)
      else:
        weights = _tri_affine_coord(a, b, c, face_dist[closest] * normal)
  feature = int(0)
  for i in range(3):
    if weights[i] > 0.0 and vertices[i] >= 0:
      feature |= 1 << vertices[i]
  if ncontact > 0 and (geomtype2 == GeomType.ELLIPSOID or geomtype2 == GeomType.CYLINDER):
    selected = wp.mat33()
    selected_indices = wp.vec4i()
    dim = int(0)
    for i in range(3):
      if weights[i] > 0.0 and vertices[i] >= 0:
        selected[dim] = points[i]
        selected_indices[dim] = indices[i]
        dim += 1
    if dim > 0:
      for i in range(dim, 3):
        selected[i] = selected[0]
      dist, point1, point2, normal = _hfield_refine_contact(
        geom1, geom2, geomtype2, selected, selected_indices, dim, dist, point1, point2, normal, tolerance, gjk_iterations
      )
  return dist, ncontact, point1, point2, normal, feature


@wp.func
def _hfield_flat_contact(
  # Model:
  hfield_data: wp.array[float],
  # In:
  adr: int,
  nrow: int,
  ncol: int,
  size: wp.vec4,
  cmin: int,
  cmax: int,
  rmin: int,
  rmax: int,
  geom2: Geom,
  geomtype2: int,
  margin: float,
  gap: float,
  tolerance: float,
  gjk_iterations: int,
  epa_iterations: int,
  epa_vert: wp.array[wp.vec3],
  epa_vert_index: wp.array[int],
  epa_face: wp.array[int],
  epa_face_normal: wp.array[wp.vec3],
  epa_face_dist: wp.array[float],
  epa_horizon: wp.array[int],
  warn_overflow: bool,
  worldid: int,
  # Data out:
  overflow_out: wp.array[int],
) -> Tuple[bool, Geom, float, wp.vec3, wp.vec3, wp.mat33]:
  """Contact with the cuboid solid of a field whose elevation samples are all identical."""
  height = hfield_data[adr] * size[2]
  geom = Geom()
  geom.pos = wp.vec3(0.0, 0.0, 0.5 * (height - size[3]))
  geom.size = wp.vec3(size[0], size[1], 0.5 * (height + size[3]))
  geom.rot = wp.identity(n=3, dtype=float)
  geom.vertnum = 8
  # Scan the whole field only when the subgrid is flat and the cuboid is within reach.
  if not _hfield_uniform(hfield_data, adr, ncol, rmin, rmax, cmin, cmax):
    return False, geom, MJ_MAXVAL, wp.vec3(), wp.vec3(), wp.mat33()
  needs_epa, dist, _ncontact, _x1, _x2, _result, _geom1, _geom2 = gjk_phase(
    tolerance, gap, gjk_iterations, geom, geom2, GeomType.HFIELD.value, geomtype2, geom.pos, geom2.pos, True
  )
  if (not needs_epa and dist >= gap) or not _hfield_uniform(hfield_data, adr, ncol, 0, nrow - 1, 0, ncol - 1):
    return False, geom, MJ_MAXVAL, wp.vec3(), wp.vec3(), wp.mat33()
  dist, ncontact, w1, w2, normal, feature = _hfield_ccd(
    tolerance,
    gap,
    gjk_iterations,
    epa_iterations,
    geom,
    geom2,
    geomtype2,
    geom.pos,
    epa_vert,
    epa_vert_index,
    epa_face,
    epa_face_normal,
    epa_face_dist,
    epa_horizon,
    warn_overflow,
    worldid,
    overflow_out,
  )
  if not (ncontact > 0 and dist < gap):
    return False, geom, MJ_MAXVAL, wp.vec3(), wp.vec3(), wp.mat33()
  normal, face = _hfield_box_surface(geom, feature, normal)
  if wp.length_sq(face[1] - face[0]) > 0.0:
    dist = wp.dot(w2 - w1, normal)
  return True, geom, dist + margin, 0.5 * (w1 + w2 + margin * normal), normal, face


@wp.func
def _hfield_plane(
  # Model:
  hfield_data: wp.array[float],
  # In:
  adr: int,
  nrow: int,
  ncol: int,
  size: wp.vec4,
  lower: wp.vec3,
  upper: wp.vec3,
  geom: Geom,
  geomtype: int,
  cutoff: float,
) -> Tuple[bool, wp.mat33]:
  """Find a planar top patch the geom reaches, or the base a contained geom escapes through."""
  empty = wp.mat33()
  dx, dy = 2.0 * size[0] / float(ncol - 1), 2.0 * size[1] / float(nrow - 1)
  touches_base = lower[2] <= -size[3]
  clearance = wp.where(touches_base, 0.0, wp.max(upper[2] + size[3], 0.0))
  if touches_base or upper[2] + clearance < size[2]:
    # A contained body can escape through the base too. Expanding its bounds by
    # that escape distance proves no top facet or outer wall is closer.
    base_lower = lower - wp.vec3(clearance, clearance, 0.0)
    base_upper = upper + wp.vec3(clearance, clearance, 0.0)
    clear = base_lower[0] > -size[0] and base_lower[1] > -size[1] and base_upper[0] < size[0] and base_upper[1] < size[1]
    if clear:
      c0 = wp.clamp(int(wp.floor((base_lower[0] + size[0]) / dx)), 0, ncol - 2)
      c1 = wp.clamp(int(wp.ceil((base_upper[0] + size[0]) / dx)), 1, ncol - 1)
      r0 = wp.clamp(int(wp.floor((base_lower[1] + size[1]) / dy)), 0, nrow - 2)
      r1 = wp.clamp(int(wp.ceil((base_upper[1] + size[1]) / dy)), 1, nrow - 1)
      for row in range(r0, r1 + 1):
        if not clear:
          break
        for col in range(c0, c1 + 1):
          if upper[2] + clearance >= size[2] * hfield_data[adr + row * ncol + col]:
            clear = False
            break
      if clear:
        return True, wp.matrix_from_rows(
          wp.vec3(-size[0], -size[1], -size[3]),
          wp.vec3(-size[0], size[1], -size[3]),
          wp.vec3(size[0], -size[1], -size[3]),
        )
  if touches_base:
    return False, empty
  c = wp.clamp(int(wp.floor((lower[0] + size[0]) / dx)), 0, ncol - 2)
  r = wp.clamp(int(wp.floor((lower[1] + size[1]) / dy)), 0, nrow - 2)
  x, y = dx * float(c) - size[0], dy * float(r) - size[1]
  a = wp.vec3(x, y, size[2] * hfield_data[adr + r * ncol + c])
  b = wp.vec3(x + dx, y, size[2] * hfield_data[adr + r * ncol + c + 1])
  e = wp.vec3(x, y + dy, size[2] * hfield_data[adr + (r + 1) * ncol + c])
  face = wp.matrix_from_rows(a, b, e)
  normal = _hfield_face_normal(face)
  center, half = 0.5 * (upper + lower), 0.5 * (upper - lower)
  max_distance = wp.abs(wp.dot(normal, center - a)) + wp.dot(wp.abs(normal), half)
  projected_lower = lower - max_distance * wp.abs(normal)
  projected_upper = upper + max_distance * wp.abs(normal)
  if (
    projected_lower[0] <= -size[0]
    or projected_lower[1] <= -size[1]
    or projected_upper[0] >= size[0]
    or projected_upper[1] >= size[1]
  ):
    return False, empty
  cmin = wp.clamp(int(wp.floor((projected_lower[0] + size[0]) / dx)), 0, ncol - 2)
  cmax = wp.clamp(int(wp.ceil((projected_upper[0] + size[0]) / dx)), 1, ncol - 1)
  rmin = wp.clamp(int(wp.floor((projected_lower[1] + size[1]) / dy)), 0, nrow - 2)
  rmax = wp.clamp(int(wp.ceil((projected_upper[1] + size[1]) / dy)), 1, nrow - 1)
  base_height = wp.float64(hfield_data[adr + r * ncol + c])
  column_step = wp.float64(hfield_data[adr + r * ncol + c + 1]) - base_height
  row_step = wp.float64(hfield_data[adr + (r + 1) * ncol + c]) - base_height
  for row in range(rmin, rmax + 1):
    for col in range(cmin, cmax + 1):
      # The height samples define the surface. Test their affine relation in grid
      # coordinates exactly; collision tolerance must not flatten small terrain features.
      expected = base_height + wp.float64(col - c) * column_step + wp.float64(row - r) * row_step
      if wp.float64(hfield_data[adr + row * ncol + col]) != expected:
        return False, empty
  return _hfield_plane_intersects(geom, geomtype, face, cutoff), face


@wp.func
def _hfield_surface(
  # Model:
  hfield_data: wp.array[float],
  # In:
  adr: int,
  nrow: int,
  ncol: int,
  size: wp.vec4,
  prism: mat63,
  grid: wp.vec3i,
  feature: int,
  normal: wp.vec3,
) -> Tuple[bool, wp.vec3, wp.mat33]:
  """Classify the witness by its prism vertex IDs and reject internal features."""
  # Bits 3, 4, and 5 name the top face; its interior needs no neighbor checks.
  if feature == ((1 << 3) | (1 << 4) | (1 << 5)):
    face = _hfield_top_face(prism)
    return True, _hfield_face_normal(face), face
  # Face bits: bottom, top, then the three vertical faces (edges 01, 12, 20).
  common = int(31)
  count = int(0)
  first, second = int(-1), int(-1)
  columns = wp.vec2i(ncol, -1)
  rows = wp.vec2i(nrow, -1)
  for i in range(6):
    if (feature & (1 << i)) == 0:
      continue
    k = i % 3
    face_bits = wp.where(i < 3, 1, 2)
    face_bits |= wp.where(k != 2, 4, 0) | wp.where(k != 0, 8, 0) | wp.where(k != 1, 16, 0)
    common &= face_bits
    if first < 0:
      first = i
    else:
      second = i
    count += 1
    rows = wp.vec2i(wp.min(rows[0], grid[k] // ncol), wp.max(rows[1], grid[k] // ncol))
    columns = wp.vec2i(wp.min(columns[0], grid[k] % ncol), wp.max(columns[1], grid[k] % ncol))
  if feature == 0 or common == 0:
    return False, normal, wp.mat33()

  physical = common & 3
  face = wp.mat33()
  if (physical & 1) != 0:
    face = wp.matrix_from_rows(prism[0], prism[1], prism[2])
    if wp.cross(face[1] - face[0], face[2] - face[0])[2] > 0.0:
      face = wp.matrix_from_rows(prism[0], prism[2], prism[1])
  elif (physical & 2) != 0:
    face = _hfield_top_face(prism)
  boundary_x = columns[0] == columns[1] and (columns[0] == 0 or columns[0] == ncol - 1)
  boundary_y = rows[0] == rows[1] and (rows[0] == 0 or rows[0] == nrow - 1)
  # A wall incident to a grid vertex may belong to a neighboring prism.
  for side in range(2):
    boundary = boundary_x if side == 0 else boundary_y
    if not boundary:
      continue
    if physical == 0:
      origin = prism[first]
      outside = wp.vec3(wp.where(columns[0] == 0, -1.0, 1.0), 0.0, 0.0)
      tangent = wp.vec3(0.0, 1.0, 0.0)
      if side == 1:
        outside = wp.vec3(0.0, wp.where(rows[0] == 0, -1.0, 1.0), 0.0)
        tangent = wp.vec3(1.0, 0.0, 0.0)
      face = wp.matrix_from_rows(origin, origin + tangent, origin + wp.cross(outside, tangent))
    physical |= 4 << side
  if physical == 0:
    return False, normal, wp.mat33()
  face_normal = _hfield_face_normal(face)
  if (common & (common - 1)) == 0:
    return True, face_normal, face

  planar = (physical & (physical - 1)) == 0
  anchor = wp.vec3d(prism[first])
  direction = wp.vec3d(normal)
  edge_vector = wp.vec3d()
  if count == 2:
    edge_vector = wp.vec3d(prism[second]) - anchor
  # Visit each neighboring vertex once, in the prism traversal order. An edge's
  # incident triangles use the neighbors shared by both endpoints.
  sample = grid[first % 3]
  other = grid[second % 3] if count == 2 else sample
  row, col = sample // ncol, sample % ncol
  row_offset, col_offset = vec6i(-1, -1, 0, 0, 1, 1), vec6i(-1, 0, -1, 1, 0, 1)
  for i in range(6):
    r, c = row + row_offset[i], col + col_offset[i]
    if r < 0 or r >= nrow or c < 0 or c >= ncol:
      continue
    index = r * ncol + c
    if index == grid[0] or index == grid[1] or index == grid[2]:
      continue
    if other != sample:
      dr, dc = r - other // ncol, c - other % ncol
      if wp.abs(dr) > 1 or wp.abs(dc) > 1 or not (dr == 0 or dc == 0 or dr == dc):
        continue
    vertex = wp.vec3d(_hfield_vertex(hfield_data, adr, nrow, ncol, size, index))
    if (common & 2) != 0:
      plane_cross = wp.cross(wp.vec3d(prism[4]) - wp.vec3d(prism[3]), wp.vec3d(prism[5]) - wp.vec3d(prism[3]))
      planar = planar and wp.dot(plane_cross, vertex - wp.vec3d(prism[3])) == wp.float64(0.0)
    for end in range(2):
      point = vertex
      if end == 1:
        point[2] = -wp.float64(size[3])
      delta = point - anchor
      if count == 2:
        delta -= edge_vector * (wp.dot(delta, edge_vector) / wp.dot(edge_vector, edge_vector))
      if wp.dot(direction, delta) > wp.float64(0.0):
        return False, normal, wp.mat33()
  if planar:
    return True, face_normal, face
  return True, normal, wp.mat33()


@wp.func
def _hfield_edge_surface(
  # Model:
  hfield_data: wp.array[float],
  # In:
  adr: int,
  nrow: int,
  ncol: int,
  size: wp.vec4,
  prism: mat63,
  grid: wp.vec3i,
  edge: int,
  normal: wp.vec3,
) -> bool:
  """Reject inward edge normals and coplanar seams."""
  vertices = _hfield_edge_vertices(edge)
  anchor = wp.vec3d(prism[vertices[0]])
  direction = wp.vec3d(prism[vertices[1]]) - anchor
  for i in range(6):
    if i == vertices[0] or i == vertices[1]:
      continue
    delta = wp.vec3d(prism[i]) - anchor
    delta -= direction * (wp.dot(delta, direction) / wp.dot(direction, direction))
    if wp.dot(wp.vec3d(normal), delta) > wp.float64(0.0):
      return False
  feature = (1 << vertices[0]) | (1 << vertices[1])
  exterior, _normal, face = _hfield_surface(hfield_data, adr, nrow, ncol, size, prism, grid, feature, normal)
  return exterior and wp.length_sq(face[1] - face[0]) == 0.0


@wp.func
def _hfield_capsule_face(
  # Model:
  hfield_data: wp.array[float],
  # In:
  adr: int,
  nrow: int,
  ncol: int,
  size: wp.vec4,
  geom: Geom,
  prism: mat63,
  grid: wp.vec3i,
  cutoff: float,
  tolerance: float,
) -> Tuple[int, vec8, mat83, wp.vec3]:
  """Exact face contacts when an endpoint ball reaches the finite triangle."""
  distances, positions, normal = _hfield_plane_contacts(
    geom, GeomType.CAPSULE.value, _hfield_top_face(prism), cutoff, tolerance
  )
  mask = int(0)
  for slot in range(2):
    # In this interval, the projected point lies in the endpoint ball (or in
    # its margin). This proves overlap without a convex collision search.
    if distances[slot] < -2.0 * geom.size[0] or distances[slot] >= cutoff:
      continue
    point = positions[slot] - 0.5 * distances[slot] * normal
    feature = _hfield_face_feature(prism, point)
    if feature == 0:
      continue
    exterior, _normal, _face = _hfield_surface(hfield_data, adr, nrow, ncol, size, prism, grid, feature, normal)
    if exterior:
      mask |= 1 << slot
  return mask, distances, positions, normal


@wp.func
def _hfield_match_capsule(
  # Model:
  hfield_data: wp.array[float],
  # In:
  adr: int,
  nrow: int,
  ncol: int,
  size: wp.vec4,
  geom: Geom,
  prism: mat63,
  grid: wp.vec3i,
  feature: int,
  distance: float,
  position: wp.vec3,
  normal: wp.vec3,
  tolerance: float,
) -> Tuple[bool, float, wp.vec3, wp.vec3, wp.mat33, int]:
  """Refine a capsule's sampled contact on a physical terrain edge or vertex."""
  if feature == 0:
    return False, distance, position, normal, wp.mat33(), 0
  radius = geom.size[0] + geom.size[1]
  for edge in range(9):
    vertices = _hfield_edge_vertices(edge)
    if (feature & ((1 << vertices[0]) | (1 << vertices[1]))) == 0:
      continue
    for side in range(2):
      sign = 1 if side == 0 else -1
      hit, candidate_dist, candidate_pos, candidate_normal = _hfield_capsule_feature(
        geom, prism[vertices[0]], prism[vertices[1]], sign
      )
      if hit:
        delta = candidate_dist - distance
        error = delta * delta + wp.length_sq(candidate_pos - position)
        error += radius * radius * wp.length_sq(candidate_normal - normal)
        # EPA bounds distance error, not normal error. When its support IDs name
        # this edge, use the exact common normal once the signed depths agree.
        edge_feature = feature == ((1 << vertices[0]) | (1 << vertices[1]))
        exact_edge = edge_feature and wp.abs(delta) <= tolerance and wp.dot(candidate_normal, normal) > 0.0
        if exact_edge or error <= tolerance * tolerance:
          if _hfield_edge_surface(hfield_data, adr, nrow, ncol, size, prism, grid, edge, candidate_normal):
            geometry = wp.matrix_from_rows(prism[vertices[0]], prism[vertices[1]], wp.vec3())
            return True, candidate_dist, candidate_pos, candidate_normal, geometry, sign
  # A triangle can touch a physical edge only at a vertex, while the edge itself
  # belongs to neighboring triangles. Match that continuation in geometric units.
  ground = position - 0.5 * distance * normal
  for vertex in range(6):
    if (feature & (1 << vertex)) == 0 or wp.length_sq(ground - prism[vertex]) > tolerance * tolerance:
      continue
    sample = grid[vertex % 3]
    row, col = sample // ncol, sample % ncol
    for r in range(wp.max(0, row - 1), wp.min(nrow - 2, row) + 1):
      for c in range(wp.max(0, col - 1), wp.min(ncol - 2, col) + 1):
        for half in range(2):
          indices = wp.vec3i(r * ncol + c, r * ncol + c + 1, (r + 1) * ncol + c + 1)
          if half == 1:
            indices = wp.vec3i(r * ncol + c, (r + 1) * ncol + c + 1, (r + 1) * ncol + c)
          local = int(-1)
          neighbor = mat63()
          for j in range(3):
            point = _hfield_vertex(hfield_data, adr, nrow, ncol, size, indices[j])
            neighbor[j] = wp.vec3(point[0], point[1], -size[3])
            neighbor[j + 3] = point
            if indices[j] == sample:
              local = j + wp.where(vertex >= 3, 3, 0)
          if local < 0:
            continue
          for edge in range(9):
            ends = _hfield_edge_vertices(edge)
            if ends[0] != local and ends[1] != local:
              continue
            direction = neighbor[ends[1]] - neighbor[ends[0]]
            projection = wp.dot(normal, direction)
            if radius * radius * projection * projection > tolerance * tolerance * wp.length_sq(direction):
              continue
            for side in range(2):
              sign = 1 if side == 0 else -1
              hit, candidate_dist, candidate_pos, candidate_normal = _hfield_capsule_feature(
                geom, neighbor[ends[0]], neighbor[ends[1]], sign
              )
              if hit:
                delta = candidate_dist - distance
                error = delta * delta + wp.length_sq(candidate_pos - position)
                error += radius * radius * wp.length_sq(candidate_normal - normal)
                if error <= tolerance * tolerance:
                  if _hfield_edge_surface(hfield_data, adr, nrow, ncol, size, neighbor, indices, edge, candidate_normal):
                    geometry = wp.matrix_from_rows(neighbor[ends[0]], neighbor[ends[1]], wp.vec3())
                    return True, candidate_dist, candidate_pos, candidate_normal, geometry, sign
  if (feature & (feature - 1)) == 0:
    for vertex in range(6):
      if feature != (1 << vertex):
        continue
      point = prism[vertex]
      hit, candidate_dist, candidate_pos, candidate_normal = _hfield_capsule_feature(geom, point, point, 1)
      if hit and wp.abs(candidate_dist - distance) <= tolerance and wp.dot(candidate_normal, normal) > 0.0:
        exterior, _normal, _face = _hfield_surface(hfield_data, adr, nrow, ncol, size, prism, grid, feature, candidate_normal)
        if exterior:
          return True, candidate_dist, candidate_pos, candidate_normal, wp.matrix_from_rows(point, point, wp.vec3()), 1
  return False, distance, position, normal, wp.mat33(), 0


# Sources of a prism's candidate contacts, each indexed by slot: primitive plane contacts
# with the top face; capsule contacts with top edge 3 + slot // 2 on side 1 - 2 * (slot % 2);
# provisional clipped capsule faces; and the prism's own GJK/EPA contact.
_HFIELD_FACE = wp.constant(0)
_HFIELD_EDGE = wp.constant(1)
_HFIELD_CLIP = wp.constant(2)
_HFIELD_PRISM = wp.constant(3)


@wp.struct
class _HfieldContacts:
  source: int
  mask: int
  dist: vec8
  pos: mat83
  normal: mat83
  center: wp.vec3  # GJK/EPA search center
  surface: wp.mat33  # top face, or the physical face of a prism contact
  capsule: wp.mat33  # capsule edge or vertex matched by a prism contact
  sign: int  # its capsule side, or 0


@wp.func
def _hfield_prism_contacts(
  # Model:
  hfield_data: wp.array[float],
  # In:
  adr: int,
  nrow: int,
  ncol: int,
  size: wp.vec4,
  geom1: Geom,
  geom2: Geom,
  geomtype2: int,
  prism: mat63,
  grid: wp.vec3i,
  zmin: float,
  margin: float,
  gap: float,
  tolerance: float,
  gjk_iterations: int,
  epa_iterations: int,
  clip: bool,
  epa_vert: wp.array[wp.vec3],
  epa_vert_index: wp.array[int],
  epa_face: wp.array[int],
  epa_face_normal: wp.array[wp.vec3],
  epa_face_dist: wp.array[float],
  epa_horizon: wp.array[int],
  warn_overflow: bool,
  worldid: int,
  # Data out:
  overflow_out: wp.array[int],
) -> _HfieldContacts:
  """Candidate contacts of one prism; clip allows provisional clipped capsule faces."""
  contacts = _HfieldContacts()
  # prism height test
  if prism[3, 2] < zmin and prism[4, 2] < zmin and prism[5, 2] < zmin:
    return contacts

  cutoff = margin + gap
  top = _hfield_top_face(prism)
  contacts.surface = top
  if geomtype2 == GeomType.CAPSULE:
    early_mask, early_dist, early_pos, early_normal = _hfield_capsule_face(
      hfield_data, adr, nrow, ncol, size, geom2, prism, grid, cutoff, tolerance
    )
    if early_mask != 0:
      contacts.mask = early_mask
      contacts.dist = early_dist
      contacts.pos = early_pos
      for slot in range(8):
        contacts.normal[slot] = early_normal
      return contacts

  geom1.polyvert = prism
  # prism center
  center = geom1.pos + geom1.rot @ (prism[0] + prism[1] + prism[2] + prism[3] + prism[4] + prism[5]) * wp.static(1.0 / 6.0)
  contacts.center = center
  dist, ncontact, w1, w2, normal, feature = _hfield_ccd(
    tolerance,
    gap,
    gjk_iterations,
    epa_iterations,
    geom1,
    geom2,
    geomtype2,
    center,
    epa_vert,
    epa_vert_index,
    epa_face,
    epa_face_normal,
    epa_face_dist,
    epa_horizon,
    warn_overflow,
    worldid,
    overflow_out,
  )
  if ncontact > 0 and dist >= gap:
    return contacts
  valid = ncontact > 0 and dist < gap
  surface = wp.mat33()
  if valid:
    valid, normal, surface = _hfield_surface(hfield_data, adr, nrow, ncol, size, prism, grid, feature, normal)
  if not valid or (geomtype2 == GeomType.BOX and normal[2] > 0.0 and wp.length_sq(surface[1] - surface[0]) > 0.0):
    # The nearest prism exit can be an internal wall during deep overlap.
    # Reuse the plane manifold for that case and box top-face contacts;
    # changing EPA's normal alone can move box witnesses off the surface.
    if _hfield_plane_intersects(geom2, geomtype2, top, gap):
      face_dist, face_pos, face_normal = _hfield_plane_contacts(geom2, geomtype2, top, cutoff, tolerance)
      for slot in range(8):
        if face_dist[slot] >= cutoff:
          continue
        ground_point = face_pos[slot] - 0.5 * face_dist[slot] * face_normal
        face_feature = _hfield_face_feature(prism, ground_point)
        if face_feature == 0:
          continue
        valid_face, _normal, _face = _hfield_surface(hfield_data, adr, nrow, ncol, size, prism, grid, face_feature, face_normal)
        if valid_face:
          contacts.mask |= 1 << slot
          contacts.dist[slot] = face_dist[slot]
          contacts.pos[slot] = face_pos[slot]
          contacts.normal[slot] = face_normal
      if contacts.mask != 0:
        return contacts
    if geomtype2 == GeomType.CAPSULE:
      contacts.source = _HFIELD_EDGE
      for edge in range(3, 6):
        vertices = _hfield_edge_vertices(edge)
        for side in range(2):
          sign = 1 - 2 * side
          hit, edge_dist, edge_pos, edge_normal = _hfield_capsule_feature(geom2, prism[vertices[0]], prism[vertices[1]], sign)
          if (
            not hit
            or edge_dist >= cutoff
            or not _hfield_edge_surface(hfield_data, adr, nrow, ncol, size, prism, grid, edge, edge_normal)
            or not _hfield_capsule_surface_overlap(geom2, prism, edge_dist, edge_pos, edge_normal, cutoff)
          ):
            continue
          slot = 2 * (edge - 3) + side
          contacts.mask |= 1 << slot
          contacts.dist[slot] = edge_dist
          contacts.pos[slot] = edge_pos
          contacts.normal[slot] = edge_normal
      if contacts.mask != 0 or not (clip and ncontact > 0):
        return contacts
      contacts.source = _HFIELD_CLIP
      for slot in range(6):
        hit, clip_dist, clip_pos, clip_normal = _hfield_clipped_capsule(geom2, top, slot)
        if not hit or clip_dist >= cutoff:
          continue
        if not _hfield_contains(hfield_data, adr, nrow, ncol, size, clip_pos + 0.5 * clip_dist * clip_normal):
          continue
        contacts.mask |= 1 << slot
        contacts.dist[slot] = clip_dist
        contacts.pos[slot] = clip_pos
        contacts.normal[slot] = clip_normal
      return contacts
    if not valid:
      return contacts

  if wp.length_sq(surface[1] - surface[0]) > 0.0:
    dist = wp.dot(w2 - w1, normal)
  # Return surface distance, as in mjc_penetration.
  dist += margin
  if dist >= cutoff:
    return contacts

  # Undo the contact-position shift from inflating only geom2.
  pos = 0.5 * (w1 + w2 + margin * normal)
  if geomtype2 == GeomType.CAPSULE and wp.length_sq(surface[1] - surface[0]) == 0.0:
    _hit, dist, pos, normal, capsule, sign = _hfield_match_capsule(
      hfield_data, adr, nrow, ncol, size, geom2, prism, grid, feature, dist, pos, normal, tolerance
    )
    contacts.capsule = capsule
    contacts.sign = sign
  contacts.source = _HFIELD_PRISM
  contacts.mask = 1
  contacts.dist[0] = dist
  contacts.pos[0] = pos
  contacts.normal[0] = normal
  contacts.surface = surface
  return contacts


@wp.func
def _hfield_contact_indices(
  # In:
  count: int,
  distances: Any,
  positions: Any,
  normals: Any,
  radius: float,
  tolerance: float,
) -> wp.vec4i:
  """Reduce a contact line to its endpoints, or keep the deepest contact and spread the rest."""
  selected = wp.vec4i(-1)
  deepest = float(MJ_MAXVAL)
  for i in range(count):
    if distances[i] < deepest:
      deepest = distances[i]
      selected[0] = i

  # Both terms have length squared units. Distinct normals at the same position can
  # constrain different motion and must survive positional deduplication.
  radius2 = radius * radius
  for k in range(1, 4):
    best = tolerance * tolerance
    for i in range(count):
      if distances[i] == MJ_MAXVAL:
        continue
      nearest = float(MJ_MAXVAL)
      for j in range(k):
        index = selected[j]
        if index >= 0:
          delta = positions[i] - positions[index]
          normal_delta = normals[i] - normals[index]
          nearest = wp.min(nearest, wp.length_sq(delta) + radius2 * wp.length_sq(normal_delta))
      if nearest > best:
        selected[k] = i
        best = nearest
    if selected[k] < 0:
      break
    if k == 1:
      # A line contact needs its two extremes, independently of the number of prisms
      # along it. Include separation in the test so a deeper interior contact survives.
      first, second = selected[0], selected[1]
      line_pos = positions[second] - positions[first]
      line_normal = normals[second] - normals[first]
      line_dist = distances[second] - distances[first]
      length2 = wp.length_sq(line_pos) + radius2 * wp.length_sq(line_normal) + line_dist * line_dist
      lower, upper = float(0.0), float(0.0)
      low, high = int(first), int(first)
      collinear = bool(True)
      for i in range(count):
        if distances[i] == MJ_MAXVAL:
          continue
        dp, dn, dd = positions[i] - positions[first], normals[i] - normals[first], distances[i] - distances[first]
        t = (wp.dot(dp, line_pos) + radius2 * wp.dot(dn, line_normal) + dd * line_dist) / length2
        residual_dist = dd - t * line_dist
        residual = wp.length_sq(dp - t * line_pos) + radius2 * wp.length_sq(dn - t * line_normal)
        if residual + residual_dist * residual_dist > tolerance * tolerance:
          collinear = False
          break
        if t < lower:
          lower, low = t, i
        if t > upper:
          upper, high = t, i
      if collinear:
        return wp.vec4i(low, high, -1, -1)
  return selected


@wp.func
def _hfield_filter(
  # Model:
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  geom_rbound: wp.array2d[float],
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  mesh_graphadr: wp.array[int],
  mesh_hullvertadr: wp.array[int],
  mesh_extrema: wp.array2d[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_graph: wp.array[int],
  mesh_hullblk: wp.array[wp.vec2i],
  mesh_hulledge_vert: wp.array[vec12],
  mesh_hulledge_id: wp.array[wp.vec4i],
  mesh_polynum: wp.array[int],
  mesh_polyadr: wp.array[int],
  mesh_polyvertadr: wp.array[int],
  mesh_polyvertnum: wp.array[int],
  mesh_polyvert: wp.array[int],
  mesh_polymapadr: wp.array[int],
  mesh_polymapnum: wp.array[int],
  mesh_polymap: wp.array[int],
  hfield_size: wp.array[wp.vec4],
  mesh_graphvert: wp.array[wp.vec3],
  # Data in:
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  # In:
  geomtype2: int,
  worldid: int,
  g1: int,
  g2: int,
  margin: float,
) -> Tuple[bool, float, float, float, float, float, float]:
  """Filter for height field collisions.

  See MuJoCo mjc_ConvexHField.
  """
  # height field info
  dataid_setid = worldid % geom_dataid.shape[0]
  hfdataid = geom_dataid[dataid_setid, g1]
  size1 = hfield_size[hfdataid]

  # geom info
  rbound_id = worldid % geom_rbound.shape[0]

  pos1 = geom_xpos_in[worldid, g1]
  mat1 = quat_to_mat(geom_xquat_in[worldid, g1])
  mat1T = wp.transpose(mat1)
  pos2 = geom_xpos_in[worldid, g2]
  pos = mat1T @ (pos2 - pos1)
  r2 = geom_rbound[rbound_id, g2]

  # box-sphere test: horizontal plane
  for i in range(2):
    if (size1[i] < pos[i] - r2 - margin) or (-size1[i] > pos[i] + r2 + margin):
      return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL

  # box-sphere test: vertical direction
  if size1[2] < pos[2] - r2 - margin:  # up
    return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL

  if -size1[3] > pos[2] + r2 + margin:  # down
    return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL

  # create geom in height field frame for support function queries
  geom2 = make_gjk_geom(
    geom_dataid,
    geom_size,
    mesh_vertadr,
    mesh_vertnum,
    mesh_graphadr,
    mesh_hullvertadr,
    mesh_extrema,
    mesh_vert,
    mesh_graph,
    mesh_hullblk,
    mesh_hulledge_vert,
    mesh_hulledge_id,
    mesh_polynum,
    mesh_polyadr,
    mesh_polyvertadr,
    mesh_polyvertnum,
    mesh_polyvert,
    mesh_polymapadr,
    mesh_polymapnum,
    mesh_polymap,
    mesh_graphvert,
    geom_xpos_in,
    geom_xquat_in,
    geomtype2,
    g2,
    worldid,
  )
  geom2.pos = pos
  geom2.rot = mat1T @ geom2.rot

  # use support functions for tight AABB bounds
  xmax = support(geom2, geomtype2, wp.vec3(1.0, 0.0, 0.0)).point[0]
  xmin = support(geom2, geomtype2, wp.vec3(-1.0, 0.0, 0.0)).point[0]
  ymax = support(geom2, geomtype2, wp.vec3(0.0, 1.0, 0.0)).point[1]
  ymin = support(geom2, geomtype2, wp.vec3(0.0, -1.0, 0.0)).point[1]
  zmax = support(geom2, geomtype2, wp.vec3(0.0, 0.0, 1.0)).point[2]
  zmin = support(geom2, geomtype2, wp.vec3(0.0, 0.0, -1.0)).point[2]

  xmin -= margin
  xmax += margin
  ymin -= margin
  ymax += margin
  zmin -= margin
  zmax += margin

  # box-box test
  if (
    (xmin > size1[0])
    or (xmax < -size1[0])
    or (ymin > size1[1])
    or (ymax < -size1[1])
    or (zmin > size1[2])
    or (zmax < -size1[3])
  ):
    return True, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL

  return False, xmin, xmax, ymin, ymax, zmin, zmax


@cache_kernel
def _hfield_pair_buckets(geomtype1: int, geomtype2: int):
  """Group surviving heightfield candidates by the second geom."""

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_extrema: wp.array2d[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    hfield_size: wp.array[wp.vec4],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    mesh_graphvert: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    ncollision_in: wp.array[int],
    # In:
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    # Out:
    count_out: wp.array[int],
    slot_out: wp.array[wp.vec2i],
  ):
    cid = wp.tid()
    if cid >= ncollision_in[0]:
      return
    slot_out[cid] = wp.vec2i(-1)
    geoms = collision_pair_in[cid]
    g1, g2 = geoms[0], geoms[1]
    if geom_type[g1] != wp.static(geomtype1) or geom_type[g2] != wp.static(geomtype2):
      return
    worldid = collision_worldid_in[cid]
    margin, gap = contact_margin_gap(geom_margin, geom_gap, pair_margin, pair_gap, geoms, collision_pairid_in[cid][0], worldid)
    reject, _xmin, _xmax, _ymin, _ymax, _zmin, _zmax = _hfield_filter(
      geom_dataid,
      geom_size,
      geom_rbound,
      mesh_vertadr,
      mesh_vertnum,
      mesh_graphadr,
      mesh_hullvertadr,
      mesh_extrema,
      mesh_vert,
      mesh_graph,
      mesh_hullblk,
      mesh_hulledge_vert,
      mesh_hulledge_id,
      mesh_polynum,
      mesh_polyadr,
      mesh_polyvertadr,
      mesh_polyvertnum,
      mesh_polyvert,
      mesh_polymapadr,
      mesh_polymapnum,
      mesh_polymap,
      hfield_size,
      mesh_graphvert,
      geom_xpos_in,
      geom_xquat_in,
      wp.static(geomtype2),
      worldid,
      g1,
      g2,
      margin + gap,
    )
    if not reject:
      bucket = g2
      slot = wp.atomic_add(count_out, bucket, 1)  # kernel_analyzer: ignore[atomic]
      slot_out[cid] = wp.vec2i(bucket, slot)

  return kernel


@wp.kernel(enable_backward=False)
def _hfield_pair_offsets(
  # In:
  count_in: wp.array[int],
  # Out:
  offset_out: wp.array[int],
  total_out: wp.array[int],
):
  # The number of buckets depends on the model, not the world batch size.
  offset = int(0)
  for bucket in range(count_in.shape[0]):
    offset_out[bucket] = offset
    offset += count_in[bucket]
  total_out[0] = offset


@wp.kernel(enable_backward=False)
def _hfield_pair_group(
  # Data in:
  ncollision_in: wp.array[int],
  # In:
  slot_in: wp.array[wp.vec2i],
  offset_in: wp.array[int],
  # Out:
  pair_out: wp.array[int],
):
  cid = wp.tid()
  if cid >= ncollision_in[0]:
    return
  slot = slot_in[cid]
  if slot[0] >= 0:
    pair_out[offset_in[slot[0]] + slot[1]] = cid


@cache_kernel
def ccd_hfield_kernel_builder(
  geomtype1: int,
  geomtype2: int,
  gjk_iterations: int,
  epa_iterations: int,
  geomgeomid: int,
  warn_overflow: int,
):
  """Kernel builder for heightfield CCD collisions (no multiccd args)."""

  # Initialize contact buffers only for surviving pairs, as in the convex path.
  @wp.func
  def eval_hfield_write_contact(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    opt_fricmix: int,
    opt_solmix: int,
    geom_condim: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_size: wp.array2d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_friction: wp.array2d[wp.vec3],
    geom_adhesion: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_extrema: wp.array2d[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    hfield_size: wp.array[wp.vec4],
    hfield_nrow: wp.array[int],
    hfield_ncol: wp.array[int],
    hfield_adr: wp.array[int],
    hfield_data: wp.array[float],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    mesh_graphvert: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    naconmax_in: int,
    naccdmax_in: int,
    # In:
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_face_normal_in: wp.array2d[wp.vec3],
    epa_face_dist_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    nccd_in: wp.array[int],
    geoms: wp.vec2i,
    collision_pairid: wp.vec2i,
    worldid: int,
    margin: float,
    gap: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    zmin: float,
    zmax: float,
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    contact_adhesion_out: wp.array[float],
    nacon_out: wp.array[int],
    # Data out:
    overflow_out: wp.array[int],
  ):
    g1, g2 = geoms[0], geoms[1]
    tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
    condim, friction, solref, solreffriction, solimp, adhesion = contact_material_params(
      opt_fricmix,
      opt_solmix,
      geom_condim,
      geom_priority,
      geom_solref,
      geom_solimp,
      geom_friction,
      geom_adhesion,
      pair_dim,
      pair_solref,
      pair_solreffriction,
      pair_solimp,
      pair_adhesion,
      pair_friction,
      geoms,
      collision_pairid[0],
      worldid,
    )

    geom1, geom2 = geom_collision_pair_from_types(
      geom_dataid,
      geom_size,
      mesh_vertadr,
      mesh_vertnum,
      mesh_graphadr,
      mesh_hullvertadr,
      mesh_extrema,
      mesh_vert,
      mesh_graph,
      mesh_hullblk,
      mesh_hulledge_vert,
      mesh_hulledge_id,
      mesh_polynum,
      mesh_polyadr,
      mesh_polynormal,
      mesh_polyvertadr,
      mesh_polyvertnum,
      mesh_polyvert,
      mesh_polymapadr,
      mesh_polymapnum,
      mesh_polymap,
      mesh_graphvert,
      geom_xpos_in,
      geom_xquat_in,
      wp.static(geomtype1),
      wp.static(geomtype2),
      geoms,
      worldid,
    )

    # transform geom2 into heightfield frame
    hf_pos = geom_xpos_in[worldid, g1]
    hf_mat = quat_to_mat(geom_xquat_in[worldid, g1])
    hf_matT = wp.transpose(hf_mat)

    geom2.pos = hf_matT @ (geom2.pos - hf_pos)
    geom2.rot = hf_matT @ geom2.rot

    # geom1 has identity pose
    geom1.pos = wp.vec3(0.0, 0.0, 0.0)
    geom1.rot = wp.identity(n=3, dtype=float)

    # see MuJoCo mjc_ConvexHField
    geom1_dataid = geom_dataid[worldid % geom_dataid.shape[0], g1]

    # height field subgrid
    nrow = hfield_nrow[geom1_dataid]
    ncol = hfield_ncol[geom1_dataid]
    size = hfield_size[geom1_dataid]

    planar, plane_face = _hfield_plane(
      hfield_data,
      hfield_adr[geom1_dataid],
      nrow,
      ncol,
      size,
      wp.vec3(xmin, ymin, zmin),
      wp.vec3(xmax, ymax, zmax),
      geom2,
      geomtype2,
      margin + gap,
    )
    if planar:
      patch_dist, patch_pos, patch_normal = _hfield_plane_contacts(geom2, geomtype2, plane_face, margin + gap, tolerance)
      for slot in range(8):
        if patch_dist[slot] >= margin + gap:
          patch_dist[slot] = MJ_MAXVAL
      patch_normals = wp.matrix_from_rows(
        patch_normal, patch_normal, patch_normal, patch_normal, patch_normal, patch_normal, patch_normal, patch_normal
      )
      radius = geom_rbound[worldid % geom_rbound.shape[0], g2]
      selected_patch = _hfield_contact_indices(8, patch_dist, patch_pos, patch_normals, radius, tolerance)
      for k in range(4):
        slot = selected_patch[k]
        if slot < 0:
          break
        write_contact(
          naconmax_in,
          slot,
          patch_dist[slot],
          hf_mat @ patch_pos[slot] + hf_pos,
          make_frame(hf_mat @ patch_normal),
          margin,
          gap,
          condim,
          friction,
          solref,
          solreffriction,
          solimp,
          adhesion,
          geoms,
          collision_pairid,
          worldid,
          contact_dist_out,
          contact_pos_out,
          contact_frame_out,
          contact_includemargin_out,
          contact_friction_out,
          contact_solref_out,
          contact_solreffriction_out,
          contact_solimp_out,
          contact_dim_out,
          contact_geom_out,
          contact_efc_address_out,
          contact_worldid_out,
          contact_type_out,
          contact_geomcollisionid_out,
          contact_adhesion_out,
          nacon_out,
        )
      return

    ccdid = wp.atomic_add(nccd_in, wp.static(geomgeomid), 1)  # kernel_analyzer: ignore[atomic]
    if ccdid >= naccdmax_in:
      if wp.static(bool(warn_overflow & OverflowType.CCD)):
        wp.printf(
          "CCD overflow - please increase naccdmax beyond %u\n"
          "To disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.CCD (or = 0 for all)\n",
          naccdmax_in,
        )
      wp.atomic_or(overflow_out, worldid, wp.static(OverflowType.CCD))
      return

    cmin, cmax, rmin, rmax = _hfield_subgrid(nrow, ncol, size, xmin, xmax, ymin, ymax)
    dx = (2.0 * size[0]) / float(ncol - 1)
    dy = (2.0 * size[1]) / float(nrow - 1)
    prism = mat63()
    prism_grid = wp.vec3i()
    adr = hfield_adr[geom1_dataid]

    hfield_contact_dist = vec_maxconpair()
    hfield_contact_pos = mat_maxconpair()
    hfield_contact_normal = mat_maxconpair()

    # Put the full margin on geom2 to keep the prism support discrete. Shift the contact
    # midpoint below to match symmetric inflation by half the margin on each geom.
    geom2.margin = 2.0 * margin

    # EPA memory
    epa_vert = epa_vert_in[ccdid]
    epa_vert_index = epa_vert_index_in[ccdid]
    epa_face = epa_face_in[ccdid]
    epa_face_normal = epa_face_normal_in[ccdid]
    epa_face_dist = epa_face_dist_in[ccdid]
    epa_horizon = epa_horizon_in[ccdid]

    # process all prisms in subgrid
    count = int(0)
    clipped_count = int(0)
    clipped_overflow = int(0)
    noverflow = int(0)
    for r in range(rmin, rmax):
      if noverflow > 0:
        break

      # pre-initialize first 2 vertices
      for i in range(2):
        prism, prism_grid = _hfield_next_prism(hfield_data, adr, ncol, size, dx, dy, prism, prism_grid, r + 1 - i, cmin)

      for c in range(cmin + 1, cmax + 1):
        if noverflow > 0:
          break

        # add both triangles from this cell
        for i in range(2):
          if count >= MJ_MAXCONPAIR:
            noverflow = 1
            break

          prism, prism_grid = _hfield_next_prism(hfield_data, adr, ncol, size, dx, dy, prism, prism_grid, r + 1 - i, c)
          contacts = _hfield_prism_contacts(
            hfield_data,
            adr,
            nrow,
            ncol,
            size,
            geom1,
            geom2,
            geomtype2,
            prism,
            prism_grid,
            zmin,
            margin,
            gap,
            tolerance,
            gjk_iterations,
            epa_iterations,
            count == 0,
            epa_vert,
            epa_vert_index,
            epa_face,
            epa_face_normal,
            epa_face_dist,
            epa_horizon,
            wp.static(bool(warn_overflow & OverflowType.EPA_HORIZON)),
            worldid,
            overflow_out,
          )
          for slot in range(8):
            if (contacts.mask & (1 << slot)) == 0:
              continue
            index = count
            if contacts.source == _HFIELD_CLIP:
              if clipped_count >= MJ_MAXCONPAIR:
                clipped_overflow = 1
                break
              index = clipped_count
              clipped_count += 1
            else:
              if count >= MJ_MAXCONPAIR:
                noverflow = 1
                break
              count += 1
            hfield_contact_dist[index] = contacts.dist[slot]
            hfield_contact_pos[index] = contacts.pos[slot]
            hfield_contact_normal[index] = contacts.normal[slot]

    if count == 0:
      # A flat finite field has no internal seams. This also handles containment,
      # where a prism's nearest exit can be an artificial wall.
      flat, _flat_geom, flat_dist, flat_pos, flat_normal, _flat_face = _hfield_flat_contact(
        hfield_data,
        adr,
        nrow,
        ncol,
        size,
        cmin,
        cmax,
        rmin,
        rmax,
        geom2,
        geomtype2,
        margin,
        gap,
        tolerance,
        gjk_iterations,
        epa_iterations,
        epa_vert,
        epa_vert_index,
        epa_face,
        epa_face_normal,
        epa_face_dist,
        epa_horizon,
        wp.static(bool(warn_overflow & OverflowType.EPA_HORIZON)),
        worldid,
        overflow_out,
      )
      if flat:
        hfield_contact_dist[0] = flat_dist
        hfield_contact_pos[0] = flat_pos
        hfield_contact_normal[0] = flat_normal
        count = 1

    if count == 0:
      # Use the provisional clipped faces only when neither ordinary contacts
      # nor the exact flat-solid query recovered a contact.
      count = clipped_count
      noverflow = clipped_overflow

    # warn once per pair rather than once per prism that did not fit
    if noverflow > 0:
      if wp.static(bool(warn_overflow & OverflowType.HFIELD)):
        wp.printf(
          "height field collision overflow, number of collisions >= %u - please adjust resolution: \n"
          "decrease the number of hfield rows/cols or modify size of colliding geom\n"
          "To disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.HFIELD (or = 0 for all)\n",
          MJ_MAXCONPAIR,
        )
      wp.atomic_or(overflow_out, worldid, OverflowType.HFIELD)

    if count == 0:
      return

    # Collision tolerance is a length, including when comparing changes in contact normal.
    radius = geom_rbound[worldid % geom_rbound.shape[0], g2]
    selected = _hfield_contact_indices(count, hfield_contact_dist, hfield_contact_pos, hfield_contact_normal, radius, tolerance)
    for k in range(wp.min(count, 4)):
      index = selected[k]
      if index < 0:
        break
      dist = hfield_contact_dist[index]
      pos = hfield_contact_pos[index]
      normal = hfield_contact_normal[index]
      write_contact(
        naconmax_in,
        k,
        dist,
        hf_mat @ pos + hf_pos,
        make_frame(hf_mat @ normal),
        margin,
        gap,
        condim,
        friction,
        solref,
        solreffriction,
        solimp,
        adhesion,
        geoms,
        collision_pairid,
        worldid,
        contact_dist_out,
        contact_pos_out,
        contact_frame_out,
        contact_includemargin_out,
        contact_friction_out,
        contact_solref_out,
        contact_solreffriction_out,
        contact_solimp_out,
        contact_dim_out,
        contact_geom_out,
        contact_efc_address_out,
        contact_worldid_out,
        contact_type_out,
        contact_geomcollisionid_out,
        contact_adhesion_out,
        nacon_out,
      )

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False)
  def ccd_hfield_kernel(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    opt_fricmix: int,
    opt_solmix: int,
    geom_type: wp.array[int],
    geom_condim: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_size: wp.array2d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geom_adhesion: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_extrema: wp.array2d[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    hfield_size: wp.array[wp.vec4],
    hfield_nrow: wp.array[int],
    hfield_ncol: wp.array[int],
    hfield_adr: wp.array[int],
    hfield_data: wp.array[float],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    mesh_graphvert: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    naconmax_in: int,
    naccdmax_in: int,
    ncollision_in: wp.array[int],
    # In:
    hfield_pair_in: wp.array[int],
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_face_normal_in: wp.array2d[wp.vec3],
    epa_face_dist_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    nccd_in: wp.array[int],
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    contact_adhesion_out: wp.array[float],
    nacon_out: wp.array[int],
    # Data out:
    overflow_out: wp.array[int],
  ):
    index = wp.tid()
    if index >= ncollision_in[0]:
      return
    collisionid = hfield_pair_in[index]

    # _hfield_pair_buckets already selected this geom type pair.
    geoms = collision_pair_in[collisionid]
    g1 = geoms[0]
    g2 = geoms[1]

    worldid = collision_worldid_in[collisionid]
    collision_pairid = collision_pairid_in[collisionid]
    margin, gap = contact_margin_gap(geom_margin, geom_gap, pair_margin, pair_gap, geoms, collision_pairid[0], worldid)

    # height field filter
    no_hf_collision, xmin, xmax, ymin, ymax, zmin, zmax = _hfield_filter(
      geom_dataid,
      geom_size,
      geom_rbound,
      mesh_vertadr,
      mesh_vertnum,
      mesh_graphadr,
      mesh_hullvertadr,
      mesh_extrema,
      mesh_vert,
      mesh_graph,
      mesh_hullblk,
      mesh_hulledge_vert,
      mesh_hulledge_id,
      mesh_polynum,
      mesh_polyadr,
      mesh_polyvertadr,
      mesh_polyvertnum,
      mesh_polyvert,
      mesh_polymapadr,
      mesh_polymapnum,
      mesh_polymap,
      hfield_size,
      mesh_graphvert,
      geom_xpos_in,
      geom_xquat_in,
      wp.static(geomtype2),
      worldid,
      g1,
      g2,
      margin + gap,
    )
    if no_hf_collision:
      return

    eval_hfield_write_contact(
      opt_ccd_tolerance,
      opt_fricmix,
      opt_solmix,
      geom_condim,
      geom_dataid,
      geom_priority,
      geom_solref,
      geom_solimp,
      geom_size,
      geom_rbound,
      geom_friction,
      geom_adhesion,
      mesh_vertadr,
      mesh_vertnum,
      mesh_graphadr,
      mesh_hullvertadr,
      mesh_extrema,
      mesh_vert,
      mesh_graph,
      mesh_hullblk,
      mesh_hulledge_vert,
      mesh_hulledge_id,
      mesh_polynum,
      mesh_polyadr,
      mesh_polynormal,
      mesh_polyvertadr,
      mesh_polyvertnum,
      mesh_polyvert,
      mesh_polymapadr,
      mesh_polymapnum,
      mesh_polymap,
      hfield_size,
      hfield_nrow,
      hfield_ncol,
      hfield_adr,
      hfield_data,
      pair_dim,
      pair_solref,
      pair_solreffriction,
      pair_solimp,
      pair_adhesion,
      pair_friction,
      mesh_graphvert,
      geom_xpos_in,
      geom_xquat_in,
      naconmax_in,
      naccdmax_in,
      epa_vert_in,
      epa_vert_index_in,
      epa_face_in,
      epa_face_normal_in,
      epa_face_dist_in,
      epa_horizon_in,
      nccd_in,
      geoms,
      collision_pairid,
      worldid,
      margin,
      gap,
      xmin,
      xmax,
      ymin,
      ymax,
      zmin,
      zmax,
      contact_dist_out,
      contact_pos_out,
      contact_frame_out,
      contact_includemargin_out,
      contact_friction_out,
      contact_solref_out,
      contact_solreffriction_out,
      contact_solimp_out,
      contact_dim_out,
      contact_geom_out,
      contact_efc_address_out,
      contact_worldid_out,
      contact_type_out,
      contact_geomcollisionid_out,
      contact_adhesion_out,
      nacon_out,
      overflow_out,
    )

  return ccd_hfield_kernel


_CCD_OVERSUBSCRIBE_WAVES = 2
_CCD_MIN_BLOCKS = 8
_PACK_BLOCK_DIM = 256
_PACK_MIN_CONVEX_PAIRS = 64
_SPLIT_MIN_NCONMAX = 128
# TODO(team): remove this cap once multi-type CCD kernels dispatch geom types at runtime
# or per-bucket to avoid super-linear NVRTC compile times with many active pair types.
_MAX_FUSED_PAIR_TYPES = 3
_PAIR_TYPE_COUNT = len(GeomType) * (len(GeomType) + 1) // 2


def _pair_uses_multiccd(geomtype1: int, geomtype2: int, use_multiccd: bool) -> bool:
  has_face1 = geomtype1 in (GeomType.BOX, GeomType.MESH, GeomType.CYLINDER)
  has_face2 = geomtype2 in (GeomType.BOX, GeomType.MESH, GeomType.CYLINDER)
  has_edge1 = geomtype1 == GeomType.CAPSULE
  has_edge2 = geomtype2 == GeomType.CAPSULE
  return (geomtype1 == GeomType.BOX and geomtype2 == GeomType.BOX) or (
    use_multiccd and ((has_face1 and has_face2) or (has_edge1 and has_face2) or (has_face1 and has_edge2))
  )


def _ccd_mode(m: Model, d: Data, convex_types: tuple[tuple[int, int, int], ...]) -> Tuple[bool, bool]:
  """Returns (use_packed, use_split) for non-heightfield convex CCD."""
  total_pairs = sum(int(m.geom_pair_type_count[b]) for _, _, b in convex_types)
  can_fuse = len(convex_types) <= _MAX_FUSED_PAIR_TYPES
  use_packed = can_fuse and len(convex_types) > 1 and total_pairs >= _PACK_MIN_CONVEX_PAIRS
  use_split = can_fuse and total_pairs >= _PACK_MIN_CONVEX_PAIRS and (d.naconmax // max(1, d.nworld)) >= _SPLIT_MIN_NCONMAX
  return use_packed, use_split


def should_use_mesh_extrema(hullvert_p75: int, hullvert_max: int, is_cuda: bool, arch: int) -> bool:
  """Returns whether to enable compile-time mesh_extrema seeding in CCD kernels.

  Seeding reduces hill-climbing iterations across all hull sizes, but on CUDA sm < 100
  it adds local-memory spill inside the register-capped CCD kernel (~200 B/thread for
  MESH-MESH), regressing small-hull models. On sm >= 100 the local stack delta is zero
  and seeding wins down to 16-vertex hulls; CPU has no register-spill penalty.
  """
  if hullvert_max <= 0:
    return False
  if not is_cuda:
    return True
  if arch >= 100:
    return hullvert_max >= 16
  return hullvert_p75 >= 32


@cache_kernel
def _ccd_overflow_reporter(warn: bool):
  """Build a CCD overflow reporter with compile-time warning elimination."""

  @wp.func
  def report_ccd_overflow(
    # Data in:
    naccdmax_in: int,
    # In:
    worldid: int,
    # Data out:
    overflow_out: wp.array[int],
  ):
    if wp.static(warn):
      wp.printf(
        "CCD overflow - please increase naccdmax beyond %u\n"
        "To disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.CCD (or = 0 for all)\n",
        naccdmax_in,
      )
    wp.atomic_or(overflow_out, worldid, OverflowType.CCD)

  return report_ccd_overflow


@wp.func
def _emit_ccd_contacts(
  # Model:
  opt_fricmix: int,
  opt_solmix: int,
  geom_condim: wp.array[int],
  geom_priority: wp.array[int],
  geom_solref: wp.array2d[wp.vec2],
  geom_solimp: wp.array2d[vec5],
  geom_friction: wp.array2d[wp.vec3],
  geom_adhesion: wp.array2d[float],
  pair_dim: wp.array[int],
  pair_solref: wp.array2d[wp.vec2],
  pair_solreffriction: wp.array2d[wp.vec2],
  pair_solimp: wp.array2d[vec5],
  pair_adhesion: wp.array2d[float],
  pair_friction: wp.array2d[vec5],
  # Data in:
  naconmax_in: int,
  # In:
  ncon: int,
  dist: float,
  dists: wp.vec4,
  witness1: mat43,
  witness2: mat43,
  origin: wp.vec3,
  margin: float,
  gap: float,
  geoms: wp.vec2i,
  pairid: wp.vec2i,
  worldid: int,
  # Data out:
  contact_dist_out: wp.array[float],
  contact_pos_out: wp.array[wp.vec3],
  contact_frame_out: wp.array[wp.mat33],
  contact_includemargin_out: wp.array[float],
  contact_friction_out: wp.array[vec5],
  contact_solref_out: wp.array[wp.vec2],
  contact_solreffriction_out: wp.array[wp.vec2],
  contact_solimp_out: wp.array[vec5],
  contact_dim_out: wp.array[int],
  contact_geom_out: wp.array[wp.vec2i],
  contact_efc_address_out: wp.array2d[int],
  contact_worldid_out: wp.array[int],
  contact_type_out: wp.array[int],
  contact_geomcollisionid_out: wp.array[int],
  contact_adhesion_out: wp.array[float],
  nacon_out: wp.array[int],
):
  condim, friction, solref, solreffriction, solimp, adhesion = contact_material_params(
    opt_fricmix,
    opt_solmix,
    geom_condim,
    geom_priority,
    geom_solref,
    geom_solimp,
    geom_friction,
    geom_adhesion,
    pair_dim,
    pair_solref,
    pair_solreffriction,
    pair_solimp,
    pair_adhesion,
    pair_friction,
    geoms,
    pairid[0],
    worldid,
  )

  # When shapes overlap (inflated dist <= 0), witness1 has crossed past witness2, so
  # witness1 - witness2 points from geom[0] to geom[1]. When shapes are separated in
  # the gap band (inflated dist > 0), witness1 is on geom[0] and witness2 is on
  # geom[1], so witness2 - witness1 points from geom[0] to geom[1].
  if dist <= 0.0:
    frame = make_frame(witness1[0] - witness2[0])
  else:
    frame = make_frame(witness2[0] - witness1[0])

  for i in range(ncon):
    write_contact(
      naconmax_in,
      i,
      dists[i] + margin,
      0.5 * (witness1[i] + witness2[i]) + origin,
      frame,
      margin,
      gap,
      condim,
      friction,
      solref,
      solreffriction,
      solimp,
      adhesion,
      geoms,
      pairid,
      worldid,
      contact_dist_out,
      contact_pos_out,
      contact_frame_out,
      contact_includemargin_out,
      contact_friction_out,
      contact_solref_out,
      contact_solreffriction_out,
      contact_solimp_out,
      contact_dim_out,
      contact_geom_out,
      contact_efc_address_out,
      contact_worldid_out,
      contact_type_out,
      contact_geomcollisionid_out,
      contact_adhesion_out,
      nacon_out,
    )


# 1-stage fused convex CCD


@cache_kernel
def _ccd_contact_evaluator(
  geomtype1: int,
  geomtype2: int,
  gjk_iterations: int,
  epa_iterations: int,
  use_multiccd: bool,
  nccd_counter_slot: int,
  warn_overflow: int,
  enable_extrema: bool = True,
):
  """Build the contact evaluator for one convex geom type pair."""
  report_ccd_overflow = _ccd_overflow_reporter(bool(warn_overflow & OverflowType.CCD))

  @wp.func
  def eval_ccd_write_contact(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    opt_fricmix: int,
    opt_solmix: int,
    geom_condim: wp.array[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_friction: wp.array2d[wp.vec3],
    geom_adhesion: wp.array2d[float],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    # Data in:
    naconmax_in: int,
    naccdmax_in: int,
    # In:
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_face_normal_in: wp.array2d[wp.vec3],
    epa_face_dist_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    multiccd_polygon_in: wp.array2d[wp.vec3],
    multiccd_clipped_in: wp.array2d[wp.vec3],
    multiccd_pnormal_in: wp.array2d[wp.vec3],
    multiccd_pdist_in: wp.array2d[float],
    multiccd_idx1_in: wp.array2d[int],
    multiccd_idx2_in: wp.array2d[int],
    multiccd_n1_in: wp.array2d[wp.vec3],
    multiccd_n2_in: wp.array2d[wp.vec3],
    multiccd_edge_in: wp.array2d[wp.vec3],
    multiccd_endvert_in: wp.array2d[wp.vec3],
    multiccd_face1_in: wp.array2d[wp.vec3],
    multiccd_face2_in: wp.array2d[wp.vec3],
    geom1: Geom,
    geom2: Geom,
    geoms: wp.vec2i,
    worldid: int,
    nccd_in: wp.array[int],
    margin: float,
    gap: float,
    pairid: wp.vec2i,
    tid: int,
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    contact_adhesion_out: wp.array[float],
    nacon_out: wp.array[int],
    overflow_out: wp.array[int],
  ):
    geom1.margin = margin
    geom2.margin = margin
    tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
    is_collision_sensor = pairid[1] >= 0
    if is_collision_sensor:
      cutoff = 1.0e32
    else:
      cutoff = gap
    # Shift origin to geom1 position for translation invariance with numerical precision.
    origin = geom1.pos
    geom1.pos = wp.vec3(0.0)
    geom2.pos = geom2.pos - origin
    needs_epa, dist, ncollision, w1, w2, gjk_result, geom1, geom2 = gjk_phase(
      tolerance,
      cutoff,
      gjk_iterations,
      geom1,
      geom2,
      wp.static(geomtype1),
      wp.static(geomtype2),
      geom1.pos,
      geom2.pos,
      wp.static(bool(enable_extrema)),
    )

    row = int(-1)
    multiccd_idx = int(-1)

    if needs_epa:
      ccdid = wp.atomic_add(nccd_in, wp.static(nccd_counter_slot), 1)  # kernel_analyzer: ignore[atomic]
      if ccdid >= naccdmax_in:
        report_ccd_overflow(naccdmax_in, worldid, overflow_out)
        return
      # the thread's own scratch row when there are fewer rows than candidates
      row = wp.where(epa_vert_in.shape[0] < naccdmax_in, tid, ccdid)
      dist, ncollision, w1, w2, multiccd_idx, _witness_idx = epa_phase(
        tolerance,
        epa_iterations,
        gjk_result,
        geom1,
        geom2,
        wp.static(geomtype1),
        wp.static(geomtype2),
        epa_vert_in[row],
        epa_vert_index_in[row],
        epa_face_in[row],
        epa_face_normal_in[row],
        epa_face_dist_in[row],
        epa_horizon_in[row],
        wp.static(bool(warn_overflow & OverflowType.EPA_HORIZON)),
        wp.static(bool(enable_extrema)),
        worldid,
        overflow_out,
      )

    if dist >= gap and not is_collision_sensor:
      return

    # CCD operates on margin-inflated shapes (support() inflates each geom by
    # 0.5 * margin).  The returned dist is therefore relative to the inflated
    # geometry.  Correct back to the true surface-to-surface distance so that
    # the constraint pipeline (pos = dist - includemargin) works consistently
    # with the primitive narrowphase, which reports un-inflated distances.
    witness1 = mat43()
    witness2 = mat43()
    dists = wp.vec4()
    witness1[0] = w1
    witness2[0] = w2
    dists[0] = dist

    if wp.static(_pair_uses_multiccd(geomtype1, geomtype2, use_multiccd)):
      if not needs_epa and dist < 0.0 and gjk_result.dim > 0:
        ccdid = wp.atomic_add(nccd_in, wp.static(nccd_counter_slot), 1)  # kernel_analyzer: ignore[atomic]
        if ccdid >= naccdmax_in:
          report_ccd_overflow(naccdmax_in, worldid, overflow_out)
          return
        row = wp.where(epa_vert_in.shape[0] < naccdmax_in, tid, ccdid)
        multiccd_idx = _gjk_simplex_to_epa(gjk_result, epa_vert_in[row], epa_vert_index_in[row], epa_face_in[row])

      if wp.static(geomtype1 == GeomType.MESH):
        # verify that geom1 mesh data is present for multicontact
        if geom1.mesh_polyadr < 0:
          multiccd_idx = -1

      if wp.static(geomtype2 == GeomType.MESH):
        # verify that geom2 mesh data is present for multicontact
        if geom2.mesh_polyadr < 0:
          multiccd_idx = -1

      if dist < 0.0 and multiccd_idx > -1:
        ncollision, witness1, witness2, dists = multicontact(
          multiccd_polygon_in[row],
          multiccd_clipped_in[row],
          multiccd_pnormal_in[row],
          multiccd_pdist_in[row],
          multiccd_idx1_in[row],
          multiccd_idx2_in[row],
          multiccd_n1_in[row],
          multiccd_n2_in[row],
          multiccd_edge_in[row],
          multiccd_endvert_in[row],
          multiccd_face1_in[row],
          multiccd_face2_in[row],
          epa_vert_index_in[row],
          epa_face_in[row, multiccd_idx],
          w1,
          w2,
          dists[0],
          geom1,
          geom2,
          wp.static(geomtype1),
          wp.static(geomtype2),
        )

    _emit_ccd_contacts(
      opt_fricmix,
      opt_solmix,
      geom_condim,
      geom_priority,
      geom_solref,
      geom_solimp,
      geom_friction,
      geom_adhesion,
      pair_dim,
      pair_solref,
      pair_solreffriction,
      pair_solimp,
      pair_adhesion,
      pair_friction,
      naconmax_in,
      ncollision,
      dist,
      dists,
      witness1,
      witness2,
      origin,
      margin,
      gap,
      geoms,
      pairid,
      worldid,
      contact_dist_out,
      contact_pos_out,
      contact_frame_out,
      contact_includemargin_out,
      contact_friction_out,
      contact_solref_out,
      contact_solreffriction_out,
      contact_solimp_out,
      contact_dim_out,
      contact_geom_out,
      contact_efc_address_out,
      contact_worldid_out,
      contact_type_out,
      contact_geomcollisionid_out,
      contact_adhesion_out,
      nacon_out,
    )

  return eval_ccd_write_contact


@cache_kernel
def ccd_kernel_builder(
  gjk_iterations: int,
  epa_iterations: int,
  use_multiccd: bool,
  block_dim: int,
  warn_overflow: int,
  pair_types: tuple[tuple[int, int, int], ...],
  packed: bool,
  enable_extrema: bool = True,
):
  """Kernel builder for non-heightfield CCD collisions (no hfield args)."""
  assert packed or len(pair_types) == 1
  geomtype1, geomtype2, geomgeomid = pair_types[0]
  evaluators = tuple(
    _ccd_contact_evaluator(
      g1,
      g2,
      gjk_iterations,
      epa_iterations,
      use_multiccd,
      0 if packed else bucket,
      warn_overflow,
      enable_extrema and (g1 == GeomType.MESH or g2 == GeomType.MESH),
    )
    for g1, g2, bucket in pair_types
  )

  # Compile occupancy queries and launches with the same block dimension.
  @wp.kernel(
    module="unique",
    module_options={"block_dim": block_dim},
    enable_backward=False,
    grid_stride=False,
    launch_bounds=(block_dim, _CCD_MIN_BLOCKS),
  )
  def ccd_kernel(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    opt_fricmix: int,
    opt_solmix: int,
    geom_type: wp.array[int],
    geom_condim: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_size: wp.array2d[wp.vec3],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geom_adhesion: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_extrema: wp.array2d[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    mesh_graphvert: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    naconmax_in: int,
    naccdmax_in: int,
    ncollision_in: wp.array[int],
    # In:
    grid_stride_in: int,
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_face_normal_in: wp.array2d[wp.vec3],
    epa_face_dist_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    multiccd_polygon_in: wp.array2d[wp.vec3],
    multiccd_clipped_in: wp.array2d[wp.vec3],
    multiccd_pnormal_in: wp.array2d[wp.vec3],
    multiccd_pdist_in: wp.array2d[float],
    multiccd_idx1_in: wp.array2d[int],
    multiccd_idx2_in: wp.array2d[int],
    multiccd_n1_in: wp.array2d[wp.vec3],
    multiccd_n2_in: wp.array2d[wp.vec3],
    multiccd_edge_in: wp.array2d[wp.vec3],
    multiccd_endvert_in: wp.array2d[wp.vec3],
    multiccd_face1_in: wp.array2d[wp.vec3],
    multiccd_face2_in: wp.array2d[wp.vec3],
    nccd_in: wp.array[int],
    packed_candidate_indices_in: wp.array[int],
    bucket_offsets_in: wp.array[int],
    bucket_block_offsets_in: wp.array[int],
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    contact_adhesion_out: wp.array[float],
    nacon_out: wp.array[int],
    # Data out:
    overflow_out: wp.array[int],
  ):
    tid = wp.tid()
    start = tid
    stride = grid_stride_in
    stop = int(0)
    if wp.static(packed):
      start = tid // wp.static(block_dim)
      stride = grid_stride_in // wp.static(block_dim)
      stop = bucket_block_offsets_in[_PAIR_TYPE_COUNT]
    else:
      stop = wp.min(ncollision_in[0], naconmax_in)

    for work_index in range(start, stop, stride):
      collisionid = work_index
      bucket = int(geomgeomid)
      if wp.static(packed):
        bucket = sap_binary_search(bucket_block_offsets_in, work_index, 1, _PAIR_TYPE_COUNT + 1) - 1
        block_in_bucket = work_index - bucket_block_offsets_in[bucket]
        index_in_bucket = block_in_bucket * wp.static(block_dim) + tid % wp.static(block_dim)
        bucket_start = bucket_offsets_in[bucket]
        if index_in_bucket >= bucket_offsets_in[bucket + 1] - bucket_start:
          continue
        collisionid = packed_candidate_indices_in[bucket_start + index_in_bucket]

      geoms = collision_pair_in[collisionid]
      if wp.static(not packed):
        if geom_type[geoms[0]] != wp.static(geomtype1) or geom_type[geoms[1]] != wp.static(geomtype2):
          continue

      worldid = collision_worldid_in[collisionid]
      pairid = collision_pairid_in[collisionid]
      margin, gap = contact_margin_gap(
        geom_margin,
        geom_gap,
        pair_margin,
        pair_gap,
        geoms,
        pairid[0],
        worldid,
      )

      for i in range(wp.static(len(pair_types))):
        if bucket == wp.static(pair_types[i][2]):
          geom1, geom2 = geom_collision_pair_from_types(
            geom_dataid,
            geom_size,
            mesh_vertadr,
            mesh_vertnum,
            mesh_graphadr,
            mesh_hullvertadr,
            mesh_extrema,
            mesh_vert,
            mesh_graph,
            mesh_hullblk,
            mesh_hulledge_vert,
            mesh_hulledge_id,
            mesh_polynum,
            mesh_polyadr,
            mesh_polynormal,
            mesh_polyvertadr,
            mesh_polyvertnum,
            mesh_polyvert,
            mesh_polymapadr,
            mesh_polymapnum,
            mesh_polymap,
            mesh_graphvert,
            geom_xpos_in,
            geom_xquat_in,
            wp.static(pair_types[i][0]),
            wp.static(pair_types[i][1]),
            geoms,
            worldid,
          )

          wp.static(evaluators[i])(
            opt_ccd_tolerance,
            opt_fricmix,
            opt_solmix,
            geom_condim,
            geom_priority,
            geom_solref,
            geom_solimp,
            geom_friction,
            geom_adhesion,
            pair_dim,
            pair_solref,
            pair_solreffriction,
            pair_solimp,
            pair_adhesion,
            pair_friction,
            naconmax_in,
            naccdmax_in,
            epa_vert_in,
            epa_vert_index_in,
            epa_face_in,
            epa_face_normal_in,
            epa_face_dist_in,
            epa_horizon_in,
            multiccd_polygon_in,
            multiccd_clipped_in,
            multiccd_pnormal_in,
            multiccd_pdist_in,
            multiccd_idx1_in,
            multiccd_idx2_in,
            multiccd_n1_in,
            multiccd_n2_in,
            multiccd_edge_in,
            multiccd_endvert_in,
            multiccd_face1_in,
            multiccd_face2_in,
            geom1,
            geom2,
            geoms,
            worldid,
            nccd_in,
            margin,
            gap,
            pairid,
            tid,
            contact_dist_out,
            contact_pos_out,
            contact_frame_out,
            contact_includemargin_out,
            contact_friction_out,
            contact_solref_out,
            contact_solreffriction_out,
            contact_solimp_out,
            contact_dim_out,
            contact_geom_out,
            contact_efc_address_out,
            contact_worldid_out,
            contact_type_out,
            contact_geomcollisionid_out,
            contact_adhesion_out,
            nacon_out,
            overflow_out,
          )

  return ccd_kernel


# 2-stage split convex CCD (GJK -> EPA/MultiCCD)


@cache_kernel
def _gjk_pair_evaluator(
  geomtype1: int,
  geomtype2: int,
  gjk_iterations: int,
  pair_multiccd: bool,
  warn_overflow: int,
  enable_extrema: bool = True,
):
  """Build the Stage 1 GJK evaluator for one convex geom type pair."""
  report_ccd_overflow = _ccd_overflow_reporter(bool(warn_overflow & OverflowType.CCD))

  @wp.func
  def eval_gjk_pair(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    opt_fricmix: int,
    opt_solmix: int,
    geom_condim: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_size: wp.array2d[wp.vec3],
    geom_friction: wp.array2d[wp.vec3],
    geom_adhesion: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_extrema: wp.array2d[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    mesh_graphvert: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    naconmax_in: int,
    naccdmax_in: int,
    # In:
    collisionid: int,
    bucket: int,
    geoms: wp.vec2i,
    worldid: int,
    pairid: wp.vec2i,
    margin: float,
    gap: float,
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    contact_adhesion_out: wp.array[float],
    nacon_out: wp.array[int],
    overflow_out: wp.array[int],
    # Out:
    nepa_out: wp.array[int],
    epa_collisionid_out: wp.array[int],
    epa_meta_out: wp.array[wp.vec4i],
    epa_dist_out: wp.array[float],
    epa_x1_out: wp.array[wp.vec3],
    epa_x2_out: wp.array[wp.vec3],
    epa_simplex1_out: wp.array2d[wp.vec3],
    epa_simplex2_out: wp.array2d[wp.vec3],
    epa_simplex_index1_out: wp.array[wp.vec4i],
    epa_simplex_index2_out: wp.array[wp.vec4i],
  ):
    geom1 = make_gjk_geom(
      geom_dataid,
      geom_size,
      mesh_vertadr,
      mesh_vertnum,
      mesh_graphadr,
      mesh_hullvertadr,
      mesh_extrema,
      mesh_vert,
      mesh_graph,
      mesh_hullblk,
      mesh_hulledge_vert,
      mesh_hulledge_id,
      mesh_polynum,
      mesh_polyadr,
      mesh_polyvertadr,
      mesh_polyvertnum,
      mesh_polyvert,
      mesh_polymapadr,
      mesh_polymapnum,
      mesh_polymap,
      mesh_graphvert,
      geom_xpos_in,
      geom_xquat_in,
      wp.static(geomtype1),
      geoms[0],
      worldid,
    )
    geom2 = make_gjk_geom(
      geom_dataid,
      geom_size,
      mesh_vertadr,
      mesh_vertnum,
      mesh_graphadr,
      mesh_hullvertadr,
      mesh_extrema,
      mesh_vert,
      mesh_graph,
      mesh_hullblk,
      mesh_hulledge_vert,
      mesh_hulledge_id,
      mesh_polynum,
      mesh_polyadr,
      mesh_polyvertadr,
      mesh_polyvertnum,
      mesh_polyvert,
      mesh_polymapadr,
      mesh_polymapnum,
      mesh_polymap,
      mesh_graphvert,
      geom_xpos_in,
      geom_xquat_in,
      wp.static(geomtype2),
      geoms[1],
      worldid,
    )
    geom1.margin = margin
    geom2.margin = margin
    tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
    is_collision_sensor = pairid[1] >= 0
    if is_collision_sensor:
      cutoff = 1.0e32
    else:
      cutoff = gap

    origin = geom1.pos
    geom1.pos = wp.vec3(0.0)
    geom2.pos = geom2.pos - origin
    needs_epa, dist, _, w1, w2, gjk_result, geom1, geom2 = gjk_phase(
      tolerance,
      cutoff,
      gjk_iterations,
      geom1,
      geom2,
      wp.static(geomtype1),
      wp.static(geomtype2),
      geom1.pos,
      geom2.pos,
      wp.static(bool(enable_extrema)),
    )

    needs_stage2 = needs_epa
    if wp.static(pair_multiccd):
      if not needs_epa and (dist < gap or is_collision_sensor) and dist < 0.0 and gjk_result.dim > 0:
        has_poly = True
        if wp.static(geomtype1 == GeomType.MESH):
          if geom1.mesh_polyadr < 0:
            has_poly = False
        if wp.static(geomtype2 == GeomType.MESH):
          if geom2.mesh_polyadr < 0:
            has_poly = False
        if has_poly:
          needs_stage2 = True

    if needs_stage2:
      qid = wp.atomic_add(nepa_out, 0, 1)  # kernel_analyzer: ignore[atomic]
      if qid >= naccdmax_in:
        report_ccd_overflow(naccdmax_in, worldid, overflow_out)
      else:
        # Keep packed GJKResult fields mirrored with eval_epa_pair unpack.
        epa_collisionid_out[qid] = collisionid
        raw_bucket = bucket if needs_epa else -(bucket + 1)
        epa_meta_out[qid] = wp.vec4i(raw_bucket, gjk_result.dim, geom1.index, geom2.index)
        epa_dist_out[qid] = dist
        epa_x1_out[qid] = w1
        epa_x2_out[qid] = w2
        for k in range(gjk_result.dim):
          epa_simplex1_out[k, qid] = gjk_result.simplex1[k]
          epa_simplex2_out[k, qid] = gjk_result.simplex2[k]
        epa_simplex_index1_out[qid] = gjk_result.simplex_index1
        epa_simplex_index2_out[qid] = gjk_result.simplex_index2
      return

    if dist >= gap and not is_collision_sensor:
      return

    condim, friction, solref, solreffriction, solimp, adhesion = contact_material_params(
      opt_fricmix,
      opt_solmix,
      geom_condim,
      geom_priority,
      geom_solref,
      geom_solimp,
      geom_friction,
      geom_adhesion,
      pair_dim,
      pair_solref,
      pair_solreffriction,
      pair_solimp,
      pair_adhesion,
      pair_friction,
      geoms,
      pairid[0],
      worldid,
    )

    if dist <= 0.0:
      frame = make_frame(w1 - w2)
    else:
      frame = make_frame(w2 - w1)

    write_contact(
      naconmax_in,
      0,
      dist + margin,
      0.5 * (w1 + w2) + origin,
      frame,
      margin,
      gap,
      condim,
      friction,
      solref,
      solreffriction,
      solimp,
      adhesion,
      geoms,
      pairid,
      worldid,
      contact_dist_out,
      contact_pos_out,
      contact_frame_out,
      contact_includemargin_out,
      contact_friction_out,
      contact_solref_out,
      contact_solreffriction_out,
      contact_solimp_out,
      contact_dim_out,
      contact_geom_out,
      contact_efc_address_out,
      contact_worldid_out,
      contact_type_out,
      contact_geomcollisionid_out,
      contact_adhesion_out,
      nacon_out,
    )

  return eval_gjk_pair


@cache_kernel
def _gjk_kernel_builder(
  gjk_iterations: int,
  use_multiccd: bool,
  block_dim: int,
  warn_overflow: int,
  pair_types: tuple[tuple[int, int, int], ...],
  packed: bool,
  enable_extrema: bool = True,
):
  """Stage 1 kernel builder: GJK-only + shallow contact write + SoA queue compaction."""
  assert packed or len(pair_types) == 1
  geomtype1, geomtype2, geomgeomid = pair_types[0]
  evaluators = tuple(
    _gjk_pair_evaluator(
      g1,
      g2,
      gjk_iterations,
      _pair_uses_multiccd(g1, g2, use_multiccd),
      warn_overflow,
      enable_extrema and (g1 == GeomType.MESH or g2 == GeomType.MESH),
    )
    for g1, g2, _ in pair_types
  )

  @wp.kernel(
    module="unique",
    module_options={"block_dim": block_dim},
    enable_backward=False,
    grid_stride=False,
    launch_bounds=(block_dim, _CCD_MIN_BLOCKS),
  )
  def gjk_kernel(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    opt_fricmix: int,
    opt_solmix: int,
    geom_type: wp.array[int],
    geom_condim: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_size: wp.array2d[wp.vec3],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geom_adhesion: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_extrema: wp.array2d[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    mesh_graphvert: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    naconmax_in: int,
    naccdmax_in: int,
    ncollision_in: wp.array[int],
    # In:
    grid_stride_in: int,
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    packed_candidate_indices_in: wp.array[int],
    bucket_offsets_in: wp.array[int],
    bucket_block_offsets_in: wp.array[int],
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    contact_adhesion_out: wp.array[float],
    nacon_out: wp.array[int],
    overflow_out: wp.array[int],
    # Out:
    nepa_out: wp.array[int],
    epa_collisionid_out: wp.array[int],
    epa_meta_out: wp.array[wp.vec4i],
    epa_dist_out: wp.array[float],
    epa_x1_out: wp.array[wp.vec3],
    epa_x2_out: wp.array[wp.vec3],
    epa_simplex1_out: wp.array2d[wp.vec3],
    epa_simplex2_out: wp.array2d[wp.vec3],
    epa_simplex_index1_out: wp.array[wp.vec4i],
    epa_simplex_index2_out: wp.array[wp.vec4i],
  ):
    tid = wp.tid()
    start = tid
    stride = grid_stride_in
    stop = int(0)
    if wp.static(packed):
      start = tid // wp.static(block_dim)
      stride = grid_stride_in // wp.static(block_dim)
      stop = bucket_block_offsets_in[_PAIR_TYPE_COUNT]
    else:
      stop = wp.min(ncollision_in[0], naconmax_in)

    for work_index in range(start, stop, stride):
      collisionid = work_index
      bucket = int(geomgeomid)
      if wp.static(packed):
        bucket = sap_binary_search(bucket_block_offsets_in, work_index, 1, _PAIR_TYPE_COUNT + 1) - 1
        block_in_bucket = work_index - bucket_block_offsets_in[bucket]
        index_in_bucket = block_in_bucket * wp.static(block_dim) + tid % wp.static(block_dim)
        bucket_start = bucket_offsets_in[bucket]
        if index_in_bucket >= bucket_offsets_in[bucket + 1] - bucket_start:
          continue
        collisionid = packed_candidate_indices_in[bucket_start + index_in_bucket]

      geoms = collision_pair_in[collisionid]
      if wp.static(not packed):
        if geom_type[geoms[0]] != wp.static(geomtype1) or geom_type[geoms[1]] != wp.static(geomtype2):
          continue

      worldid = collision_worldid_in[collisionid]
      pairid = collision_pairid_in[collisionid]
      margin, gap = contact_margin_gap(
        geom_margin,
        geom_gap,
        pair_margin,
        pair_gap,
        geoms,
        pairid[0],
        worldid,
      )

      for i in range(wp.static(len(pair_types))):
        if bucket == wp.static(pair_types[i][2]):
          wp.static(evaluators[i])(
            opt_ccd_tolerance,
            opt_fricmix,
            opt_solmix,
            geom_condim,
            geom_dataid,
            geom_priority,
            geom_solref,
            geom_solimp,
            geom_size,
            geom_friction,
            geom_adhesion,
            mesh_vertadr,
            mesh_vertnum,
            mesh_graphadr,
            mesh_hullvertadr,
            mesh_extrema,
            mesh_vert,
            mesh_graph,
            mesh_hullblk,
            mesh_hulledge_vert,
            mesh_hulledge_id,
            mesh_polynum,
            mesh_polyadr,
            mesh_polyvertadr,
            mesh_polyvertnum,
            mesh_polyvert,
            mesh_polymapadr,
            mesh_polymapnum,
            mesh_polymap,
            pair_dim,
            pair_solref,
            pair_solreffriction,
            pair_solimp,
            pair_adhesion,
            pair_friction,
            mesh_graphvert,
            geom_xpos_in,
            geom_xquat_in,
            naconmax_in,
            naccdmax_in,
            collisionid,
            bucket,
            geoms,
            worldid,
            pairid,
            margin,
            gap,
            contact_dist_out,
            contact_pos_out,
            contact_frame_out,
            contact_includemargin_out,
            contact_friction_out,
            contact_solref_out,
            contact_solreffriction_out,
            contact_solimp_out,
            contact_dim_out,
            contact_geom_out,
            contact_efc_address_out,
            contact_worldid_out,
            contact_type_out,
            contact_geomcollisionid_out,
            contact_adhesion_out,
            nacon_out,
            overflow_out,
            nepa_out,
            epa_collisionid_out,
            epa_meta_out,
            epa_dist_out,
            epa_x1_out,
            epa_x2_out,
            epa_simplex1_out,
            epa_simplex2_out,
            epa_simplex_index1_out,
            epa_simplex_index2_out,
          )

  return gjk_kernel


@cache_kernel
def _epa_pair_evaluator(
  geomtype1: int,
  geomtype2: int,
  epa_iterations: int,
  pair_multiccd: bool,
  warn_overflow: int,
  enable_extrema: bool = True,
):
  """Build the Stage 2 EPA + MultiCCD evaluator for one convex geom type pair."""

  @wp.func
  def eval_epa_pair(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    opt_fricmix: int,
    opt_solmix: int,
    geom_condim: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_size: wp.array2d[wp.vec3],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geom_adhesion: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_extrema: wp.array2d[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    mesh_graphvert: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    naconmax_in: int,
    # In:
    slot: int,
    qid: int,
    collisionid: int,
    needs_epa: bool,
    meta: wp.vec4i,
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_face_normal_in: wp.array2d[wp.vec3],
    epa_face_dist_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    multiccd_polygon_in: wp.array2d[wp.vec3],
    multiccd_clipped_in: wp.array2d[wp.vec3],
    multiccd_pnormal_in: wp.array2d[wp.vec3],
    multiccd_pdist_in: wp.array2d[float],
    multiccd_idx1_in: wp.array2d[int],
    multiccd_idx2_in: wp.array2d[int],
    multiccd_n1_in: wp.array2d[wp.vec3],
    multiccd_n2_in: wp.array2d[wp.vec3],
    multiccd_edge_in: wp.array2d[wp.vec3],
    multiccd_endvert_in: wp.array2d[wp.vec3],
    multiccd_face1_in: wp.array2d[wp.vec3],
    multiccd_face2_in: wp.array2d[wp.vec3],
    epa_dist_in: wp.array[float],
    epa_x1_in: wp.array[wp.vec3],
    epa_x2_in: wp.array[wp.vec3],
    epa_simplex1_in: wp.array2d[wp.vec3],
    epa_simplex2_in: wp.array2d[wp.vec3],
    epa_simplex_index1_in: wp.array[wp.vec4i],
    epa_simplex_index2_in: wp.array[wp.vec4i],
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    contact_adhesion_out: wp.array[float],
    nacon_out: wp.array[int],
    overflow_out: wp.array[int],
  ):
    # Keep unpacked GJKResult fields mirrored with eval_gjk_pair pack.
    gjk_result = GJKResult()
    gjk_result.separated = False
    gjk_result.dist = epa_dist_in[qid]
    gjk_result.x1 = epa_x1_in[qid]
    gjk_result.x2 = epa_x2_in[qid]
    gjk_result.dim = meta[1]
    gjk_result.index1 = meta[2]
    gjk_result.index2 = meta[3]
    for k in range(gjk_result.dim):
      s1 = epa_simplex1_in[k, qid]
      s2 = epa_simplex2_in[k, qid]
      gjk_result.simplex1[k] = s1
      gjk_result.simplex2[k] = s2
      gjk_result.simplex[k] = s1 - s2
    gjk_result.simplex_index1 = epa_simplex_index1_in[qid]
    gjk_result.simplex_index2 = epa_simplex_index2_in[qid]

    geoms = collision_pair_in[collisionid]
    worldid = collision_worldid_in[collisionid]
    pairid = collision_pairid_in[collisionid]
    margin, gap = contact_margin_gap(
      geom_margin,
      geom_gap,
      pair_margin,
      pair_gap,
      geoms,
      pairid[0],
      worldid,
    )
    tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
    is_collision_sensor = pairid[1] >= 0

    geom1, geom2 = geom_collision_pair_from_types(
      geom_dataid,
      geom_size,
      mesh_vertadr,
      mesh_vertnum,
      mesh_graphadr,
      mesh_hullvertadr,
      mesh_extrema,
      mesh_vert,
      mesh_graph,
      mesh_hullblk,
      mesh_hulledge_vert,
      mesh_hulledge_id,
      mesh_polynum,
      mesh_polyadr,
      mesh_polynormal,
      mesh_polyvertadr,
      mesh_polyvertnum,
      mesh_polyvert,
      mesh_polymapadr,
      mesh_polymapnum,
      mesh_polymap,
      mesh_graphvert,
      geom_xpos_in,
      geom_xquat_in,
      wp.static(geomtype1),
      wp.static(geomtype2),
      geoms,
      worldid,
    )
    geom1.margin = margin
    geom2.margin = margin
    geom1.index = gjk_result.index1
    geom2.index = gjk_result.index2
    origin = geom1.pos
    geom1.pos = wp.vec3(0.0)
    geom2.pos = geom2.pos - origin

    dist = gjk_result.dist
    ncollision = int(1)
    w1 = gjk_result.x1
    w2 = gjk_result.x2
    multiccd_idx = int(-1)
    run_epa = True
    # Keep wp.static(pair_multiccd) as a sole top-level condition so Warp drops
    # _gjk_simplex_to_epa and multicontact from non-multiccd specializations.
    if wp.static(pair_multiccd):
      run_epa = needs_epa
      if not needs_epa:
        multiccd_idx = _gjk_simplex_to_epa(gjk_result, epa_vert_in[slot], epa_vert_index_in[slot], epa_face_in[slot])
    if run_epa:
      dist, ncollision, w1, w2, multiccd_idx, _witness_idx = epa_phase(
        tolerance,
        epa_iterations,
        gjk_result,
        geom1,
        geom2,
        wp.static(geomtype1),
        wp.static(geomtype2),
        epa_vert_in[slot],
        epa_vert_index_in[slot],
        epa_face_in[slot],
        epa_face_normal_in[slot],
        epa_face_dist_in[slot],
        epa_horizon_in[slot],
        wp.static(bool(warn_overflow & OverflowType.EPA_HORIZON)),
        wp.static(bool(enable_extrema)),
        worldid,
        overflow_out,
      )

    if (dist >= gap and not is_collision_sensor) or ncollision == 0:
      return

    witness1 = mat43()
    witness2 = mat43()
    dists = wp.vec4()
    witness1[0] = w1
    witness2[0] = w2
    dists[0] = dist
    if wp.static(pair_multiccd):
      if wp.static(geomtype1 == GeomType.MESH):
        if geom1.mesh_polyadr < 0:
          multiccd_idx = -1
      if wp.static(geomtype2 == GeomType.MESH):
        if geom2.mesh_polyadr < 0:
          multiccd_idx = -1
      if dist < 0.0 and multiccd_idx > -1:
        ncollision, witness1, witness2, dists = multicontact(
          multiccd_polygon_in[slot],
          multiccd_clipped_in[slot],
          multiccd_pnormal_in[slot],
          multiccd_pdist_in[slot],
          multiccd_idx1_in[slot],
          multiccd_idx2_in[slot],
          multiccd_n1_in[slot],
          multiccd_n2_in[slot],
          multiccd_edge_in[slot],
          multiccd_endvert_in[slot],
          multiccd_face1_in[slot],
          multiccd_face2_in[slot],
          epa_vert_index_in[slot],
          epa_face_in[slot, multiccd_idx],
          w1,
          w2,
          dists[0],
          geom1,
          geom2,
          wp.static(geomtype1),
          wp.static(geomtype2),
        )

    _emit_ccd_contacts(
      opt_fricmix,
      opt_solmix,
      geom_condim,
      geom_priority,
      geom_solref,
      geom_solimp,
      geom_friction,
      geom_adhesion,
      pair_dim,
      pair_solref,
      pair_solreffriction,
      pair_solimp,
      pair_adhesion,
      pair_friction,
      naconmax_in,
      ncollision,
      dist,
      dists,
      witness1,
      witness2,
      origin,
      margin,
      gap,
      geoms,
      pairid,
      worldid,
      contact_dist_out,
      contact_pos_out,
      contact_frame_out,
      contact_includemargin_out,
      contact_friction_out,
      contact_solref_out,
      contact_solreffriction_out,
      contact_solimp_out,
      contact_dim_out,
      contact_geom_out,
      contact_efc_address_out,
      contact_worldid_out,
      contact_type_out,
      contact_geomcollisionid_out,
      contact_adhesion_out,
      nacon_out,
    )

  return eval_epa_pair


@cache_kernel
def _epa_kernel_builder(
  epa_iterations: int,
  use_multiccd: bool,
  block_dim: int,
  warn_overflow: int,
  pair_types: tuple[tuple[int, int, int], ...],
  enable_extrema: bool = True,
):
  """Stage 2 kernel builder: Compacted EPA + MultiCCD with per-thread scratch reuse."""
  evaluators = tuple(
    _epa_pair_evaluator(
      g1,
      g2,
      epa_iterations,
      _pair_uses_multiccd(g1, g2, use_multiccd),
      warn_overflow,
      enable_extrema and (g1 == GeomType.MESH or g2 == GeomType.MESH),
    )
    for g1, g2, _ in pair_types
  )

  @wp.kernel(
    module="unique",
    module_options={"block_dim": block_dim},
    enable_backward=False,
    grid_stride=False,
    launch_bounds=(block_dim, _CCD_MIN_BLOCKS),
  )
  def epa_kernel(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    opt_fricmix: int,
    opt_solmix: int,
    geom_condim: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_priority: wp.array[int],
    geom_solref: wp.array2d[wp.vec2],
    geom_solimp: wp.array2d[vec5],
    geom_size: wp.array2d[wp.vec3],
    geom_friction: wp.array2d[wp.vec3],
    geom_margin: wp.array2d[float],
    geom_gap: wp.array2d[float],
    geom_adhesion: wp.array2d[float],
    mesh_vertadr: wp.array[int],
    mesh_vertnum: wp.array[int],
    mesh_graphadr: wp.array[int],
    mesh_hullvertadr: wp.array[int],
    mesh_extrema: wp.array2d[int],
    mesh_vert: wp.array[wp.vec3],
    mesh_graph: wp.array[int],
    mesh_hullblk: wp.array[wp.vec2i],
    mesh_hulledge_vert: wp.array[vec12],
    mesh_hulledge_id: wp.array[wp.vec4i],
    mesh_polynum: wp.array[int],
    mesh_polyadr: wp.array[int],
    mesh_polynormal: wp.array[wp.vec3],
    mesh_polyvertadr: wp.array[int],
    mesh_polyvertnum: wp.array[int],
    mesh_polyvert: wp.array[int],
    mesh_polymapadr: wp.array[int],
    mesh_polymapnum: wp.array[int],
    mesh_polymap: wp.array[int],
    pair_dim: wp.array[int],
    pair_solref: wp.array2d[wp.vec2],
    pair_solreffriction: wp.array2d[wp.vec2],
    pair_solimp: wp.array2d[vec5],
    pair_margin: wp.array2d[float],
    pair_gap: wp.array2d[float],
    pair_adhesion: wp.array2d[float],
    pair_friction: wp.array2d[vec5],
    mesh_graphvert: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    naconmax_in: int,
    naccdmax_in: int,
    # In:
    grid_stride_in: int,
    collision_pair_in: wp.array[wp.vec2i],
    collision_pairid_in: wp.array[wp.vec2i],
    collision_worldid_in: wp.array[int],
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_face_normal_in: wp.array2d[wp.vec3],
    epa_face_dist_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    multiccd_polygon_in: wp.array2d[wp.vec3],
    multiccd_clipped_in: wp.array2d[wp.vec3],
    multiccd_pnormal_in: wp.array2d[wp.vec3],
    multiccd_pdist_in: wp.array2d[float],
    multiccd_idx1_in: wp.array2d[int],
    multiccd_idx2_in: wp.array2d[int],
    multiccd_n1_in: wp.array2d[wp.vec3],
    multiccd_n2_in: wp.array2d[wp.vec3],
    multiccd_edge_in: wp.array2d[wp.vec3],
    multiccd_endvert_in: wp.array2d[wp.vec3],
    multiccd_face1_in: wp.array2d[wp.vec3],
    multiccd_face2_in: wp.array2d[wp.vec3],
    # In (Stage 2 SoA queue):
    nepa_in: wp.array[int],
    epa_collisionid_in: wp.array[int],
    epa_meta_in: wp.array[wp.vec4i],
    epa_dist_in: wp.array[float],
    epa_x1_in: wp.array[wp.vec3],
    epa_x2_in: wp.array[wp.vec3],
    epa_simplex1_in: wp.array2d[wp.vec3],
    epa_simplex2_in: wp.array2d[wp.vec3],
    epa_simplex_index1_in: wp.array[wp.vec4i],
    epa_simplex_index2_in: wp.array[wp.vec4i],
    # Data out:
    contact_dist_out: wp.array[float],
    contact_pos_out: wp.array[wp.vec3],
    contact_frame_out: wp.array[wp.mat33],
    contact_includemargin_out: wp.array[float],
    contact_friction_out: wp.array[vec5],
    contact_solref_out: wp.array[wp.vec2],
    contact_solreffriction_out: wp.array[wp.vec2],
    contact_solimp_out: wp.array[vec5],
    contact_dim_out: wp.array[int],
    contact_geom_out: wp.array[wp.vec2i],
    contact_efc_address_out: wp.array2d[int],
    contact_worldid_out: wp.array[int],
    contact_type_out: wp.array[int],
    contact_geomcollisionid_out: wp.array[int],
    contact_adhesion_out: wp.array[float],
    nacon_out: wp.array[int],
    overflow_out: wp.array[int],
  ):
    slot = wp.tid()
    nepa = wp.min(nepa_in[0], naccdmax_in)
    if slot >= nepa:
      return

    for qid in range(slot, nepa, grid_stride_in):
      collisionid = epa_collisionid_in[qid]
      meta = epa_meta_in[qid]
      raw_bucket = meta[0]
      needs_epa = raw_bucket >= 0
      bucket = raw_bucket if needs_epa else -raw_bucket - 1

      for i in range(wp.static(len(pair_types))):
        if bucket == wp.static(pair_types[i][2]):
          wp.static(evaluators[i])(
            opt_ccd_tolerance,
            opt_fricmix,
            opt_solmix,
            geom_condim,
            geom_dataid,
            geom_priority,
            geom_solref,
            geom_solimp,
            geom_size,
            geom_friction,
            geom_margin,
            geom_gap,
            geom_adhesion,
            mesh_vertadr,
            mesh_vertnum,
            mesh_graphadr,
            mesh_hullvertadr,
            mesh_extrema,
            mesh_vert,
            mesh_graph,
            mesh_hullblk,
            mesh_hulledge_vert,
            mesh_hulledge_id,
            mesh_polynum,
            mesh_polyadr,
            mesh_polynormal,
            mesh_polyvertadr,
            mesh_polyvertnum,
            mesh_polyvert,
            mesh_polymapadr,
            mesh_polymapnum,
            mesh_polymap,
            pair_dim,
            pair_solref,
            pair_solreffriction,
            pair_solimp,
            pair_margin,
            pair_gap,
            pair_adhesion,
            pair_friction,
            mesh_graphvert,
            geom_xpos_in,
            geom_xquat_in,
            naconmax_in,
            slot,
            qid,
            collisionid,
            needs_epa,
            meta,
            collision_pair_in,
            collision_pairid_in,
            collision_worldid_in,
            epa_vert_in,
            epa_vert_index_in,
            epa_face_in,
            epa_face_normal_in,
            epa_face_dist_in,
            epa_horizon_in,
            multiccd_polygon_in,
            multiccd_clipped_in,
            multiccd_pnormal_in,
            multiccd_pdist_in,
            multiccd_idx1_in,
            multiccd_idx2_in,
            multiccd_n1_in,
            multiccd_n2_in,
            multiccd_edge_in,
            multiccd_endvert_in,
            multiccd_face1_in,
            multiccd_face2_in,
            epa_dist_in,
            epa_x1_in,
            epa_x2_in,
            epa_simplex1_in,
            epa_simplex2_in,
            epa_simplex_index1_in,
            epa_simplex_index2_in,
            contact_dist_out,
            contact_pos_out,
            contact_frame_out,
            contact_includemargin_out,
            contact_friction_out,
            contact_solref_out,
            contact_solreffriction_out,
            contact_solimp_out,
            contact_dim_out,
            contact_geom_out,
            contact_efc_address_out,
            contact_worldid_out,
            contact_type_out,
            contact_geomcollisionid_out,
            contact_adhesion_out,
            nacon_out,
            overflow_out,
          )

  return epa_kernel


# Block-aligned bucket packing for convex CCD


@wp.func
def _convex_pair_bucket(geom_type: wp.array[int], candidate: wp.vec2i, eligible: wp.uint64) -> int:
  # Inline upper_trid_index since math.upper_trid_index is a plain Python host helper.
  g1 = geom_type[candidate[0]]
  g2 = geom_type[candidate[1]]
  lo = wp.min(g1, g2)
  hi = wp.max(g1, g2)
  bucket = (lo * (2 * wp.static(len(GeomType)) - lo - 1)) // 2 + hi
  if bucket >= 0 and bucket < 64 and (eligible & (wp.uint64(1) << wp.uint64(bucket))) != wp.uint64(0):
    return bucket
  return -1


@wp.kernel(enable_backward=False, module="unique")
def _count_convex_pairs(
  # Model:
  geom_type: wp.array[int],
  # Data in:
  ncollision_in: wp.array[int],
  # In:
  candidates_in: wp.array[wp.vec2i],
  eligible_in: wp.uint64,
  # Out:
  bucket_offsets_out: wp.array[int],
):
  block_idx, lane = wp.tid()
  ncand = wp.min(ncollision_in[0], candidates_in.shape[0])
  block_start = block_idx * wp.block_dim()
  if block_start >= ncand:
    return
  index = block_start + lane
  bucket = int(-1)
  if index < ncand:
    bucket = _convex_pair_bucket(geom_type, candidates_in[index], eligible_in)
  bins = wp.tile_zeros(shape=_PAIR_TYPE_COUNT, dtype=int, storage="shared")
  wp.tile_scatter_add(bins, bucket, 1, bucket >= 0)
  # bucket_offsets_out is in CSR layout, thus offset 1.
  wp.tile_atomic_add(bucket_offsets_out, bins, offset=1)


@wp.kernel(enable_backward=False)
def _convex_bucket_offsets(
  # In:
  block_size_in: int,
  # Out:
  bucket_offsets_out: wp.array[int],
  bucket_block_offsets_out: wp.array[int],
):
  # Serial exclusive scan.
  offset = int(0)
  block_offset = int(0)
  bucket_block_offsets_out[0] = 0
  for bucket in range(_PAIR_TYPE_COUNT):
    count = bucket_offsets_out[bucket + 1]
    bucket_offsets_out[bucket + 1] = offset
    offset += count
    block_offset += (count + block_size_in - 1) // block_size_in
    bucket_block_offsets_out[bucket + 1] = block_offset


@cache_kernel
def _scatter_convex_pairs(active_buckets: tuple[int, ...]):
  @wp.kernel(enable_backward=False, module="unique")
  def _scatter_kernel(
    # Model:
    geom_type: wp.array[int],
    # Data in:
    ncollision_in: wp.array[int],
    # In:
    candidates_in: wp.array[wp.vec2i],
    eligible_in: wp.uint64,
    # Out:
    bucket_offsets_out: wp.array[int],
    packed_out: wp.array[int],
  ):
    block_idx, lane = wp.tid()
    ncand = wp.min(ncollision_in[0], candidates_in.shape[0])
    block_start = block_idx * wp.block_dim()
    if block_start >= ncand:
      return
    index = block_start + lane
    bucket = int(-1)
    if index < ncand:
      bucket = _convex_pair_bucket(geom_type, candidates_in[index], eligible_in)

    last_lane = wp.block_dim() - 1
    for i in range(wp.static(len(active_buckets))):
      b = wp.static(active_buckets[i])
      is_b = int(bucket == b)
      ranks = wp.tile_scan_exclusive(wp.tile(is_b))
      local_rank = wp.untile(ranks)

      # The last lane of a block atomically increments the global bucket offset to find base offset.
      block_base = int(0)
      if lane == last_lane:
        block_count = local_rank + is_b
        if block_count > 0:
          block_base = wp.atomic_add(bucket_offsets_out, b + 1, block_count)  # kernel_analyzer: ignore[atomic]

      base = wp.tile_from_thread(shape=1, value=block_base, thread_idx=last_lane, storage="shared")[0]
      if is_b != 0:
        packed_out[base + local_rank] = index

  return _scatter_kernel


# Scratch allocation and narrowphase dispatch


def _pair_count(m: Model, p1: int, p2: int) -> Tuple[int, int]:
  idx = upper_trid_index(len(GeomType), p1, p2)
  return m.geom_pair_type_count[idx], idx


def _active_convex_pair_types(m: Model, collision_table: list[tuple[GeomType, GeomType]]) -> tuple[tuple[int, int, int], ...]:
  types = []
  for first, second in collision_table:
    if GeomType.HFIELD in (first, second):
      continue
    count, bucket = _pair_count(m, first.value, second.value)
    if count:
      types.append((first.value, second.value, bucket))
  return tuple(types)


def ccd_grid_size(kernel, naconmax: int, device) -> int:
  # Grid-stride launch width for the CCD kernel: a few device waves, capped at the contact
  # capacity. The kernel strides over the actual candidate count, so we avoid launching one
  # (mostly idle) thread per naconmax slot.
  if device.is_cpu:
    # Warp forces CPU block_dim to 1 and has no CUDA occupancy information.
    return naconmax

  block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
  return max(1, min(naconmax, _CCD_OVERSUBSCRIBE_WAVES * block_size * min_grid_size))


def _ccd_scratch_rows(m: Model, d: Data) -> int:
  """Returns the number of EPA and multiccd scratch rows."""
  device = d.ncollision.device
  # the height field kernel runs a thread per candidate
  if device.is_cpu or m.nhfield:
    return d.naccdmax
  # a thread of the CCD kernel finishes a candidate before it takes the next, so a row per thread
  # of the grid its launch bounds guarantee is enough
  return min(d.naccdmax, _CCD_OVERSUBSCRIBE_WAVES * m.block_dim.convex_ccd * _CCD_MIN_BLOCKS * device.sm_count)


def _convex_scratch_dims(m: Model, collision_table: list[tuple[GeomType, GeomType]]) -> Tuple[int, int, bool, int, int]:
  ncollision = sum(_pair_count(m, g[0].value, g[1].value)[0] for g in collision_table)
  if ncollision == 0:
    return 0, 0, False, 0, 0

  nboxbox, _ = _pair_count(m, GeomType.BOX.value, GeomType.BOX.value)
  if (GeomType.BOX, GeomType.BOX) not in collision_table:
    nboxbox = 0

  epa_iterations = 16 if nboxbox == ncollision else m.opt.ccd_iterations
  use_multiccd = (m.opt.disableflags & DisableBit.MULTICCD) == 0
  npolygonmax, nmeshdegmax = multiccd_scratch_dims(m, collision_table, speculative=False)
  return ncollision, epa_iterations, use_multiccd, npolygonmax, nmeshdegmax


def prepare_convex_context(m: Model, d: Data, ctx: CollisionContext, collision_table: list[tuple[GeomType, GeomType]]):
  """Allocates EPA, multiccd, bucket, and Stage 2 scratch arrays on ctx for convex_narrowphase."""
  ncollision, epa_iterations, _, npolygonmax, nmeshdegmax = _convex_scratch_dims(m, collision_table)
  if ncollision == 0:
    return

  # Atomic row allocators into the EPA/multiccd scratch pool, indexed by geomgeomid
  # (the upper-triangular geom pair type index). Serial convex and heightfield kernels
  # each use their own geomgeomid slot; packed convex CCD runs all pair types together
  # so it shares slot 0 (unused PLANE-PLANE).
  ctx.nccd = wp.empty(_PAIR_TYPE_COUNT, dtype=int)
  if any(
    GeomType.HFIELD in pair and m.geom_pair_type_count[upper_trid_index(len(GeomType), pair[0].value, pair[1].value)]
    for pair in collision_table
  ):
    ctx.hfield_count = wp.zeros(m.ngeom, dtype=int)
    ctx.hfield_offset = wp.empty(m.ngeom, dtype=int)
    ctx.hfield_slot = wp.empty(d.naconmax, dtype=wp.vec2i)
    ctx.hfield_npair = wp.zeros(1, dtype=int)
    ctx.hfield_pair = wp.empty(d.naconmax, dtype=int)
  nrow = _ccd_scratch_rows(m, d)
  ctx.epa_vert = wp.empty(shape=(nrow, 10 + 2 * epa_iterations), dtype=wp.vec3)
  ctx.epa_vert_index = wp.empty(shape=(nrow, 10 + 2 * epa_iterations), dtype=int)
  ctx.epa_face = wp.empty(shape=(nrow, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=int)
  ctx.epa_face_normal = wp.empty(shape=(nrow, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=wp.vec3)
  ctx.epa_face_dist = wp.empty(shape=(nrow, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=float)
  ctx.epa_horizon = wp.empty(shape=(nrow, epa_horizon_size(epa_iterations)), dtype=int)
  allocate_multiccd_scratch(ctx, nrow, npolygonmax, nmeshdegmax)
  convex_types = _active_convex_pair_types(m, collision_table)
  use_packed, use_split = _ccd_mode(m, d, convex_types)
  if use_packed:
    ctx.packed_candidate_indices = wp.empty(d.naconmax, dtype=int)
    ctx.bucket_offsets = wp.empty(_PAIR_TYPE_COUNT + 1, dtype=int)
    ctx.bucket_block_offsets = wp.empty(_PAIR_TYPE_COUNT + 1, dtype=int)
  if use_split:
    ctx.nepa = wp.empty(1, dtype=int)
    ctx.epa_collisionid = wp.empty(d.naccdmax, dtype=int)
    ctx.epa_meta = wp.empty(d.naccdmax, dtype=wp.vec4i)
    ctx.epa_dist = wp.empty(d.naccdmax, dtype=float)
    ctx.epa_x1 = wp.empty(d.naccdmax, dtype=wp.vec3)
    ctx.epa_x2 = wp.empty(d.naccdmax, dtype=wp.vec3)
    ctx.epa_simplex1 = wp.empty(shape=(4, d.naccdmax), dtype=wp.vec3)
    ctx.epa_simplex2 = wp.empty(shape=(4, d.naccdmax), dtype=wp.vec3)
    ctx.epa_simplex_index1 = wp.empty(d.naccdmax, dtype=wp.vec4i)
    ctx.epa_simplex_index2 = wp.empty(d.naccdmax, dtype=wp.vec4i)


@event_scope
def convex_narrowphase(m: Model, d: Data, ctx: CollisionContext, collision_table: list[tuple[GeomType, GeomType]]):
  """Runs narrowphase collision detection for convex geom pairs.

  This function handles collision detection for pairs of convex geometries that were
  identified during the broadphase. It uses the Gilbert-Johnson-Keerthi (GJK) algorithm to
  determine the distance between shapes and the Expanding Polytope Algorithm (EPA) to find
  the penetration depth and contact normal for colliding pairs.

  The convex geom types handled by this function are `SPHERE`, `CAPSULE`, `ELLIPSOID`, `CYLINDER`,
  `BOX`, `MESH`, `HFIELD`.

  Non-heightfield convex pairs dispatch across three regimes:
  - Direct 1-stage: models with a single active pair type or fewer than 64 total convex pairs
    launch one fused CCD kernel per pair type directly to avoid packing overhead.
  - Packed 1-stage: multi-type models with at least 64 convex pairs and low per-world contact
    capacity group candidates into block-aligned buckets for a single fused CCD kernel launch.
  - 2-stage split: models with at least 64 convex pairs and high per-world contact capacity
    separate Stage 1 GJK (writing shallow contacts directly and compacting deep/multiccd pairs
    into an SoA queue) from Stage 2 EPA/MultiCCD.
  """
  ncollision, epa_iterations, use_multiccd, _, _ = _convex_scratch_dims(m, collision_table)
  # no convex collisions, early return
  if ncollision == 0:
    return

  if ctx.epa_vert is None:
    prepare_convex_context(m, d, ctx, collision_table)

  convex_types = _active_convex_pair_types(m, collision_table)
  use_packed, use_split = _ccd_mode(m, d, convex_types)
  # Skip zeroing nccd when only the 2-stage split path runs (Stage 1 uses ctx.nepa).
  if m.nhfield or (convex_types and not use_split):
    ctx.nccd.zero_()

  # Launch heightfield collision kernels
  for geom_pair in collision_table:
    g1 = geom_pair[0].value
    g2 = geom_pair[1].value
    count, geomgeomid = _pair_count(m, g1, g2)
    if (g1 == GeomType.HFIELD or g2 == GeomType.HFIELD) and count:
      ctx.hfield_count.zero_()
      wp.launch(
        _hfield_pair_buckets(g1, g2),
        dim=d.naconmax,
        inputs=[
          m.geom_type,
          m.geom_dataid,
          m.geom_size,
          m.geom_rbound,
          m.geom_margin,
          m.geom_gap,
          m.mesh_vertadr,
          m.mesh_vertnum,
          m.mesh_graphadr,
          m.mesh_hullvertadr,
          m.mesh_extrema,
          m.mesh_vert,
          m.mesh_graph,
          m.mesh_hullblk,
          m.mesh_hulledge_vert,
          m.mesh_hulledge_id,
          m.mesh_polynum,
          m.mesh_polyadr,
          m.mesh_polyvertadr,
          m.mesh_polyvertnum,
          m.mesh_polyvert,
          m.mesh_polymapadr,
          m.mesh_polymapnum,
          m.mesh_polymap,
          m.hfield_size,
          m.pair_margin,
          m.pair_gap,
          m.mesh_graphvert,
          d.geom_xpos,
          d.geom_xquat,
          d.ncollision,
          ctx.collision_pair,
          ctx.collision_pairid,
          ctx.collision_worldid,
        ],
        outputs=[ctx.hfield_count, ctx.hfield_slot],
      )
      wp.launch(_hfield_pair_offsets, dim=1, inputs=[ctx.hfield_count], outputs=[ctx.hfield_offset, ctx.hfield_npair])
      wp.launch(
        _hfield_pair_group, dim=d.naconmax, inputs=[d.ncollision, ctx.hfield_slot, ctx.hfield_offset], outputs=[ctx.hfield_pair]
      )
      wp.launch(
        ccd_hfield_kernel_builder(g1, g2, m.opt.ccd_iterations, epa_iterations, geomgeomid, int(m.opt.warn_overflow)),
        dim=min(d.naconmax, d.nworld * count),
        block_dim=m.block_dim.hfield_ccd,
        inputs=[
          m.opt.ccd_tolerance,
          m.opt.fricmix,
          m.opt.solmix,
          m.geom_type,
          m.geom_condim,
          m.geom_dataid,
          m.geom_priority,
          m.geom_solref,
          m.geom_solimp,
          m.geom_size,
          m.geom_rbound,
          m.geom_friction,
          m.geom_margin,
          m.geom_gap,
          m.geom_adhesion,
          m.mesh_vertadr,
          m.mesh_vertnum,
          m.mesh_graphadr,
          m.mesh_hullvertadr,
          m.mesh_extrema,
          m.mesh_vert,
          m.mesh_graph,
          m.mesh_hullblk,
          m.mesh_hulledge_vert,
          m.mesh_hulledge_id,
          m.mesh_polynum,
          m.mesh_polyadr,
          m.mesh_polynormal,
          m.mesh_polyvertadr,
          m.mesh_polyvertnum,
          m.mesh_polyvert,
          m.mesh_polymapadr,
          m.mesh_polymapnum,
          m.mesh_polymap,
          m.hfield_size,
          m.hfield_nrow,
          m.hfield_ncol,
          m.hfield_adr,
          m.hfield_data,
          m.pair_dim,
          m.pair_solref,
          m.pair_solreffriction,
          m.pair_solimp,
          m.pair_margin,
          m.pair_gap,
          m.pair_adhesion,
          m.pair_friction,
          m.mesh_graphvert,
          d.geom_xpos,
          d.geom_xquat,
          d.naconmax,
          d.naccdmax,
          ctx.hfield_npair,
          ctx.hfield_pair,
          ctx.collision_pair,
          ctx.collision_pairid,
          ctx.collision_worldid,
          ctx.epa_vert,
          ctx.epa_vert_index,
          ctx.epa_face,
          ctx.epa_face_normal,
          ctx.epa_face_dist,
          ctx.epa_horizon,
          ctx.nccd,
        ],
        outputs=[
          d.contact.dist,
          d.contact.pos,
          d.contact.frame,
          d.contact.includemargin,
          d.contact.friction,
          d.contact.solref,
          d.contact.solreffriction,
          d.contact.solimp,
          d.contact.dim,
          d.contact.geom,
          d.contact.efc_address,
          d.contact.worldid,
          d.contact.type,
          d.contact.geomcollisionid,
          d.contact.adhesion,
          d.nacon,
          d.overflow,
        ],
      )

  if not convex_types:
    return

  device = d.ncollision.device
  use_extrema = should_use_mesh_extrema(m.mesh_hullvert_p75, m.mesh_hullvert_max, device.is_cuda, device.arch)

  if use_packed:
    # Zero on every call because ctx is reused across steps; bucket_offsets holds
    # per-bucket counts, then exclusive-scan write cursors, then final CSR offsets
    # after scatter advances each cursor to its end.
    ctx.bucket_offsets.zero_()
    pack_block_dim = 1 if device.is_cpu else _PACK_BLOCK_DIM
    num_blocks = (d.naconmax + pack_block_dim - 1) // pack_block_dim
    assert all(0 <= bucket < 64 for _, _, bucket in convex_types)
    eligible = wp.uint64(sum(1 << bucket for _, _, bucket in convex_types))
    wp.launch_tiled(
      _count_convex_pairs,
      dim=num_blocks,
      inputs=[m.geom_type, d.ncollision, ctx.collision_pair, eligible],
      outputs=[ctx.bucket_offsets],
      block_dim=pack_block_dim,
    )
    wp.launch(
      _convex_bucket_offsets,
      dim=1,
      inputs=[m.block_dim.convex_ccd],
      outputs=[ctx.bucket_offsets, ctx.bucket_block_offsets],
    )
    active_buckets = tuple(bucket for _, _, bucket in convex_types)
    wp.launch_tiled(
      _scatter_convex_pairs(active_buckets),
      dim=num_blocks,
      inputs=[m.geom_type, d.ncollision, ctx.collision_pair, eligible],
      outputs=[ctx.bucket_offsets, ctx.packed_candidate_indices],
      block_dim=pack_block_dim,
    )

  if use_split:
    ctx.nepa.zero_()
    split_use_extrema = use_extrema and any(g1 == GeomType.MESH or g2 == GeomType.MESH for g1, g2, _ in convex_types)
    gjk_k = _gjk_kernel_builder(
      m.opt.ccd_iterations,
      use_multiccd,
      m.block_dim.convex_ccd,
      int(m.opt.warn_overflow),
      convex_types,
      use_packed,
      split_use_extrema,
    )
    gjk_grid = ccd_grid_size(gjk_k, d.naconmax, device)
    if use_packed:
      gjk_grid = ((gjk_grid + m.block_dim.convex_ccd - 1) // m.block_dim.convex_ccd) * m.block_dim.convex_ccd
    wp.launch(
      gjk_k,
      dim=gjk_grid,
      block_dim=m.block_dim.convex_ccd,
      inputs=[
        m.opt.ccd_tolerance,
        m.opt.fricmix,
        m.opt.solmix,
        m.geom_type,
        m.geom_condim,
        m.geom_dataid,
        m.geom_priority,
        m.geom_solref,
        m.geom_solimp,
        m.geom_size,
        m.geom_friction,
        m.geom_margin,
        m.geom_gap,
        m.geom_adhesion,
        m.mesh_vertadr,
        m.mesh_vertnum,
        m.mesh_graphadr,
        m.mesh_hullvertadr,
        m.mesh_extrema,
        m.mesh_vert,
        m.mesh_graph,
        m.mesh_hullblk,
        m.mesh_hulledge_vert,
        m.mesh_hulledge_id,
        m.mesh_polynum,
        m.mesh_polyadr,
        m.mesh_polyvertadr,
        m.mesh_polyvertnum,
        m.mesh_polyvert,
        m.mesh_polymapadr,
        m.mesh_polymapnum,
        m.mesh_polymap,
        m.pair_dim,
        m.pair_solref,
        m.pair_solreffriction,
        m.pair_solimp,
        m.pair_margin,
        m.pair_gap,
        m.pair_adhesion,
        m.pair_friction,
        m.mesh_graphvert,
        d.geom_xpos,
        d.geom_xquat,
        d.naconmax,
        d.naccdmax,
        d.ncollision,
        gjk_grid,
        ctx.collision_pair,
        ctx.collision_pairid,
        ctx.collision_worldid,
        # Unused non-None placeholder when packed buffers are not allocated.
        ctx.packed_candidate_indices if use_packed else ctx.nccd,
        ctx.bucket_offsets if use_packed else ctx.nccd,
        ctx.bucket_block_offsets if use_packed else ctx.nccd,
      ],
      outputs=[
        d.contact.dist,
        d.contact.pos,
        d.contact.frame,
        d.contact.includemargin,
        d.contact.friction,
        d.contact.solref,
        d.contact.solreffriction,
        d.contact.solimp,
        d.contact.dim,
        d.contact.geom,
        d.contact.efc_address,
        d.contact.worldid,
        d.contact.type,
        d.contact.geomcollisionid,
        d.contact.adhesion,
        d.nacon,
        d.overflow,
        ctx.nepa,
        ctx.epa_collisionid,
        ctx.epa_meta,
        ctx.epa_dist,
        ctx.epa_x1,
        ctx.epa_x2,
        ctx.epa_simplex1,
        ctx.epa_simplex2,
        ctx.epa_simplex_index1,
        ctx.epa_simplex_index2,
      ],
    )
    epa_k = _epa_kernel_builder(
      epa_iterations,
      use_multiccd,
      m.block_dim.convex_ccd,
      int(m.opt.warn_overflow),
      convex_types,
      split_use_extrema,
    )
    epa_grid = min(ccd_grid_size(epa_k, d.naccdmax, device), ctx.epa_vert.shape[0])
    wp.launch(
      epa_k,
      dim=epa_grid,
      block_dim=m.block_dim.convex_ccd,
      inputs=[
        m.opt.ccd_tolerance,
        m.opt.fricmix,
        m.opt.solmix,
        m.geom_condim,
        m.geom_dataid,
        m.geom_priority,
        m.geom_solref,
        m.geom_solimp,
        m.geom_size,
        m.geom_friction,
        m.geom_margin,
        m.geom_gap,
        m.geom_adhesion,
        m.mesh_vertadr,
        m.mesh_vertnum,
        m.mesh_graphadr,
        m.mesh_hullvertadr,
        m.mesh_extrema,
        m.mesh_vert,
        m.mesh_graph,
        m.mesh_hullblk,
        m.mesh_hulledge_vert,
        m.mesh_hulledge_id,
        m.mesh_polynum,
        m.mesh_polyadr,
        m.mesh_polynormal,
        m.mesh_polyvertadr,
        m.mesh_polyvertnum,
        m.mesh_polyvert,
        m.mesh_polymapadr,
        m.mesh_polymapnum,
        m.mesh_polymap,
        m.pair_dim,
        m.pair_solref,
        m.pair_solreffriction,
        m.pair_solimp,
        m.pair_margin,
        m.pair_gap,
        m.pair_adhesion,
        m.pair_friction,
        m.mesh_graphvert,
        d.geom_xpos,
        d.geom_xquat,
        d.naconmax,
        d.naccdmax,
        epa_grid,
        ctx.collision_pair,
        ctx.collision_pairid,
        ctx.collision_worldid,
        ctx.epa_vert,
        ctx.epa_vert_index,
        ctx.epa_face,
        ctx.epa_face_normal,
        ctx.epa_face_dist,
        ctx.epa_horizon,
        ctx.multiccd_polygon,
        ctx.multiccd_clipped,
        ctx.multiccd_pnormal,
        ctx.multiccd_pdist,
        ctx.multiccd_idx1,
        ctx.multiccd_idx2,
        ctx.multiccd_n1,
        ctx.multiccd_n2,
        ctx.multiccd_edge,
        ctx.multiccd_endvert,
        ctx.multiccd_face1,
        ctx.multiccd_face2,
        ctx.nepa,
        ctx.epa_collisionid,
        ctx.epa_meta,
        ctx.epa_dist,
        ctx.epa_x1,
        ctx.epa_x2,
        ctx.epa_simplex1,
        ctx.epa_simplex2,
        ctx.epa_simplex_index1,
        ctx.epa_simplex_index2,
      ],
      outputs=[
        d.contact.dist,
        d.contact.pos,
        d.contact.frame,
        d.contact.includemargin,
        d.contact.friction,
        d.contact.solref,
        d.contact.solreffriction,
        d.contact.solimp,
        d.contact.dim,
        d.contact.geom,
        d.contact.efc_address,
        d.contact.worldid,
        d.contact.type,
        d.contact.geomcollisionid,
        d.contact.adhesion,
        d.nacon,
        d.overflow,
      ],
    )
    return

  # 1-stage fused path: single packed launch when use_packed, else direct per-pair-type launch
  launch_batches = (convex_types,) if use_packed else tuple((pt,) for pt in convex_types)
  for pair_types in launch_batches:
    pair_has_mesh = any(g1 == GeomType.MESH or g2 == GeomType.MESH for g1, g2, _ in pair_types)
    ccd_k = ccd_kernel_builder(
      m.opt.ccd_iterations,
      epa_iterations,
      use_multiccd,
      m.block_dim.convex_ccd,
      int(m.opt.warn_overflow),
      pair_types,
      use_packed,
      use_extrema and pair_has_mesh,
    )
    ccd_grid = ccd_grid_size(ccd_k, d.naconmax, device)
    if use_packed:
      ccd_grid = ((ccd_grid + m.block_dim.convex_ccd - 1) // m.block_dim.convex_ccd) * m.block_dim.convex_ccd
    if ctx.epa_vert.shape[0] < d.naccdmax:
      # a scratch row per thread; _ccd_scratch_rows is a multiple of block_dim when < naccdmax
      ccd_grid = min(ccd_grid, ctx.epa_vert.shape[0])
    assert not use_packed or (ccd_grid >= m.block_dim.convex_ccd and ccd_grid % m.block_dim.convex_ccd == 0)
    wp.launch(
      ccd_k,
      dim=ccd_grid,
      block_dim=m.block_dim.convex_ccd,
      inputs=[
        m.opt.ccd_tolerance,
        m.opt.fricmix,
        m.opt.solmix,
        m.geom_type,
        m.geom_condim,
        m.geom_dataid,
        m.geom_priority,
        m.geom_solref,
        m.geom_solimp,
        m.geom_size,
        m.geom_friction,
        m.geom_margin,
        m.geom_gap,
        m.geom_adhesion,
        m.mesh_vertadr,
        m.mesh_vertnum,
        m.mesh_graphadr,
        m.mesh_hullvertadr,
        m.mesh_extrema,
        m.mesh_vert,
        m.mesh_graph,
        m.mesh_hullblk,
        m.mesh_hulledge_vert,
        m.mesh_hulledge_id,
        m.mesh_polynum,
        m.mesh_polyadr,
        m.mesh_polynormal,
        m.mesh_polyvertadr,
        m.mesh_polyvertnum,
        m.mesh_polyvert,
        m.mesh_polymapadr,
        m.mesh_polymapnum,
        m.mesh_polymap,
        m.pair_dim,
        m.pair_solref,
        m.pair_solreffriction,
        m.pair_solimp,
        m.pair_margin,
        m.pair_gap,
        m.pair_adhesion,
        m.pair_friction,
        m.mesh_graphvert,
        d.geom_xpos,
        d.geom_xquat,
        d.naconmax,
        d.naccdmax,
        d.ncollision,
        ccd_grid,
        ctx.collision_pair,
        ctx.collision_pairid,
        ctx.collision_worldid,
        ctx.epa_vert,
        ctx.epa_vert_index,
        ctx.epa_face,
        ctx.epa_face_normal,
        ctx.epa_face_dist,
        ctx.epa_horizon,
        ctx.multiccd_polygon,
        ctx.multiccd_clipped,
        ctx.multiccd_pnormal,
        ctx.multiccd_pdist,
        ctx.multiccd_idx1,
        ctx.multiccd_idx2,
        ctx.multiccd_n1,
        ctx.multiccd_n2,
        ctx.multiccd_edge,
        ctx.multiccd_endvert,
        ctx.multiccd_face1,
        ctx.multiccd_face2,
        ctx.nccd,
        # Unused non-None placeholder when packed buffers are not allocated.
        ctx.packed_candidate_indices if use_packed else ctx.nccd,
        ctx.bucket_offsets if use_packed else ctx.nccd,
        ctx.bucket_block_offsets if use_packed else ctx.nccd,
      ],
      outputs=[
        d.contact.dist,
        d.contact.pos,
        d.contact.frame,
        d.contact.includemargin,
        d.contact.friction,
        d.contact.solref,
        d.contact.solreffriction,
        d.contact.solimp,
        d.contact.dim,
        d.contact.geom,
        d.contact.efc_address,
        d.contact.worldid,
        d.contact.type,
        d.contact.geomcollisionid,
        d.contact.adhesion,
        d.nacon,
        d.overflow,
      ],
    )
