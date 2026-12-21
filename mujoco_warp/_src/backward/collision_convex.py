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
"""Adjoints for convex and heightfield contact geometry."""

import warp as wp

from mujoco_warp._src import collision_convex
from mujoco_warp._src import collision_core
from mujoco_warp._src import collision_gjk
from mujoco_warp._src import collision_primitive_core
from mujoco_warp._src import math
from mujoco_warp._src.backward import collision_gjk as collision_gjk_bwd
from mujoco_warp._src.backward.types import ClipWorkspace
from mujoco_warp._src.backward.types import CollisionBackwardContext
from mujoco_warp._src.collision_convex import _HFIELD_CLIP
from mujoco_warp._src.collision_convex import _HFIELD_EDGE
from mujoco_warp._src.collision_convex import _HFIELD_FACE
from mujoco_warp._src.collision_convex import _hfield_capsule_feature
from mujoco_warp._src.collision_convex import _hfield_clipped_capsule
from mujoco_warp._src.collision_convex import _hfield_edge_vertices
from mujoco_warp._src.collision_convex import _hfield_face_normal
from mujoco_warp._src.collision_convex import _hfield_filter
from mujoco_warp._src.collision_convex import _hfield_flat_contact
from mujoco_warp._src.collision_convex import _hfield_next_prism
from mujoco_warp._src.collision_convex import _hfield_plane
from mujoco_warp._src.collision_convex import _hfield_prism_contacts
from mujoco_warp._src.collision_convex import _hfield_shared_tangents
from mujoco_warp._src.collision_convex import _hfield_subgrid
from mujoco_warp._src.collision_convex import _HfieldContacts
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_core import epa_horizon_size
from mujoco_warp._src.collision_core import geom_collision_pair
from mujoco_warp._src.collision_driver import MJ_COLLISION_TABLE
from mujoco_warp._src.collision_gjk import _get_face_verts
from mujoco_warp._src.math import make_frame
from mujoco_warp._src.math import upper_trid_index
from mujoco_warp._src.types import MJ_MAX_EPAFACES
from mujoco_warp._src.types import MJ_MAXCONPAIR
from mujoco_warp._src.types import MJ_MAXVAL
from mujoco_warp._src.types import CollisionType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import GeomType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import mat43
from mujoco_warp._src.types import mat63
from mujoco_warp._src.types import vec12
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": True})


_JUNK_DIST = 0.5 * MJ_MAXVAL


# Packed feature case: tag, GJK dimension, capsule endpoint signs, and distance sign.
CASE_DEAD = wp.constant(0)
CASE_FROZEN = wp.constant(1)
CASE_GJK_FEATURE = wp.constant(2)
CASE_PLANE = wp.constant(3)
CASE_EPA = wp.constant(4)
CASE_FACE = wp.constant(5)
CASE_SUPPORT = wp.constant(6)
CASE_CAPSULE = wp.constant(7)
CASE_TAG_MASK = wp.constant(7)
CASE_DIM_MASK = wp.constant(3)
CASE_DIM_SHIFT = wp.constant(3)
CASE_SIGN_SHIFT = wp.constant(5)
CASE_NEG_BIT = wp.constant(1 << 11)
CASE_EPA_RAY_BIT = wp.constant(1 << 12)
CASE_SURFACE_FACE_BIT = wp.constant(1 << 13)


def _smooth_convex_pair(geomtype0: int, geomtype1: int) -> bool:
  """Both support maps have no discrete features to recover."""
  smooth = (GeomType.SPHERE, GeomType.ELLIPSOID)
  return geomtype0 in smooth and geomtype1 in smooth


@wp.func
def _smooth_witness_normal(geom: Geom, geomtype: int, point: wp.vec3) -> wp.vec3:
  """Recover an outward normal where forward's support witnesses coincide."""
  offset = point - geom.pos
  if geomtype == GeomType.ELLIPSOID:
    local = wp.transpose(geom.rot) @ offset
    return wp.normalize(geom.rot @ collision_gjk_bwd.ellipsoid_normal(local, geom.size, geom.margin))
  if geomtype == GeomType.CAPSULE:
    axis = geom.rot[:, 2]
    return wp.normalize(offset - axis * wp.clamp(wp.dot(offset, axis), -geom.size[1], geom.size[1]))
  if geomtype == GeomType.SPHERE:
    return wp.normalize(offset)
  return wp.vec3()


@wp.func
def _closest_boundary(face: wp.array[wp.vec3], count: int, target: wp.vec3) -> tuple[int, int, float]:
  """Find the edge containing a clipped point and the nearest endpoint."""
  edge, vertex = int(0), int(0)
  best, nearest = float(MJ_MAXVAL), float(MJ_MAXVAL)
  for i in range(count):
    a, b = face[i], face[(i + 1) % count]
    _point, distance = math.closest_segment_point_and_dist(a, b, target)
    if distance < best:
      edge, best = i, distance
    distance = wp.length_sq(a - target)
    if distance < nearest:
      vertex, nearest = i, distance
  return edge, vertex, nearest


@wp.func
def _clip_feature(
  # In:
  workspace: ClipWorkspace,
  row: int,
  slot: int,
  epa_index: wp.array[int],
  epa_face: int,
  point0: wp.vec3,
  point1: wp.vec3,
  geom0: Geom,
  geom1: Geom,
  kind0: int,
  kind1: int,
) -> tuple[wp.vec4i, wp.mat33, wp.mat33]:
  """Recover the selected polygon vertex or intersection from the forward clipping planes."""
  face = collision_gjk._get_face_verts(epa_face)
  n0, ids0 = collision_gjk._feature_dim(face, epa_index, 0)
  n1, ids1 = collision_gjk._feature_dim(face, epa_index, 1)
  face0 = workspace.multiccd_face1[row]
  face1 = workspace.multiccd_face2[row]
  count0, count1, flip, _normal, n, dir = collision_gjk._multicontact_faces(
    workspace.multiccd_idx1[row],
    workspace.multiccd_idx2[row],
    workspace.multiccd_n1[row],
    workspace.multiccd_n2[row],
    workspace.multiccd_edge[row],
    workspace.multiccd_endvert[row],
    face0,
    face1,
    n0,
    ids0,
    n1,
    ids1,
    point0,
    point1,
    geom0,
    geom1,
    kind0,
    kind1,
    False,
  )
  if count0 < 0:
    return wp.vec4i(), wp.mat33(), wp.mat33()
  if flip:
    ref, inc = geom1, geom0
    f0, f1 = face1, face0
    nr, ni = count1, count0
    incident_type = kind0
  else:
    ref, inc = geom0, geom1
    f0, f1 = face0, face1
    nr, ni = count0, count1
    incident_type = kind1
  margin = 0.5 * (geom0.margin + geom1.margin)
  if ni == 2:
    count, w0, _w1, dist = collision_gjk._edge_clip(f0, nr, f1, n, dir, margin)
  else:
    count, w0, _w1, dist = collision_gjk._polygon_clip(
      workspace.multiccd_pnormal[row],
      workspace.multiccd_pdist[row],
      f0,
      nr,
      f1,
      ni,
      n,
      dir,
      margin,
      workspace.multiccd_polygon[row],
      workspace.multiccd_clipped[row],
    )
  if count == 0:
    return wp.vec4i(), wp.mat33(), wp.mat33()
  if slot < 0 or slot >= count or wp.abs(wp.dot(n, dir)) < 1.0e-6:
    return wp.vec4i(0, 0, -1, 0), wp.mat33(), wp.mat33()

  # Undo _witness_on_face's normal projection to identify the incident vertex.
  projected = w0[slot]
  v = projected - n * (dist[slot] / wp.dot(n, dir))
  e0, k0, err0 = _closest_boundary(f0, nr, projected)
  e1, k1, err1 = _closest_boundary(f1, ni, v)
  tol2 = 1.0e-11 * wp.max(1.0e-6, wp.max(wp.length_sq(f0[0]), wp.length_sq(v)))
  mode = int(2)
  if err1 <= tol2:
    mode = 1
    e1 = k1
  elif ni > 2 and err0 <= tol2:
    mode = 3
    e0 = k0

  # Keep points and directions in their own body frames. A round generator
  # also moves with the other body's face normal, so retain its endpoint sign.
  rot0, rot1 = wp.transpose(ref.rot), wp.transpose(inc.rot)
  local0 = wp.matrix_from_rows(rot0 @ (f0[e0] - ref.pos), rot0 @ (f0[(e0 + 1) % nr] - ref.pos), rot0 @ n)
  local1 = wp.matrix_from_rows(rot1 @ (f1[e1] - inc.pos), rot1 @ (f1[(e1 + 1) % ni] - inc.pos), rot1 @ dir)
  generator = int(0)
  if ni == 2 and (incident_type == GeomType.CYLINDER or incident_type == GeomType.CAPSULE):
    generator = wp.where(e1 == 0, -1, 1)
  return wp.vec4i(flip, generator, mode, int(ni == 2)), local0, local1


@wp.func
def _clip_geometry(
  # In:
  ref: Geom,
  inc: Geom,
  kind: int,
  feature: wp.vec4i,
  local0: wp.mat33,
  local1: wp.mat33,
) -> tuple[float, wp.vec3, wp.mat33]:
  """Differentiate the retained clipping construction, keeping the contributing edges fixed."""
  n = ref.rot @ local0[2]
  direction = -n if feature[3] else inc.rot @ local1[2]
  a = ref.pos + ref.rot @ local0[0]
  p = inc.pos + inc.rot @ local1[0]
  q = inc.pos + inc.rot @ local1[1]
  if feature[1] != 0:
    axis = inc.rot[:, 2]
    radial = n
    if kind == GeomType.CYLINDER:
      radial = wp.normalize(n - axis * wp.dot(axis, n))
    center = inc.pos - inc.size[0] * radial
    extent = float(feature[1]) * inc.size[1] * axis
    p, q = center + extent, center - extent

  v = p
  if feature[2] == 2:
    # The incident edge crosses a side plane of the reference polygon.
    b = ref.pos + ref.rot @ local0[1]
    plane = wp.cross(b - a, n)
    denom = wp.dot(plane, q - p)
    if wp.abs(denom) <= 1.0e-10:
      return MJ_MAXVAL, wp.vec3(), wp.mat33()
    v = p + wp.dot(a - p, plane) / denom * (q - p)
  elif feature[2] == 3:
    # Two reference edges meet inside the incident face.
    v = a + n * (wp.dot(p - a, direction) / wp.dot(n, direction))
  w0, w1, distance = collision_gjk._witness_on_face(v, a, n, direction)
  normal = direction if feature[0] else -direction
  return distance, 0.5 * (w0 + w1), make_frame(normal)


@wp.func
def _valid_contact(
  # In:
  dist: float,
  pos: wp.vec3,
  frame: wp.mat33,
  recorded_dist: float,
  recorded_pos: wp.vec3,
  normal: wp.vec3,
  tolerance: float,
  scale: float,
) -> bool:
  """Require agreement with the recorded contact at CCD precision before taking a VJP."""
  eps = wp.max(8.0 * tolerance, 2.0e-6 * scale)
  return (
    wp.abs(dist - recorded_dist) <= eps
    and wp.length_sq(pos - recorded_pos) <= eps * wp.max(scale, eps)
    and wp.dot(frame[0], normal) > 0.99
  )


@wp.func
def _convex_replay(
  # In:
  geom0: Geom,
  geom1: Geom,
  geomtype0: int,
  geomtype1: int,
  reference: wp.vec3,
  feature: wp.vec4i,
  local0: wp.mat33,
  local1: wp.mat33,
) -> tuple[float, wp.vec3, wp.mat33]:
  """Replay one retained contact without differentiating search or feature selection."""
  if feature[2] > 0:
    if feature[0]:
      return _clip_geometry(geom1, geom0, geomtype0, feature, local0, local1)
    return _clip_geometry(geom0, geom1, geomtype1, feature, local0, local1)
  query0, query1 = geom0, geom1
  kind0, kind1 = geomtype0, geomtype1
  if geomtype0 == GeomType.MESH:
    query0 = collision_gjk_bwd._mesh_feature(geom0, local0, feature[0])
    kind0 = GeomType.HFIELD.value
  if geomtype1 == GeomType.MESH:
    query1 = collision_gjk_bwd._mesh_feature(geom1, local1, feature[1])
    kind1 = GeomType.HFIELD.value
  dist, point0, point1, normal = collision_gjk._contact_geometry(query0, query1, kind0, kind1, feature, reference)
  return dist, 0.5 * (point0 + point1), make_frame(normal)


@wp.func
def convex_contract(
  # In:
  pos0: wp.vec3,
  quat0: wp.quat,
  pos1: wp.vec3,
  quat1: wp.quat,
  size0: wp.vec3,
  size1: wp.vec3,
  type0: int,
  type1: int,
  local0: wp.mat33,
  local1: wp.mat33,
  normal: wp.vec3,
  feature: wp.vec4i,
  pos_bar: wp.vec3,
  dist_bar: float,
  frame_bar: wp.mat33,
):
  """Contract the contact geometry with its position, distance and frame seeds."""
  geom0, geom1 = Geom(), Geom()
  # Use forward CCD's translated origin for the contact geometry as well as its search.
  geom0.pos = wp.vec3()
  geom0.rot = math.quat_to_mat(quat0)
  geom0.size = size0
  geom1.pos = pos1 - pos0
  geom1.rot = math.quat_to_mat(quat1)
  geom1.size = size1
  dist, pos, frame = _convex_replay(geom0, geom1, type0, type1, normal, feature, local0, local1)
  return wp.dot(pos + pos0, pos_bar) + dist * dist_bar + wp.ddot(frame, frame_bar)


@cache_kernel
def _convex_witness(geomtype0: int, geomtype1: int, multiccd: bool = False, extrema: bool = False):
  """Recover support features and refine the forward contact normal."""
  smooth_pair = _smooth_convex_pair(geomtype0, geomtype1)
  clip_pair = collision_convex._pair_uses_multiccd(geomtype0, geomtype1, multiccd)

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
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
    mesh_graphvert: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    contact_dist_in: wp.array[float],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_includemargin_in: wp.array[float],
    contact_geom_in: wp.array[wp.vec2i],
    contact_worldid_in: wp.array[int],
    contact_geomcollisionid_in: wp.array[int],
    nacon_in: wp.array[int],
    # In:
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_face_normal_in: wp.array2d[wp.vec3],
    epa_face_dist_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    clip: ClipWorkspace,
    workers: int,
    gjk_iterations: int,
    epa_iterations: int,
    # Data out:
    overflow_out: wp.array[int],
    # Out:
    normal_out: wp.array[wp.vec3],
    feature_out: wp.array[wp.vec4i],
    vertices_out: wp.array2d[wp.mat33],
  ):
    thread = wp.tid()
    # A thread owns its EPA and clipping scratch for the entire grid-stride loop.
    for cid in range(thread, wp.min(nacon_in[0], contact_pos_in.shape[0]), workers):
      g0, g1 = contact_geom_in[cid][0], contact_geom_in[cid][1]
      if g0 < 0 or g1 < 0:
        continue
      if geom_type[g0] != wp.static(geomtype0) or geom_type[g1] != wp.static(geomtype1):
        continue
      feature_out[cid] = wp.vec4i(0, 0, -1, 0)
      worldid = contact_worldid_in[cid]
      margin = contact_includemargin_in[cid]
      geom0, geom1 = collision_core.geom_collision_pair_from_types(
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
        wp.static(geomtype0),
        wp.static(geomtype1),
        contact_geom_in[cid],
        worldid,
      )
      geom0.margin = margin
      geom1.margin = margin
      geom1.pos = geom1.pos - geom0.pos
      geom0.pos = wp.vec3()
      normal = contact_frame_in[cid][0]
      if wp.length_sq(normal) == 0.0:
        # At exact tangency the forward witnesses coincide. A smooth surface still
        # determines the signed-distance normal at their common point.
        point = contact_pos_in[cid] - geom_xpos_in[worldid, g0]
        normal = _smooth_witness_normal(geom0, wp.static(geomtype0), point)
        if wp.length_sq(normal) == 0.0:
          normal = -_smooth_witness_normal(geom1, wp.static(geomtype1), point)
        if wp.length_sq(normal) == 0.0:
          continue
      if wp.static(smooth_pair):
        # Smooth support maps need no GJK/EPA feature search.
        feature = wp.vec4i()
        normal_out[cid] = collision_gjk._refine_normal(
          geom0, geom1, wp.static(geomtype0), wp.static(geomtype1), feature, normal, gjk_iterations
        )
        feature_out[cid] = feature
        continue
      # A retained contact already passed the cutoff, so no gap lookup is needed.
      tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
      needs_epa, dist, count, point0, point1, result, geom0, geom1 = collision_gjk.gjk_phase(
        tolerance,
        collision_gjk.FLOAT_MAX,
        gjk_iterations,
        geom0,
        geom1,
        wp.static(geomtype0),
        wp.static(geomtype1),
        geom0.pos,
        geom1.pos,
        wp.static(extrema),
      )
      points0 = result.simplex1
      points1 = result.simplex2
      indices0 = result.simplex_index1
      indices1 = result.simplex_index2
      dim = int(result.dim)
      rowid, closest_idx = int(-1), int(-1)
      if needs_epa:
        rowid = thread
        dist, count, point0, point1, closest_idx, witness_idx = collision_gjk.epa_phase(
          tolerance,
          epa_iterations,
          result,
          geom0,
          geom1,
          wp.static(geomtype0),
          wp.static(geomtype1),
          epa_vert_in[rowid],
          epa_vert_index_in[rowid],
          epa_face_in[rowid],
          epa_face_normal_in[rowid],
          epa_face_dist_in[rowid],
          epa_horizon_in[rowid],
          False,
          wp.static(extrema),
          worldid,
          overflow_out,
        )
        if witness_idx < 0:
          continue
        vertices = _get_face_verts(epa_face_in[rowid, witness_idx])
        points0, points1 = mat43(), mat43()
        indices0, indices1 = wp.vec4i(), wp.vec4i()
        dim = 3
        for i in range(3):
          vertex = 2 * vertices[i]
          points0[i] = epa_vert_in[rowid, vertex]
          points1[i] = epa_vert_in[rowid, vertex + 1]
          indices0[i] = epa_vert_index_in[rowid, vertex]
          indices1[i] = epa_vert_index_in[rowid, vertex + 1]
        tolerance = wp.max(tolerance, collision_gjk.MIN_EPATOL)
      elif wp.static(clip_pair):
        if dist < 0.0 and result.dim > 0:
          rowid = thread
          closest_idx = collision_gjk._gjk_simplex_to_epa(
            result, epa_vert_in[rowid], epa_vert_index_in[rowid], epa_face_in[rowid]
          )
      if count == 0 or dim == 0:
        continue
      reference_dist = contact_dist_in[cid]
      reference_point = contact_pos_in[cid] - geom_xpos_in[worldid, g0]
      scale = wp.max(wp.length(geom1.pos), wp.length(geom0.size) + wp.length(geom1.size))
      local0, local1 = wp.mat33(), wp.mat33()
      if wp.static(clip_pair):
        if dist < 0.0 and closest_idx >= 0:
          clip_id, local0, local1 = _clip_feature(
            clip,
            rowid,
            contact_geomcollisionid_in[cid],
            epa_vert_index_in[rowid],
            epa_face_in[rowid, closest_idx],
            point0,
            point1,
            geom0,
            geom1,
            wp.static(geomtype0),
            wp.static(geomtype1),
          )
          if clip_id[2] != 0:
            if clip_id[2] > 0:
              dc, pc, fc = _convex_replay(
                geom0, geom1, wp.static(geomtype0), wp.static(geomtype1), normal, clip_id, local0, local1
              )
              if _valid_contact(dc, pc, fc, reference_dist, reference_point, normal, tolerance, scale):
                vertices_out[cid, 0] = local0
                vertices_out[cid, 1] = local1
                normal_out[cid] = normal
                feature_out[cid] = clip_id
            continue

      feature = wp.vec4i(
        collision_gjk._simplex_feature(geom0, wp.static(geomtype0), points0, indices0, dim),
        collision_gjk._simplex_feature(geom1, wp.static(geomtype1), points1, indices1, dim),
        0,
        0,
      )
      query0, query1 = geom0, geom1
      if wp.static(geomtype0 == GeomType.MESH):
        local0 = collision_gjk_bwd._mesh_vertices(geom0, indices0, dim)
        query0 = collision_gjk_bwd._mesh_feature(geom0, local0, 0)
      if wp.static(geomtype1 == GeomType.MESH):
        local1 = collision_gjk_bwd._mesh_vertices(geom1, indices1, dim)
        query1 = collision_gjk_bwd._mesh_feature(geom1, local1, 0)
      ends = collision_gjk_bwd._segment_ends(query0, query1, wp.static(geomtype0), wp.static(geomtype1), feature)
      if ends[2] != 0:
        continue
      feature[0] = collision_gjk_bwd._end_feature(wp.static(geomtype0), feature[0], ends[0])
      feature[1] = collision_gjk_bwd._end_feature(wp.static(geomtype1), feature[1], ends[1])
      if wp.static(geomtype0 == GeomType.MESH):
        query0 = collision_gjk_bwd._mesh_feature(geom0, local0, ends[0])
      if wp.static(geomtype1 == GeomType.MESH):
        query1 = collision_gjk_bwd._mesh_feature(geom1, local1, ends[1])
      kind0 = wp.static(GeomType.HFIELD.value if geomtype0 == GeomType.MESH else geomtype0)
      kind1 = wp.static(GeomType.HFIELD.value if geomtype1 == GeomType.MESH else geomtype1)
      feature = collision_gjk._cap_features(
        query0,
        query1,
        kind0,
        kind1,
        feature,
        normal,
        reference_dist,
        reference_point,
        wp.max(tolerance, collision_gjk.MIN_EPATOL),
      )
      refined = collision_gjk._refine_normal(query0, query1, kind0, kind1, feature, normal, gjk_iterations)
      distance, p0, p1, n = collision_gjk._contact_geometry(query0, query1, kind0, kind1, feature, refined)
      if not _valid_contact(
        distance, 0.5 * (p0 + p1), make_frame(n), reference_dist, reference_point, normal, tolerance, scale
      ):
        continue
      if wp.static(geomtype0 == GeomType.MESH):
        vertices_out[cid, 0] = local0
      if wp.static(geomtype1 == GeomType.MESH):
        vertices_out[cid, 1] = local1
      normal_out[cid] = refined
      feature_out[cid] = feature

  return kernel


def convex_contact_witness(m: Model, d: Data, ctx: CollisionBackwardContext, geomtype0: int, geomtype1: int):
  """Recover one convex pair's active features in reusable backward scratch."""
  device = d.qpos.device
  extrema = geomtype1 == GeomType.MESH and collision_convex.should_use_mesh_extrema(
    m.mesh_hullvert_p75, m.mesh_hullvert_max, device.is_cuda, device.arch
  )
  workers = d.naconmax if _smooth_convex_pair(geomtype0, geomtype1) else ctx.epa_vert.shape[0]
  wp.launch(
    _convex_witness(geomtype0, geomtype1, not bool(m.opt.disableflags & DisableBit.MULTICCD), extrema),
    dim=workers,
    inputs=[
      m.opt.ccd_tolerance,
      m.geom_type,
      m.geom_dataid,
      m.geom_size,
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
      m.mesh_graphvert,
      d.geom_xpos,
      d.geom_xquat,
      d.contact.dist,
      d.contact.pos,
      d.contact.frame,
      d.contact.includemargin,
      d.contact.geom,
      d.contact.worldid,
      d.contact.geomcollisionid,
      d.nacon,
      ctx.epa_vert,
      ctx.epa_vert_index,
      ctx.epa_face,
      ctx.epa_face_normal,
      ctx.epa_face_dist,
      ctx.epa_horizon,
      ctx.clip,
      workers,
      ctx.gjk_iterations,
      ctx.epa_iterations,
    ],
    outputs=[ctx.overflow, ctx.normal, ctx.contact_feature, ctx.vertices],
    block_dim=m.block_dim.convex_ccd,
  )


def convex_pairs(m: Model) -> tuple:
  """Return the model's convex pairs, including heightfields and any box-box CCD."""
  pair_counts = m.geom_pair_type_count
  return tuple(
    pair
    for pair, kind in MJ_COLLISION_TABLE.items()
    if kind == CollisionType.CONVEX
    and pair_counts[upper_trid_index(len(GeomType), pair[0].value, pair[1].value)]
    and not (pair == (GeomType.BOX, GeomType.BOX) and m.opt.disableflags & DisableBit.NATIVECCD)
  )


def create_collision_backward_context(m: Model, d: Data, nprobe: int | None = None) -> CollisionBackwardContext | None:
  """Creates shared feature-recovery scratch for convex rigid and flex contacts."""
  pairs = convex_pairs(m)
  needs_flex_probe = bool(
    m.nflex and (m.has_3d_flex or m.has_flex_selfcollide or m.nflex > 1 or m.nmesh or m.has_ellipsoid_geom)
  )
  if not pairs and not needs_flex_probe:
    return None
  naconmax = d.contact.pos.shape[0]
  nflex = naconmax if needs_flex_probe else 0
  nconvex = naconmax if needs_flex_probe or any(pair[0] != GeomType.HFIELD for pair in pairs) else 0
  nhfield = naconmax if any(pair[0] == GeomType.HFIELD for pair in pairs) else 0
  needs_convex_probe = any(first != GeomType.HFIELD and not _smooth_convex_pair(first, second) for first, second in pairs)
  gjk_iterations = int(m.opt.ccd_iterations)
  epa_iterations = int(m.opt.ccd_iterations)
  if nprobe is None:
    rows = collision_convex._ccd_scratch_rows(m, d)
    if nhfield:
      rows *= 4
    nprobe = max(nflex, min(naconmax, max(1, rows))) if needs_convex_probe or nhfield or nflex else 0
  if nprobe < nflex:
    raise ValueError("flex feature recovery requires naconmax scratch rows")
  if needs_convex_probe and naconmax and nprobe < 1:
    raise ValueError("convex feature recovery requires at least one scratch row")
  clip = ClipWorkspace()
  npoly, ndeg = collision_core.multiccd_scratch_dims(m, pairs)
  if npoly:
    collision_core.allocate_multiccd_scratch(clip, nprobe, npoly, ndeg)
  nvertices = nconvex if npoly or any(b == GeomType.MESH for _, b in pairs) else 0
  return CollisionBackwardContext(
    normal=wp.empty(nconvex, dtype=wp.vec3),
    contact_feature=wp.empty(nconvex, dtype=wp.vec4i),
    vertices=wp.empty((nvertices, 2), dtype=wp.mat33),
    clip=clip,
    case=wp.zeros(nhfield, dtype=int),
    prism=wp.zeros(nhfield, dtype=wp.mat33),
    top=wp.zeros(nhfield, dtype=wp.mat33),
    feature=wp.zeros(nhfield, dtype=wp.vec4i),
    direction=wp.zeros(nhfield, dtype=wp.mat33),
    reference=wp.zeros(nhfield, dtype=wp.vec3),
    closest_prism=wp.empty(nhfield, dtype=wp.mat33),
    closest_direction=wp.empty(nhfield, dtype=wp.mat33),
    closest_feature=wp.empty(nhfield, dtype=wp.vec4i),
    epa_vert=wp.empty(shape=(nprobe, 10 + 2 * epa_iterations), dtype=wp.vec3),
    epa_vert_index=wp.empty(shape=(nprobe, 10 + 2 * epa_iterations), dtype=int),
    epa_face=wp.empty(shape=(nprobe, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=int),
    epa_face_normal=wp.empty(shape=(nprobe, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=wp.vec3),
    epa_face_dist=wp.empty(shape=(nprobe, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=float),
    epa_horizon=wp.empty(shape=(nprobe, epa_horizon_size(epa_iterations)), dtype=int),
    probe_count=wp.zeros(1, dtype=int),
    overflow=wp.zeros(d.nworld, dtype=int),
    gjk_iterations=gjk_iterations,
    epa_iterations=epa_iterations,
    flex_vertices=wp.empty(nflex * 8, dtype=wp.vec3),
    flex_feature0=wp.empty(nflex, dtype=wp.vec3i),
    flex_feature1=wp.empty(nflex, dtype=wp.vec3i),
    flex_weight0=wp.empty(nflex, dtype=wp.vec4),
    flex_weight1=wp.empty(nflex, dtype=wp.vec4),
    flex_valid=wp.zeros(nflex, dtype=bool),
  )


@wp.func
def _hfield_simplex(
  # In:
  geom2: Geom,
  geomtype2: int,
  reference: wp.vec3,
  result: collision_gjk.GJKResult,
  is_gjk: bool,
  face_vertices: wp.vec3i,
  epa_vert: wp.array[wp.vec3],
  epa_vert_index: wp.array[int],
) -> tuple[bool, wp.mat33, wp.mat33, wp.vec4i]:
  """Recover prism points, support directions, and support IDs of a GJK simplex or EPA face."""
  prism = wp.mat33()
  directions = wp.mat33()
  features = wp.vec4i(-1, -1, -1, -1)
  axial_cap = bool(False)
  if geomtype2 == GeomType.CYLINDER and geom2.margin == 0.0:
    local_ref = wp.transpose(geom2.rot) @ wp.normalize(reference)
    axial_cap = local_ref[2] != 0.0 and wp.length_sq(wp.vec2(local_ref[0], local_ref[1])) <= collision_gjk._NORMAL_EPS2
  for k in range(3):
    if is_gjk:
      vertex = wp.min(k, result.dim - 1)
      point1 = result.simplex1[vertex]
      point2 = result.simplex2[vertex]
      feature = result.simplex_index2[vertex]
    else:
      vertex = face_vertices[k]
      point1 = epa_vert[2 * vertex]
      point2 = epa_vert[2 * vertex + 1]
      feature = epa_vert_index[2 * vertex + 1]
    if geomtype2 == GeomType.CAPSULE:
      axis = wp.vec3(geom2.rot[0, 2], geom2.rot[1, 2], geom2.rot[2, 2])
      height = wp.dot(point2 - geom2.pos, axis)
      feature = wp.where(height > 0.0, 0, wp.where(height < 0.0, 1, 2))
    elif axial_cap:
      feature += collision_gjk_bwd.CYLINDER_AXIAL_CAP
    ok, direction = collision_gjk_bwd.recover_direction(
      geom2.vert, geomtype2, point2, feature, geom2.pos, geom2.rot, geom2.size, geom2.margin, geom2.vertadr, reference
    )
    if not ok:
      return False, prism, directions, features
    prism[k] = point1
    directions[k] = direction
    features[k] = feature
  return True, prism, directions, features


@cache_kernel
def _hfield_witness(geomtype: int):
  """Recover heightfield features for one geom type, as in forward CCD."""

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    geom_rbound: wp.array2d[float],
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
    pair_geom1: wp.array[int],
    pair_geom2: wp.array[int],
    pair_gap: wp.array2d[float],
    mesh_graphvert: wp.array[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    contact_dist_in: wp.array[float],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_includemargin_in: wp.array[float],
    contact_geom_in: wp.array[wp.vec2i],
    contact_worldid_in: wp.array[int],
    contact_geomcollisionid_in: wp.array[int],
    nacon_in: wp.array[int],
    # In:
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_face_normal_in: wp.array2d[wp.vec3],
    epa_face_dist_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    probe_count_in: wp.array[int],
    gjk_iterations: int,
    epa_iterations: int,
    # Data out:
    overflow_out: wp.array[int],
    # Out:
    case_out: wp.array[int],
    prism_out: wp.array[wp.mat33],
    top_out: wp.array[wp.mat33],
    feature_out: wp.array[wp.vec4i],
    direction_out: wp.array[wp.mat33],
    reference_out: wp.array[wp.vec3],
    closest_prism_out: wp.array[wp.mat33],
    closest_direction_out: wp.array[wp.mat33],
    closest_feature_out: wp.array[wp.vec4i],
  ):
    cid = wp.tid()
    if cid >= nacon_in[0]:
      return
    geoms = contact_geom_in[cid]
    g1 = geoms[0]
    g2 = geoms[1]
    if g1 < 0 or g2 < 0:
      return
    if geom_type[g1] != GeomType.HFIELD or geom_type[g2] != wp.static(geomtype):
      return
    case_out[cid] = CASE_DEAD
    contact_dist = contact_dist_in[cid]
    if wp.abs(contact_dist) >= _JUNK_DIST:
      return

    worldid = contact_worldid_in[cid]
    contact_pos = contact_pos_in[cid]
    contact_frame = contact_frame_in[cid]
    normal = wp.vec3(contact_frame[0, 0], contact_frame[0, 1], contact_frame[0, 2])
    half_dist = -0.5 * contact_dist
    witness1 = contact_pos + half_dist * normal
    witness2 = contact_pos - half_dist * normal
    geom1_pos = geom_xpos_in[worldid, g1]
    geom1_mat = math.quat_to_mat(geom_xquat_in[worldid, g1])
    geom2_pos = geom_xpos_in[worldid, g2]
    geom2_mat = math.quat_to_mat(geom_xquat_in[worldid, g2])
    local1 = wp.transpose(geom1_mat) @ (witness1 - geom1_pos)
    local2 = wp.transpose(geom2_mat) @ (witness2 - geom2_pos)
    prism_out[cid] = wp.matrix_from_rows(local1, local2, wp.vec3(0.0, 0.0, 0.0))
    case_out[cid] = int(CASE_FROZEN) | wp.where(contact_dist < 0.0, CASE_NEG_BIT, 0)

    geomtype2 = wp.static(geomtype)
    margin = contact_includemargin_in[cid]
    tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
    # Contacts retain the margin, but not the gap or explicit pair id.
    gap_worldid = worldid % geom_gap.shape[0]
    gap = geom_gap[gap_worldid, g1] + geom_gap[gap_worldid, g2]
    # Match nxn_pairid in io.py, where the last explicit pair for a geom pair wins.
    for p in range(pair_geom1.shape[0]):
      pair1, pair2 = pair_geom1[p], pair_geom2[p]
      if (pair1 == g1 and pair2 == g2) or (pair1 == g2 and pair2 == g1):
        gap = pair_gap[worldid % pair_gap.shape[0], p]

    # Bound the prism search for this retained contact.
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
      geomtype2,
      worldid,
      g1,
      g2,
      margin + gap,
    )
    if no_hf_collision:
      return

    geom1, geom2 = geom_collision_pair(
      geom_type,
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
      geoms,
      worldid,
    )

    hfield_mat_t = wp.transpose(geom1_mat)
    geom2.pos = hfield_mat_t @ (geom2.pos - geom1_pos)
    geom2.rot = hfield_mat_t @ geom2.rot
    geom1.pos = wp.vec3(0.0, 0.0, 0.0)
    geom1.rot = wp.identity(n=3, dtype=float)

    hfield_id = geom_dataid[worldid % geom_dataid.shape[0], g1]
    nrow = hfield_nrow[hfield_id]
    ncol = hfield_ncol[hfield_id]
    size = hfield_size[hfield_id]

    planar, plane_face = _hfield_plane(
      hfield_data,
      hfield_adr[hfield_id],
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
      top_out[cid] = plane_face
      feature_out[cid] = wp.vec4i(contact_geomcollisionid_in[cid], 0, 0, 0)
      case_out[cid] = CASE_PLANE
      return

    cmin, cmax, rmin, rmax = _hfield_subgrid(nrow, ncol, size, xmin, xmax, ymin, ymax)
    dx = (2.0 * size[0]) / float(ncol - 1)
    dy = (2.0 * size[1]) / float(nrow - 1)
    adr = hfield_adr[hfield_id]
    geom2.margin = 2.0 * margin

    geom2_axis = wp.vec3(geom2.rot[0, 2], geom2.rot[1, 2], geom2.rot[2, 2])

    # Each contact uses its own scratch row for feature recovery.
    rowid = wp.atomic_add(probe_count_in, 0, 1)  # kernel_analyzer: ignore[atomic]
    if rowid >= epa_vert_in.shape[0]:
      return  # Keep the frozen-witness replay when scratch is exhausted.

    epa_vert = epa_vert_in[rowid]
    epa_vert_index = epa_vert_index_in[rowid]
    epa_face = epa_face_in[rowid]
    epa_face_normal = epa_face_normal_in[rowid]
    epa_face_dist = epa_face_dist_in[rowid]
    epa_horizon = epa_horizon_in[rowid]

    radius = geom_rbound[worldid % geom_rbound.shape[0], g2]
    radius2 = radius * radius
    best_error = float(MJ_MAXVAL)
    winner = _HfieldContacts()
    winning_slot = int(-1)
    winning_prism = mat63()
    clipped_error = float(MJ_MAXVAL)
    clipped_slot = int(-1)
    clipped_surface = wp.mat33()
    count = int(0)
    clipped_count = int(0)
    hfield_prism = mat63()
    prism_grid = wp.vec3i()

    # Match forward's candidates, including make_frame's world-normal normalization.
    for r in range(rmin, rmax):
      if count >= MJ_MAXCONPAIR or best_error == 0.0:
        break
      for i in range(2):
        hfield_prism, prism_grid = _hfield_next_prism(
          hfield_data, adr, ncol, size, dx, dy, hfield_prism, prism_grid, r + 1 - i, cmin
        )

      for c in range(cmin + 1, cmax + 1):
        if count >= MJ_MAXCONPAIR or best_error == 0.0:
          break
        for i in range(2):
          if count >= MJ_MAXCONPAIR or best_error == 0.0:
            break
          hfield_prism, prism_grid = _hfield_next_prism(
            hfield_data, adr, ncol, size, dx, dy, hfield_prism, prism_grid, r + 1 - i, c
          )
          contacts = _hfield_prism_contacts(
            hfield_data,
            adr,
            nrow,
            ncol,
            size,
            geom1,
            geom2,
            geomtype2,
            hfield_prism,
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
            False,
            worldid,
            overflow_out,
          )
          for slot in range(8):
            if (contacts.mask & (1 << slot)) == 0:
              continue
            pos = geom1_mat @ contacts.pos[slot] + geom1_pos
            distance_error = contacts.dist[slot] - contact_dist
            error = wp.length_sq(pos - contact_pos) + distance_error * distance_error
            error += radius2 * wp.length_sq(wp.normalize(geom1_mat @ contacts.normal[slot]) - normal)
            if contacts.source == _HFIELD_CLIP:
              if clipped_count >= MJ_MAXCONPAIR:
                break
              clipped_count += 1
              if error < clipped_error:
                clipped_error = error
                clipped_slot = slot
                clipped_surface = contacts.surface
            else:
              if count >= MJ_MAXCONPAIR or best_error == 0.0:
                break
              count += 1
              if error < best_error:
                best_error = error
                winner = contacts
                winning_slot = slot
                winning_prism = hfield_prism

    if best_error == MJ_MAXVAL:
      flat, flat_geom, _flat_dist, _flat_pos, _flat_normal, flat_face = _hfield_flat_contact(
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
        False,
        worldid,
        overflow_out,
      )
      if not flat:
        if clipped_slot < 0:
          return
        top_out[cid] = clipped_surface
        # Slots 0..7 belong to the primitive plane manifold.
        feature_out[cid] = wp.vec4i(8 + clipped_slot, 0, 0, 0)
        case_out[cid] = CASE_FACE
        return
      geom1 = flat_geom
      winner.center = flat_geom.pos
      winner.surface = flat_face
    elif winner.source == _HFIELD_FACE:
      top_out[cid] = winner.surface
      feature_out[cid] = wp.vec4i(winning_slot, 0, 0, 0)
      case_out[cid] = CASE_FACE
      return
    elif winner.source == _HFIELD_EDGE or winner.sign != 0:
      if winner.source == _HFIELD_EDGE:
        vertices = _hfield_edge_vertices(3 + winning_slot // 2)
        winner.capsule = wp.matrix_from_rows(winning_prism[vertices[0]], winning_prism[vertices[1]], wp.vec3())
        winner.sign = 1 - 2 * (winning_slot % 2)
      prism_out[cid] = winner.capsule
      feature_out[cid] = wp.vec4i(winner.sign, 0, 0, 0)
      top_out[cid] = wp.mat33()
      case_out[cid] = CASE_CAPSULE
      return
    else:
      geom1.polyvert = winning_prism
    _probe_dist, ncontact, _probe_point1, _probe_point2, tag, result, closest_idx, witness_idx = collision_gjk_bwd.ccd_probe(
      tolerance,
      gap,
      gjk_iterations,
      epa_iterations,
      geom1,
      geom2,
      GeomType.HFIELD.value,
      geomtype2,
      winner.center,
      geom2.pos,
      epa_vert,
      epa_vert_index,
      epa_face,
      epa_face_normal,
      epa_face_dist,
      epa_horizon,
      worldid,
      overflow_out,
    )
    if ncontact == 0:
      return

    top_out[cid] = winner.surface
    surface_case = wp.where(wp.length_sq(winner.surface[1] - winner.surface[0]) > 0.0, int(CASE_SURFACE_FACE_BIT), 0)

    if wp.static(geomtype in (GeomType.SPHERE, GeomType.CAPSULE)):
      if tag == collision_gjk_bwd.TAG_GJK_FEATURE:
        dim = result.dim
        if dim < 1 or dim > 3:
          return
        signs = int(0)
        points = wp.mat33()
        for i in range(3):
          if i < dim:
            points[i] = result.simplex1[i]
            height = wp.dot(result.simplex2[i] - geom2.pos, geom2_axis)
            code = wp.where(height > 0.0, 1, wp.where(height < 0.0, 2, 0))
            signs |= code << (2 * i)
        prism_out[cid] = points
        case_out[cid] = surface_case | int(CASE_GJK_FEATURE) | (dim << CASE_DIM_SHIFT) | (signs << CASE_SIGN_SHIFT)
        return

    is_gjk = tag == collision_gjk_bwd.TAG_GJK_FEATURE
    face_vertices = wp.vec3i()
    reference = wp.vec3()
    if is_gjk:
      if result.dim < 1 or result.dim > 3:
        return
      reference = result.x2 - result.x1
    elif tag == collision_gjk_bwd.TAG_EPA and witness_idx >= 0:
      face_vertices = _get_face_verts(epa_face[witness_idx])
      reference = epa_face_normal[closest_idx]
    else:
      return

    ok, prism, directions, features = _hfield_simplex(
      geom2, geomtype2, reference, result, is_gjk, face_vertices, epa_vert, epa_vert_index
    )
    if not ok:
      return
    use_ray = witness_idx != closest_idx
    if use_ray:
      closest_vertices = _get_face_verts(epa_face[closest_idx])
      ok, closest_prism, closest_direction, closest_feature = _hfield_simplex(
        geom2, geomtype2, reference, result, False, closest_vertices, epa_vert, epa_vert_index
      )
      if not ok:
        return
      closest_prism_out[cid] = closest_prism
      closest_direction_out[cid] = closest_direction
      closest_feature_out[cid] = closest_feature

    prism_out[cid] = prism
    direction_out[cid] = directions
    feature_out[cid] = features
    if wp.static(geomtype in (GeomType.ELLIPSOID, GeomType.CYLINDER, GeomType.BOX)):
      # Use the shared support derivative against the selected affine prism feature.
      prism_geom = collision_gjk._prism_feature(prism)
      analytic_feature = wp.vec4i()
      unique_witness = bool(True)
      if wp.static(geomtype == GeomType.BOX):
        analytic_feature[1] = collision_gjk._simplex_feature(
          geom2, GeomType.BOX.value, mat43(), features, result.dim if is_gjk else 3
        )
        # Overlapping flat features leave tangent coordinates undetermined. Keep
        # forward's EPA witness there instead of choosing a different point.
        _projection0, _projection1, shared = _hfield_shared_tangents(prism_geom, geom2, geomtype2, analytic_feature[1])
        unique_witness = shared == 0
      elif wp.static(geomtype == GeomType.CYLINDER):
        cylinder_features = features
        for i in range(3):
          cylinder_features[i] = features[i] % 2
        analytic_feature[1] = collision_gjk._simplex_feature(
          geom2, GeomType.CYLINDER.value, mat43(), cylinder_features, result.dim if is_gjk else 3
        )
        analytic_feature = collision_gjk._cap_features(
          prism_geom,
          geom2,
          GeomType.HFIELD.value,
          geomtype2,
          analytic_feature,
          wp.normalize(reference),
          contact_dist,
          hfield_mat_t @ (contact_pos - geom1_pos),
          tolerance,
        )
        # Record the interpolation that selects coordinates along shared tangents.
        _projection0, _projection1, shared = _hfield_shared_tangents(prism_geom, geom2, geomtype2, analytic_feature[1])
        analytic_feature[2] = shared
        if shared > 0:
          # Retain each sampled cap ID and axial flag in two bits for tangent replay.
          for i in range(3):
            analytic_feature[3] |= features[i] << (2 * i)
      if unique_witness:
        reference_out[cid] = collision_gjk._refine_normal(
          prism_geom, geom2, GeomType.HFIELD.value, geomtype2, analytic_feature, reference, gjk_iterations
        )
        feature_out[cid] = analytic_feature
        support_case = surface_case | int(CASE_SUPPORT)
        if geomtype2 == GeomType.CYLINDER and analytic_feature[2] > 0:
          if is_gjk:
            support_case |= result.dim << CASE_DIM_SHIFT
          elif use_ray:
            support_case |= int(CASE_EPA_RAY_BIT)
        case_out[cid] = support_case
        return
    reference_out[cid] = reference
    if is_gjk:
      case_out[cid] = surface_case | int(CASE_GJK_FEATURE) | (result.dim << CASE_DIM_SHIFT)
    else:
      case_out[cid] = surface_case | int(CASE_EPA) | wp.where(use_ray, int(CASE_EPA_RAY_BIT), 0)

  return kernel


@wp.func
def plane_replay(
  # In:
  normal: wp.vec3,
  point: wp.vec3,
  geom: Geom,
  geomtype: int,
  slot: int,
  mesh_point: wp.vec3,
) -> tuple[float, wp.vec3, wp.mat33]:
  """Replay a plane contact with the retained primitive contact slot."""
  dist, pos = float(0.0), wp.vec3()
  frame = make_frame(normal)
  if geomtype == GeomType.SPHERE:
    dist, pos = collision_primitive_core.plane_sphere(normal, point, geom.pos, geom.size[0])
  elif geomtype == GeomType.CAPSULE:
    cap_dist, cap_pos, frame = collision_primitive_core.plane_capsule(
      normal, point, geom.pos, geom.rot[:, 2], geom.size[0], geom.size[1]
    )
    if slot == 0:
      dist, pos = cap_dist[0], cap_pos[0]
    else:
      dist, pos = cap_dist[1], cap_pos[1]
  elif geomtype == GeomType.ELLIPSOID:
    dist, pos, _normal = collision_primitive_core.plane_ellipsoid(normal, point, geom.pos, geom.rot, geom.size)
  elif geomtype == GeomType.CYLINDER:
    cyl_dist, cyl_pos, _normal = collision_primitive_core.plane_cylinder(
      normal, point, geom.pos, geom.rot, geom.size[0], geom.size[1]
    )
    for i in range(4):
      if i == slot:
        dist, pos = cyl_dist[i], cyl_pos[i]
  elif geomtype == GeomType.BOX:
    box_dist, box_pos, _normal = collision_primitive_core.plane_box(normal, point, geom.pos, geom.rot, geom.size)
    for i in range(8):
      if i == slot:
        dist, pos = box_dist[i], box_pos[i]
  elif geomtype == GeomType.MESH:
    vertex = geom.pos + geom.rot @ mesh_point
    dist, pos = collision_primitive_core.plane_sphere(normal, point, vertex, 0.0)
  return dist, pos, frame


@wp.func
def _hfield_contact_geometry(
  # In:
  distance: float,
  point1: wp.vec3,
  point2: wp.vec3,
  normal: wp.vec3,
  margin: float,
  hfield_pos: wp.vec3,
  hfield_mat: wp.mat33,
  surface: wp.mat33,
  contact_case: int,
) -> tuple[float, wp.vec3, wp.mat33]:
  normal = wp.normalize(normal)
  if (contact_case & CASE_SURFACE_FACE_BIT) != 0:
    normal = _hfield_face_normal(surface)
    distance = wp.dot(point2 - point1, normal)
  pos = hfield_mat @ (0.5 * (point1 + point2 + margin * normal)) + hfield_pos
  return distance + margin, pos, make_frame(hfield_mat @ normal)


# One contact's recovered heightfield replay inputs, as stored in CollisionBackwardContext.
@wp.struct
class HfieldReplay:
  contact_case: int
  prism: wp.mat33
  top: wp.mat33
  feature: wp.vec4i
  direction: wp.mat33
  reference: wp.vec3
  closest_prism: wp.mat33
  closest_direction: wp.mat33
  closest_feature: wp.vec4i


@wp.func
def _hfield_tangent_point(geom: Geom, replay: HfieldReplay) -> tuple[int, wp.vec3]:
  """Retained cylinder support interpolation along a shared contact tangent."""
  sampled_feature = wp.vec4i()
  for i in range(3):
    sampled_feature[i] = (replay.feature[3] >> (2 * i)) & 3
  dim = (replay.contact_case >> CASE_DIM_SHIFT) & CASE_DIM_MASK
  normal = wp.vec3()
  point1, point2 = wp.vec3(), wp.vec3()
  if dim > 0:
    ok, _distance, point1, point2, normal = collision_gjk_bwd.replay_gjk(
      geom.vert,
      dim,
      GeomType.CYLINDER.value,
      sampled_feature,
      replay.prism,
      replay.direction,
      geom.pos,
      geom.rot,
      geom.size,
      2.0 * geom.margin,
      geom.vertadr,
    )
  else:
    ok, _distance, point1, point2 = collision_gjk_bwd.replay_epa(
      geom.vert,
      GeomType.CYLINDER.value,
      sampled_feature,
      replay.prism,
      replay.direction,
      replay.reference,
      geom.pos,
      geom.rot,
      geom.size,
      2.0 * geom.margin,
      geom.vertadr,
      bool(replay.contact_case & CASE_EPA_RAY_BIT),
      replay.closest_prism,
      replay.closest_direction,
      replay.closest_feature,
    )
    normal = wp.normalize(point1 - point2)
  return ok, 0.5 * (point1 + point2 + geom.margin * normal)


@wp.func(inline=False)
def _hfield_support_geometry(
  # In:
  geom: Geom,
  geomtype: int,
  replay: HfieldReplay,
  interpolation_offset: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec3, wp.vec3]:
  """Evaluate retained support features separately from the primitive heightfield paths."""
  feature = replay.feature
  prism_geom = collision_gjk._prism_feature(replay.prism)
  dist, x1, x2, support_normal = collision_gjk._contact_geometry(
    prism_geom, geom, GeomType.HFIELD.value, geomtype, feature, replay.reference
  )
  if geomtype == GeomType.CYLINDER and feature[2] > 0:
    # Stationarity leaves shared tangent coordinates free. Preserve the
    # interpolation selected by forward GJK/EPA, including its derivative.
    ok, tangent_point = _hfield_tangent_point(geom, replay)
    if ok != 0:
      projection0, dimension0 = collision_gjk._feature_projection(prism_geom, GeomType.HFIELD.value, feature[0])
      projection1, dimension1 = collision_gjk._feature_projection(geom, geomtype, feature[1])
      shared = projection0 if dimension0 <= dimension1 else projection1
      offset = shared @ (tangent_point - 0.5 * (x1 + x2) + interpolation_offset)
      x1 += offset
      x2 += offset
  return dist, x1, x2, support_normal


@wp.func
def _hfield_replay(
  # In:
  geom1_pos: wp.vec3,
  geom1_quat: wp.quat,
  geom2: Geom,
  geom2_quat: wp.quat,
  geomtype2: int,
  replay: HfieldReplay,
  interpolation_offset: wp.vec3,
) -> tuple[float, wp.vec3, wp.mat33]:
  """Evaluates heightfield contact geometry with the recovered feature fixed."""
  contact_case, prism, top, feature = replay.contact_case, replay.prism, replay.top, replay.feature
  tag = contact_case & CASE_TAG_MASK
  if tag == CASE_DEAD:
    return 0.0, wp.vec3(), wp.mat33()

  geom1_mat = math.quat_to_mat(geom1_quat)
  geom2_mat = math.quat_to_mat(geom2_quat)
  geom2_pos = geom2.pos
  geom2_size = geom2.size
  margin = geom2.margin
  mesh_vert, vertadr = geom2.vert, geom2.vertadr

  if tag == CASE_PLANE or tag == CASE_FACE:
    plane_normal = _hfield_face_normal(top)
    plane_geom = geom2
    plane_geom.pos = wp.transpose(geom1_mat) @ (geom2_pos - geom1_pos)
    plane_geom.rot = wp.transpose(geom1_mat) @ geom2_mat
    if tag == CASE_FACE and geomtype2 == GeomType.CAPSULE and feature[0] >= 8:
      _hit, plane_dist, plane_point, plane_normal = _hfield_clipped_capsule(plane_geom, top, feature[0] - 8)
      return plane_dist, geom1_mat @ plane_point + geom1_pos, make_frame(geom1_mat @ plane_normal)
    plane_dist, plane_point, plane_frame = plane_replay(plane_normal, top[0], plane_geom, geomtype2, feature[0], prism[1])
    if geomtype2 == GeomType.CYLINDER:
      plane_point += interpolation_offset - wp.dot(interpolation_offset, plane_normal) * plane_normal
    return plane_dist, geom1_mat @ plane_point + geom1_pos, make_frame(geom1_mat @ plane_normal)

  if tag == CASE_FROZEN:
    dist0, x1w, x2w = collision_gjk_bwd.replay_frozen(
      prism, (contact_case & CASE_NEG_BIT) != 0, geom1_pos, geom1_mat, geom2_pos, geom2_mat
    )
    return dist0, 0.5 * (x1w + x2w), make_frame(x1w - x2w if dist0 <= 0.0 else x2w - x1w)

  hfield_mat_t = wp.transpose(geom1_mat)
  local_pos = hfield_mat_t @ (geom2_pos - geom1_pos)
  local_mat = hfield_mat_t @ geom2_mat
  shape_margin = 2.0 * margin

  if tag == CASE_CAPSULE:
    capsule_geom = geom2
    capsule_geom.pos = local_pos
    capsule_geom.rot = local_mat
    _hit, edge_dist, edge_pos, edge_normal = _hfield_capsule_feature(capsule_geom, prism[0], prism[1], feature[0])
    return edge_dist, geom1_mat @ edge_pos + geom1_pos, make_frame(geom1_mat @ edge_normal)

  ok = int(0)
  dist = float(0.0)
  x1 = wp.vec3(0.0, 0.0, 0.0)
  x2 = wp.vec3(0.0, 0.0, 0.0)

  if tag == CASE_SUPPORT:
    local_geom = geom2
    local_geom.pos = local_pos
    local_geom.rot = local_mat
    dist, x1, x2, support_normal = _hfield_support_geometry(local_geom, geomtype2, replay, interpolation_offset)
    return _hfield_contact_geometry(
      dist - margin, x1, x2 - margin * support_normal, support_normal, margin, geom1_pos, geom1_mat, top, contact_case
    )
  elif tag == CASE_GJK_FEATURE:
    dim = (contact_case >> CASE_DIM_SHIFT) & CASE_DIM_MASK
    normal_f = wp.vec3()
    if geomtype2 == GeomType.SPHERE or geomtype2 == GeomType.CAPSULE:
      axis_f = wp.vec3(local_mat[0, 2], local_mat[1, 2], local_mat[2, 2])
      half_f = wp.where(geomtype2 == GeomType.CAPSULE, geom2_size[1], 0.0)
      ok, dist, x1, x2, normal_f = collision_gjk_bwd.replay_gjk_feature(
        dim,
        contact_case >> CASE_SIGN_SHIFT,
        prism,
        local_pos,
        axis_f,
        geom2_size[0],
        half_f,
        shape_margin,
      )
    else:
      ok, dist, x1, x2, normal_f = collision_gjk_bwd.replay_gjk(
        mesh_vert,
        dim,
        geomtype2,
        feature,
        prism,
        replay.direction,
        local_pos,
        local_mat,
        geom2_size,
        shape_margin,
        vertadr,
      )
    if ok != 0:
      return _hfield_contact_geometry(dist, x1, x2, normal_f, margin, geom1_pos, geom1_mat, top, contact_case)
    return 0.0, wp.vec3(), wp.mat33()
  elif tag == CASE_EPA:
    ok, dist, x1, x2 = collision_gjk_bwd.replay_epa(
      mesh_vert,
      geomtype2,
      feature,
      prism,
      replay.direction,
      replay.reference,
      local_pos,
      local_mat,
      geom2_size,
      shape_margin,
      vertadr,
      bool(contact_case & CASE_EPA_RAY_BIT),
      replay.closest_prism,
      replay.closest_direction,
      replay.closest_feature,
    )

  if ok == 0:
    return 0.0, wp.vec3(), wp.mat33()

  normal = x1 - x2 if dist <= 0.0 else x2 - x1
  return _hfield_contact_geometry(dist, x1, x2, normal, margin, geom1_pos, geom1_mat, top, contact_case)


@wp.func
def hfield_interpolation_offset(
  # In:
  geom1_pos: wp.vec3,
  geom1_quat: wp.quat,
  geom2: Geom,
  geom2_quat: wp.quat,
  replay: HfieldReplay,
  reference_pos: wp.vec3,
) -> wp.vec3:
  """Cylinder replay roundoff to the forward contact, which is held fixed by differentiation."""
  tag = replay.contact_case & CASE_TAG_MASK
  if tag == CASE_PLANE or tag == CASE_FACE or (tag == CASE_SUPPORT and replay.feature[2] > 0):
    # Retain the forward-selected tangent position and its interpolation derivative.
    _dist, point, _frame = _hfield_replay(geom1_pos, geom1_quat, geom2, geom2_quat, GeomType.CYLINDER.value, replay, wp.vec3())
    return wp.transpose(math.quat_to_mat(geom1_quat)) @ (reference_pos - point)
  return wp.vec3()


@wp.func
def hfield_contract(
  # In:
  geom1_pos: wp.vec3,
  geom1_quat: wp.quat,
  geom2: Geom,
  geom2_quat: wp.quat,
  geomtype2: int,
  replay: HfieldReplay,
  pos_bar: wp.vec3,
  dist_bar: float,
  frame_bar: wp.mat33,
  interpolation_offset: wp.vec3,
):
  dist, pos, frame = _hfield_replay(geom1_pos, geom1_quat, geom2, geom2_quat, geomtype2, replay, interpolation_offset)
  phi = wp.dot(pos, pos_bar) + dist * dist_bar
  return phi + wp.ddot(frame, frame_bar)


@event_scope
def hfield_contact_witness(m: Model, d: Data, ctx: CollisionBackwardContext, geomtype: int):
  """Recover heightfield prism features in reusable backward scratch."""
  naconmax = ctx.case.shape[0]
  ctx.probe_count.zero_()

  wp.launch(
    _hfield_witness(geomtype),
    dim=naconmax,
    inputs=[
      m.opt.ccd_tolerance,
      m.geom_type,
      m.geom_dataid,
      m.geom_size,
      m.geom_rbound,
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
      m.pair_geom1,
      m.pair_geom2,
      m.pair_gap,
      m.mesh_graphvert,
      d.geom_xpos,
      d.geom_xquat,
      d.contact.dist,
      d.contact.pos,
      d.contact.frame,
      d.contact.includemargin,
      d.contact.geom,
      d.contact.worldid,
      d.contact.geomcollisionid,
      d.nacon,
      ctx.epa_vert,
      ctx.epa_vert_index,
      ctx.epa_face,
      ctx.epa_face_normal,
      ctx.epa_face_dist,
      ctx.epa_horizon,
      ctx.probe_count,
      ctx.gjk_iterations,
      ctx.epa_iterations,
    ],
    outputs=[
      ctx.overflow,
      ctx.case,
      ctx.prism,
      ctx.top,
      ctx.feature,
      ctx.direction,
      ctx.reference,
      ctx.closest_prism,
      ctx.closest_direction,
      ctx.closest_feature,
    ],
    block_dim=m.block_dim.convex_ccd,
  )
