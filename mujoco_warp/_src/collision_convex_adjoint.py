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
"""Convex contact adjoints: recover active features, then differentiate contact geometry."""

import warp as wp

from mujoco_warp._src import collision_gjk
from mujoco_warp._src import collision_gjk_adjoint
from mujoco_warp._src import math
from mujoco_warp._src.collision_convex import _hfield_filter
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_core import geom_collision_pair
from mujoco_warp._src.collision_driver import MJ_COLLISION_TABLE
from mujoco_warp._src.collision_gjk import _get_face_verts
from mujoco_warp._src.collision_gjk import _tri_affine_coord
from mujoco_warp._src.collision_gjk import support
from mujoco_warp._src.math import make_frame
from mujoco_warp._src.math import upper_trid_index
from mujoco_warp._src.types import MJ_MAX_EPAFACES
from mujoco_warp._src.types import MJ_MAX_EPAHORIZON
from mujoco_warp._src.types import MJ_MAXCONPAIR
from mujoco_warp._src.types import MJ_MAXVAL
from mujoco_warp._src.types import CollisionConvexBackwardContext
from mujoco_warp._src.types import CollisionType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import GeomType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.types import mat43
from mujoco_warp._src.types import mat63
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": True})


_JUNK_DIST = 0.5 * MJ_MAXVAL


# Packed feature case: tag, GJK dimension, capsule endpoint signs, and distance sign.
_CASE_DEAD = wp.constant(0)
_CASE_FROZEN = wp.constant(1)
_CASE_GJK_FEATURE = wp.constant(2)
_CASE_GJK_SIDE = wp.constant(3)
_CASE_EPA = wp.constant(4)
_CASE_EPA_HFIELD = wp.constant(5)
_CASE_TAG_MASK = wp.constant(7)
_CASE_DIM_MASK = wp.constant(3)
_CASE_DIM_SHIFT = wp.constant(3)
_CASE_SIGN_SHIFT = wp.constant(5)
_CASE_NEG_BIT = wp.constant(1 << 11)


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
    return wp.normalize(geom.rot @ collision_gjk_adjoint._ellipsoid_normal(local, geom.size, geom.margin))
  if geomtype == GeomType.CAPSULE:
    axis = geom.rot[:, 2]
    return wp.normalize(offset - axis * wp.clamp(wp.dot(offset, axis), -geom.size[1], geom.size[1]))
  if geomtype == GeomType.SPHERE:
    return wp.normalize(offset)
  return wp.vec3()


@cache_kernel
def _convex_witness(geomtype0: int, geomtype1: int):
  """Recover support features and refine the forward contact normal."""
  smooth_pair = _smooth_convex_pair(geomtype0, geomtype1)

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    opt_ccd_tolerance: wp.array[float],
    geom_type: wp.array[int],
    geom_size: wp.array2d[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    contact_dist_in: wp.array[float],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_includemargin_in: wp.array[float],
    contact_geom_in: wp.array[wp.vec2i],
    contact_worldid_in: wp.array[int],
    nacon_in: wp.array[int],
    # In:
    epa_vert_in: wp.array2d[wp.vec3],
    epa_vert_index_in: wp.array2d[int],
    epa_face_in: wp.array2d[int],
    epa_pr_in: wp.array2d[wp.vec3],
    epa_norm2_in: wp.array2d[float],
    epa_horizon_in: wp.array2d[int],
    probe_count_in: wp.array[int],
    gjk_iterations: int,
    epa_iterations: int,
    # Data out:
    overflow_out: wp.array[int],
    # Out:
    normal_out: wp.array[wp.vec3],
    feature_out: wp.array[wp.vec4i],
  ):
    cid = wp.tid()
    if cid >= nacon_in[0]:
      return
    g0, g1 = contact_geom_in[cid][0], contact_geom_in[cid][1]
    if g0 < 0 or g1 < 0:
      return
    if geom_type[g0] != wp.static(geomtype0) or geom_type[g1] != wp.static(geomtype1):
      return
    feature_out[cid] = wp.vec4i(0, 0, -1, 0)
    worldid = contact_worldid_in[cid]
    gw = worldid % geom_size.shape[0]
    margin = contact_includemargin_in[cid]
    geom0, geom1 = Geom(), Geom()
    # Match forward CCD's translated origin to preserve its support selection.
    geom0.pos = wp.vec3()
    geom0.rot = math.quat_to_mat(geom_xquat_in[worldid, g0])
    geom0.size = geom_size[gw, g0]
    geom0.margin = margin
    geom1.pos = geom_xpos_in[worldid, g1] - geom_xpos_in[worldid, g0]
    geom1.rot = math.quat_to_mat(geom_xquat_in[worldid, g1])
    geom1.size = geom_size[gw, g1]
    geom1.margin = margin
    normal = contact_frame_in[cid][0]
    if wp.length_sq(normal) == 0.0:
      # At exact tangency the forward witnesses coincide. A smooth surface still
      # determines the signed-distance normal at their common point.
      point = contact_pos_in[cid] - geom_xpos_in[worldid, g0]
      normal = _smooth_witness_normal(geom0, wp.static(geomtype0), point)
      if wp.length_sq(normal) == 0.0:
        normal = -_smooth_witness_normal(geom1, wp.static(geomtype1), point)
      if wp.length_sq(normal) == 0.0:
        return
    if wp.static(smooth_pair):
      # Smooth support maps need no GJK/EPA feature search.
      feature = wp.vec4i()
      normal_out[cid] = collision_gjk._refine_normal(
        geom0, geom1, wp.static(geomtype0), wp.static(geomtype1), feature, normal, gjk_iterations
      )
      feature_out[cid] = feature
      return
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
    )
    points0 = result.simplex1
    points1 = result.simplex2
    indices0 = result.simplex_index1
    indices1 = result.simplex_index2
    dim = int(result.dim)
    if needs_epa:
      rowid = wp.atomic_add(probe_count_in, 0, 1)  # kernel_analyzer: ignore[atomic]
      if rowid >= epa_vert_in.shape[0]:
        wp.atomic_or(overflow_out, worldid, OverflowType.CCD)
        return
      dist, count, point0, point1, _closest_idx, witness_idx = collision_gjk.epa_phase(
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
        epa_pr_in[rowid],
        epa_norm2_in[rowid],
        epa_horizon_in[rowid],
        False,
        worldid,
        overflow_out,
      )
      if witness_idx < 0:
        return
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
    if count == 0 or dim == 0:
      return
    feature = wp.vec4i(
      collision_gjk._simplex_feature(geom0, wp.static(geomtype0), points0, indices0, dim),
      collision_gjk._simplex_feature(geom1, wp.static(geomtype1), points1, indices1, dim),
      0,
      0,
    )
    feature = collision_gjk._cap_features(
      geom0,
      geom1,
      wp.static(geomtype0),
      wp.static(geomtype1),
      feature,
      normal,
      contact_dist_in[cid],
      contact_pos_in[cid] - geom_xpos_in[worldid, g0],
      tolerance,
    )
    normal_out[cid] = collision_gjk._refine_normal(
      geom0, geom1, wp.static(geomtype0), wp.static(geomtype1), feature, normal, gjk_iterations
    )
    feature_out[cid] = feature

  return kernel


def convex_contact_witness(m: Model, d: Data, ctx: CollisionConvexBackwardContext, geomtype0: int, geomtype1: int):
  """Recover one convex pair's active features in reusable backward scratch."""
  if not _smooth_convex_pair(geomtype0, geomtype1):
    ctx.probe_count.zero_()
  wp.launch(
    _convex_witness(geomtype0, geomtype1),
    dim=d.contact.pos.shape[0],
    inputs=[
      m.opt.ccd_tolerance,
      m.geom_type,
      m.geom_size,
      d.geom_xpos,
      d.geom_xquat,
      d.contact.dist,
      d.contact.pos,
      d.contact.frame,
      d.contact.includemargin,
      d.contact.geom,
      d.contact.worldid,
      d.nacon,
      ctx.epa_vert,
      ctx.epa_vert_index,
      ctx.epa_face,
      ctx.epa_pr,
      ctx.epa_norm2,
      ctx.epa_horizon,
      ctx.probe_count,
      ctx.gjk_iterations,
      ctx.epa_iterations,
    ],
    outputs=[ctx.overflow, ctx.normal, ctx.contact_feature],
    block_dim=m.block_dim.convex_ccd,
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
) -> tuple[float, wp.vec3, wp.mat33]:
  """Assemble a single convex contact from shared support-feature derivatives."""
  dist, point0, point1, normal = collision_gjk._contact_geometry(geom0, geom1, geomtype0, geomtype1, feature, reference)
  # As in forward convex_narrowphase, contact assembly follows GJK/EPA witnesses.
  # Multiccd face selection and clipping will need their own adjoint at this stage.
  return dist, 0.5 * (point0 + point1), make_frame(normal)


@wp.func
def _convex_contract(
  # In:
  pos0: wp.vec3,
  quat0: wp.quat,
  pos1: wp.vec3,
  quat1: wp.quat,
  size0: wp.vec3,
  size1: wp.vec3,
  type0: int,
  type1: int,
  slot: int,
  normal: wp.vec3,
  feature: wp.vec4i,
  pos_bar: wp.vec3,
  dist_bar: float,
  frame_bar: wp.mat33,
):
  """Convex contact contraction with the driver's common contact-slot interface."""
  geom0, geom1 = Geom(), Geom()
  # Use forward CCD's translated origin for the contact geometry as well as its search.
  geom0.pos = wp.vec3()
  geom0.rot = math.quat_to_mat(quat0)
  geom0.size = size0
  geom1.pos = pos1 - pos0
  geom1.rot = math.quat_to_mat(quat1)
  geom1.size = size1
  dist, pos, frame = _convex_replay(geom0, geom1, type0, type1, normal, feature)
  return wp.dot(pos + pos0, pos_bar) + dist * dist_bar + wp.ddot(frame, frame_bar)


def create_collision_convex_backward_context(
  m: Model, d: Data, nprobe: int | None = None
) -> CollisionConvexBackwardContext | None:
  """Creates convex feature-recovery scratch, or None without convex pairs."""
  pair_counts = m.geom_pair_type_count
  pairs = [
    pair
    for pair, kind in MJ_COLLISION_TABLE.items()
    if kind == CollisionType.CONVEX
    and pair_counts[upper_trid_index(len(GeomType), pair[0].value, pair[1].value)]
    and not (pair == (GeomType.BOX, GeomType.BOX) and m.opt.disableflags & DisableBit.NATIVECCD)
  ]
  if not pairs:
    return None
  naconmax = d.contact.pos.shape[0]
  nconvex = naconmax if any(pair[0] != GeomType.HFIELD for pair in pairs) else 0
  nhfield = naconmax if any(pair[0] == GeomType.HFIELD for pair in pairs) else 0
  needs_convex_probe = any(first != GeomType.HFIELD and not _smooth_convex_pair(first, second) for first, second in pairs)
  gjk_iterations = int(m.opt.ccd_iterations)
  epa_iterations = int(m.opt.ccd_iterations)
  if nprobe is None:
    maxconpair = (4 if m.opt.hfield_reduce_contacts else MJ_MAXCONPAIR) if nhfield else 1
    nprobe = min(naconmax, max(maxconpair * d.naccdmax, 1)) if nhfield or needs_convex_probe else 0
  if needs_convex_probe and nprobe < min(naconmax, d.naccdmax):
    raise ValueError("convex feature recovery requires at least min(naconmax, naccdmax) scratch rows")
  return CollisionConvexBackwardContext(
    normal=wp.empty(nconvex, dtype=wp.vec3),
    contact_feature=wp.empty(nconvex, dtype=wp.vec4i),
    case=wp.zeros(nhfield, dtype=int),
    prism=wp.zeros(nhfield, dtype=wp.mat33),
    top=wp.zeros(nhfield, dtype=wp.mat33),
    feature=wp.zeros(nhfield, dtype=wp.vec4i),
    direction=wp.zeros(nhfield, dtype=wp.mat33),
    reference=wp.zeros(nhfield, dtype=wp.vec3),
    epa_vert=wp.empty(shape=(nprobe, 10 + 2 * epa_iterations), dtype=wp.vec3),
    epa_vert_index=wp.empty(shape=(nprobe, 10 + 2 * epa_iterations), dtype=int),
    epa_face=wp.empty(shape=(nprobe, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=int),
    epa_pr=wp.empty(shape=(nprobe, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=wp.vec3),
    epa_norm2=wp.empty(shape=(nprobe, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=float),
    epa_horizon=wp.empty(shape=(nprobe, MJ_MAX_EPAHORIZON), dtype=int),
    probe_count=wp.zeros(1, dtype=int),
    overflow=wp.zeros(d.nworld, dtype=int),
    gjk_iterations=gjk_iterations,
    epa_iterations=epa_iterations,
  )


# Isolate iterative collision code from replay adjoint code generation.
@wp.kernel(module="unique", enable_backward=False)
def _hfield_witness(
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
  mesh_vert: wp.array[wp.vec3],
  mesh_graph: wp.array[int],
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
  # Data in:
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  contact_dist_in: wp.array[float],
  contact_pos_in: wp.array[wp.vec3],
  contact_frame_in: wp.array[wp.mat33],
  contact_includemargin_in: wp.array[float],
  contact_geom_in: wp.array[wp.vec2i],
  contact_worldid_in: wp.array[int],
  nacon_in: wp.array[int],
  # In:
  epa_vert_in: wp.array2d[wp.vec3],
  epa_vert_index_in: wp.array2d[int],
  epa_face_in: wp.array2d[int],
  epa_pr_in: wp.array2d[wp.vec3],
  epa_norm2_in: wp.array2d[float],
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
):
  cid = wp.tid()
  if cid >= nacon_in[0]:
    return
  case_out[cid] = _CASE_DEAD
  geoms = contact_geom_in[cid]
  g1 = geoms[0]
  g2 = geoms[1]
  if g1 < 0 or g2 < 0:
    return
  if geom_type[g1] != GeomType.HFIELD:
    return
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
  case_out[cid] = int(_CASE_FROZEN) | wp.where(contact_dist < 0.0, _CASE_NEG_BIT, 0)

  geomtype2 = geom_type[g2]
  supported = (
    geomtype2 == GeomType.SPHERE
    or geomtype2 == GeomType.CAPSULE
    or geomtype2 == GeomType.ELLIPSOID
    or geomtype2 == GeomType.CYLINDER
    or geomtype2 == GeomType.BOX
    or geomtype2 == GeomType.MESH
  )
  if not supported:
    return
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
    geom_type,
    geom_dataid,
    geom_size,
    geom_rbound,
    mesh_vertadr,
    mesh_vertnum,
    mesh_graphadr,
    mesh_vert,
    mesh_graph,
    hfield_size,
    geom_xpos_in,
    geom_xquat_in,
    worldid,
    g1,
    g2,
    margin + gap,
  )
  if no_hf_collision:
    return

  # Each contact uses its own scratch row for feature recovery.
  rowid = wp.atomic_add(probe_count_in, 0, 1)  # kernel_analyzer: ignore[atomic]
  if rowid >= epa_vert_in.shape[0]:
    return  # Keep the frozen-witness replay when scratch is exhausted.

  geom1, geom2 = geom_collision_pair(
    geom_type,
    geom_dataid,
    geom_size,
    mesh_vertadr,
    mesh_vertnum,
    mesh_graphadr,
    mesh_vert,
    mesh_graph,
    mesh_polynum,
    mesh_polyadr,
    mesh_polynormal,
    mesh_polyvertadr,
    mesh_polyvertnum,
    mesh_polyvert,
    mesh_polymapadr,
    mesh_polymapnum,
    mesh_polymap,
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

  x_scale = 0.5 * float(ncol - 1) / size[0]
  y_scale = 0.5 * float(nrow - 1) / size[1]
  cmin = wp.max(0, int(wp.floor((xmin + size[0]) * x_scale)))
  cmax = wp.min(ncol - 1, int(wp.ceil((xmax + size[0]) * x_scale)))
  rmin = wp.max(0, int(wp.floor((ymin + size[1]) * y_scale)))
  rmax = wp.min(nrow - 1, int(wp.ceil((ymax + size[1]) * y_scale)))

  dx = (2.0 * size[0]) / float(ncol - 1)
  dy = (2.0 * size[1]) / float(nrow - 1)
  dr = wp.vec2i(1, 0)

  hfield_prism = mat63()
  hfield_prism[0, 2] = -size[3]
  hfield_prism[1, 2] = -size[3]
  hfield_prism[2, 2] = -size[3]

  adr = hfield_adr[hfield_id]
  geom2.margin = 2.0 * margin

  geom2_axis = wp.vec3(geom2.rot[0, 2], geom2.rot[1, 2], geom2.rot[2, 2])

  epa_vert = epa_vert_in[rowid]
  epa_vert_index = epa_vert_index_in[rowid]
  epa_face = epa_face_in[rowid]
  epa_pr = epa_pr_in[rowid]
  epa_norm2 = epa_norm2_in[rowid]
  epa_horizon = epa_horizon_in[rowid]

  best_error = float(MJ_MAXVAL)
  winning_prism = mat63()
  winning_center = wp.vec3()
  count = int(0)

  # Match among the candidates forward retained before contact reduction.
  for r in range(rmin, rmax):
    if count >= MJ_MAXCONPAIR:
      break
    for init_i in range(2):
      x = dx * float(cmin) - size[0]
      y = dy * float(r + dr[init_i]) - size[1]
      z = hfield_data[adr + (r + dr[init_i]) * ncol + cmin] * size[2]
      hfield_prism[0] = hfield_prism[1]
      hfield_prism[1] = hfield_prism[2]
      hfield_prism[3] = hfield_prism[4]
      hfield_prism[4] = hfield_prism[5]
      hfield_prism[2, 0] = x
      hfield_prism[5, 0] = x
      hfield_prism[2, 1] = y
      hfield_prism[5, 1] = y
      hfield_prism[5, 2] = z

    for c in range(cmin + 1, cmax + 1):
      if count >= MJ_MAXCONPAIR:
        break
      for i in range(2):
        if count >= MJ_MAXCONPAIR:
          break
        x = dx * float(c) - size[0]
        y = dy * float(r + dr[i]) - size[1]
        z = hfield_data[adr + (r + dr[i]) * ncol + c] * size[2]
        hfield_prism[0] = hfield_prism[1]
        hfield_prism[1] = hfield_prism[2]
        hfield_prism[3] = hfield_prism[4]
        hfield_prism[4] = hfield_prism[5]
        hfield_prism[2, 0] = x
        hfield_prism[5, 0] = x
        hfield_prism[2, 1] = y
        hfield_prism[5, 1] = y
        hfield_prism[5, 2] = z

        if hfield_prism[3, 2] < zmin and hfield_prism[4, 2] < zmin and hfield_prism[5, 2] < zmin:
          continue

        geom1.polyvert = hfield_prism
        center = (
          hfield_prism[0] + hfield_prism[1] + hfield_prism[2] + hfield_prism[3] + hfield_prism[4] + hfield_prism[5]
        ) * wp.static(1.0 / 6.0)

        dist, ncontact, w1, w2, _multiccd_idx = collision_gjk.ccd(
          tolerance,
          gap,
          gjk_iterations,
          epa_iterations,
          geom1,
          geom2,
          GeomType.HFIELD.value,
          geomtype2,
          center,
          geom2.pos,
          epa_vert,
          epa_vert_index,
          epa_face,
          epa_pr,
          epa_norm2,
          epa_horizon,
          False,
          worldid,
          overflow_out,
        )
        dist += margin
        if ncontact == 0 or dist >= margin + gap:
          continue
        count += 1
        frame_local = make_frame(w1 - w2 if dist <= margin else w2 - w1)
        normal_local = wp.vec3(frame_local[0, 0], frame_local[0, 1], frame_local[0, 2])
        pos_local = 0.5 * (w1 + w2 + margin * normal_local)
        pos = geom1_mat @ pos_local + geom1_pos
        error = wp.length_sq(pos - contact_pos) + (dist - contact_dist) * (dist - contact_dist)
        if error < best_error:
          best_error = error
          winning_prism = hfield_prism
          winning_center = center

  if best_error == MJ_MAXVAL:
    return

  geom1.polyvert = winning_prism
  _probe_dist, ncontact, _probe_point1, _probe_point2, tag, result, face_index = collision_gjk_adjoint._ccd_probe(
    tolerance,
    gap,
    gjk_iterations,
    epa_iterations,
    geom1,
    geom2,
    GeomType.HFIELD.value,
    geomtype2,
    winning_center,
    geom2.pos,
    epa_vert,
    epa_vert_index,
    epa_face,
    epa_pr,
    epa_norm2,
    epa_horizon,
    worldid,
    overflow_out,
  )
  if ncontact == 0:
    return

  prism_top = wp.matrix_from_rows(winning_prism[3], winning_prism[4], winning_prism[5])

  if geomtype2 == GeomType.SPHERE or geomtype2 == GeomType.CAPSULE:
    if tag == collision_gjk_adjoint._TAG_GJK_FEATURE:
      dim = result.dim
      if dim < 1 or dim > 3:
        return
      # Forward's heightfield inflation corrects witnesses spanning prism features.
      is_side = bool(False)
      for i in range(dim):
        if result.simplex_index1[i] != result.simplex_index1[0]:
          is_side = True
      if is_side:
        top_out[cid] = prism_top
        reference_out[cid] = result.x2
        case_out[cid] = _CASE_GJK_SIDE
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
      top_out[cid] = prism_top
      case_out[cid] = int(_CASE_GJK_FEATURE) | (dim << _CASE_DIM_SHIFT) | (signs << _CASE_SIGN_SHIFT)
      return

  is_gjk = tag == collision_gjk_adjoint._TAG_GJK_FEATURE
  face_vertices = wp.vec3i()
  reference = wp.vec3()
  mixed = bool(False)
  if is_gjk:
    if result.dim < 1 or result.dim > 3:
      return
    reference = result.x2 - result.x1
  elif tag == collision_gjk_adjoint._TAG_EPA and face_index >= 0:
    face_vertices = _get_face_verts(epa_face[face_index])
    marker0 = epa_vert_index[2 * face_vertices[0]]
    marker1 = epa_vert_index[2 * face_vertices[1]]
    marker2 = epa_vert_index[2 * face_vertices[2]]
    mixed = marker0 != marker1 or marker0 != marker2
    reference = epa_pr[face_index]
  else:
    return

  prism = wp.mat33()
  directions = wp.mat33()
  features = wp.vec4i(-1, -1, -1, -1)
  for k in range(3):
    point1 = wp.vec3()
    point2 = wp.vec3()
    feature = int(-1)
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
      height = wp.dot(point2 - geom2.pos, geom2_axis)
      feature = wp.where(height > 0.0, 0, wp.where(height < 0.0, 1, 2))
    # The direction recovery only uses the reference's sign-independent components.
    ok, support_direction = collision_gjk_adjoint._recover_direction(
      mesh_vert, geomtype2, point2, feature, geom2.pos, geom2.rot, geom2.size, geom2.margin, geom2.vertadr, reference
    )
    if not ok:
      return
    prism[k] = point1
    directions[k] = support_direction
    features[k] = feature

  if mixed and (geomtype2 == GeomType.BOX or geomtype2 == GeomType.MESH):
    delta_a = prism[0] - epa_vert[2 * face_vertices[0] + 1]
    delta_b = prism[1] - epa_vert[2 * face_vertices[1] + 1]
    delta_c = prism[2] - epa_vert[2 * face_vertices[2] + 1]
    weights = _tri_affine_coord(delta_a, delta_b, delta_c, epa_pr[face_index])
    point2 = (
      weights[0] * epa_vert[2 * face_vertices[0] + 1]
      + weights[1] * epa_vert[2 * face_vertices[1] + 1]
      + weights[2] * epa_vert[2 * face_vertices[2] + 1]
    )
    length = wp.norm_l2(point2)
    if length < 1.0e-12:
      return
    features[3] = support(geom2, geomtype2, point2 / length).vertex_index
    if features[3] < 0:
      return

  prism_out[cid] = prism
  direction_out[cid] = directions
  feature_out[cid] = features
  reference_out[cid] = reference
  top_out[cid] = prism_top
  if is_gjk:
    case_out[cid] = int(_CASE_GJK_FEATURE) | (result.dim << _CASE_DIM_SHIFT)
  else:
    case_out[cid] = wp.where(mixed, int(_CASE_EPA_HFIELD), int(_CASE_EPA))


@wp.func
def _hfield_project_top(top: wp.mat33, point: wp.vec3) -> wp.vec3:
  """Match the prism-top correction in collision_gjk._epa_witness and _inflate."""
  n = wp.vec3(0.0, 0.0, 1.0)
  a, b, c = top[0], top[1], top[2]
  coords = _tri_affine_coord(a, b, c, point)
  if coords[0] > 0.0 and coords[1] > 0.0 and coords[2] > 0.0:
    return coords[0] * a + coords[1] * b + coords[2] * c
  p = wp.where(coords[0] > 0.0, a, wp.where(coords[1] > 0.0, b, c))
  return point - wp.dot(point - p, n) * n


@wp.func
def _hfield_correct_witness(
  # Model:
  mesh_vert: wp.array[wp.vec3],
  # In:
  geomtype: int,
  vertex: int,
  top: wp.mat33,
  pos: wp.vec3,
  mat: wp.mat33,
  size: wp.vec3,
  margin: float,
  vertadr: int,
  point: wp.vec3,
) -> tuple[int, float, wp.vec3, wp.vec3]:
  """Replays the heightfield witness correction of collision_gjk._epa_witness and _inflate."""
  x2 = wp.vec3()
  if geomtype == GeomType.SPHERE or geomtype == GeomType.CAPSULE:
    axis = wp.vec3(mat[0, 2], mat[1, 2], mat[2, 2])
    half_length = wp.where(geomtype == GeomType.CAPSULE, size[1], 0.0)
    sign = wp.sign(wp.dot(axis, point))
    x2 = pos + sign * half_length * axis - (0.5 * margin + size[0]) * wp.vec3(0.0, 0.0, 1.0)
  else:
    length = wp.norm_l2(point)
    if length < 1.0e-12:
      return 0, 0.0, wp.vec3(), wp.vec3()
    x2 = collision_gjk_adjoint._support_frozen(mesh_vert, geomtype, vertex, point / length, pos, mat, size, margin, vertadr)
  x1 = _hfield_project_top(top, x2)
  dvec = x1 - x2
  return 1, -wp.sqrt(wp.dot(dvec, dvec)), x1, x2


@wp.func
def _hfield_replay(
  # In:
  geom1_pos: wp.vec3,
  geom1_quat: wp.quat,
  geom2: collision_gjk.Geom,
  geom2_quat: wp.quat,
  geomtype2: int,
  contact_case: int,
  prism: wp.mat33,
  top: wp.mat33,
  feature: wp.vec4i,
  direction: wp.mat33,
  reference: wp.vec3,
) -> tuple[float, wp.vec3, wp.mat33]:
  """Evaluates heightfield contact geometry with the recovered feature fixed."""
  tag = contact_case & _CASE_TAG_MASK
  if tag == _CASE_DEAD:
    return 0.0, wp.vec3(), wp.mat33()

  geom1_mat = math.quat_to_mat(geom1_quat)
  geom2_mat = math.quat_to_mat(geom2_quat)
  geom2_pos = geom2.pos
  geom2_size = geom2.size
  margin = geom2.margin
  mesh_vert, vertadr = geom2.vert, geom2.vertadr

  if tag == _CASE_FROZEN:
    dist0, x1w, x2w = collision_gjk_adjoint._replay_frozen(
      prism, (contact_case & _CASE_NEG_BIT) != 0, geom1_pos, geom1_mat, geom2_pos, geom2_mat
    )
    return dist0, 0.5 * (x1w + x2w), make_frame(x1w - x2w if dist0 <= 0.0 else x2w - x1w)

  hfield_mat_t = wp.transpose(geom1_mat)
  local_pos = hfield_mat_t @ (geom2_pos - geom1_pos)
  local_mat = hfield_mat_t @ geom2_mat
  shape_margin = 2.0 * margin

  ok = int(0)
  dist = float(0.0)
  x1 = wp.vec3(0.0, 0.0, 0.0)
  x2 = wp.vec3(0.0, 0.0, 0.0)

  if tag == _CASE_GJK_FEATURE:
    dim = (contact_case >> _CASE_DIM_SHIFT) & _CASE_DIM_MASK
    normal_f = wp.vec3()
    if geomtype2 == GeomType.SPHERE or geomtype2 == GeomType.CAPSULE:
      axis_f = wp.vec3(local_mat[0, 2], local_mat[1, 2], local_mat[2, 2])
      half_f = wp.where(geomtype2 == GeomType.CAPSULE, geom2_size[1], 0.0)
      ok, dist, x1, x2, normal_f = collision_gjk_adjoint._replay_gjk_feature(
        dim,
        contact_case >> _CASE_SIGN_SHIFT,
        prism,
        local_pos,
        axis_f,
        geom2_size[0],
        half_f,
        shape_margin,
      )
    else:
      ok, dist, x1, x2, normal_f = collision_gjk_adjoint._replay_gjk(
        mesh_vert,
        dim,
        geomtype2,
        feature,
        prism,
        direction,
        local_pos,
        local_mat,
        geom2_size,
        shape_margin,
        vertadr,
      )
    if ok != 0:
      pos = geom1_mat @ (0.5 * (x1 + x2 + margin * wp.normalize(normal_f))) + geom1_pos
      return dist + margin, pos, make_frame(geom1_mat @ normal_f)
    return 0.0, wp.vec3(), wp.mat33()
  elif tag == _CASE_GJK_SIDE:
    ok, dist, x1, x2 = _hfield_correct_witness(
      mesh_vert, geomtype2, -1, top, local_pos, local_mat, geom2_size, shape_margin, vertadr, reference
    )
  elif tag == _CASE_EPA or tag == _CASE_EPA_HFIELD:
    ok, dist, x1, x2 = collision_gjk_adjoint._replay_epa(
      mesh_vert,
      geomtype2,
      feature,
      prism,
      direction,
      reference,
      local_pos,
      local_mat,
      geom2_size,
      shape_margin,
      vertadr,
    )
    if ok != 0 and tag == _CASE_EPA_HFIELD:
      ok, dist, x1, x2 = _hfield_correct_witness(
        mesh_vert, geomtype2, feature[3], top, local_pos, local_mat, geom2_size, shape_margin, vertadr, x2
      )

  if ok == 0:
    return 0.0, wp.vec3(), wp.mat33()

  normal = x1 - x2 if dist <= 0.0 else x2 - x1
  pos = geom1_mat @ (0.5 * (x1 + x2 + margin * wp.normalize(normal))) + geom1_pos
  return dist + margin, pos, make_frame(geom1_mat @ normal)


@wp.func
def _hfield_contract(
  # In:
  geom1_pos: wp.vec3,
  geom1_quat: wp.quat,
  geom2: collision_gjk.Geom,
  geom2_quat: wp.quat,
  geomtype2: int,
  contact_case: int,
  prism: wp.mat33,
  top: wp.mat33,
  feature: wp.vec4i,
  direction: wp.mat33,
  reference: wp.vec3,
  pos_bar: wp.vec3,
  dist_bar: float,
  frame_bar: wp.mat33,
):
  dist, pos, frame = _hfield_replay(
    geom1_pos, geom1_quat, geom2, geom2_quat, geomtype2, contact_case, prism, top, feature, direction, reference
  )
  phi = wp.dot(pos, pos_bar) + dist * dist_bar
  return phi + wp.ddot(frame, frame_bar)


@event_scope
def hfield_contact_witness(m: Model, d_out: Data, ctx: CollisionConvexBackwardContext):
  """Recover heightfield prism features in reusable backward scratch."""
  naconmax = ctx.case.shape[0]
  ctx.probe_count.zero_()

  wp.launch(
    _hfield_witness,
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
      m.mesh_vert,
      m.mesh_graph,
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
      d_out.geom_xpos,
      d_out.geom_xquat,
      d_out.contact.dist,
      d_out.contact.pos,
      d_out.contact.frame,
      d_out.contact.includemargin,
      d_out.contact.geom,
      d_out.contact.worldid,
      d_out.nacon,
      ctx.epa_vert,
      ctx.epa_vert_index,
      ctx.epa_face,
      ctx.epa_pr,
      ctx.epa_norm2,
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
    ],
    block_dim=m.block_dim.convex_ccd,
  )
