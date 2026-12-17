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
"""Backward pass for collisions between primitive shapes."""

import warp as wp

from mujoco_warp._src import collision_primitive_core
from mujoco_warp._src import math
from mujoco_warp._src.backward import smooth as smooth_bwd
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_driver import MJ_COLLISION_TABLE
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import GeomType
from mujoco_warp._src.types import Model
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": True})

# Analytic primitive pairs, in the forward collision table's order.
_SUPPORTED_PAIRS = {
  (GeomType.PLANE, GeomType.SPHERE),
  (GeomType.PLANE, GeomType.CAPSULE),
  (GeomType.PLANE, GeomType.ELLIPSOID),
  (GeomType.PLANE, GeomType.CYLINDER),
  (GeomType.PLANE, GeomType.BOX),
  (GeomType.SPHERE, GeomType.SPHERE),
  (GeomType.SPHERE, GeomType.CAPSULE),
  (GeomType.SPHERE, GeomType.CYLINDER),
  (GeomType.SPHERE, GeomType.BOX),
  (GeomType.CAPSULE, GeomType.CAPSULE),
}

_UNSUPPORTED_PAIRS = {
  math.upper_trid_index(len(GeomType), first.value, second.value): f"{first.name.lower()}-{second.name.lower()}"
  for first in GeomType
  for second in GeomType
  if first <= second <= GeomType.SDF and (first, second) not in _SUPPORTED_PAIRS
}


def unsupported_collisions(m: Model) -> tuple[str, ...]:
  """Returns reasons if the model contains collision pairs without a complete pose VJP."""
  if m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT):
    return ()
  unsupported = [name for index, name in _UNSUPPORTED_PAIRS.items() if m.geom_pair_type_count[index]]
  if unsupported:
    return ("contact pose gradients are not implemented for: " + ", ".join(unsupported),)
  return ()


@wp.func
def _plane_replay(
  # In:
  normal: wp.vec3,
  point: wp.vec3,
  geom: Geom,
  geomtype: int,
  slot: int,
) -> tuple[float, wp.vec3, wp.mat33]:
  """Replay a plane contact with the retained primitive contact slot."""
  dist, pos = float(0.0), wp.vec3()
  frame = math.make_frame(normal)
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
  return dist, pos, frame


@wp.func
def _primitive_replay(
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
) -> tuple[float, wp.vec3, wp.mat33]:
  """Evaluates primitive contact geometry with the primal slot fixed."""
  m0, m1 = math.quat_to_mat(quat0), math.quat_to_mat(quat1)
  if type0 == GeomType.PLANE:
    geom = Geom()
    geom.pos = pos1
    geom.rot = m1
    geom.size = size1
    return _plane_replay(m0[:, 2], pos0, geom, type1, slot)
  dist, pos, n = float(0.0), wp.vec3(), wp.vec3()
  if type0 == GeomType.SPHERE and type1 == GeomType.SPHERE:
    dist, pos, n = collision_primitive_core.sphere_sphere(pos0, size0[0], pos1, size1[0], m0[:, 2], m1[:, 2])
  elif type0 == GeomType.SPHERE and type1 == GeomType.BOX:
    dist, pos, n = collision_primitive_core.sphere_box(pos0, size0[0], pos1, m1, size1)
  elif type0 == GeomType.SPHERE and type1 == GeomType.CAPSULE:
    dist, pos, n = collision_primitive_core.sphere_capsule(pos0, m0[:, 2], size0[0], pos1, m1[:, 2], size1[0], size1[1])
  elif type0 == GeomType.SPHERE and type1 == GeomType.CYLINDER:
    dist, pos, n = collision_primitive_core.sphere_cylinder(pos0, m0[:, 2], size0[0], pos1, m1[:, 2], size1[0], size1[1])
  elif type0 == GeomType.CAPSULE and type1 == GeomType.CAPSULE:
    axis0, axis1 = m0[:, 2] * size0[1], m1[:, 2] * size1[1]
    a, b = pos0 - axis0, pos0 + axis0
    c, e = pos1 - axis1, pos1 + axis1
    _, weights0, weights1 = collision_primitive_core._segment_weights(a, b, c, e)
    weights = weights0 if slot == 0 else weights1
    # Replay one slot directly to avoid differentiating the forward's output component writes.
    dist, pos, n = collision_primitive_core.sphere_sphere(
      a + weights[0] * (b - a), size0[0], c + weights[1] * (e - c), size1[0], m0[:, 2], m1[:, 2]
    )
  return dist, pos, math.make_frame(n)


@wp.func
def _primitive_contract(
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
  point_bar: wp.vec3,
  dist_bar: float,
  frame_bar: wp.mat33,
):
  dist, pos, frame = _primitive_replay(pos0, quat0, pos1, quat1, size0, size1, type0, type1, slot)
  return wp.dot(pos, point_bar) + dist * dist_bar + wp.ddot(frame, frame_bar)


@wp.func
def _primitive_vjp(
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
  point_bar: wp.vec3,
  dist_bar: float,
  frame_bar: wp.mat33,
) -> tuple[wp.vec3, wp.quat, wp.vec3, wp.quat]:
  # Return typed pose cotangents so unrolled pair loops do not rebind a grad tuple.
  grads = wp.grad(_primitive_contract)(
    pos0, quat0, pos1, quat1, size0, size1, type0, type1, slot, point_bar, dist_bar, frame_bar
  )
  return grads[0], grads[1], grads[2], grads[3]


@cache_kernel
def _narrowphase_vjp(pairs: tuple, deterministic: bool = False):
  """Gather contact cotangents and differentiate the model's primitive collision pairs."""
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    # A contact contributes to at most two geoms.
    module_options["deterministic_max_records"] = 2

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    geom_type: wp.array[int],
    geom_size: wp.array2d[wp.vec3],
    # Data in:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xquat_in: wp.array2d[wp.quat],
    contact_geom_in: wp.array[wp.vec2i],
    contact_efc_address_in: wp.array2d[int],
    contact_worldid_in: wp.array[int],
    contact_geomcollisionid_in: wp.array[int],
    nacon_in: wp.array[int],
    # In:
    adj_contact_pos: wp.array[wp.vec3],
    adj_contact_frame: wp.array[wp.mat33],
    res_efc_pos: wp.array2d[float],
    # Out:
    adj_geom_xpos_out: wp.array2d[wp.vec3],
    adj_geom_xquat_out: wp.array2d[wp.quat],
  ):
    contactid = wp.tid()
    if contactid >= nacon_in[0]:
      return
    worldid = contact_worldid_in[contactid]
    point_bar = adj_contact_pos[contactid] if adj_contact_pos else wp.vec3()
    frame_bar = adj_contact_frame[contactid] if adj_contact_frame else wp.mat33()
    efc = contact_efc_address_in[contactid, 0]
    dist_bar = float(0.0)
    if efc >= 0:
      dist_bar = res_efc_pos[worldid, efc]
    if dist_bar == 0.0 and point_bar == wp.vec3() and frame_bar == wp.mat33():
      return
    g0, g1 = contact_geom_in[contactid][0], contact_geom_in[contactid][1]
    type0, type1 = geom_type[g0], geom_type[g1]
    gw = worldid % geom_size.shape[0]
    p0, p1 = geom_xpos_in[worldid, g0], geom_xpos_in[worldid, g1]
    q0, q1 = geom_xquat_in[worldid, g0], geom_xquat_in[worldid, g1]
    s0, s1 = geom_size[gw, g0], geom_size[gw, g1]
    for i in range(wp.static(len(pairs))):
      if type0 == wp.static(pairs[i][0]) and type1 == wp.static(pairs[i][1]):
        dp0, dq0, dp1, dq1 = _primitive_vjp(
          p0,
          q0,
          p1,
          q1,
          s0,
          s1,
          wp.static(pairs[i][0]),
          wp.static(pairs[i][1]),
          contact_geomcollisionid_in[contactid],
          point_bar,
          dist_bar,
          frame_bar,
        )
        wp.atomic_add(adj_geom_xpos_out, worldid, g0, dp0)
        wp.atomic_add(adj_geom_xquat_out, worldid, g0, dq0)
        wp.atomic_add(adj_geom_xpos_out, worldid, g1, dp1)
        wp.atomic_add(adj_geom_xquat_out, worldid, g1, dq1)
        return

  return kernel


@event_scope
def contact_qpos_vjp(
  m: Model,
  d: Data,
  adj_contact_pos: wp.array,
  adj_contact_frame: wp.array,
  adj_efc_pos: wp.array,
  adj_cdof: wp.array,
  adj_subtree_com: wp.array,
  res_qpos: wp.array,
):
  """Propagate contact point, frame and distance gradients through both geometry poses."""
  pairs = tuple(
    (int(first), int(second))
    for first, second in MJ_COLLISION_TABLE
    if (first, second) in _SUPPORTED_PAIRS
    and m.geom_pair_type_count[math.upper_trid_index(len(GeomType), first.value, second.value)]
  )
  res_geom_xpos = wp.zeros_like(d.geom_xpos, requires_grad=False)
  res_geom_xquat = wp.zeros_like(d.geom_xquat, requires_grad=False)
  wp.launch(
    _narrowphase_vjp(pairs, bool(m.opt.deterministic & DeterminismType.ATOMICS)),
    dim=d.contact.pos.shape[0],
    inputs=[
      m.geom_type,
      m.geom_size,
      d.geom_xpos,
      d.geom_xquat,
      d.contact.geom,
      d.contact.efc_address,
      d.contact.worldid,
      d.contact.geomcollisionid,
      d.nacon,
      adj_contact_pos,
      adj_contact_frame,
      adj_efc_pos,
    ],
    outputs=[res_geom_xpos, res_geom_xquat],
  )
  # For v + omega x (p - c), the derivative of c cancels the origin shift in cdof.
  smooth_bwd.kinematics_qpos_vjp(m, d, res_geom_xpos, res_geom_xquat, adj_cdof, res_qpos, contact=True, adj_com=adj_subtree_com)
