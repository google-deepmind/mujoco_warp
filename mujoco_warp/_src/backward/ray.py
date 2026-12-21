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

"""Adjoints for ray queries on the recorded surface."""

import dataclasses

import warp as wp

from mujoco_warp._src import diff
from mujoco_warp._src import math
from mujoco_warp._src.backward import io as io_bwd
from mujoco_warp._src.backward import smooth as smooth_bwd
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import GeomType
from mujoco_warp._src.warp_util import cache_kernel

wp.set_module_options({"enable_backward": False})


@wp.struct
class _Hit:
  geom: int
  dist: float
  normal: wp.vec3
  direction: wp.vec3
  offset: wp.vec3
  rotation: wp.quat


@dataclasses.dataclass
class _Query:
  geom_type: wp.array
  geom_size: wp.array
  geom_xpos: wp.array
  geom_xquat: wp.array
  pnt: wp.array
  vec: wp.array
  dist: wp.array | None = None
  geomid: wp.array | None = None
  normal: wp.array | None = None
  mask: wp.array | None = None
  mask_id: wp.array | None = None
  hits: wp.array | None = None
  deterministic: bool = False


@wp.kernel
def _save_hits(
  # Data in:
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  # In:
  pnt: wp.array2d[wp.vec3],
  vec: wp.array2d[wp.vec3],
  dist: wp.array2d[float],
  geomid: wp.array2d[int],
  normal: wp.array2d[wp.vec3],
  mask: wp.array2d[bool],
  mask_id: wp.array[int],
  # Out:
  hits_out: wp.array2d[_Hit],
):
  w, r = wp.tid()
  hit = _Hit()
  hit.geom = -2  # A masked ray preserves its previous outputs, including their gradients.
  if not mask or mask[w, mask_id[r] if mask_id else r]:
    g = geomid[w, r]
    hit.geom = g
    if g >= 0:
      idx = w % pnt.shape[0]
      hit.dist = dist[w, r]
      hit.direction = vec[idx, r]
      hit.normal = normal[w, r]
      hit.offset = pnt[idx, r] - geom_xpos_in[w, g] + hit.dist * hit.direction
      hit.rotation = geom_xquat_in[w, g]
  hits_out[w, r] = hit


@wp.func
def _normal_vjp(kind: int, size: wp.vec3, hit: _Hit, seed: wp.vec3) -> wp.vec3:
  """Transpose of the shape operator at a fixed hit, in world coordinates."""
  n = hit.normal
  tangent = seed - wp.dot(seed, n) * n
  if kind == GeomType.SPHERE:
    return tangent / size[0]
  if kind == GeomType.CAPSULE or kind == GeomType.CYLINDER:
    axis = math.quat_to_mat(hit.rotation)[:, 2]
    if kind == GeomType.CAPSULE and wp.abs(wp.dot(hit.offset, axis)) > size[1]:
      return tangent / size[0]
    if kind == GeomType.CYLINDER and wp.abs(wp.dot(n, axis)) > 0.5:
      return wp.vec3()
    return (tangent - wp.dot(tangent, axis) * axis) / size[0]
  if kind == GeomType.ELLIPSOID:
    rot = math.quat_to_mat(hit.rotation)
    radii2 = wp.cw_mul(size, size)
    gradient = wp.cw_div(wp.transpose(rot) @ hit.offset, radii2)
    return rot @ wp.cw_div(wp.transpose(rot) @ tangent, radii2) / wp.length(gradient)
  # Plane, box and individual heightfield or mesh triangles have constant local normals.
  return wp.vec3()


@cache_kernel
def _rays_vjp(deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    module_options["deterministic_max_records"] = 2

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    geom_type: wp.array[int],
    geom_size: wp.array2d[wp.vec3],
    # In:
    hits: wp.array2d[_Hit],
    # Out:
    geom_xpos_grad_out: wp.array2d[wp.vec3],
    geom_xquat_grad_out: wp.array2d[wp.quat],
    pnt_grad_out: wp.array2d[wp.vec3],
    vec_grad_out: wp.array2d[wp.vec3],
    dist_grad_out: wp.array2d[float],
    normal_grad_out: wp.array2d[wp.vec3],
  ):
    w, r = wp.tid()
    hit = hits[w, r]
    g = hit.geom
    if g == -2:
      return
    dt = dist_grad_out[w, r]
    dn = normal_grad_out[w, r]
    dist_grad_out[w, r] = 0.0
    normal_grad_out[w, r] = wp.vec3()
    if g < 0:
      return
    n, v = hit.normal, hit.direction
    denom = wp.dot(n, v)
    if wp.abs(denom) <= 1.0e-6 * wp.length(v):
      return

    # The normal component of the relative hit motion vanishes. Eliminate
    # the distance differential before applying the rigid pose pullback.
    offset_bar = _normal_vjp(geom_type[g], geom_size[w % geom_size.shape[0], g], hit, dn)
    bar = offset_bar - n * ((dt + wp.dot(offset_bar, v)) / denom)
    torque = wp.cross(n, dn) - wp.cross(hit.offset, bar)
    wp.atomic_sub(geom_xpos_grad_out, w, g, bar)
    wp.atomic_add(geom_xquat_grad_out, w, g, smooth_bwd.mocap_quat_vjp(hit.rotation, torque))
    wp.atomic_add(pnt_grad_out, w % pnt_grad_out.shape[0], r, bar)
    wp.atomic_add(vec_grad_out, w % vec_grad_out.shape[0], r, hit.dist * bar)

  return kernel


def _save(q: _Query):
  q.hits = wp.empty(q.dist.shape, dtype=_Hit)
  wp.launch(
    _save_hits,
    dim=q.dist.shape,
    inputs=[q.geom_xpos, q.geom_xquat, q.pnt, q.vec, q.dist, q.geomid, q.normal, q.mask, q.mask_id],
    outputs=[q.hits],
  )


def _save_returned(q: _Query, result):
  q.dist, q.geomid, q.normal = result
  _save(q)
  return q.dist, q.normal


def record_ray(tape, m, d, pnt, vec, geomgroup=None, flg_static=True, bodyexclude=-1, rc=None):
  if tape is None:
    return None
  query = _Query(m.geom_type, m.geom_size, d.geom_xpos, d.geom_xquat, pnt, vec)
  query.deterministic = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  return diff.Recording((query,), save_result=_save_returned)


def record_rays(
  tape, m, d, pnt, vec, geomgroup, flg_static, bodyexclude, dist, geomid, normal, rc=None, mask=None, mask_id=None
):
  if tape is None:
    return None
  # Hit recording reads the ray and pose after the forward writes its outputs.
  # The normal derivative also reads the shape and dimensions in backward.
  inputs = (pnt, vec, m.geom_type, m.geom_size, d.geom_xpos, d.geom_xquat, bodyexclude, mask, mask_id)
  outputs = (dist, geomid, normal)
  for i, out in enumerate(outputs):
    if any(diff.overlaps(out, a) for a in (*inputs, *outputs[:i]) if a is not None):
      raise ValueError("Taped ray queries require outputs distinct from each other and the inputs")
  if io_bwd.overlaps_retained(tape, outputs):
    raise ValueError("rays must preserve earlier states on the tape")
  query = _Query(m.geom_type, m.geom_size, d.geom_xpos, d.geom_xquat, pnt, vec, dist, geomid, normal, mask, mask_id)
  query.deterministic = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  return diff.Recording((query,), save_outputs=_save, array_outputs=(dist, normal))


def rays_backward(q: _Query):
  wp.launch(
    _rays_vjp(q.deterministic),
    dim=q.hits.shape,
    inputs=[q.geom_type, q.geom_size, q.hits],
    outputs=[q.geom_xpos.grad, q.geom_xquat.grad, q.pnt.grad, q.vec.grad, q.dist.grad, q.normal.grad],
  )
