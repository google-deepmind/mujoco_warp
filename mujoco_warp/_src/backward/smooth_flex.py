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
"""Adjoints for flex forces and equality constraints.

The local contractions differentiate the forces evaluated by the forward, including its
finite-step elastic damper, and propagate vertex motions through their body attachments.
The surrounding rigid-body, mass and constraint solves use the ordinary step adjoint.
Internal cell rotations use Warp's xyzw convention, matching the forward corotational helpers.
"""

import numpy as np
import warp as wp

from mujoco_warp._src import constraint
from mujoco_warp._src import diff
from mujoco_warp._src import math
from mujoco_warp._src import passive
from mujoco_warp._src import support
from mujoco_warp._src.backward import smooth as smooth_bwd
from mujoco_warp._src.backward import util as util_bwd
from mujoco_warp._src.backward.types import BackwardContext
from mujoco_warp._src.backward.types import BackwardFields
from mujoco_warp._src.types import FLEX_STIFFNESS_3D
from mujoco_warp._src.types import MJ_MINVAL
from mujoco_warp._src.types import SHELL_BEND_SIZE
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import mat43
from mujoco_warp._src.types import vec5
from mujoco_warp._src.types import vec6
from mujoco_warp._src.types import vec12
from mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": True})
_vec8i = wp.types.vector(length=8, dtype=int)


def model_reasons(m: Model) -> tuple[str, ...]:
  """Checks the fixed flex structure before recording a step."""
  reasons = []
  if not np.isin(m.flex_dim.numpy(), (2, 3)).all():
    reasons.append("flex dimensions other than 2 and 3")
  if m.has_flex_snh:
    reasons.append("stable Neo-Hookean elasticity (requires the discrete integrator)")
  return tuple(reasons)


@wp.kernel(enable_backward=False)
def _gather_vertex_motion(
  # Model:
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_simple: wp.array[int],
  dof_parentid: wp.array[int],
  flex_vertbodyid: wp.array[int],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  flexvert_xpos_in: wp.array2d[wp.vec3],
  # In:
  lam: wp.array2d[float],
  # Out:
  velocity_out: wp.array2d[wp.vec3],
  acceleration_out: wp.array2d[wp.vec3],
  adjoint_out: wp.array2d[wp.vec3],
):
  world, vertex = wp.tid()
  velocity, acceleration, adjoint = wp.vec3(), wp.vec3(), wp.vec3()
  body = flex_vertbodyid[vertex]
  if body > 0:
    body = body_weldid[body]
    start = body_dofadr[body]
    simple = body_simple[body] == 2
    dof = start + body_dofnum[body] - 1 if body_dofnum[body] else -1
    offset = flexvert_xpos_in[world, vertex] - subtree_com_in[world, body_rootid[body]]
    while dof >= 0:
      column = cdof_in[world, dof]
      axis = wp.spatial_bottom(column)
      if not simple:
        axis += wp.cross(wp.spatial_top(column), offset)
      velocity += axis * qvel_in[world, dof]
      acceleration += axis * qacc_in[world, dof]
      adjoint += axis * lam[world, dof]
      dof = (dof - 1 if dof > start else -1) if simple else dof_parentid[dof]
  velocity_out[world, vertex] = velocity
  acceleration_out[world, vertex] = acceleration
  adjoint_out[world, vertex] = adjoint


@wp.kernel(enable_backward=False)
def _scatter_vertex_gradients(
  # Model:
  body_rootid: wp.array[int],
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  body_simple: wp.array[int],
  body_ipos: wp.array2d[wp.vec3],
  dof_parentid: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_vert: wp.array[wp.vec3],
  # Data in:
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  xquat_in: wp.array2d[wp.quat],
  xiquat_in: wp.array2d[wp.quat],
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  flexvert_xpos_in: wp.array2d[wp.vec3],
  # In:
  lam: wp.array2d[float],
  position_bar: wp.array2d[wp.vec3],
  velocity_bar: wp.array2d[wp.vec3],
  acceleration_bar: wp.array2d[wp.vec3],
  adjoint_bar: wp.array2d[wp.vec3],
  # Out:
  qvel_bar_out: wp.array2d[float],
  xpos_bar_out: wp.array2d[wp.vec3],
  xquat_bar_out: wp.array2d[wp.quat],
  cdof_bar_out: wp.array2d[wp.spatial_vector],
  com_bar_out: wp.array2d[wp.vec3],
):
  world, vertex = wp.tid()
  body = flex_vertbodyid[vertex]
  # Body 0 is the fixed world: its pose has no state or mocap input to differentiate.
  if body <= 0:
    return
  position = position_bar[world, vertex]
  if velocity_bar:
    velocity, acceleration, adjoint = velocity_bar[world, vertex], acceleration_bar[world, vertex], adjoint_bar[world, vertex]
    weld, root = body_weldid[body], body_rootid[body]
    start = body_dofadr[weld]
    simple = body_simple[weld] == 2
    dof = start + body_dofnum[weld] - 1 if body_dofnum[weld] else -1
    offset = flexvert_xpos_in[world, vertex] - subtree_com_in[world, root]
    while dof >= 0:
      column = cdof_in[world, dof]
      angular, axis = wp.spatial_top(column), wp.spatial_bottom(column)
      value = qvel_in[world, dof] * velocity + qacc_in[world, dof] * acceleration + lam[world, dof] * adjoint
      angular_bar = wp.vec3()
      if not simple:
        axis += wp.cross(angular, offset)
        angular_bar = wp.cross(offset, value)
        position += wp.cross(value, angular)
        wp.atomic_add(com_bar_out, world, root, wp.cross(angular, value))  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(qvel_bar_out, world, dof, wp.dot(axis, velocity))  # kernel_analyzer: ignore[atomic]
      wp.atomic_add(cdof_bar_out, world, dof, wp.spatial_vector(angular_bar, value))  # kernel_analyzer: ignore[atomic]
      dof = (dof - 1 if dof > start else -1) if simple else dof_parentid[dof]
  # Express the point cotangent at the inertial frame consumed by the kinematics VJP.
  # Form the offset in local coordinates to avoid subtracting large world positions.
  offset = math.rot_vec_quat(flex_vert[vertex] - body_ipos[world % body_ipos.shape[0], body], xquat_in[world, body])
  torque = wp.cross(offset, position)
  quat_bar = smooth_bwd.mocap_quat_vjp(xiquat_in[world, body], torque)
  wp.atomic_add(xpos_bar_out, world, body, position)  # kernel_analyzer: ignore[atomic]
  wp.atomic_add(xquat_bar_out, world, body, quat_bar)  # kernel_analyzer: ignore[atomic]


def _scatter_points(
  m: Model,
  d: Data,
  position_bar,
  bc: BackwardContext,
  velocity_bar=None,
  qvel_bar=None,
  *,
  lam=None,
  acceleration_bar=None,
  adjoint_bar=None,
  nodes=False,
):
  """Accumulates one set of point cotangents before projecting the combined body gradients."""
  wp.launch(
    _scatter_vertex_gradients,
    dim=(d.nworld, m.nflexnode if nodes else m.nflexvert),
    inputs=[
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_simple,
      m.body_ipos,
      m.dof_parentid,
      m.flex_nodebodyid if nodes else m.flex_vertbodyid,
      m.flex_node if nodes else m.flex_vert,
      d.qvel,
      d.qacc,
      d.xquat,
      d.xiquat,
      d.subtree_com,
      d.cdof,
      d.flexnode_xpos if nodes else d.flexvert_xpos,
      lam,
      position_bar,
      velocity_bar,
      acceleration_bar,
      adjoint_bar,
    ],
    outputs=[qvel_bar, bc.adj_xipos, bc.adj_xiquat, bc.adj_cdof, bc.adj_subtree_com],
  )


def scatter_vertex_gradients(
  m: Model,
  d: Data,
  bc: BackwardContext,
  position_bar: wp.array,
  qpos_bar: wp.array,
  *,
  mocap_scale: float = 1.0,
  nodes: bool = False,
):
  """Propagates Cartesian flex losses through interpolation and body attachments."""
  smooth_bwd.clear_kinematic_grads(bc)
  if m.nflexnode and not nodes:
    node_bar = wp.zeros_like(d.flexnode_xpos)
    _interpolate_vertex_gradients(m, d, position_bar, node_bar)
    _scatter_points(m, d, node_bar, bc, nodes=True)
  _scatter_points(m, d, position_bar, bc, nodes=nodes)
  smooth_bwd.kinematics_qpos_vjp(m, d, bc, qpos_bar)
  smooth_bwd.kinematics_mocap_backward(m, d, bc, scale=mocap_scale)


def _gather_motion(m: Model, d: Data, lam, *, nodes=False):
  """Gather velocity, acceleration and solver-adjoint motion through the same point Jacobian."""
  positions = d.flexnode_xpos if nodes else d.flexvert_xpos
  velocity, acceleration, adjoint = [wp.empty_like(positions) for _ in range(3)]
  wp.launch(
    _gather_vertex_motion,
    dim=positions.shape,
    inputs=[
      m.body_rootid,
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.body_simple,
      m.dof_parentid,
      m.flex_nodebodyid if nodes else m.flex_vertbodyid,
      d.qvel,
      d.qacc,
      d.subtree_com,
      d.cdof,
      positions,
      lam,
    ],
    outputs=[velocity, acceleration, adjoint],
  )
  return velocity, acceleration, adjoint


@wp.kernel
def _stretch_contract(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  flex_dim: wp.array[int],
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_elemedgeadr: wp.array[int],
  flex_elem: wp.array[int],
  flex_elemedge: wp.array[int],
  flexedge_length0: wp.array[float],
  flex_stiffness: wp.array[float],
  flex_damping: wp.array[float],
  flexedge_J_rownnz: wp.array[int],
  flex_elemflexid: wp.array[int],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array2d[float],
):
  w, elemid = wp.tid()
  f = flex_elemflexid[elemid]
  if flex_interp[f] != 0:
    return
  base = flex_stiffnessadr[f]
  if base < 0 or flex_stiffness[base] == 0.0:
    return
  dim = flex_dim[f]
  nedge = 3 if dim == 2 else 6
  local = elemid - flex_elemadr[f]
  adr = base + local * (21 if dim == 2 else wp.static(FLEX_STIFFNESS_3D))
  eadr = flex_elemdataadr[f] + local * (dim + 1)
  vadr = flex_vertadr[f]
  pos, vel, lam = mat43(), mat43(), mat43()
  for i in range(4):
    if i < dim + 1:
      vert = vadr + flex_elem[eadr + i]
      pos[i] = vert_pos[w, vert]
      vel[i] = xvel[w, vert]
      lam[i] = xlam[w, vert]
  edges = passive.stretch_edge_endpoints(dim)
  elongation = vec6()
  contraction = vec6()
  dt = opt_timestep[w % opt_timestep.shape[0]]
  damping = flex_damping[f]
  spring = not (opt_disableflags & DisableBit.SPRING)
  damper = not (opt_disableflags & DisableBit.DAMPER) and dt > 0.0 and damping / dt > 0.0
  for e in range(6):
    if e < nedge:
      i, j = edges[e, 0], edges[e, 1]
      g = pos[i] - pos[j]
      axis, length = math.normalize_with_norm(g)
      edgeid = flex_edgeadr[f] + flex_elemedge[flex_elemedgeadr[f] + local * nedge + e]
      reference = flexedge_length0[edgeid]
      value = float(0.0)
      if spring:
        value = passive.stretch_elongation_scalar(length, reference)
      if damper and flexedge_J_rownnz[edgeid] > 0:
        delta = dt * wp.dot(axis, vel[i] - vel[j])
        value += delta * (2.0 * length - delta) * (damping / dt)
      elongation[e] = value
      contraction[e] = wp.dot(g, lam[i] - lam[j])
  # Contract the packed symmetric stiffness directly, without a dense 6x6 temporary.
  # Fixed-size loops preserve local vector values in Warp's reverse replay.
  value = float(0.0)
  for i in range(6):
    for j in range(6):
      if i < nedge and j >= i and j < nedge:
        index = i * nedge - i * (i - 1) // 2 + j - i
        product = contraction[i] * elongation[j]
        if i != j:
          product += contraction[j] * elongation[i]
        value += flex_stiffness[adr + index] * product
  # -lambda.T force: the residual's local spring/damper contribution.
  phi_out[w, elemid] = value


@wp.func
def _bend_edge(
  # In:
  w: int,
  vertadr: int,
  edge: wp.vec2i,
  flap: wp.vec2i,
  opposite: int,
  reference: float,
  spring: bool,
  damping: float,
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
) -> tuple[float, float]:
  """Returns the dihedral Jacobian times lambda and the spring plus damping strain."""
  if flap[1] < 0 or (flap[0] != opposite and flap[1] != opposite):
    return 0.0, 0.0
  vertices = wp.vec4i(edge[0], edge[1], flap[0], flap[1])
  ok, angle, gradient = passive.dihedral_angle_grad(
    vert_pos[w, vertadr + edge[0]],
    vert_pos[w, vertadr + edge[1]],
    vert_pos[w, vertadr + flap[0]],
    vert_pos[w, vertadr + flap[1]],
  )
  if not ok:
    return 0.0, 0.0
  rate, projection = float(0.0), float(0.0)
  for i in range(4):
    vertex = vertadr + vertices[i]
    rate += wp.dot(gradient[i], xvel[w, vertex])
    projection += wp.dot(gradient[i], xlam[w, vertex])
  strain = passive.wrap_angle(angle - reference) if spring else 0.0
  return projection, strain + damping * rate


@wp.func
def _triangle_product(matrix: wp.array[float], offset: int, projection: wp.vec3, strain: wp.vec3) -> float:
  """Contract a symmetric triangle stiffness matrix stored by its upper triangle."""
  a, b, c = matrix[offset], matrix[offset + 1], matrix[offset + 2]
  d, e, g = matrix[offset + 3], matrix[offset + 4], matrix[offset + 5]
  return wp.dot(projection, wp.mat33(a, b, c, b, d, e, c, e, g) * strain)


@wp.func
def _bend_triangle(
  # Model:
  flex_edge: wp.array[wp.vec2i],
  flex_edgeflap: wp.array[wp.vec2i],
  flex_bending: wp.array[float],
  # In:
  w: int,
  vertadr: int,
  edgeadr: int,
  vertices: wp.vec3i,
  edges: wp.vec3i,
  base: int,
  offset: int,
  spring: bool,
  damping: float,
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
) -> float:
  """Both mesh and cage triangles use CR1 bending with one rest angle per edge."""
  projection, strain = wp.vec3(), wp.vec3()
  for k in range(3):
    edge = edges[k]
    value, delta = _bend_edge(
      w,
      vertadr,
      flex_edge[edgeadr + edge],
      flex_edgeflap[edgeadr + edge],
      vertices[k],
      flex_bending[base + edge],
      spring,
      damping,
      vert_pos,
      xvel,
      xlam,
    )
    projection[k] = value
    strain[k] = delta

  return _triangle_product(flex_bending, offset, projection, strain)


@wp.kernel
def _bend_contract(
  # Model:
  opt_disableflags: int,
  flex_dim: wp.array[int],
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_edgenum: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_elemedgeadr: wp.array[int],
  flex_bendingadr: wp.array[int],
  flex_edge: wp.array[wp.vec2i],
  flex_edgeflap: wp.array[wp.vec2i],
  flex_elem: wp.array[int],
  flex_elemedge: wp.array[int],
  flex_bending: wp.array[float],
  flex_damping: wp.array[float],
  flex_rigid: wp.array[bool],
  flex_elemflexid: wp.array[int],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array2d[float],
):
  w, elemid = wp.tid()
  f = flex_elemflexid[elemid]
  if f < 0 or flex_rigid[f] or flex_dim[f] != 2 or flex_interp[f] != 0:
    return
  base = flex_bendingadr[f]
  if base < 0:
    return
  spring = not (opt_disableflags & DisableBit.SPRING)
  damping = flex_damping[f] if not (opt_disableflags & DisableBit.DAMPER) else 0.0
  local = elemid - flex_elemadr[f]
  elemadr = flex_elemdataadr[f] + 3 * local
  eedgeadr = flex_elemedgeadr[f] + 3 * local
  edgeadr, vertadr = flex_edgeadr[f], flex_vertadr[f]
  vertices = wp.vec3i(flex_elem[elemadr], flex_elem[elemadr + 1], flex_elem[elemadr + 2])
  edges = wp.vec3i(flex_elemedge[eedgeadr], flex_elemedge[eedgeadr + 1], flex_elemedge[eedgeadr + 2])
  offset = base + flex_edgenum[f] + wp.static(SHELL_BEND_SIZE) * local
  phi_out[w, elemid] = _bend_triangle(
    flex_edge,
    flex_edgeflap,
    flex_bending,
    w,
    vertadr,
    edgeadr,
    vertices,
    edges,
    base,
    offset,
    spring,
    damping,
    vert_pos,
    xvel,
    xlam,
  )


@wp.kernel
def _cage_contract(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  flex_nodeadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_bendingadr: wp.array[int],
  flex_nodebodyid: wp.array[int],
  flex_stiffness: wp.array[float],
  flex_bending: wp.array[float],
  flex_damping: wp.array[float],
  flex_edgeequality: wp.array[int],
  flex_rigid: wp.array[bool],
  flex_cageelemadr: wp.array[int],
  flex_cageedgeadr: wp.array[int],
  flex_cageedgenum: wp.array[int],
  flex_cageelem: wp.array[wp.vec3i],
  flex_cageelemedge: wp.array[wp.vec3i],
  flex_cageedge: wp.array[wp.vec2i],
  flex_cageedgeflap: wp.array[wp.vec2i],
  flex_cageedgelen0: wp.array[float],
  flex_cageelemflexid: wp.array[int],
  # In:
  positions: wp.array2d[wp.vec3],
  velocities: wp.array2d[wp.vec3],
  adjoints: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array2d[float],
):
  """Contract shell stretching and bending on the coarse mesh used by the forward pass."""
  world, triangle = wp.tid()
  f = flex_cageelemflexid[triangle]
  if f < 0 or flex_rigid[f]:
    return
  local = triangle - flex_cageelemadr[f]
  vertices, edges = flex_cageelem[triangle], flex_cageelemedge[triangle]
  nodeadr, edgeadr = flex_nodeadr[f], flex_cageedgeadr[f]
  spring = not (opt_disableflags & DisableBit.SPRING)
  damping = flex_damping[f] if not (opt_disableflags & DisableBit.DAMPER) else 0.0
  value = float(0.0)
  base = flex_stiffnessadr[f]
  if base >= 0 and flex_edgeequality[f] != 3 and flex_nodebodyid[nodeadr + vertices[0]] >= 0:
    offset = base + 21 * local
    if flex_stiffness[offset] != 0.0:
      dt = opt_timestep[world % opt_timestep.shape[0]]
      endpoints = passive.stretch_edge_endpoints(2)
      strain, projection = wp.vec3(), wp.vec3()
      for k in range(3):
        i, j = nodeadr + vertices[endpoints[k, 0]], nodeadr + vertices[endpoints[k, 1]]
        delta = positions[world, i] - positions[world, j]
        length = wp.length(delta)
        extension = float(0.0)
        if spring:
          reference = flex_cageedgelen0[edgeadr + edges[k]]
          extension = length * length - reference * reference
        if dt > 0.0 and length > MJ_MINVAL:
          dl = dt * wp.dot(delta, velocities[world, i] - velocities[world, j]) / length
          extension += dl * (2.0 * length - dl) * (damping / dt)
        strain[k] = extension
        projection[k] = wp.dot(delta, adjoints[world, i] - adjoints[world, j])
      value = _triangle_product(flex_stiffness, offset, projection, strain)
  bend = flex_bendingadr[f]
  if bend >= 0:
    bend_offset = bend + flex_cageedgenum[f] + wp.static(SHELL_BEND_SIZE) * local
    value += _bend_triangle(
      flex_cageedge,
      flex_cageedgeflap,
      flex_bending,
      world,
      nodeadr,
      edgeadr,
      vertices,
      edges,
      bend,
      bend_offset,
      spring,
      damping,
      positions,
      velocities,
      adjoints,
    )
  phi_out[world, triangle] = value


@wp.kernel
def _edge_force_contract(
  # Model:
  opt_disableflags: int,
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edge: wp.array[wp.vec2i],
  flexedge_length0: wp.array[float],
  flex_edgestiffness: wp.array[float],
  flex_edgedamping: wp.array[float],
  flexedge_rigid: wp.array[bool],
  flexedge_J_rownnz: wp.array[int],
  flex_edgeflexid: wp.array[int],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array2d[float],
):
  w, edgeid = wp.tid()
  if flexedge_rigid[edgeid] or flexedge_J_rownnz[edgeid] == 0:
    return
  f = flex_edgeflexid[edgeid]
  if flex_interp[f] != 0:
    return
  edge = flex_edge[edgeid]
  i, j = flex_vertadr[f] + edge[0], flex_vertadr[f] + edge[1]
  axis, length = math.normalize_with_norm(vert_pos[w, j] - vert_pos[w, i])
  force = float(0.0)
  if not (opt_disableflags & DisableBit.SPRING):
    force += flex_edgestiffness[f] * (length - flexedge_length0[edgeid])
  if not (opt_disableflags & DisableBit.DAMPER):
    force += flex_edgedamping[f] * wp.dot(axis, xvel[w, j] - xvel[w, i])
  phi_out[w, edgeid] = force * wp.dot(axis, xlam[w, j] - xlam[w, i])


@wp.kernel
def _edge_equality_contract(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  flex_interp: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_edgenum: wp.array[int],
  flex_edge: wp.array[wp.vec2i],
  flexedge_length0: wp.array[float],
  flexedge_invweight0: wp.array[float],
  eq_obj1id: wp.array[int],
  eq_solref: wp.array2d[wp.vec2],
  eq_solimp: wp.array2d[vec5],
  eq_flex_adr: wp.array[int],
  flexedge_efcadr: wp.array[int],
  # Data in:
  eq_active_in: wp.array2d[bool],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  xvel: wp.array2d[wp.vec3],
  xlam: wp.array2d[wp.vec3],
  xacc: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array3d[float],
):
  w, eqflexid, edgeid = wp.tid()
  eqid = eq_flex_adr[eqflexid]
  if not eq_active_in[w, eqid]:
    return
  f = eq_obj1id[eqid]
  if flex_interp[f] != 0:
    return
  if edgeid < flex_edgeadr[f] or edgeid >= flex_edgeadr[f] + flex_edgenum[f] or flexedge_efcadr[edgeid] < 0:
    return
  edge = flex_edge[edgeid]
  i, j = flex_vertadr[f] + edge[0], flex_vertadr[f] + edge[1]
  axis, length = math.normalize_with_norm(vert_pos[w, j] - vert_pos[w, i])
  pos = length - flexedge_length0[edgeid]
  velocity = wp.dot(axis, xvel[w, j] - xvel[w, i])
  acceleration = wp.dot(axis, xacc[w, j] - xacc[w, i])
  z = wp.dot(axis, xlam[w, j] - xlam[w, i])
  kbi = constraint._contact_kbimp(
    opt_disableflags,
    opt_timestep[w % opt_timestep.shape[0]],
    eq_solref[w % eq_solref.shape[0], eqid],
    eq_solimp[w % eq_solimp.shape[0], eqid],
    pos,
    False,
  )
  D = constraint._efc_D(flexedge_invweight0[edgeid], kbi[2])
  phi_out[w, eqflexid, edgeid] = z * D * (acceleration + kbi[0] * kbi[2] * pos + kbi[1] * velocity)


@wp.kernel(enable_backward=False)
def _interp_vertices_vjp(
  # Model:
  flex_interp: wp.array[int],
  flex_cellnum: wp.array[wp.vec3i],
  flex_cagevertadr: wp.array[int],
  flex_nodeadr: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_vertcell: wp.array[int],
  flex_vertnode: wp.array[wp.vec4i],
  flex_vertweight: wp.array[wp.vec4],
  flex_vert0: wp.array[wp.vec3],
  flex_vertflexid: wp.array[int],
  # In:
  vertex_bar: wp.array2d[wp.vec3],
  # Out:
  node_bar_out: wp.array2d[wp.vec3],
):
  world, vertex = wp.tid()
  f = flex_vertflexid[vertex]
  order = flex_interp[f]
  if order == 0:
    return
  seed = vertex_bar[world, vertex]
  if order < 0:
    # Shell vertices have four fixed barycentric weights on the coarse cage.
    cv = flex_cagevertadr[f] + vertex - flex_vertadr[f]
    nodes, weights = flex_vertnode[cv], flex_vertweight[cv]
    for i in range(4):
      if weights[i] != 0.0:
        node = flex_nodeadr[f] + nodes[i]
        wp.atomic_add(node_bar_out, world, node, weights[i] * seed)  # kernel_analyzer: ignore[atomic]
    return
  cells = flex_cellnum[f]
  coord = wp.cw_mul(flex_vert0[vertex], wp.vec3(float(cells[0]), float(cells[1]), float(cells[2])))
  ci = wp.clamp(int(wp.floor(coord[0])), 0, cells[0] - 1)
  cj = wp.clamp(int(wp.floor(coord[1])), 0, cells[1] - 1)
  ck = wp.clamp(int(wp.floor(coord[2])), 0, cells[2] - 1)
  low, high = float(0.0), float(1.0)
  cell = flex_vertcell[vertex]
  if cell >= 0 and cell != (ci * cells[1] + cj) * cells[2] + ck:
    ci, cj, ck = cell // (cells[1] * cells[2]), (cell // cells[2]) % cells[1], cell % cells[2]
    low, high = -0.02, 1.02
  local = wp.vec3(
    wp.clamp(coord[0] - float(ci), low, high),
    wp.clamp(coord[1] - float(cj), low, high),
    wp.clamp(coord[2] - float(ck), low, high),
  )
  for corner in range(8):
    basis = support.eval_basis_trilinear(local, corner)
    if basis != 0.0:
      gi, gj, gk = ci + (corner >> 2), cj + ((corner >> 1) & 1), ck + (corner & 1)
      node = flex_nodeadr[f] + (gi * (cells[1] + 1) + gj) * (cells[2] + 1) + gk
      wp.atomic_add(node_bar_out, world, node, basis * seed)  # kernel_analyzer: ignore[atomic]


def _interpolate_vertex_gradients(m, d, vertex_bar, node_bar):
  wp.launch(
    _interp_vertices_vjp,
    dim=(d.nworld, m.nflexvert),
    inputs=[
      m.flex_interp,
      m.flex_cellnum,
      m.flex_cagevertadr,
      m.flex_nodeadr,
      m.flex_vertadr,
      m.flex_vertcell,
      m.flex_vertnode,
      m.flex_vertweight,
      m.flex_vert0,
      m.flex_vertflexid,
      vertex_bar,
    ],
    outputs=[node_bar],
  )


@wp.func
def _polar_quat(deformation: wp.mat33) -> wp.quat:
  return support.mat33_to_quat_polar(deformation)


@wp.func_grad(_polar_quat)
def _polar_quat_grad(deformation: wp.mat33, seed: wp.quat):
  # Differentiate R.T F = F.T R at the selected proper polar rotation.
  # This avoids differentiating the iteration history or reconstructing a deformed rest shape.
  quat = _polar_quat(deformation)
  rotation = wp.quat_to_matrix(quat)
  stretch = wp.transpose(rotation) * deformation
  stretch = 0.5 * (stretch + wp.transpose(stretch))
  tangent = wp.quat_inverse(quat) * seed
  angular = 0.5 * wp.vec3(tangent[0], tangent[1], tangent[2])
  trace = stretch[0, 0] + stretch[1, 1] + stretch[2, 2]
  multiplier = wp.inverse(trace * wp.identity(n=3, dtype=float) - stretch) * angular
  wp.adjoint[deformation] += rotation * wp.skew(multiplier)


@wp.func
def _cell_nodes(cells: wp.vec3i, start: int, ci: int, cj: int, ck: int) -> _vec8i:
  ids = _vec8i(-1)
  for i in range(8):
    ids[i] = start + ((ci + (i >> 2)) * (cells[1] + 1) + cj + ((i >> 1) & 1)) * (cells[2] + 1) + ck + (i & 1)
  return ids


@wp.func
def _cell_quat(reference: wp.array[wp.vec3], positions: wp.array2d[wp.vec3], world: int, ids: _vec8i) -> wp.quat:
  deformation = wp.mat33()
  for i in range(8):
    grad = 0.25 * wp.vec3(float(2 * (i >> 2) - 1), float(2 * ((i >> 1) & 1) - 1), float(2 * (i & 1) - 1))
    deformation += wp.outer(positions[world, ids[i]], grad)
  extent = reference[ids[7]] - reference[ids[0]]
  inverse_extent = wp.vec3(
    1.0 / extent[0] if extent[0] > MJ_MINVAL else 1.0,
    1.0 / extent[1] if extent[1] > MJ_MINVAL else 1.0,
    1.0 / extent[2] if extent[2] > MJ_MINVAL else 1.0,
  )
  return _polar_quat(deformation * wp.diag(inverse_extent))


@wp.kernel
def _interp_rotations(
  # Model:
  flex_cellnum: wp.array[wp.vec3i],
  flex_nodeadr: wp.array[int],
  flex_node0: wp.array[wp.vec3],
  eq_obj1id: wp.array[int],
  eq_data: wp.array2d[vec12],
  eq_flexstrain_adr: wp.array[int],
  flex_cell_map: wp.array[wp.vec4i],
  # Data in:
  flexnode_xpos_in: wp.array2d[wp.vec3],
  # Out:
  rotations_out: wp.array2d[wp.quat],
):
  world, index = wp.tid()
  nc = flex_cell_map.shape[0]
  if index < nc:
    cell = flex_cell_map[index]
    f, ci, cj, ck = cell[0], cell[1], cell[2], cell[3]
  else:
    eq = eq_flexstrain_adr[index - nc]
    data = eq_data[world % eq_data.shape[0], eq]
    f, ci, cj, ck = int(eq_obj1id[eq]), int(data[0]), int(data[1]), int(data[2])
  ids = _cell_nodes(flex_cellnum[f], flex_nodeadr[f], ci, cj, ck)
  rotations_out[world, index] = _cell_quat(flex_node0, flexnode_xpos_in, world, ids)


@wp.kernel
def _interp_elasticity_contract(
  # Model:
  opt_disableflags: int,
  flex_cellnum: wp.array[wp.vec3i],
  flex_nodeadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_node0: wp.array[wp.vec3],
  flex_stiffness: wp.array[float],
  flex_damping: wp.array[float],
  flex_cell_map: wp.array[wp.vec4i],
  # In:
  positions: wp.array2d[wp.vec3],
  velocities: wp.array2d[wp.vec3],
  adjoints: wp.array2d[wp.vec3],
  rotations: wp.array2d[wp.quat],
  # Out:
  phi_out: wp.array3d[float],
):
  world, cellid, i = wp.tid()
  cell = flex_cell_map[cellid]
  f, ci, cj, ck = cell[0], cell[1], cell[2], cell[3]
  cells = flex_cellnum[f]
  cell_index = (ci * cells[1] + cj) * cells[2] + ck
  base = flex_stiffnessadr[f] + cell_index * 24 * 24
  if flex_stiffnessadr[f] < 0 or flex_stiffness[base] == 0.0:
    return
  ids = _cell_nodes(cells, flex_nodeadr[f], ci, cj, ck)
  rotation = rotations[world, cellid]
  inverse = wp.quat_inverse(rotation)
  lam = wp.quat_rotate(inverse, adjoints[world, ids[i]])
  spring = not (opt_disableflags & DisableBit.SPRING)
  damper = not (opt_disableflags & DisableBit.DAMPER)
  value = float(0.0)
  for j in range(8):
    motion = wp.vec3()
    if spring:
      motion = wp.quat_rotate(inverse, positions[world, ids[j]]) - flex_node0[ids[j]]
    if damper:
      motion += flex_damping[f] * wp.quat_rotate(inverse, velocities[world, ids[j]])
    for row in range(3):
      for col in range(3):
        value += lam[row] * flex_stiffness[base + (3 * i + row) * 24 + 3 * j + col] * motion[col]
  # Interpolated stiffness stores the signed force matrix used by the forward.
  phi_out[world, cellid, i] = -value


@wp.kernel
def _interp_strain_contract(
  # Model:
  opt_timestep: wp.array[float],
  opt_disableflags: int,
  body_invweight0: wp.array2d[wp.vec2],
  flex_cellnum: wp.array[wp.vec3i],
  flex_nodeadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_nodebodyid: wp.array[int],
  flex_node0: wp.array[wp.vec3],
  flex_stiffness: wp.array[float],
  eq_obj1id: wp.array[int],
  eq_solref: wp.array2d[wp.vec2],
  eq_solimp: wp.array2d[vec5],
  eq_data: wp.array2d[vec12],
  eq_flexstrain_adr: wp.array[int],
  # Data in:
  eq_active_in: wp.array2d[bool],
  # In:
  rotation_offset: int,
  positions: wp.array2d[wp.vec3],
  velocities: wp.array2d[wp.vec3],
  adjoints: wp.array2d[wp.vec3],
  accelerations: wp.array2d[wp.vec3],
  rotations: wp.array2d[wp.quat],
  # Out:
  phi_out: wp.array3d[float],
):
  world, equality, mode = wp.tid()
  eq = eq_flexstrain_adr[equality]
  if not eq_active_in[world, eq]:
    return
  f = eq_obj1id[eq]
  data = eq_data[world % eq_data.shape[0], eq]
  ci, cj, ck = int(data[0]), int(data[1]), int(data[2])
  cells = flex_cellnum[f]
  cell = (ci * cells[1] + cj) * cells[2] + ck
  base = flex_stiffnessadr[f] + cell * 24 * 24
  if mode >= int(flex_stiffness[base]):
    return
  ids = _cell_nodes(cells, flex_nodeadr[f], ci, cj, ck)
  rotation = rotations[world, rotation_offset + equality]
  inverse = wp.quat_inverse(rotation)
  position, velocity, acceleration, z, invweight = float(0.0), float(0.0), float(0.0), float(0.0), float(0.0)
  for i in range(8):
    start = base + 1 + mode * 24 + 3 * i
    eig = wp.vec3(flex_stiffness[start], flex_stiffness[start + 1], flex_stiffness[start + 2])
    direction = wp.quat_rotate(rotation, eig)
    position += wp.dot(eig, wp.quat_rotate(inverse, positions[world, ids[i]]) - flex_node0[ids[i]])
    velocity += wp.dot(direction, velocities[world, ids[i]])
    acceleration += wp.dot(direction, accelerations[world, ids[i]])
    z += wp.dot(direction, adjoints[world, ids[i]])
    invweight += body_invweight0[world % body_invweight0.shape[0], flex_nodebodyid[ids[i]]][0] / 8.0
  kbi = constraint._contact_kbimp(
    opt_disableflags,
    opt_timestep[world % opt_timestep.shape[0]],
    eq_solref[world % eq_solref.shape[0], eq],
    eq_solimp[world % eq_solimp.shape[0], eq],
    position,
    False,
  )
  D = constraint._efc_D(invweight, kbi[2])
  phi_out[world, equality, mode] = z * D * (acceleration + kbi[0] * kbi[2] * position + kbi[1] * velocity)


def _interp_backward(m, d, velocity, acceleration, adjoint, position_bar, velocity_bar, acceleration_bar, adjoint_bar):
  """Accumulates node and material cotangents, including the rotation of every cell."""
  nc, ne = m.flex_cell_map.size, m.eq_flexstrain_adr.size
  rotations = wp.empty((d.nworld, nc + ne), dtype=wp.quat)
  rotation_bar = wp.zeros_like(rotations)
  rotation_names = (
    "flex_cellnum",
    "flex_nodeadr",
    "flex_node0",
    "eq_obj1id",
    "eq_data",
    "eq_flexstrain_adr",
    "flex_cell_map",
  )
  rotation_inputs = [getattr(m, name) for name in rotation_names] + [d.flexnode_xpos]
  wp.launch(_interp_rotations, dim=rotations.shape, inputs=rotation_inputs, outputs=[rotations])

  def launch(kernel, dim, names, extra=(), with_acceleration=False):
    parameters = ("flex_stiffness", "flex_damping", "flex_bending", "eq_solref", "eq_solimp")
    pairs = []
    for name in names:
      value = diff.get(m, name)
      pairs.append((value, value.grad if name in parameters else None))
    pairs += list(extra) + [(d.flexnode_xpos, position_bar), (velocity, velocity_bar), (adjoint, adjoint_bar)]
    if with_acceleration:
      pairs.append((acceleration, acceleration_bar))
    if kernel is not _cage_contract:
      pairs.append((rotations, rotation_bar))
    phi = wp.empty(dim, dtype=float)
    util_bwd.launch_vjp(kernel, dim, pairs, [phi], [wp.full(dim, -1.0)])

  launch(
    _cage_contract,
    (d.nworld, m.nflexcageelem),
    (
      "opt.timestep",
      "opt.disableflags",
      "flex_nodeadr",
      "flex_stiffnessadr",
      "flex_bendingadr",
      "flex_nodebodyid",
      "flex_stiffness",
      "flex_bending",
      "flex_damping",
      "flex_edgeequality",
      "flex_rigid",
      "flex_cageelemadr",
      "flex_cageedgeadr",
      "flex_cageedgenum",
      "flex_cageelem",
      "flex_cageelemedge",
      "flex_cageedge",
      "flex_cageedgeflap",
      "flex_cageedgelen0",
      "flex_cageelemflexid",
    ),
  )
  launch(
    _interp_elasticity_contract,
    (d.nworld, nc, 8),
    (
      "opt.disableflags",
      "flex_cellnum",
      "flex_nodeadr",
      "flex_stiffnessadr",
      "flex_node0",
      "flex_stiffness",
      "flex_damping",
      "flex_cell_map",
    ),
  )
  if not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.EQUALITY)):
    launch(
      _interp_strain_contract,
      (d.nworld, ne, 24),
      (
        "opt.timestep",
        "opt.disableflags",
        "body_invweight0",
        "flex_cellnum",
        "flex_nodeadr",
        "flex_stiffnessadr",
        "flex_nodebodyid",
        "flex_node0",
        "flex_stiffness",
        "eq_obj1id",
        "eq_solref",
        "eq_solimp",
        "eq_data",
        "eq_flexstrain_adr",
      ),
      ((d.eq_active, None), (nc, None)),
      with_acceleration=True,
    )
  pairs = [(value, None) for value in rotation_inputs[:-1]] + [(d.flexnode_xpos, position_bar)]
  util_bwd.launch_vjp(_interp_rotations, rotations.shape, pairs, [rotations], [rotation_bar])


@event_scope
def flex_backward(m: Model, d: Data, bc: BackwardContext):
  """Adds flex force and edge-equality contributions to step input and parameter gradients."""
  lam = bc.lam
  xvel, xacc, xlam = _gather_motion(m, d, lam)
  xpos_grad, xvel_grad, xacc_grad, xlam_grad = [wp.zeros_like(xvel) for _ in range(4)]

  def launch(kernel, dim, names, extra=()):
    parameters = BackwardFields.FLEX_SMOOTH + ("eq_solref", "eq_solimp")
    pairs = []
    for name in names:
      value = diff.get(m, name)
      pairs.append((value, value.grad if name in parameters else None))
    pairs += list(extra)
    pairs += [(d.flexvert_xpos, xpos_grad), (xvel, xvel_grad), (xlam, xlam_grad)]
    if kernel is _edge_equality_contract:
      pairs.append((xacc, xacc_grad))
    phi = wp.empty(dim, dtype=float)
    seed = wp.full(dim, -1.0, dtype=float)
    util_bwd.launch_vjp(kernel, dim, pairs, [phi], [seed])

  launch(
    _stretch_contract,
    (d.nworld, m.nflexelem),
    (
      "opt.timestep",
      "opt.disableflags",
      "flex_dim",
      "flex_interp",
      "flex_vertadr",
      "flex_edgeadr",
      "flex_elemadr",
      "flex_elemdataadr",
      "flex_stiffnessadr",
      "flex_elemedgeadr",
      "flex_elem",
      "flex_elemedge",
      "flexedge_length0",
      "flex_stiffness",
      "flex_damping",
      "flexedge_J_rownnz",
      "flex_elemflexid",
    ),
  )
  launch(
    _bend_contract,
    (d.nworld, m.nflexelem),
    (
      "opt.disableflags",
      "flex_dim",
      "flex_interp",
      "flex_vertadr",
      "flex_edgeadr",
      "flex_edgenum",
      "flex_elemadr",
      "flex_elemdataadr",
      "flex_elemedgeadr",
      "flex_bendingadr",
      "flex_edge",
      "flex_edgeflap",
      "flex_elem",
      "flex_elemedge",
      "flex_bending",
      "flex_damping",
      "flex_rigid",
      "flex_elemflexid",
    ),
  )
  launch(
    _edge_force_contract,
    (d.nworld, m.nflexedge),
    (
      "opt.disableflags",
      "flex_interp",
      "flex_vertadr",
      "flex_edge",
      "flexedge_length0",
      "flex_edgestiffness",
      "flex_edgedamping",
      "flexedge_rigid",
      "flexedge_J_rownnz",
      "flex_edgeflexid",
    ),
  )
  if d.njmax and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.EQUALITY)):
    launch(
      _edge_equality_contract,
      (d.nworld, m.eq_flex_adr.size, m.nflexedge),
      (
        "opt.timestep",
        "opt.disableflags",
        "flex_interp",
        "flex_vertadr",
        "flex_edgeadr",
        "flex_edgenum",
        "flex_edge",
        "flexedge_length0",
        "flexedge_invweight0",
        "eq_obj1id",
        "eq_solref",
        "eq_solimp",
        "eq_flex_adr",
        "flexedge_efcadr",
      ),
      ((d.eq_active, None),),
    )
  smooth_bwd.clear_kinematic_grads(bc)
  _scatter_points(m, d, xpos_grad, bc, xvel_grad, bc.adj_qvel, lam=lam, acceleration_bar=xacc_grad, adjoint_bar=xlam_grad)
  if m.nflexnode:
    velocity, acceleration, adjoint = _gather_motion(m, d, lam, nodes=True)
    position_bar, velocity_bar, acceleration_bar, adjoint_bar = [wp.zeros_like(velocity) for _ in range(4)]
    _interp_backward(m, d, velocity, acceleration, adjoint, position_bar, velocity_bar, acceleration_bar, adjoint_bar)
    _scatter_points(
      m,
      d,
      position_bar,
      bc,
      velocity_bar,
      bc.adj_qvel,
      lam=lam,
      acceleration_bar=acceleration_bar,
      adjoint_bar=adjoint_bar,
      nodes=True,
    )
  smooth_bwd.kinematics_qpos_vjp(m, d, bc, bc.adj_qpos)
  smooth_bwd.kinematics_mocap_backward(m, d, bc, scale=1.0)
