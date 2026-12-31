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

"""Convergence checks for independent components of a dense discrete Newton solve."""

import warp as wp

from mujoco_warp._src import types
from mujoco_warp._src.warp_util import cache_kernel


@wp.func
def _connected(ntree: int, graph: wp.uint64, root: int) -> int:
  """Return the trees reachable from root in the packed 8x8 adjacency matrix."""
  mask = int((graph >> wp.uint64(8 * root)) & wp.uint64(255))
  pending = mask & ~(1 << root)
  while pending != 0:
    for t in range(ntree):
      if (pending & (1 << t)) != 0:
        edges = int((graph >> wp.uint64(8 * t)) & wp.uint64(255))
        pending = (pending & ~(1 << t)) | (edges & ~mask)
        mask |= edges
  return mask


@wp.struct
class State:
  """Per-world convergence data shared by the phase and fused Newton kernels."""

  nv: int
  ntree: int
  opt_tolerance: wp.array[float]
  opt_iterations: int
  body_treeid: wp.array[int]
  jnt_dofadr: wp.array[int]
  dof_treeid: wp.array[int]
  geom_bodyid: wp.array[int]
  site_bodyid: wp.array[int]
  eq_obj1id: wp.array[int]
  eq_obj2id: wp.array[int]
  eq_objtype: wp.array[int]
  M_rownnz: wp.array[int]
  M_rowadr: wp.array[int]
  nefc: wp.array[int]
  nisland: wp.array[int]
  M: wp.array2d[float]
  contact_geom: wp.array[wp.vec2i]
  efc_type: wp.array2d[int]
  efc_id: wp.array2d[int]
  tree_island: wp.array2d[int]
  bounds: wp.array2d[int]
  tree_dofadr: wp.array[int]
  tree_dofnum: wp.array[int]
  split_mask: wp.array[int]
  slot: int
  njmax: int
  warn_overflow: int
  grad_dot: wp.array[float]
  improvement: wp.array[float]
  alpha: wp.array[float]
  grad: wp.array2d[float]
  grad_scale: wp.array[float]
  solver_niter: wp.array[int]
  overflow: wp.array[int]
  nsolving: wp.array[int]
  done: wp.array[bool]
  retry: wp.array[int]
  inertia_scale: wp.array[float]
  search: wp.array2d[float]
  search_dot: wp.array[float]
  newton_decrement: wp.array[float]
  search_unchanged: wp.array[bool]
  qH: wp.array2d[float]
  efm_diag: wp.array2d[float]


def state(m: types.Model, d: types.Data, ctx: types.SolverContext, nsolving: wp.array | None = None) -> State:
  s = State()
  s.nv = m.nv
  s.ntree = m.ntree
  s.opt_tolerance = m.opt.tolerance
  s.opt_iterations = m.opt.iterations
  s.body_treeid = m.body_treeid
  s.jnt_dofadr = m.jnt_dofadr
  s.dof_treeid = m.dof_treeid
  s.geom_bodyid = m.geom_bodyid
  s.site_bodyid = m.site_bodyid
  s.eq_obj1id = m.eq_obj1id
  s.eq_obj2id = m.eq_obj2id
  s.eq_objtype = m.eq_objtype
  s.M_rownnz = m.M_rownnz
  s.M_rowadr = m.M_rowadr
  s.nefc = d.nefc
  s.nisland = ctx.component_count
  s.M = d.M
  s.contact_geom = d.contact.geom
  s.efc_type = d.efc.type
  s.efc_id = d.efc.id
  s.tree_island = ctx.tree_component
  s.bounds = ctx.component_rows
  s.tree_dofadr = m.tree_dofadr
  s.tree_dofnum = m.tree_dofnum
  s.split_mask = ctx.component_mask
  s.njmax = d.njmax
  s.warn_overflow = int(m.opt.warn_overflow)
  s.grad_dot = ctx.grad_dot
  s.improvement = ctx.improvement
  s.alpha = ctx.alpha
  s.grad = ctx.grad
  s.grad_scale = ctx.grad_scale
  s.solver_niter = d.solver_niter
  s.overflow = d.overflow
  s.nsolving = nsolving
  s.done = ctx.done
  s.retry = ctx.component_retry
  s.inertia_scale = ctx.inertia_scale
  s.search = ctx.search
  s.search_dot = ctx.search_dot
  s.newton_decrement = ctx.newton_decrement
  s.search_unchanged = ctx.search_unchanged
  s.qH = d.qH
  s.efm_diag = d.efm_diag
  return s


def width(m: types.Model) -> int:
  """Group DOFs only when every tree has the same small size."""
  size = m.Minv_block_dofmax
  return size if 0 < size <= 8 and m.nv == size * m.ntree else 1


@wp.func
def mass_diag(s: State, worldid: int, i: int) -> float:
  return s.M[worldid, s.M_rowadr[i] + s.M_rownnz[i] - 1]


@wp.func
def _contact_trees(s: State, contact: int) -> tuple[int, int]:
  pair = s.contact_geom[contact]
  return s.body_treeid[s.geom_bodyid[pair[0]]], s.body_treeid[s.geom_bodyid[pair[1]]]


@wp.func
def _constraint_graph(worldid: int, s: State, start: int, stride: int) -> wp.uint64:
  graph = wp.uint64(0)
  # Diagonal bits mark active trees. Off-diagonal bits join coupled trees.
  for row in range(start, wp.min(s.njmax, s.nefc[worldid]), stride):
    kind = s.efc_type[worldid, row]
    if kind < 0:  # cleared row of a contact straddling njmax
      continue
    idx = s.efc_id[worldid, row]
    b = int(-1)
    if kind == types.ConstraintType.EQUALITY:
      body0 = s.eq_obj1id[idx]
      body1 = s.eq_obj2id[idx]
      if s.eq_objtype[idx] == types.ObjType.SITE:
        body0 = s.site_bodyid[body0]
        body1 = s.site_bodyid[body1]
      a = s.body_treeid[body0]
      b = s.body_treeid[body1]
    elif kind == types.ConstraintType.FRICTION_DOF:
      a = s.dof_treeid[idx]
    elif kind == types.ConstraintType.LIMIT_JOINT:
      a = s.dof_treeid[s.jnt_dofadr[idx]]
    else:
      a, b = _contact_trees(s, idx)
    if a >= 0:
      graph |= wp.uint64(1) << wp.uint64(9 * a)
    if b >= 0:
      graph |= wp.uint64(1) << wp.uint64(9 * b)
    if a >= 0 and b >= 0:
      graph |= (wp.uint64(1) << wp.uint64(8 * a + b)) | (wp.uint64(1) << wp.uint64(8 * b + a))
  return graph


@cache_kernel
def initial_scale(compact: bool, split: bool):
  """Exclude unconstrained trees at rest along the initial Newton direction."""

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(s: State):
    w, lane = wp.tid()
    if s.done[w]:
      return
    if wp.static(split):
      mask = int(0)
      # Split only when each tree owns one contiguous run of contact rows.
      n = s.nefc[w]
      if n <= wp.min(s.njmax, 32):
        owners = wp.tile_zeros(shape=32, dtype=int, storage="shared")
        bits = int(0)
        for row in range(lane, 32, wp.block_dim()):
          tree = int(-1)
          if row < n and s.efc_type[w, row] >= types.ConstraintType.CONTACT_FRICTIONLESS:
            a, b = _contact_trees(s, s.efc_id[w, row])
            if a < 0 or b < 0 or a == b:
              tree = wp.max(a, b)
          wp.tile_scatter_add(owners, row, tree, row < n)
          if tree >= 0:
            bits |= 1 << tree
          elif row < n:
            bits = -1
        active = wp.tile_reduce(wp.bit_or, wp.tile(bits))[0]
        starts = int(0)
        for row in range(lane, n, wp.block_dim()):
          if row == 0 or owners[row - 1] != owners[row]:
            starts += 1
        runs = wp.tile_sum(wp.tile(starts))[0]
        if active > 0 and runs > 1 and runs == wp.bit_count(active):
          mask = active
          for row in range(lane, n, wp.block_dim()):
            tree = owners[row]
            if row == 0 or owners[row - 1] != tree:
              s.bounds[w, 2 * tree] = row
            if row + 1 == n or owners[row + 1] != tree:
              s.bounds[w, 2 * tree + 1] = row + 1
      # The line search computes its own scale when every tree participates.
      if mask == (1 << s.ntree) - 1:
        if lane == 0:
          s.split_mask[w] = mask
          s.inertia_scale[w] = 1.0
        return

    if wp.static(compact):
      edges = _constraint_graph(w, s, lane, wp.block_dim())
      graph = wp.tile_reduce(wp.bit_or, wp.tile(edges))[0]
    sums = wp.vec3(0.0)
    for i in range(lane, s.nv, wp.block_dim()):
      tree = s.dof_treeid[i]
      diag = mass_diag(s, w, i)
      if wp.static(compact):
        constrained = (graph & (wp.uint64(1) << wp.uint64(9 * tree))) != wp.uint64(0)
      else:
        constrained = s.tree_island[w, tree] >= 0
      # External forces or a warm start can leave an unconstrained tree in the search.
      moving = not constrained and s.search[w, i] != 0.0
      sums += wp.vec3(diag, wp.where(constrained, diag, 0.0), float(moving))
    total = wp.tile_reduce(wp.add, wp.tile(sums, preserve_type=True))[0]
    if lane == 0:
      trace = wp.where(total[2] == 0.0 and total[1] > 0.0, total[1], total[0])
      s.inertia_scale[w] = 1.0 / wp.max(types.MJ_MINVAL, trace)
      if wp.static(split):
        s.split_mask[w] = wp.where(total[2] == 0.0, mask, 0)

  return kernel


@cache_kernel
def check(newton_converged: wp.Function, compact: bool, width: int):
  """Check active components before accepting a world-level Newton stop."""

  @wp.func
  def check_world(worldid: int, s: State):
    if s.done[worldid]:
      return
    tol = s.opt_tolerance[worldid % s.opt_tolerance.shape[0]]
    first_step = s.solver_niter[worldid] == 0
    previous = int(0)
    if not first_step:
      previous = s.retry[worldid]
    # A split step has no world-level alpha or improvement.
    split = first_step and s.split_mask.shape[0] > 0 and s.split_mask[worldid] != 0
    alpha = 0.0 if split else s.alpha[worldid]
    done = split or previous != 0
    if not done:
      done = newton_converged(
        tol, s.inertia_scale[worldid], alpha, s.improvement[worldid], s.grad_dot[worldid], s.newton_decrement[worldid]
      )
    graph = wp.uint64(0)
    count = int(0)
    retry = int(0)
    scale = s.grad_scale[worldid]
    # An accepted step on an unchanged quadratic leaves every component at zero gradient.
    if done and (scale != 0.0 or tol <= 0.0):
      grad_ok = bool(True)
      dec_ok = bool(True)
      for start in range(0, s.nv, width):
        sums = wp.vec3(0.0)
        abs_dec = float(0.0)
        for j in range(wp.static(width)):
          i = start + j
          g = scale * s.grad[worldid, i]
          dec = -g * (scale * s.search[worldid, i])
          abs_dec += wp.abs(dec)
          sums += wp.vec3(mass_diag(s, worldid, i), g * g, dec)
        # A common bound holds for any union of trees. Leave room for rounding
        # and fall back if cancellation makes the decrement's sign uncertain.
        bound = tol * sums[0]
        grad_ok = grad_ok and wp.sqrt(sums[1]) < 0.5 * bound
        dec_ok = dec_ok and sums[2] >= 0.5 * abs_dec and abs_dec < bound
        if not (grad_ok or dec_ok):
          break

      if not (grad_ok or dec_ok):
        if wp.static(compact):
          graph = _constraint_graph(worldid, s, 0, 1)
          count = s.ntree
        else:
          count = s.nisland[worldid]

    # Retry indices are one-based. Advance past a component whose own search found no descent.
    first = previous - 1 if previous != 0 and alpha != 0.0 else previous
    for root in range(first, count):
      mask = int(0)
      if wp.static(compact):
        mask = _connected(s.ntree, graph, root)
        # Only the lowest tree in a connected component is its root.
        if mask == 0 or (mask & ((1 << root) - 1)) != 0:
          continue
      else:
        for t in range(s.ntree):
          if s.tree_island[worldid, t] == root:
            mask |= 1 << t
      if mask == (1 << s.ntree) - 1:
        break

      local = wp.vec4(0.0)
      for i in range(s.nv):
        if (mask & (1 << s.dof_treeid[i])) != 0:
          g = scale * s.grad[worldid, i]
          p = s.search[worldid, i]
          local += wp.vec4(mass_diag(s, worldid, i), g * g, -g * (scale * p), p * p)
      trace, grad_sq, dec, search_sq = local[0], local[1], local[2], local[3]
      inv_trace = 1.0 / wp.max(types.MJ_MINVAL, trace)
      if inv_trace * wp.sqrt(grad_sq) < tol or (dec >= 0.0 and 0.5 * inv_trace * dec < tol):
        continue

      # Independent Hessian blocks let us restrict the Newton direction to this component.
      for i in range(s.nv):
        if (mask & (1 << s.dof_treeid[i])) == 0:
          s.search[worldid, i] = 0.0
      s.search_unchanged[worldid] = False
      s.search_dot[worldid] = search_sq
      s.newton_decrement[worldid] = dec
      s.inertia_scale[worldid] = inv_trace
      retry = root + 1
      done = False
      break

    s.retry[worldid] = retry
    s.solver_niter[worldid] += 1
    if done or s.solver_niter[worldid] >= s.opt_iterations:
      if not done:
        if s.warn_overflow & types.OverflowType.ITERATIONS:
          wp.printf("component Newton iteration limit reached (%d)\n", s.opt_iterations)
        s.overflow[worldid] = s.overflow[worldid] | types.OverflowType.ITERATIONS
      s.done[worldid] = True
      wp.atomic_sub(s.nsolving, 0, 1)  # kernel_analyzer: ignore[atomic]

  return check_world


@cache_kernel
def solve_done(newton_converged: wp.Function, compact: bool, width: int):
  check_world = check(newton_converged, compact, width)

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(state: State):
    check_world(wp.tid(), state)

  return kernel
