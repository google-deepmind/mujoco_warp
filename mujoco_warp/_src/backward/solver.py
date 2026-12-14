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
"""Adjoints for the Newton constraint solver."""

from typing import Any

import warp as wp

from mujoco_warp._src import island
from mujoco_warp._src import smooth
from mujoco_warp._src import solver
from mujoco_warp._src.backward.types import BackwardContext
from mujoco_warp._src.types import ConeType
from mujoco_warp._src.types import ConstraintState
from mujoco_warp._src.types import ConstraintType
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import InverseContext
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import vec5
from mujoco_warp._src.types import vec6
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import efc_threads_per_world
from mujoco_warp._src.warp_util import event_scope
from mujoco_warp._src.warp_util import tile_sync

wp.set_module_options({"enable_backward": False})


@wp.func
def _row(
  # Data in:
  efc_D_in: wp.array2d[float],
  efc_frictionloss_in: wp.array2d[float],
  # In:
  w: int,
  row: int,
  nequality: int,
  nfriction: int,
  value: float,
  # Data out:
  efc_force_out: wp.array2d[float],
  efc_state_out: wp.array2d[int],
  # Out:
  Jaref_out: wp.array2d[float],
) -> float:
  """Reevaluate the forward force law and return the active row's curvature."""
  friction = nequality <= row and row < nequality + nfriction
  loss = efc_frictionloss_in[w, row] if friction else 0.0
  weight = efc_D_in[w, row]
  result = solver._eval_constraint(row < nequality, friction, False, value, weight, loss, row, -1, 0.0, 0.0, 0.0, 0.0, 0.0)
  state = int(result[1])
  efc_force_out[w, row] = result[0]
  efc_state_out[w, row] = state
  Jaref_out[w, row] = value
  return weight if state == ConstraintState.QUADRATIC else 0.0


@wp.kernel(enable_backward=False)
def _prepare_sparse_rows(
  # Data in:
  ne_in: wp.array[int],
  nf_in: wp.array[int],
  nefc_in: wp.array[int],
  qacc_in: wp.array2d[float],
  efc_J_rownnz_in: wp.array2d[int],
  efc_J_rowadr_in: wp.array2d[int],
  efc_J_colind_in: wp.array3d[int],
  efc_J_in: wp.array3d[float],
  efc_D_in: wp.array2d[float],
  efc_aref_in: wp.array2d[float],
  efc_frictionloss_in: wp.array2d[float],
  # In:
  stride: int,
  # Data out:
  efc_force_out: wp.array2d[float],
  efc_state_out: wp.array2d[int],
  # Out:
  Jaref_out: wp.array2d[float],
):
  """Evaluate independent pyramidal rows at the recorded acceleration."""
  w, lane = wp.tid()
  ne, nf = ne_in[w], nf_in[w]
  for row in range(lane, wp.min(nefc_in[w], Jaref_out.shape[1]), stride):
    value = solver._sparse_row_dot(efc_J_rownnz_in, efc_J_rowadr_in, efc_J_colind_in, efc_J_in, w, row, qacc_in)
    value -= efc_aref_in[w, row]
    _row(efc_D_in, efc_frictionloss_in, w, row, ne, nf, value, efc_force_out, efc_state_out, Jaref_out)


def use_tiled_solve(m: Model, d: Data) -> bool:
  """Whether one warp can build and solve each world's Newton system."""
  # At record time make_constraint may not have set d.island_order yet.
  return (
    d.qacc.device.is_cuda
    and m.is_sparse
    and 0 < m.nv <= 40
    and not island.island_rows(m)
    and not island.rows_in_island_order(d)
  )


def prepare_rows(m: Model, d: Data, bc: BackwardContext):
  """Recompute the constraint forces and states used by the Hessian and residual VJPs."""
  ctx = bc.solver_ctx
  ctx.done.zero_()
  # Elliptic forces read neighboring rows. Island ordering may mix dense and sparse rows.
  if not m.is_sparse or m.opt.cone != ConeType.PYRAMIDAL or island.rows_in_island_order(d):
    solver._init_jaref(m, d, ctx, done=ctx.done)
    solver._update_efc_force(m, d, ctx)
    return
  stride = efc_threads_per_world(d.nworld, d.njmax, d.qacc.device, _prepare_sparse_rows)
  wp.launch(
    _prepare_sparse_rows,
    dim=(d.nworld, stride),
    inputs=[
      d.ne,
      d.nf,
      d.nefc,
      d.qacc,
      d.efc.J_rownnz,
      d.efc.J_rowadr,
      d.efc.J_colind,
      d.efc.J,
      d.efc.D,
      d.efc.aref,
      d.efc.frictionloss,
      stride,
    ],
    outputs=[d.efc.force, d.efc.state, ctx.Jaref],
  )


@cache_kernel
def scatter_mass(nC: int, lanes: int):
  """Expand a packed inertia matrix into a zeroed upper-triangular tile."""
  # Issue coalesced loads together before synchronizing on each scatter.
  # Bound the register footprint as in the forward on-chip Newton solver.
  batch = min(16, (nC + lanes - 1) // lanes)
  indices = wp.types.vector(length=batch, dtype=int)
  values = wp.types.vector(length=batch, dtype=float)

  @wp.func
  def scatter(
    # Model:
    M_colind: wp.array[int],
    M_hinit_i: wp.array[int],
    # In:
    packed: wp.array2d[float],
    w: int,
    lane: int,
    # Out:
    matrix_out: Any,
  ):
    for start in range(0, wp.static(nC), wp.static(batch * lanes)):
      rows, cols, vals = indices(), indices(), values()
      for j in range(wp.static(batch)):
        k = wp.min(start + j * wp.static(lanes) + lane, wp.static(nC - 1))
        rows[j] = M_hinit_i[k]
        cols[j] = M_colind[k]
        vals[j] = packed[w, k]
      for j in range(wp.static(batch)):
        valid = start + j * wp.static(lanes) + lane < wp.static(nC)
        wp.tile_scatter_masked(matrix_out, cols[j], rows[j], vals[j], valid)

  return scatter


@cache_kernel
def bordered_solve(nv: int):
  """Solve a symmetric positive definite system just wider than a warp.

  Split the system matrix into [B C; C' A] with A of width 32. Eliminate the small leading
  block B, then factor the Schur complement two columns at a time. Keeping
  individual rows in registers avoids a padded dense factor in shared memory.
  """
  width = 32
  extra = nv - width
  row_type = wp.types.vector(length=width, dtype=float)
  border_type = wp.types.vector(length=extra, dtype=float)
  block_type = wp.types.matrix(shape=(extra, extra), dtype=float)

  @wp.func
  def entry(values: Any, i: int, j: int):
    return values[wp.min(i, j), wp.max(i, j)]

  @wp.func
  def leading(B: block_type, b: border_type):
    for k in range(wp.static(extra)):
      inv = 1.0 / B[k, k]
      B[k, k] = inv
      for i in range(k + 1, wp.static(extra)):
        factor = B[i, k] * inv
        b[i] -= factor * b[k]
        for j in range(k + 1, wp.static(extra)):
          B[i, j] -= factor * B[k, j]
    for it in range(wp.static(extra)):
      k = wp.static(extra) - 1 - it
      for j in range(k + 1, wp.static(extra)):
        b[k] -= B[k, j] * b[j]
      b[k] *= B[k, k]
    return b

  @wp.func
  def solve(values: Any, rhs: Any, lane: int, pivots: Any, columns: Any):
    i = lane + wp.static(extra)
    B = block_type()
    col, head = border_type(), border_type()
    for j in range(wp.static(extra)):
      for k in range(wp.static(extra)):
        B[j, k] = entry(values, j, k)
      col[j] = entry(values, j, i)
      head[j] = rhs[j]
    z = leading(B, col)
    b = rhs[i] - wp.dot(z, head)
    wp.tile_assign(columns, wp.tile(col))
    row = row_type()
    for j in range(wp.static(width)):
      row[j] = entry(values, j + wp.static(extra), i)
      for k in range(wp.static(extra)):
        row[j] -= z[k] * columns[k, j]

    # LDL' with two scalar pivots per exchange. The two pivot rows
    # keep the upper triangle used in back substitution.
    diagonal = float(0.0)
    lower = float(0.0)
    for panel in range(wp.static(width // 2)):
      k = 2 * panel
      base = 3 * (panel & 1)
      a0, a1 = row[k], row[k + 1]
      wp.tile_assign(pivots, wp.tile(wp.vec3(a0, a1, b)), offset=(base, 0))
      p0 = wp.vec3(pivots[base, k], pivots[base + 1, k], pivots[base + 2, k])
      p1 = wp.vec3(pivots[base, k + 1], pivots[base + 1, k + 1], pivots[base + 2, k + 1])
      inv0 = 1.0 / p0[0]
      ratio = p0[1] * inv0
      inv1 = 1.0 / (p1[1] - ratio * p0[1])
      f1 = (a1 - a0 * ratio) * inv1
      f0 = a0 * inv0 - ratio * f1
      if lane <= k + 1:
        f0 = wp.where(lane == k + 1, ratio, 0.0)
        f1 = 0.0
      if lane // 2 == panel:
        diagonal = wp.where(lane == k, inv0, inv1)
        lower = ratio
      b = b - f0 * p0[2] - f1 * p1[2]
      for j in range(k + 2, wp.static(width)):
        row[j] = row[j] - f0 * pivots[base, j] - f1 * pivots[base + 1, j]

    value = float(0.0)
    for panel in range(wp.static(width // 2)):
      k = wp.static(width) - 2 - 2 * panel
      # Finish reading both pivots before reusing the rows. Keeping one
      # pair of rows here reduces register pressure in the tiled solve.
      tile_sync()
      wp.tile_assign(pivots, wp.tile(wp.vec2(b * diagonal, lower)), offset=(0, 0))
      x1 = pivots[0, k + 1]
      x0 = pivots[0, k] - pivots[1, k] * x1
      value = wp.where(lane == k, x0, wp.where(lane == k + 1, x1, value))
      b = b - row[k] * x0 - row[k + 1] * x1
    wp.tile_scatter_masked(rhs, i, value, True)
    # Recover the leading entries as B^-1 (head - C x).
    result = leading(B, head) - wp.tile_sum(wp.tile(z * value, preserve_type=True))[0]
    wp.tile_scatter_masked(rhs, lane, result[wp.min(lane, wp.static(extra - 1))], lane < wp.static(extra))

  return solve


# One warp owns a small Hessian. Keep a chunk of J in shared memory only
# until the forward solver has accumulated its contribution to H.
_BLOCK_SIZE = 32
_ROW_CHUNK = 24


@cache_kernel
def _solve_sparse(nv: int, nC: int, njmax: int, lanes: int, max_condim: int):
  elliptic = max_condim > 0
  row_terms = solver._elliptic_row_terms_func(False)
  width = (nv + 3) // 4 * 4
  nblock = solver.jtdaj_upper_nblock(width)
  chunk = min(_ROW_CHUNK, njmax, lanes)

  # After assembly, use the space occupied by J for the six pivot rows and leading columns.
  bordered = lanes == 32 and 32 < nv <= 40 and chunk >= 6 + nv - 32
  scatter = scatter_mass(nC, lanes)
  solve = bordered_solve(nv) if bordered else None

  @wp.kernel(
    module="unique",
    enable_backward=False,
    cuda_max_registers=None if bordered and not elliptic else 144,
    module_options={"max_unroll": 32 if bordered else 16},
  )
  def kernel(
    # Model:
    opt_impratio_invsqrt: wp.array[float],
    M_colind: wp.array[int],
    M_hinit_i: wp.array[int],
    # Data in:
    ne_in: wp.array[int],
    nf_in: wp.array[int],
    nefc_in: wp.array[int],
    qacc_in: wp.array2d[float],
    M_in: wp.array2d[float],
    contact_friction_in: wp.array[vec5],
    contact_dim_in: wp.array[int],
    contact_efc_address_in: wp.array2d[int],
    efc_type_in: wp.array2d[int],
    efc_id_in: wp.array2d[int],
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    efc_J_colind_in: wp.array3d[int],
    efc_J_in: wp.array3d[float],
    efc_D_in: wp.array2d[float],
    efc_aref_in: wp.array2d[float],
    efc_frictionloss_in: wp.array2d[float],
    # In:
    hessian_rhs: wp.array2d[float],
    adj_efc_Ma: wp.array2d[float],
    # Data out:
    efc_force_out: wp.array2d[float],
    efc_state_out: wp.array2d[int],
    # Out:
    Jaref_out: wp.array2d[float],
    lam_out: wp.array2d[float],
  ):
    w, lane = wp.tid()
    ne, nf = ne_in[w], nf_in[w]
    nefc = wp.min(nefc_in[w], wp.static(njmax))
    if wp.static(elliptic):
      # Cone rows are coupled, including across chunk boundaries. Evaluate
      # J*a - aref first. The collective M scatter synchronizes the lanes.
      for r in range(lane, nefc, wp.static(lanes)):
        raw = solver._sparse_row_dot(efc_J_rownnz_in, efc_J_rowadr_in, efc_J_colind_in, efc_J_in, w, r, qacc_in)
        Jaref_out[w, r] = raw - efc_aref_in[w, r]
    else:
      acc = wp.tile_load(qacc_in[w], shape=wp.static(nv), storage="shared", bounds_check=False)

    # Scatter M from lower CSR to the upper triangle. Padded rows are identity.
    h = wp.tile_zeros((width, width), dtype=float, storage="shared")
    scatter(M_colind, M_hinit_i, M_in, w, lane, h)
    for it in range(wp.static((width - nv + lanes - 1) // lanes)):
      padding = it * wp.static(lanes) + lane
      i = wp.min(wp.static(nv) + padding, wp.static(width - 1))
      wp.tile_scatter_masked(h, i, i, 1.0, padding < wp.static(width - nv))

    # Expand one row per lane for the forward upper-triangle update.
    J = wp.tile_empty((chunk, width), dtype=float, storage="shared")
    for start in range(0, nefc, wp.static(chunk)):
      count = wp.min(wp.static(chunk), nefc - start)
      wp.tile_assign(J, wp.tile_zeros((chunk, width), dtype=float, storage="register"))
      D = wp.tile_empty((chunk,), dtype=float, storage="shared")
      live = lane < count
      row = start + wp.min(lane, count - 1)
      nnz = wp.where(live, efc_J_rownnz_in[w, row], 0)
      base = efc_J_rowadr_in[w, row]
      max_nnz = wp.tile_max(wp.tile(nnz))[0]
      dot, weight = float(0.0), float(0.0)
      if wp.static(elliptic):
        cone_adr = int(-1)
        coef = vec6()
        if live:
          value = Jaref_out[w, row]
          if efc_type_in[w, row] == ConstraintType.CONTACT_ELLIPTIC:
            first, normal, D0, mu, uj, tt, u, dim, friction = wp.static(row_terms)(
              opt_impratio_invsqrt,
              contact_friction_in,
              contact_dim_in,
              contact_efc_address_in,
              efc_id_in,
              efc_D_in,
              w,
              row,
              Jaref_out,
            )
            Drow = efc_D_in[w, row]
            result = solver._eval_constraint(False, False, True, value, Drow, 0.0, row, first, normal, D0, mu, uj, tt)
            state = int(result[1])
            efc_force_out[w, row] = result[0]
            efc_state_out[w, row] = state
            if state == ConstraintState.CONE:
              # The same virtual rows as the forward dense Hessian, applied
              # to the contact's shared sparse column indices.
              coef, weight = solver._cone_virtual_row(row - first, dim, mu, D0, normal, u, tt, friction)
              cone_adr = efc_J_rowadr_in[w, first]
            elif state == ConstraintState.QUADRATIC:
              weight = Drow
          else:
            weight = _row(efc_D_in, efc_frictionloss_in, w, row, ne, nf, value, efc_force_out, efc_state_out, Jaref_out)
      # Read several sparse entries before the first dependent gather or
      # cooperative write. All lanes then scatter in the original row order.
      for first_col in range(0, max_nnz, 4):
        cols = wp.vec4i()
        values = wp.vec4()
        for j in range(4):
          k = first_col + j
          if k < nnz:
            cols[j] = efc_J_colind_in[w, 0, base + k]
            value = efc_J_in[w, 0, base + k]
            if wp.static(elliptic):
              if cone_adr >= 0:
                value = 0.0
                for axis in range(wp.static(max_condim)):
                  if coef[axis] != 0.0:
                    value += coef[axis] * efc_J_in[w, 0, cone_adr + axis * nnz + k]
            values[j] = value
        for j in range(4):
          col = cols[j]
          if wp.static(not elliptic):
            dot += values[j] * acc[col]
          wp.tile_scatter_masked(J, lane, col, values[j], first_col + j < nnz)
      if wp.static(not elliptic):
        if live:
          weight = _row(
            efc_D_in, efc_frictionloss_in, w, row, ne, nf, dot - efc_aref_in[w, row], efc_force_out, efc_state_out, Jaref_out
          )
      # Pad a partial chunk with zero curvature. A fixed contraction length
      # allows the compiler to unroll the forward upper-triangle update.
      wp.tile_scatter_masked(D, lane, weight, lane < wp.static(chunk))
      solver.jtdaj_upper_add(wp.static(width), D, J, wp.static(chunk), wp.static(nblock), lane, wp.static(lanes), h)

    rhs = wp.tile_load(hessian_rhs[w], shape=wp.static(width), storage="shared")
    if wp.static(bordered):
      pivots = wp.tile_view(J, shape=(6, 32), offset=(0, 0))
      columns = wp.tile_view(J, shape=(wp.static(nv - 32), 32), offset=(6, 0))
      solve(h, rhs, lane, pivots, columns)
    else:
      wp.tile_cholesky_inplace(h, fill_mode="upper")
      wp.tile_cholesky_solve_inplace(h, rhs, fill_mode="upper")
    if nefc == 0 and adj_efc_Ma:
      free = wp.tile_load(adj_efc_Ma[w], shape=wp.static(width))
      wp.tile_store(lam_out[w], rhs + free)
    else:
      wp.tile_store(lam_out[w], rhs)

  return kernel


def _tiled_solve(m: Model, d: Data, hessian_rhs: wp.array, bc: BackwardContext, adj_efc_Ma: wp.array | None = None):
  lanes = 1 if d.qacc.device.is_cpu else _BLOCK_SIZE
  wp.launch_tiled(
    _solve_sparse(m.nv, m.nC, d.njmax, lanes, int(m.nmaxcondim) if m.opt.cone == ConeType.ELLIPTIC else 0),
    dim=d.nworld,
    inputs=[
      m.opt.impratio_invsqrt,
      m.M_colind,
      m.M_hinit_i,
      d.ne,
      d.nf,
      d.nefc,
      d.qacc,
      d.M,
      d.contact.friction,
      d.contact.dim,
      d.contact.efc_address,
      d.efc.type,
      d.efc.id,
      d.efc.J_rownnz,
      d.efc.J_rowadr,
      d.efc.J_colind,
      d.efc.J,
      d.efc.D,
      d.efc.aref,
      d.efc.frictionloss,
      hessian_rhs,
      adj_efc_Ma,
    ],
    outputs=[d.efc.force, d.efc.state, bc.solver_ctx.Jaref, bc.lam],
    block_dim=lanes,
  )


@wp.kernel(enable_backward=False)
def _load_rhs(nv: int, hessian_rhs: wp.array2d[float], grad_out: wp.array2d[float]):
  worldid, i = wp.tid()
  grad_out[worldid, i] = -hessian_rhs[worldid, i] if i < nv else 0.0


@wp.kernel(enable_backward=False)
def _add_unconstrained(
  # Data in:
  nefc_in: wp.array[int],
  # In:
  adj_efc_Ma: wp.array2d[float],
  # Out:
  lam_out: wp.array2d[float],
):
  w, i = wp.tid()
  if not nefc_in or nefc_in[w] == 0:
    lam_out[w, i] += adj_efc_Ma[w, i]


@event_scope
def solve_backward(m: Model, d_bwd: Data, hessian_rhs: wp.array, bc: BackwardContext, *, adj_efc_Ma: wp.array | None = None):
  """Solve for the implicit multiplier at the recorded acceleration.

  At y = J @ qacc - aref, rebuild H = M + J.T @ G @ J using the forward
  penalty curvature G. Every input VJP uses the same multiplier bc.lam.
  The tiled solver writes it directly. The general solver writes it through
  solver_ctx.search, which aliases bc.lam.

  For worlds without rows, H = M. When integration used a velocity solve,
  hessian_rhs omits M.T @ adj_efc_Ma in these worlds. Add adj_efc_Ma directly
  to lambda to avoid a round trip through M.
  """
  solver_ctx = bc.solver_ctx
  if isinstance(solver_ctx, InverseContext):
    _tiled_solve(m, d_bwd, hessian_rhs, bc, adj_efc_Ma)
    return
  if solver_ctx is None:
    if not m.nv:
      return
    # An in-place step can overwrite any previously computed factors.
    smooth.factor_solve_i(m, d_bwd, d_bwd.M, bc.qLD, bc.qLDiagInv, bc.lam, hessian_rhs, store_factor=False)
  else:
    # Recompute constraint forces and states in private scratch. The forward
    # helper solves H * search = -grad and handles internal permutations.
    prepare_rows(m, d_bwd, bc)
    wp.launch(_load_rhs, dim=(d_bwd.nworld, m.nv_pad), inputs=[m.nv, hessian_rhs], outputs=[solver_ctx.grad])
    solver.solve_hessian(m, d_bwd, solver_ctx)
  if adj_efc_Ma is not None:
    wp.launch(
      _add_unconstrained,
      dim=d_bwd.qvel.shape,
      inputs=[d_bwd.nefc if d_bwd.njmax else None, adj_efc_Ma],
      outputs=[bc.lam],
    )
