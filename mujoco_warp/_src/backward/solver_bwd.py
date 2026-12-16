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
"""Backward pass for the Newton constraint solver."""

import dataclasses

import warp as wp

from mujoco_warp._src import smooth
from mujoco_warp._src import solver
from mujoco_warp._src.backward.types_bwd import BackwardContext
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import Model
from mujoco_warp._src.warp_util import event_scope

wp.set_module_options({"enable_backward": False})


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


def solver_data(d: Data, bc: BackwardContext) -> Data:
  """Redirect solver outputs to private scratch so the recorded active set stays intact."""
  if bc.solver_ctx is None:
    return d
  efc = dataclasses.replace(
    d.efc,
    force=wp.empty_like(d.efc.force, requires_grad=False),
    state=wp.empty_like(d.efc.state, requires_grad=False),
  )
  return dataclasses.replace(d, efc=efc)


@event_scope
def solve_backward(m: Model, d_bwd: Data, hessian_rhs: wp.array, bc: BackwardContext, *, adj_efc_Ma: wp.array | None = None):
  """Solve for the implicit multiplier at the recorded acceleration.

  At y = J * qacc - aref, rebuild H = M + J' * G * J using the forward penalty
  curvature G and solve H * lam = hessian_rhs. For worlds without active rows,
  H = M; when integration used a velocity solve, add adj_efc_Ma directly to lam.
  """
  if bc.solver_ctx is None:
    if not m.nv:
      return
    smooth.factor_solve_i(m, d_bwd, d_bwd.M, bc.qLD, bc.qLDiagInv, bc.lam, hessian_rhs, store_factor=False)
  else:
    # Recompute constraint forces and states in private scratch; solve_hessian
    # solves H * search = -grad where solver_ctx.search aliases bc.lam.
    bc.solver_ctx.done.zero_()
    solver._init_jaref(m, d_bwd, bc.solver_ctx, done=bc.solver_ctx.done)
    solver._update_efc_force(m, d_bwd, bc.solver_ctx)
    wp.launch(_load_rhs, dim=(d_bwd.nworld, m.nv_pad), inputs=[m.nv, hessian_rhs], outputs=[bc.solver_ctx.grad])
    solver.solve_hessian(m, d_bwd, bc.solver_ctx)
  if adj_efc_Ma is not None:
    wp.launch(
      _add_unconstrained,
      dim=d_bwd.qvel.shape,
      inputs=[d_bwd.nefc if d_bwd.njmax else None, adj_efc_Ma],
      outputs=[bc.lam],
    )
