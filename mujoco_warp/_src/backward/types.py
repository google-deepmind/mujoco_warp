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
"""Data structures for the backward pass."""

import dataclasses

from mujoco_warp._src.types import SolverContext
from mujoco_warp._src.types import array


@dataclasses.dataclass
class BackwardContext:
  """Cross-stage cotangent accumulators allocated inline for a single backward pass.

  Attributes:
    adj_qpos: position cotangent                                (nworld, nq)
    adj_qvel: velocity cotangent                                (nworld, nv)
    adj_efc_Ma: cotangent of the integration right-hand side    (nworld, nv)
    qacc_delta: qacc - qacc_step                                (nworld, nv)
    qLD: scratch factor of the integration or mass matrix       (nworld, qld_total)
    qLDiagInv: reciprocal diagonal of the scratch factor        (nworld, nv)
    solver_ctx: Newton solver workspace
    lam: implicit multiplier from the Hessian solve             (nworld, nv)
    res_qpos: position derivative of the contracted residual    (nworld, nq)
    res_qvel: velocity derivative of the contracted residual    (nworld, nv)
  """

  adj_qpos: array("nworld", "nq", float) = None
  adj_qvel: array("nworld", "nv", float) = None
  adj_efc_Ma: array("nworld", "nv", float) = None
  qacc_delta: array("nworld", "nv", float) = None
  qLD: array("nworld", "qld_total", float) = None
  qLDiagInv: array("nworld", "nv", float) = None
  solver_ctx: SolverContext | None = None
  lam: array("nworld", "nv", float) = None
  res_qpos: array("nworld", "nq", float) = None
  res_qvel: array("nworld", "nv", float) = None
