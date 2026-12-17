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
"""Analytic backward passes for MuJoCo Warp."""

from mujoco_warp._src import diff
from mujoco_warp._src.backward import flex
from mujoco_warp._src.backward import forward as forward_bwd
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import IntegratorType
from mujoco_warp._src.types import Model


def _step_supported(m: Model, d: Data, d_out: Data | None = None) -> tuple[str, ...]:
  """Routes the step gate: flex backward for the discrete integrator, rigid-body otherwise."""
  if m.opt.integrator == IntegratorType.DISCRETE:
    return flex.step_supported(m, d, d_out)
  # The step rule lists the flex parameters, so diff does not flag them on the rigid-body path.
  for name in flex.STEP_MODEL_FIELDS:
    if vars(m)[name].requires_grad:
      return (f"step supports Model field '{name}' gradients only with IntegratorType.DISCRETE",)
  return forward_bwd.step_supported(m, d, d_out)


def _step_backward(m: Model, d: Data, d_out: Data | None = None):
  """Routes the step backward like _step_supported."""
  if m.opt.integrator == IntegratorType.DISCRETE:
    flex.step_backward(m, d, d_out)
  else:
    forward_bwd.step_backward(m, d, d_out)


def register(namespace: dict[str, object]) -> None:
  """Wraps public API functions and registers analytic backward rules."""
  diff.differentiable(namespace)
  diff.register_adjoint(
    "fwd_kinematics",
    forward_bwd.fwd_kinematics_backward,
    in_fields=forward_bwd.KINEMATICS_IN_FIELDS,
    out_fields=forward_bwd.KINEMATICS_OUT_FIELDS,
    supported=forward_bwd.kinematics_supported,
  )
  # One rule per function: step lists the fields of both backwards.
  diff.register_adjoint(
    "step",
    _step_backward,
    in_fields=tuple(dict.fromkeys(forward_bwd.STEP_IN_FIELDS + flex.STEP_IN_FIELDS)),
    out_fields=tuple(dict.fromkeys(forward_bwd.STEP_OUT_FIELDS + flex.STEP_OUT_FIELDS)),
    model_fields=flex.STEP_MODEL_FIELDS,
    supported=_step_supported,
  )
