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
from mujoco_warp._src.backward import flex as flex_bwd
from mujoco_warp._src.backward import forward as forward_bwd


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
  diff.register_adjoint(
    "step",
    forward_bwd.step_backward,
    in_fields=forward_bwd.STEP_IN_FIELDS,
    out_fields=forward_bwd.STEP_OUT_FIELDS,
    model_fields=flex_bwd.STEP_MODEL_FIELDS,
    supported=forward_bwd.step_supported,
  )
