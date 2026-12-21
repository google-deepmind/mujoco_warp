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

import functools

from mujoco_warp._src import diff
from mujoco_warp._src.backward import forward as forward_bwd
from mujoco_warp._src.backward import ray as ray_bwd
from mujoco_warp._src.backward.forward import fwd_kinematics_backward as fwd_kinematics_backward
from mujoco_warp._src.backward.forward import step_backward as step_backward
from mujoco_warp._src.backward.io import copy_state_step as copy_state_step
from mujoco_warp._src.types import IntegratorType


def register(namespace: dict[str, object]) -> None:
  """Wraps public API functions and registers analytic backward rules."""
  diff.differentiable(namespace)
  geom_fields = ("geom_xpos", "geom_xquat")
  diff.register_adjoint(
    "ray",
    ray_bwd.rays_backward,
    in_fields=geom_fields,
    out_fields=(),
    array_args=("pnt", "vec"),
    record=ray_bwd.record_ray,
  )
  diff.register_adjoint(
    "rays",
    ray_bwd.rays_backward,
    in_fields=geom_fields,
    out_fields=(),
    array_args=("pnt", "vec", "dist", "normal"),
    record=ray_bwd.record_rays,
  )
  diff.register_adjoint(
    "fwd_kinematics",
    fwd_kinematics_backward,
    in_fields=forward_bwd.FWDKINEMATICS_IN_FIELDS,
    out_fields=forward_bwd.FWDKINEMATICS_OUT_FIELDS,
    optional_out_fields=geom_fields,
    model_fields=forward_bwd.FWDKINEMATICS_MODEL_FIELDS,
    supported=forward_bwd.kinematics_supported,
    record=forward_bwd.record_kinematics,
  )
  diff.register_adjoint(
    "step",
    step_backward,
    in_fields=forward_bwd.STEP_IN_FIELDS,
    out_fields=forward_bwd.STEP_OUT_FIELDS,
    optional_out_fields=(*geom_fields, "sensordata"),
    model_fields=forward_bwd.STEP_MODEL_FIELDS,
    supported=forward_bwd.step_supported,
    record=forward_bwd.record_step,
  )
  # An untaped integrator replay refreshes the forward values saved for step.
  diff.register_adjoint("euler", record=functools.partial(forward_bwd.record_integrator, IntegratorType.EULER))
  diff.register_adjoint("implicit", record=functools.partial(forward_bwd.record_integrator, IntegratorType.IMPLICITFAST))
