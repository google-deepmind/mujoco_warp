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
"""Backward adjoints for Differentiable MuJoCo Warp."""

# These imports register the backward rules for the public API.
from mujoco_warp._src.backward.context import fwd_kinematics_backward as fwd_kinematics_backward
from mujoco_warp._src.backward.context import step_backward as step_backward

# Helpers used by the forward pass in _src.
from mujoco_warp._src.backward.io import copy_state_step as copy_state_step
