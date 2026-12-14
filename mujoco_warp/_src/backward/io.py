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
"""Data transfer and array utilities for analytic backward passes."""

import dataclasses

import warp as wp

from mujoco_warp._src.types import Data
from mujoco_warp._src.warp_util import cache_kernel

wp.set_module_options({"enable_backward": False})


def launch_vjp(kernel, dim, pairs, outputs, adj_outputs):
  """Launches a generated reverse with inputs paired to their cotangents."""
  wp.launch(
    kernel,
    dim=dim,
    inputs=[value for value, _ in pairs],
    outputs=outputs,
    adj_inputs=[adjoint for _, adjoint in pairs],
    adj_outputs=adj_outputs,
    adjoint=True,
  )


def clone_nograd(d: Data) -> Data:
  """Deep-clone a Data's wp.arrays, grads off, so replay never mutates the tape-tracked d_out."""

  def clone(value):
    if isinstance(value, wp.array):
      return wp.clone(value, requires_grad=False)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
      result = dataclasses.replace(value)
      vars(result).update({name: clone(field) for name, field in vars(value).items()})
      return result
    return value

  return clone(d)


@cache_kernel
def accum_cols(dtype, zero_src: bool = False):
  zero = 0.0 if wp.types.type_is_float(dtype) else dtype()

  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Out:
    src_out: wp.array2d[dtype],
    dst_out: wp.array2d[dtype],
  ):
    w, i = wp.tid()
    dst_out[w, i] += src_out[w, i]
    if wp.static(zero_src):
      src_out[w, i] = wp.static(zero)

  return kernel
