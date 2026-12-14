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
"""Tests for backward data transfer and array utilities."""

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

from mujoco_warp import test_data
from mujoco_warp._src.backward import io as backward_io


class IOTest(parameterized.TestCase):
  def test_clone_nograd(self):
    _, _, _, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint/>
            <geom size="0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=0.1,
    )
    d.qpos.requires_grad = True
    cloned = backward_io.clone_nograd(d)
    self.assertIsNot(cloned.qpos, d.qpos)
    self.assertIsNot(cloned.efc.pos, d.efc.pos)
    self.assertFalse(cloned.qpos.requires_grad)
    np.testing.assert_array_equal(cloned.qpos.numpy(), d.qpos.numpy())
    np.testing.assert_array_equal(cloned.qvel.numpy(), d.qvel.numpy())

  @parameterized.product(dtype=(float, wp.spatial_vector), zero_src=(False, True))
  def test_accum_cols(self, dtype, zero_src):
    shape = (2, 3) if dtype is float else (2, 3, 6)
    src_np = np.arange(1, 1 + np.prod(shape), dtype=np.float32).reshape(shape)
    src = wp.array(src_np, dtype=dtype)
    dst = wp.array(np.ones(shape, dtype=np.float32), dtype=dtype)
    wp.launch(backward_io.accum_cols(dtype, zero_src), dim=(2, 3), outputs=[src, dst])
    np.testing.assert_array_equal(dst.numpy(), 1.0 + src_np)
    np.testing.assert_array_equal(src.numpy(), 0.0 * src_np if zero_src else src_np)


if __name__ == "__main__":
  wp.init()
  absltest.main()
