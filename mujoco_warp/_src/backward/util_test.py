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

"""Tests for backward utilities."""

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

from mujoco_warp import test_data
from mujoco_warp._src import diff
from mujoco_warp._src.backward import util as util_bwd


class UtilTest(parameterized.TestCase):
  @parameterized.parameters(1, 2)
  def test_clone_nograd(self, nworld):
    """Cloned arrays, including nested fields, own storage without gradient buffers."""
    _, _, _, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=2,
      njmax=4,
    )
    fields = ("qpos", "efc.pos", "contact.pos")
    originals = {}
    for name in fields:
      source = diff.get(d, name)
      values = np.arange(source.numpy().size, dtype=np.float32).reshape(source.numpy().shape) + 1.0
      source.assign(values)
      source.requires_grad = True
      source.grad.fill_(0.25)
      originals[name] = values

    cloned = util_bwd.clone_nograd(d)
    self.assertEqual(cloned.nworld, nworld)
    self.assertIsNot(cloned.efc, d.efc)
    self.assertIsNot(cloned.contact, d.contact)
    self.assertEqual(cloned.act.shape, d.act.shape)
    self.assertFalse(cloned.act.requires_grad)
    for name in fields:
      source, target = diff.get(d, name), diff.get(cloned, name)
      self.assertNotEqual(target.ptr, source.ptr)
      self.assertFalse(target.requires_grad)
      self.assertIsNone(target.grad)
      np.testing.assert_array_equal(target.numpy(), originals[name])
      target.fill_(wp.inf)
      np.testing.assert_array_equal(source.numpy(), originals[name])
      np.testing.assert_array_equal(source.grad.numpy(), 0.25)


if __name__ == "__main__":
  wp.init()
  absltest.main()
