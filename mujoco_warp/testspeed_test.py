# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Tests for mjwarp-testspeed rollout measurement reports."""

import numpy as np
from absl.testing import absltest
from absl.testing import parameterized

from mujoco_warp import testspeed


class TestspeedTest(parameterized.TestCase):
  """Tests for the rollout measurement reports of mjwarp-testspeed."""

  @parameterized.parameters(1, 5, 10, 23)
  def test_bucket_stats(self, nstep):
    """Tests measurement buckets for rollouts shorter and longer than the number of buckets."""
    num_buckets = 10
    values = np.arange(nstep, dtype=float)

    stats = testspeed._bucket_stats(list(values), num_buckets)

    # a rollout with fewer steps than buckets has one bucket per step
    nbucket = min(nstep, num_buckets)
    self.assertLen(stats, nbucket)
    idx = 0
    for i, row in enumerate(stats):
      size = nstep // nbucket + (i < nstep % nbucket)
      bucket = values[idx : idx + size]
      np.testing.assert_allclose(row, [bucket.mean(), bucket.std(), bucket.min(), bucket.max()])
      idx += size
    self.assertEqual(idx, nstep)

  def test_bucket_stats_per_world(self):
    """Tests that per-world measurements (e.g. solver iterations) are pooled within a bucket."""
    values = [np.array([1, 3]), np.array([5, 7]), np.array([2, 4])]

    stats = testspeed._bucket_stats(values, 2)

    np.testing.assert_allclose(stats, [[4.0, np.std([1, 3, 5, 7]), 1.0, 7.0], [3.0, 1.0, 2.0, 4.0]])


if __name__ == "__main__":
  absltest.main()
