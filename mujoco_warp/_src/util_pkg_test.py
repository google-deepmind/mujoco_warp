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

"""Tests for package version utilities."""

import importlib.metadata
import subprocess
import sys
from unittest import mock

import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

from mujoco_warp._src import util_pkg


class ParseVersionTest(parameterized.TestCase):
  """Tests for version string parsing."""

  @parameterized.parameters(
    ("1.0.0", ((0, 1), (0, 0), (0, 0), (0, 0))),
    ("3.5.0", ((0, 3), (0, 5), (0, 0), (0, 0))),
    ("1.20.0", ((0, 1), (0, 20), (0, 0), (0, 0))),
    ("3.5.0.dev869102767", ((0, 3), (0, 5), (0, 0), (-1, "dev869102767"), (0, 0))),
    # hyphen-separated suffixes are stripped as local build identifiers
    ("3.5.0-foobar", ((0, 3), (0, 5), (0, 0), (0, 0))),
    ("1.0.0-alpha", ((0, 1), (0, 0), (0, 0), (0, 0))),
    ("3.9.0-newton", ((0, 3), (0, 9), (0, 0), (0, 0))),
  )
  def test_parse_version(self, version_str, expected):
    self.assertEqual(util_pkg._parse_version(version_str), expected)


class CheckVersionTest(parameterized.TestCase):
  """Tests for check_version function."""

  @parameterized.parameters(
    # >= operator
    ("pkg>=1.0.0", "1.0.0", True),
    ("pkg>=1.0.0", "1.0.1", True),
    ("pkg>=1.0.0", "2.0.0", True),
    ("pkg>=1.0.0", "0.9.0", False),
    # <= operator
    ("pkg<=1.0.0", "1.0.0", True),
    ("pkg<=1.0.0", "0.9.0", True),
    ("pkg<=1.0.0", "1.0.1", False),
    # > operator
    ("pkg>1.0.0", "1.0.1", True),
    ("pkg>1.0.0", "1.0.0", False),
    # < operator
    ("pkg<1.0.0", "0.9.0", True),
    ("pkg<1.0.0", "1.0.0", False),
    # == operator
    ("pkg==1.0.0", "1.0.0", True),
    ("pkg==1.0.0", "1.0.1", False),
    # != operator
    ("pkg!=1.0.0", "1.0.1", True),
    ("pkg!=1.0.0", "1.0.0", False),
    # With dev/pre-release versions (pre-release < clean release)
    ("pkg>=3.5.0", "3.5.0.dev869102767", False),  # dev version < base
    ("pkg>3.5.0", "3.5.0.dev869102767", False),  # dev version < base
    ("pkg>=3.5.0", "3.5.0", True),  # exact match
    ("pkg>=3.5.0.dev", "3.5.0", True),  # clean release > dev
    # hyphen-separated suffixes are stripped (local build identifiers)
    ("pkg>=3.5.0", "3.5.0-foobar", True),  # 3.5.0-foobar == 3.5.0
    ("pkg>=3.9.0", "3.9.0-newton", True),  # 3.9.0-newton == 3.9.0
  )
  def test_check_version(self, spec, installed_version, expected):
    with mock.patch("importlib.metadata.version", return_value=installed_version):
      self.assertEqual(util_pkg.check_version(spec), expected)

  def test_check_version_given(self):
    """A given version takes the place of the installed distribution's."""
    with mock.patch("importlib.metadata.version", return_value="1.0.0"):
      self.assertTrue(util_pkg.check_version("pkg>=2.0.0.dev5", installed="2.0.0.dev7"))
      self.assertFalse(util_pkg.check_version("pkg>=2.0.0.dev5", installed="2.0.0.dev0"))

  @parameterized.parameters(
    "numpy",  # no operator
    ">=1.0.0",  # no package name
    "numpy~=1.0.0",  # unsupported operator
    "",  # empty string
  )
  def test_check_version_invalid_spec(self, spec):
    with self.assertRaises(ValueError):
      util_pkg.check_version(spec)

  def test_check_version_fallback_to_dunder_version(self):
    """Test fallback to __version__ when metadata lookup fails."""
    fake_module = mock.MagicMock()
    fake_module.__version__ = "2.0.0"
    with (
      mock.patch(
        "importlib.metadata.version",
        side_effect=importlib.metadata.PackageNotFoundError("pkg"),
      ),
      mock.patch("importlib.import_module", return_value=fake_module),
    ):
      self.assertTrue(util_pkg.check_version("pkg>=1.5.0"))
      self.assertFalse(util_pkg.check_version("pkg>=3.0.0"))

  @parameterized.parameters(
    ("mujoco", "mujoco-core"),
    ("mujoco-core", "mujoco"),
  )
  def test_check_version_mujoco_dist_alias(self, package, installed_dist):
    """Test that mujoco and mujoco-core resolve to whichever distribution is installed."""

    def version(name):
      if name != installed_dist:
        raise importlib.metadata.PackageNotFoundError(name)
      return "4.0.1.dev100"

    fake_module = mock.MagicMock()
    fake_module.__version__ = "4.0.1"  # mujoco.__version__ has no dev suffix
    with (
      mock.patch("importlib.metadata.version", side_effect=version),
      mock.patch("importlib.import_module", return_value=fake_module),
    ):
      self.assertTrue(util_pkg.check_version(f"{package}>=4.0.1.dev100"))
      self.assertFalse(util_pkg.check_version(f"{package}>=4.0.1.dev200"))

  def test_check_version_mujoco_core_fallback_module(self):
    """Test that the __version__ fallback for mujoco-core imports the mujoco module."""
    fake_module = mock.MagicMock()
    fake_module.__version__ = "4.0.1"
    with (
      mock.patch(
        "importlib.metadata.version",
        side_effect=importlib.metadata.PackageNotFoundError("mujoco-core"),
      ),
      mock.patch("importlib.import_module", return_value=fake_module) as import_module,
    ):
      self.assertTrue(util_pkg.check_version("mujoco-core>=4.0.0"))
      import_module.assert_called_once_with("mujoco")

  def test_check_version_package_not_found(self):
    """Test that PackageNotFoundError is raised when both lookups fail."""
    with (
      mock.patch(
        "importlib.metadata.version",
        side_effect=importlib.metadata.PackageNotFoundError("nonexistent"),
      ),
      mock.patch("importlib.import_module", side_effect=ImportError),
    ):
      with self.assertRaises(importlib.metadata.PackageNotFoundError):
        util_pkg.check_version("nonexistent>=1.0.0")


class ImportTest(absltest.TestCase):
  def test_import_does_not_init_warp(self):
    if sys.executable:
      subprocess.run(
        [sys.executable, "-c", "import mujoco_warp, warp as wp; assert wp._src.context.runtime is None"],
        check=True,
      )
    else:
      import mujoco_warp

      self.assertIsNotNone(mujoco_warp)
      self.assertIsNone(wp._src.context.runtime)


if __name__ == "__main__":
  absltest.main()
