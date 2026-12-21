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
"""Tests for render functions."""

import gc
import os
import weakref
from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import bvh
from mujoco_warp._src import render_optix
from mujoco_warp._src import util_pkg
from mujoco_warp._src.types import vec6

warp_optix = render_optix.get_wo()

_BACKENDS = ("warp", "optix") if wp.get_device().is_cuda and warp_optix is not None else ("warp",)

try:
  mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"))
  _HAS_RENDERER = True
except Exception:
  _HAS_RENDERER = False


def _assert_eq(a, b, name):
  tol = 5e-4
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


def _unpack_rgb(packed):
  r = ((packed >> 16) & 0xFF).astype(np.uint8)
  g = ((packed >> 8) & 0xFF).astype(np.uint8)
  b = (packed & 0xFF).astype(np.uint8)
  return np.stack([r, g, b], axis=-1)


def _sample_splats(position, scale, rgba):
  """Creates one splat with an identity rotation for renderer tests."""
  return {
    "splat_position": np.asarray([position], dtype=np.float32),
    "splat_rotation": np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    "splat_scale": np.asarray([scale], dtype=np.float32),
    "splat_rgba": np.asarray([rgba], dtype=np.float32),
  }


class RenderTest(parameterized.TestCase):
  def test_render_splat(self):
    xml = """
    <mujoco>
      <worldbody>
        <camera pos="0 -3 1" xyaxes="1 0 0 0 0.2 1"/>
        <geom type="plane" size="3 3 0.1" rgba="0.2 0.2 0.2 1"/>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml)
    rc = mjw.create_render_context(mjm, cam_res=(48, 48), render_rgb=True)
    mjw.render(m, d, rc)
    without_splat = rc.rgb_data.numpy().copy()
    rc = mjw.create_render_context(
      mjm,
      cam_res=(48, 48),
      render_rgb=True,
      **_sample_splats([0.0, 0.0, 0.6], [0.25, 0.25, 0.25], [1.0, 0.0, 0.0, 0.95]),
    )
    mjw.render(m, d, rc)
    with_splat = rc.rgb_data.numpy()

    self.assertGreater(np.count_nonzero(with_splat != without_splat), 20)
    rgb = _unpack_rgb(with_splat[0]).reshape(48, 48, 3)
    self.assertGreater(int(rgb[..., 0].max()), int(rgb[..., 1].max()))

  @parameterized.product(background_only=(False, True), opacity=(0.5, 0.95))
  def test_splat_depth_transmittance(self, background_only: bool, opacity: float):
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <camera/>
          <geom type="box" pos="0 0 {1 if background_only else -2}" size="10 10 0.1"/>
        </worldbody>
      </mujoco>
      """
    )
    rc = mjw.create_render_context(
      mjm,
      cam_res=(3, 3),
      render_rgb=True,
      render_depth=True,
      **_sample_splats([0.0, 0.0, -1.0], [0.2, 0.2, 0.2], [1.0, 0.0, 0.0, opacity]),
    )
    rc.depth_data.fill_(wp.inf)
    mjw.render(m, d, rc)
    expected_depth = 1.0 if opacity > 0.9 else (0.0 if background_only else 1.9)
    np.testing.assert_allclose(rc.depth_data.numpy()[0, 4], expected_depth, atol=1e-5)
    rgb = _unpack_rgb(rc.rgb_data.numpy())[0, 4]
    self.assertGreater(int(rgb[0]), int(rgb[1]) + 100)

  @parameterized.parameters(
    (0.01, 0.6, 1.0, True),
    (0.01, 0.2, 1.5, True),
    (0.01, 0.1, 1.9, True),
    (0.4, 0.6, 1.0, False),
  )
  def test_configurable_splat_transmittance(
    self,
    min_transmittance: float,
    depth_threshold: float,
    expected_depth: float,
    expect_rear_splat: bool,
  ):
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <camera/>
          <geom type="box" pos="0 0 -2" size="10 10 0.1" rgba="0 0 0 1"/>
        </worldbody>
      </mujoco>
    """
    )
    splats = {
      "splat_position": np.asarray([[0.0, 0.0, -1.0], [0.0, 0.0, -1.5]], dtype=np.float32),
      "splat_rotation": np.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
      "splat_scale": np.asarray([[0.2, 0.2, 0.2], [0.2, 0.2, 0.2]], dtype=np.float32),
      "splat_rgba": np.asarray([[1.0, 0.0, 0.0, 0.7], [0.0, 1.0, 0.0, 0.5]], dtype=np.float32),
    }
    rc = mjw.create_render_context(
      mjm,
      cam_res=(3, 3),
      render_rgb=True,
      render_depth=True,
      enable_specular=False,
      splat_min_transmittance=np.float32(min_transmittance),
      splat_depth_transmittance_threshold=np.float32(depth_threshold),
      **splats,
    )
    rc.rgb_data.fill_(wp.uint32(0xFFFFFFFF))
    rc.depth_data.fill_(wp.inf)
    mjw.render(m, d, rc)

    np.testing.assert_allclose(rc.depth_data.numpy()[0, 4], expected_depth, atol=1e-5)
    rgb = _unpack_rgb(rc.rgb_data.numpy())[0, 4]
    if expect_rear_splat:
      self.assertGreater(int(rgb[1]), 30)
    else:
      self.assertEqual(int(rgb[1]), 0)

  @parameterized.parameters((0.6, 1.0), (0.2, 1.5), (0.1, 1.9))
  def test_splat_depth_only_transmittance(self, depth_threshold: float, expected_depth: float):
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <camera/>
          <geom type="box" pos="0 0 -2" size="10 10 0.1"/>
        </worldbody>
      </mujoco>
      """
    )
    splats = {
      "splat_position": np.asarray([[0.0, 0.0, -1.0], [0.0, 0.0, -1.5]], dtype=np.float32),
      "splat_rotation": np.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
      "splat_scale": np.asarray([[0.2, 0.2, 0.2], [0.2, 0.2, 0.2]], dtype=np.float32),
      "splat_rgba": np.asarray([[1.0, 0.0, 0.0, 0.7], [0.0, 1.0, 0.0, 0.5]], dtype=np.float32),
    }
    rc = mjw.create_render_context(
      mjm,
      cam_res=(3, 3),
      render_rgb=False,
      render_depth=True,
      splat_depth_transmittance_threshold=depth_threshold,
      **splats,
    )
    rc.depth_data.fill_(wp.inf)
    mjw.render(m, d, rc)

    np.testing.assert_allclose(rc.depth_data.numpy()[0, 4], expected_depth, atol=1e-5)

  @parameterized.product(render_rgb=(False, True), nsplat=(2, 33), min_equals_depth=(False, True))
  def test_splat_depth_threshold_equality(self, render_rgb: bool, nsplat: int, min_equals_depth: bool):
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <camera/>
          <geom type="box" pos="0 0 -2" size="10 10 0.1"/>
        </worldbody>
      </mujoco>
      """
    )
    positions = np.zeros((nsplat, 3), dtype=np.float32)
    positions[:, 2] = np.linspace(-1.0, -1.5, nsplat)
    # Each hit halves transmittance exactly. Equality must not stop depth-only
    # traversal before the final hit, including across a 32-hit BVH pass, unless
    # the minimum compositing transmittance has also been reached.
    depth_threshold = 2.0 ** (1 - nsplat)
    rc = mjw.create_render_context(
      mjm,
      cam_res=(3, 3),
      render_rgb=render_rgb,
      render_depth=True,
      splat_min_transmittance=depth_threshold if min_equals_depth else 2.0 ** (-nsplat - 1),
      splat_depth_transmittance_threshold=depth_threshold,
      splat_position=positions,
      splat_rotation=np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (nsplat, 1)),
      splat_scale=np.full((nsplat, 3), 0.2, dtype=np.float32),
      splat_rgba=np.tile(np.asarray([1.0, 0.0, 0.0, 0.5], dtype=np.float32), (nsplat, 1)),
    )
    rc.depth_data.fill_(wp.inf)
    mjw.render(m, d, rc)

    np.testing.assert_allclose(rc.depth_data.numpy()[0, 4], 1.9 if min_equals_depth else 1.5, atol=1e-5)

  @parameterized.parameters((0.01, True), (0.4, False))
  def test_splat_rgb_only_early_termination(self, min_transmittance: float, expect_rear_splat: bool):
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <camera/>
          <geom type="box" pos="0 0 -2" size="10 10 0.1" rgba="0 0 0 1"/>
        </worldbody>
      </mujoco>
      """
    )
    splats = {
      "splat_position": np.asarray([[0.0, 0.0, -1.0], [0.0, 0.0, -1.5]], dtype=np.float32),
      "splat_rotation": np.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
      "splat_scale": np.asarray([[0.2, 0.2, 0.2], [0.2, 0.2, 0.2]], dtype=np.float32),
      "splat_rgba": np.asarray([[1.0, 0.0, 0.0, 0.7], [0.0, 1.0, 0.0, 0.5]], dtype=np.float32),
    }
    rc = mjw.create_render_context(
      mjm,
      cam_res=(3, 3),
      render_rgb=True,
      render_depth=False,
      enable_specular=False,
      splat_min_transmittance=min_transmittance,
      splat_depth_transmittance_threshold=0.6,
      **splats,
    )
    rc.rgb_data.fill_(wp.uint32(0xFFFFFFFF))
    mjw.render(m, d, rc)

    rgb = _unpack_rgb(rc.rgb_data.numpy())[0, 4]
    if expect_rear_splat:
      self.assertGreater(int(rgb[1]), 30)
    else:
      self.assertEqual(int(rgb[1]), 0)

  def test_splat_is_occluded_by_geometry(self):
    xml = """
    <mujoco>
      <worldbody>
        <camera pos="0 -3 0.6" xyaxes="1 0 0 0 0 1"/>
        <geom type="box" pos="0 0 0.6" size="0.6 0.2 0.6" rgba="0 1 0 1"/>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml)
    rc = mjw.create_render_context(mjm, cam_res=(33, 33), render_rgb=True)
    mjw.render(m, d, rc)
    center_without = rc.rgb_data.numpy()[0, 16 * 33 + 16]
    rc = mjw.create_render_context(
      mjm,
      cam_res=(33, 33),
      render_rgb=True,
      **_sample_splats([0.0, 1.0, 0.6], [0.3, 0.3, 0.3], [1.0, 0.0, 0.0, 1.0]),
    )
    mjw.render(m, d, rc)
    center_with = rc.rgb_data.numpy()[0, 16 * 33 + 16]

    self.assertEqual(center_with, center_without)

  @parameterized.product(backend=_BACKENDS, nworld=(1, 2, 512), cam_active=(False, True))
  def test_render(self, nworld: int, cam_active: bool, backend: str):
    mjm, mjd, m, d = test_data.fixture("primitives.xml", nworld=nworld)

    rc = mjw.create_render_context(
      mjm,
      nworld=nworld,
      cam_res=(32, 32),
      render_rgb=True,
      render_depth=True,
      backend=backend,
      cam_active=[cam_active],
    )

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 0] += 0.15
      d.qpos.assign(qpos)
      geom_size = np.repeat(m.geom_size.numpy(), nworld, axis=0)
      geom_size[1] *= 1.25
      m.geom_size = wp.array(geom_size, dtype=wp.vec3)
      mjw.kinematics(m, d)
    mjw.refit_bvh(m, d, rc)
    rc.rgb_data.fill_(wp.uint32(0xFFFFFFFF))
    rc.depth_data.fill_(wp.inf)
    mjw.render(m, d, rc)
    if not cam_active:
      self.assertEqual(rc.total_rays, 0)
      self.assertEqual(rc.rgb_data.size, 0)
      self.assertEqual(rc.depth_data.size, 0)
      return

    rgb = rc.rgb_data.numpy()
    depth = rc.depth_data.numpy()

    self.assertGreater(np.count_nonzero(rgb), 0)
    self.assertGreater(np.count_nonzero(depth), 0)

    self.assertNotEqual(np.unique(rgb).shape[0], 1)
    self.assertNotEqual(np.unique(depth).shape[0], 1)

    if nworld == 2:
      self.assertFalse(np.array_equal(rgb[0], rgb[1]))
      self.assertFalse(np.array_equal(depth[0], depth[1]))

  @parameterized.product(backend=_BACKENDS)
  def test_render_humanoid(self, backend: str):
    mjm, mjd, m, d = test_data.fixture("humanoid/humanoid.xml")
    rc = mjw.create_render_context(
      mjm,
      cam_res=(32, 32),
      render_rgb=True,
      render_depth=True,
      backend=backend,
    )
    mjw.render(m, d, rc)
    rgb = rc.rgb_data.numpy()

    self.assertNotEqual(np.unique(rgb).shape[0], 1)

  @parameterized.product(backend=_BACKENDS)
  def test_render_texture_by_reference(self, backend: str):
    """A scene with a by-reference file texture renders the same image as its eager compile."""
    path = os.path.join(os.path.dirname(test_data.__file__), "mug", "mug.xml")
    spec = mujoco.MjSpec.from_file(path)
    spec.compiler.passthrough = mujoco.mjtPassthrough.mjPASSTHROUGH_TEXTURES
    mjm_ref = spec.compile()
    self.assertEqual(mjm_ref.tex_adr[0], -1, "tex_adr")
    mjm, mjd, m, d = test_data.fixture("mug/mug.xml")
    m_ref, d_ref = mjw.put_model(mjm_ref), mjw.put_data(mjm_ref, mjd)

    rgb = []
    for mjm_i, m_i, d_i in ((mjm, m, d), (mjm_ref, m_ref, d_ref)):
      rc = mjw.create_render_context(mjm_i, cam_res=(64, 64), render_rgb=True, use_textures=True, backend=backend)
      mjw.render(m_i, d_i, rc)
      rgb.append(rc.rgb_data.numpy().copy())

    self.assertNotEqual(np.unique(rgb[0]).shape[0], 1)
    np.testing.assert_array_equal(rgb[0], rgb[1])

  @parameterized.product(backend=_BACKENDS)
  def test_render_texture_raw_embedded(self, backend: str):
    """A scene with a raw-embedded texture renders the same image as its eager compile."""
    # TODO(team): Remove once released MuJoCo includes mjEMBED_RAW.
    if not hasattr(mujoco.mjtEmbed, "mjEMBED_RAW"):
      self.skipTest("Requires MuJoCo with mjEMBED_RAW")
    path = os.path.join(os.path.dirname(test_data.__file__), "mug", "mug.xml")
    spec = mujoco.MjSpec.from_file(path)
    spec.textures[0].embed = mujoco.mjtEmbed.mjEMBED_RAW
    mjm_raw = spec.compile()
    self.assertGreaterEqual(mjm_raw.tex_adr[0], 0, "tex_adr")
    self.assertEqual(mjm_raw.tex_width[0], 0, "tex_width")
    self.assertEqual(mjm_raw.tex_height[0], 0, "tex_height")
    mjm, mjd, m, d = test_data.fixture("mug/mug.xml")
    m_raw, d_raw = mjw.put_model(mjm_raw), mjw.put_data(mjm_raw, mjd)

    rgb = []
    for mjm_i, m_i, d_i in ((mjm, m, d), (mjm_raw, m_raw, d_raw)):
      rc = mjw.create_render_context(mjm_i, cam_res=(64, 64), render_rgb=True, use_textures=True, backend=backend)
      mjw.render(m_i, d_i, rc)
      rgb.append(rc.rgb_data.numpy().copy())

    self.assertNotEqual(np.unique(rgb[0]).shape[0], 1)
    np.testing.assert_array_equal(rgb[0], rgb[1])

  def test_render_graph_capture(self):
    mjm, mjd, m, d = test_data.fixture("humanoid/humanoid.xml")
    rc = mjw.create_render_context(
      mjm,
      cam_res=(32, 32),
      render_rgb=True,
      render_depth=True,
    )

    mjw.render(m, d, rc)
    rgb_np = rc.rgb_data.numpy().copy()
    depth_np = rc.depth_data.numpy().copy()

    with wp.ScopedCapture() as capture:
      mjw.render(m, d, rc)

    # clear the outputs the eager render above already filled
    rc.rgb_data.zero_()
    rc.depth_data.fill_(wp.inf)
    wp.capture_launch(capture.graph)

    np.testing.assert_array_equal(rc.rgb_data.numpy(), rgb_np)
    _assert_eq(rc.depth_data.numpy(), depth_np, "depth_data")

  @parameterized.product(backend=_BACKENDS, nworld=(2, 512))
  def test_render_segmentation(self, nworld: int, backend: str):
    mjm, mjd, m, d = test_data.fixture("primitives.xml", nworld=nworld)

    rc = mjw.create_render_context(
      mjm,
      nworld=nworld,
      cam_res=(32, 32),
      render_rgb=False,
      render_depth=False,
      render_seg=True,
      backend=backend,
    )

    mjw.render(m, d, rc)

    seg = rc.seg_data.numpy()

    geom_mask = seg[..., 1] == int(mjw.ObjType.GEOM)
    self.assertTrue(np.any(geom_mask), "Expected at least one geom hit")
    self.assertGreater(np.unique(seg[..., 0][geom_mask]).shape[0], 1)

  @parameterized.product(backend=_BACKENDS)
  def test_render_rgb_and_segmentation(self, backend: str):
    mjm, mjd, m, d = test_data.fixture("primitives.xml", nworld=2)

    rc = mjw.create_render_context(
      mjm,
      nworld=2,
      cam_res=(32, 32),
      render_rgb=True,
      render_seg=True,
      backend=backend,
    )

    mjw.render(m, d, rc)

    rgb = rc.rgb_data.numpy()
    seg = rc.seg_data.numpy()

    self.assertGreater(np.count_nonzero(rgb), 0)
    self.assertTrue(np.any(seg[..., 1] == int(mjw.ObjType.GEOM)))

  @parameterized.product(backend=_BACKENDS)
  def test_render_spot_light_with_attenuation(self, backend: str):
    """Kernel runs under `has_spot_lights=True` and non-default attenuation."""
    xml = """
    <mujoco>
      <visual>
        <headlight active="0"/>
      </visual>
      <worldbody>
        <camera pos="0 -2 0.8" xyaxes="1 0 0 0 0.5 1" resolution="32 32"/>
        <light pos="0 0 2.5" dir="0 0 -1" cutoff="25" exponent="10"
               attenuation="1 0.1 0.05" diffuse="1 0.9 0.7"/>
        <geom type="plane" size="2 2 0.1" rgba="0.7 0.7 0.7 1"/>
        <geom pos="0 0 0.3" size="0.3" rgba="0.8 0.8 0.8 1"/>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml)
    rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_rgb=True, backend=backend)
    self.assertTrue(rc.has_spot_lights, "fixture must trigger `has_spot_lights`")
    self.assertFalse(rc.light_attenuation_is_default, "fixture must trigger non-default attenuation")
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(32, 32, 3)
    self.assertGreater(int(rgb.max()), 10, "spot light should illuminate the floor cone")

  @parameterized.product(backend=_BACKENDS)
  def test_render_with_features_disabled(self, backend: str):
    """Kernel compiles + runs with static options disabled."""
    xml = """
    <mujoco>
      <asset>
        <material name="m" specular="0.7" emission="0.3" rgba="0.4 0.5 0.8 1"/>
      </asset>
      <worldbody>
        <camera pos="0 -2 0.5" xyaxes="1 0 0 0 0.3 1" resolution="32 32"/>
        <light pos="0 0 3" dir="0 0 -1" directional="true"
               diffuse="0.6 0.6 0.6" ambient="0.15 0.15 0.15"/>
        <geom type="sphere" pos="0 0 0.3" size="0.3" material="m"/>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml)
    rc = mjw.create_render_context(
      mjm,
      cam_res=(32, 32),
      render_rgb=True,
      use_fast_math=False,
      enable_specular=False,
      enable_emission=False,
      enable_per_light_ambient=False,
      backend=backend,
    )
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(32, 32, 3)
    self.assertGreater(int(rgb.max()), 10, "directional light + headlight should still light the scene")

  @parameterized.product(backend=_BACKENDS)
  def test_render_per_world_mat_texid_batch_size(self, backend: str):
    """Tests render uses per-world material texture IDs allocated by put_model."""
    nworld = 2
    mjm = mujoco.MjModel.from_xml_string(
      """
      <mujoco>
        <asset>
          <texture name="red" type="2d" builtin="flat" width="4" height="4"
            rgb1="1 0 0" rgb2="1 0 0"/>
          <texture name="green" type="2d" builtin="flat" width="4" height="4"
            rgb1="0 1 0" rgb2="0 1 0"/>
          <material name="mat" texture="red" rgba="1 1 1 1"/>
        </asset>
        <worldbody>
          <camera pos="0 0 2" xyaxes="1 0 0 0 1 0"/>
          <geom type="plane" size="2 2 0.1" material="mat"/>
        </worldbody>
      </mujoco>
      """
    )
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm, batch_sizes={"mat_texid": nworld})
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    red_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TEXTURE, "red")
    green_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TEXTURE, "green")
    mat_texid = m.mat_texid.numpy()
    mat_texid[:, 0, 1] = [red_id, green_id]
    m.mat_texid.assign(mat_texid)

    rc = mjw.create_render_context(
      mjm,
      nworld=nworld,
      cam_res=(16, 16),
      render_rgb=True,
      use_textures=True,
      enable_specular=False,
      enable_emission=False,
      backend=backend,
    )
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()).reshape(nworld, 16, 16, 3).mean(axis=(1, 2))

    # Assert world 0 is red (channel 0 dominates), world 1 is green (channel 1 dominates)
    self.assertGreater(rgb[0, 0], rgb[0, 1] + 0.1)
    self.assertGreater(rgb[1, 1], rgb[1, 0] + 0.1)

    # Swap textures and re-render to verify dynamic updates
    mat_texid[:, 0, 1] = [green_id, red_id]
    m.mat_texid.assign(mat_texid)
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()).reshape(nworld, 16, 16, 3).mean(axis=(1, 2))

    # Assert world 0 is green (channel 1 dominates), world 1 is red (channel 0 dominates)
    self.assertGreater(rgb[0, 1], rgb[0, 0] + 0.1)
    self.assertGreater(rgb[1, 0], rgb[1, 1] + 0.1)

  @parameterized.product(backend=_BACKENDS)
  def test_render_textured_mesh_texcoords_handling(self, backend: str):
    """Meshes without texcoords in a scene with textured UV meshes must not mis-index."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <texture name="red" type="2d" builtin="flat" rgb1="1 0 0" width="1" height="1"/>
        <material name="mat" texture="red"/>
        <mesh name="m_uv" vertex="1 1 1  1 -1 -1  -1 1 -1  -1 -1 1" texcoord="0 0  1 0  0 1  1 1"/>
        <mesh name="tetra" vertex="1 1 1  1 -1 -1  -1 1 -1  -1 -1 1"/>
      </asset>
      <worldbody>
        <camera pos="0 -4 0" xyaxes="1 0 0 0 0 1" resolution="32 32"/>
        <geom type="mesh" mesh="tetra" material="mat"/>
      </worldbody>
    </mujoco>
    """
    )
    self.assertGreaterEqual(mjm.mesh_texcoordadr[0], 0, "m_uv must have texcoords")
    self.assertEqual(mjm.mesh_texcoordadr[1], -1, "tetra must have no texcoords")

    rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_rgb=True, render_seg=True, backend=backend)
    rc.rgb_data.fill_(0)
    rc.seg_data.fill_(wp.vec2i(-1, -1))

    mjw.render(m, d, rc)

    seg = rc.seg_data.numpy()[0]
    geom_mask = seg[:, 1] == int(mjw.ObjType.GEOM)
    self.assertTrue(np.any(geom_mask), "Expected the mesh to be hit")

    rgb = _unpack_rgb(rc.rgb_data.numpy()[0])[geom_mask]
    self.assertTrue(np.all(rgb[:, 0] > rgb[:, 1]), "mesh should read as red from its texture")
    self.assertTrue(np.all(rgb[:, 0] > rgb[:, 2]), "mesh should read as red from its texture")

  @parameterized.product(backend=_BACKENDS, corner=(0, 1, 2), preceding_uv=(False, True))
  def test_render_mesh_missing_face_texcoord(self, corner, preceding_uv, backend: str):
    """Incomplete face UVs use mesh projection without reading adjacent UV data."""
    prefix = (
      '<mesh name="prefix" vertex="1 1 1  1 -1 -1  -1 1 -1  -1 -1 1" texcoord="0.75 0.75  0.75 0.75  0.75 0.75  0.75 0.75"/>'
      if preceding_uv
      else ""
    )
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <texture name="checker" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 1 0" width="16" height="16"/>
          <material name="mat" texture="checker"/>
          {prefix}
          <mesh name="mesh" vertex="1 1 1  1 -1 -1  -1 1 -1  -1 -1 1" texcoord="0.125 0.125  0.125 0.125  0.125 0.125  0.75 0.75"/>
        </asset>
        <worldbody>
          <camera pos="0 -4 0" xyaxes="1 0 0 0 0 1"/>
          <geom type="mesh" mesh="mesh" material="mat"/>
        </worldbody>
      </mujoco>
      """
    )
    mesh_id = mjm.mesh("mesh").id
    face_adr = mjm.mesh_faceadr[mesh_id]
    texcoord_adr = 4 if preceding_uv else 0

    def render(texcoordadr, facetexcoord):
      mjm.mesh_texcoordadr[mesh_id] = texcoordadr
      mjm.mesh_facetexcoord[face_adr:] = facetexcoord
      rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_rgb=True, render_seg=True, backend=backend)
      mjw.render(m, d, rc)
      mask = rc.seg_data.numpy()[0, :, 1] == int(mjw.ObjType.GEOM)
      self.assertTrue(np.any(mask), "Expected the mesh to be hit")
      return _unpack_rgb(rc.rgb_data.numpy()[0])[mask]

    projected = render(-1, 0)
    self.assertTrue(np.any(projected[:, 0] > projected[:, 1]))
    self.assertTrue(np.any(projected[:, 1] > projected[:, 0]))

    missing_coords = np.zeros((4, 3), dtype=np.int32)
    missing_coords[:, corner] = -1
    np.testing.assert_array_equal(render(texcoord_adr, missing_coords), projected)

    valid = render(texcoord_adr, 0)
    self.assertFalse(np.array_equal(valid, projected))
    self.assertNotEqual(np.any(valid[:, 0] > valid[:, 1]), np.any(valid[:, 1] > valid[:, 0]))

  @parameterized.product(backend=_BACKENDS)
  def test_disable_ambient_lighting(self, backend: str):
    xml = """
    <mujoco>
      <visual>
        <headlight active="0" ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/>
      </visual>
      <worldbody>
        <camera name="cam" pos="0 -3 1" xyaxes="1 0 0 0 0.25 1" resolution="32 32" output="rgb"/>
        <geom type="sphere" pos="0 0 0.5" size="0.5" rgba="1 0 0 1"/>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)
    self.assertEqual(mjm.nlight, 0)
    self.assertEqual(m.nlight, 0)

    rc = mjw.create_render_context(
      mjm,
      cam_res=(32, 32),
      render_rgb=True,
      render_seg=True,
      backend=backend,
    )
    mjw.render(m, d, rc)

    seg = rc.seg_data.numpy()[0]
    geom_mask = seg[:, 1] == int(mjw.ObjType.GEOM)
    self.assertTrue(np.any(geom_mask), "Expected at least one geom hit")

    rgb = _unpack_rgb(rc.rgb_data.numpy()[0])
    self.assertGreater(np.count_nonzero(rgb[geom_mask]), 0)

    rc = mjw.create_render_context(
      mjm,
      cam_res=(32, 32),
      render_rgb=True,
      render_seg=True,
      use_ambient_lighting=False,
      backend=backend,
    )
    mjw.render(m, d, rc)

    seg = rc.seg_data.numpy()[0]
    geom_mask = seg[:, 1] == int(mjw.ObjType.GEOM)
    rgb = _unpack_rgb(rc.rgb_data.numpy()[0])
    np.testing.assert_array_equal(rgb[geom_mask], 0)

  @absltest.skipIf(not _HAS_RENDERER, "MuJoCo rendering requires OpenGL")
  @parameterized.product(backend=_BACKENDS)
  def test_segmentation_matches_mujoco(self, backend: str):
    """Segmentation should match native MuJoCo's `(object_id, object_type)` output."""
    mjm, mjd, m, d = test_data.fixture("primitives.xml", nworld=1, overrides={"vis.quality.offsamples": 0})
    cam_w, cam_h = 32, 32

    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(cam_w, cam_h),
      render_seg=[True],
      backend=backend,
    )
    mjw.render(m, d, rc)

    warp_seg_np = rc.seg_data.numpy()[0].reshape(-1, 2)

    with mujoco.Renderer(mjm, height=cam_h, width=cam_w) as renderer:
      renderer.update_scene(mjd, camera=0)
      renderer.enable_segmentation_rendering()
      mj_seg = renderer.render().reshape(-1, 2)

    np.testing.assert_array_equal(warp_seg_np, mj_seg)

  # The two boxes sit in diagonally opposite quadrants (bottom-left and top-right, in
  # image space) so that a flip along either the horizontal or the vertical ray axis
  # is caught by a single scene, unlike a left/right or top/bottom split alone, each
  # of which is symmetric under the other axis' flip.
  _ORTHOGRAPHIC_SCENE = """
    <mujoco>
      <worldbody>
        <camera name="cam" pos="0 -10 0" xyaxes="1 0 0 0 0 1" projection="orthographic" fovy="10"/>
        <geom name="bottom_left_box" type="box" size="1 1 1" pos="-2 0 -2" rgba="1 0 0 1"/>
        <geom name="top_right_box" type="box" size="1 1 1" pos="2 0 2" rgba="0 0 1 1"/>
      </worldbody>
    </mujoco>
  """

  @parameterized.product(backend=_BACKENDS)
  def test_render_segmentation_orthographic(self, backend: str):
    """Orthographic camera's rays must shift across pixels, depending on its offset."""
    mjm, mjd, m, d = test_data.fixture(xml=self._ORTHOGRAPHIC_SCENE)

    rc = mjw.create_render_context(
      mjm, nworld=1, cam_res=(64, 64), render_rgb=False, render_depth=False, render_seg=True, backend=backend
    )
    mjw.render(m, d, rc)

    seg = rc.seg_data.numpy().reshape(1, 64, 64, 2)[0]
    bottom_left_ids = set(np.unique(seg[32:, :32, 0])) - {-1}
    top_right_ids = set(np.unique(seg[:32, 32:, 0])) - {-1}
    self.assertTrue(bottom_left_ids, "bottom-left quadrant should hit the bottom-left box")
    self.assertTrue(top_right_ids, "top-right quadrant should hit the top-right box")
    self.assertFalse(bottom_left_ids & top_right_ids, "the two boxes are distinct geoms")

  @absltest.skipIf(not _HAS_RENDERER, "MuJoCo rendering requires OpenGL")
  @parameterized.named_parameters(
    (f"{case[0]}_{backend}", *case[1:], backend)
    for case in (
      ("precomputed_rays", True),
      ("dynamic_rays", False),
    )
    for backend in _BACKENDS
  )
  def test_segmentation_orthographic_matches_mujoco(self, use_precomputed_rays: bool, backend: str):
    """Orthographic segmentation should match native MuJoCo, including vertical orientation."""
    mjm, mjd, m, d = test_data.fixture(xml=self._ORTHOGRAPHIC_SCENE)
    cam_w, cam_h = 64, 64

    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(cam_w, cam_h),
      render_seg=[True],
      use_precomputed_rays=use_precomputed_rays,
      backend=backend,
    )
    mjw.render(m, d, rc)
    warp_seg_np = rc.seg_data.numpy()[0].reshape(-1, 2)

    with mujoco.Renderer(mjm, height=cam_h, width=cam_w) as renderer:
      renderer.update_scene(mjd, camera="cam")
      renderer.enable_segmentation_rendering()
      mj_seg = renderer.render().reshape(-1, 2)

    np.testing.assert_array_equal(warp_seg_np, mj_seg)

  @parameterized.product(backend=_BACKENDS)
  def test_depth_orthographic_is_correct(self, backend: str):
    """Orthographic depth should equal the true planar distance to each box's near face."""
    mjm, mjd, m, d = test_data.fixture(xml=self._ORTHOGRAPHIC_SCENE)
    cam_w, cam_h = 64, 64

    rc = mjw.create_render_context(
      mjm, nworld=1, cam_res=(cam_w, cam_h), render_depth=[True], render_seg=[True], backend=backend
    )
    mjw.render(m, d, rc)
    depth = rc.depth_data.numpy()[0]
    seg = rc.seg_data.numpy()[0]

    # Camera is at y=-10, both boxes are centered at y=0 with half-extent 1 along y,
    # so the true planar distance from the camera to either box's near face is 9.
    hit = seg[:, 1] == int(mjw.ObjType.GEOM)
    self.assertTrue(np.any(hit))
    _assert_eq(depth[hit], 9.0, "orthographic depth")
    self.assertTrue(np.all(depth[~hit] == 0.0))  # background

  @parameterized.product(backend=_BACKENDS)
  def test_rgb_orthographic_is_correct(self, backend: str):
    """Orthographic RGB should show each box's color in the correct quadrant of the frame."""
    mjm, mjd, m, d = test_data.fixture(xml=self._ORTHOGRAPHIC_SCENE)
    cam_w, cam_h = 64, 64

    rc = mjw.create_render_context(mjm, nworld=1, cam_res=(cam_w, cam_h), render_rgb=[True], render_seg=[True], backend=backend)
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(cam_h, cam_w, 3).astype(np.int16)
    seg = rc.seg_data.numpy()[0].reshape(cam_h, cam_w, 2)

    bottom_left_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "bottom_left_box")
    top_right_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "top_right_box")
    bottom_left_hit = seg[32:, :32, 0] == bottom_left_id
    top_right_hit = seg[:32, 32:, 0] == top_right_id
    self.assertTrue(np.any(bottom_left_hit))
    self.assertTrue(np.any(top_right_hit))

    # bottom_left_box (rgba="1 0 0 1") should read red, and top_right_box
    # (rgba="0 0 1 1") should read blue.
    bottom_left_colors = rgb[32:, :32, :][bottom_left_hit]
    top_right_colors = rgb[:32, 32:, :][top_right_hit]
    self.assertTrue(np.all(bottom_left_colors[:, 0] > bottom_left_colors[:, 2]), "bottom-left box should read red, not blue")
    self.assertTrue(np.all(top_right_colors[:, 2] > top_right_colors[:, 0]), "top-right box should read blue, not red")

  @absltest.skipIf(not _HAS_RENDERER, "MuJoCo rendering requires OpenGL")
  @parameterized.product(backend=_BACKENDS)
  def test_depth_matches_mujoco(self, backend: str):
    """Depth values should match native MuJoCo (planar depth, not Euclidean)."""
    mjm, mjd, m, d = test_data.fixture("primitives.xml", nworld=1, overrides={"vis.quality.offsamples": 0})
    cam_w, cam_h = 32, 32

    # mjwarp depth
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(cam_w, cam_h),
      render_rgb=[False],
      render_depth=[True],
      backend=backend,
    )
    mjw.render(m, d, rc)
    warp_depth = rc.depth_data.numpy()[0]  # flat array for world 0

    # Native MuJoCo depth
    with mujoco.Renderer(mjm, height=cam_h, width=cam_w) as renderer:
      renderer.update_scene(mjd, camera=0)
      renderer.enable_depth_rendering()
      mj_depth = renderer.render().flatten()

    # Compare only pixels that hit geometry (non-zero in both)
    valid = (warp_depth > 0) & (mj_depth > 0)
    np.testing.assert_allclose(
      warp_depth[valid],
      mj_depth[valid],
      atol=1e-2,
      rtol=1e-2,
    )

  # Each scene places the camera at the origin fully enclosed by a geom (a
  # primitive or a convex mesh), with a marker box at +Y (in front of the
  # camera) well outside the enclosure. A correctly backface-culling renderer
  # must drop the far exit-face hit on the enclosure and "see through" to the
  # marker.
  _BACKFACE_CULL_SCENE = """
    <mujoco>
      <visual>
        <map znear="0.001" />
      </visual>{asset}
      <worldbody>
        <camera xyaxes="1 0 0 0 0 1" />
        <geom name="enclosure" {enclosure} />
        <geom name="marker" type="box" size="0.5 0.5 0.5" pos="0 5 0" />
      </worldbody>
    </mujoco>"""

  _MESH_ASSET = """
  <asset>
    <mesh name="tetra" vertex="1 1 1  1 -1 -1  -1 1 -1  -1 -1 1" />
  </asset>"""

  _BACKFACE_CULL_PRIMITIVES = (
    ("sphere", "", 'type="sphere" size="1"'),
    ("ellipsoid", "", 'type="ellipsoid" size="1 1 1"'),
    ("capsule", "", 'type="capsule" size="0.5 0.5"'),
    ("cylinder", "", 'type="cylinder" size="1 1"'),
    ("box", "", 'type="box" size="1 1 1"'),
    ("mesh", _MESH_ASSET, 'type="mesh" mesh="tetra"'),
  )

  @parameterized.named_parameters(
    (f"{case[0]}_{backend}", *case[1:], backend) for case in _BACKFACE_CULL_PRIMITIVES for backend in _BACKENDS
  )
  def test_backface_cull_camera_inside_primitive(self, asset: str, enclosure: str, backend: str):
    """Camera inside a geom must not render that geom's back face."""
    xml = self._BACKFACE_CULL_SCENE.format(asset=asset, enclosure=enclosure)
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=1)

    cam_w, cam_h = 16, 16
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(cam_w, cam_h),
      render_rgb=True,
      render_depth=True,
      render_seg=True,
      backend=backend,
    )
    mjw.render(m, d, rc)

    seg = rc.seg_data.numpy()[0]
    depth = rc.depth_data.numpy()[0]

    geom_mask = seg[..., 1] == int(mjw.ObjType.GEOM)
    hit_ids = seg[..., 0][geom_mask]
    enclosure_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "enclosure")
    marker_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "marker")

    self.assertFalse(
      np.any(hit_ids == enclosure_id),
      "enclosing geom should be backface-culled but appeared in segmentation",
    )

    self.assertTrue(
      np.any(hit_ids == marker_id),
      "camera should see through the enclosing geom to the marker box",
    )

    # Considering the inner surface of the enclosure is culled, the depth of the marker should
    # be ~5.0 i.e. the distance to the box surface.
    marker_depth = depth.reshape(cam_h, cam_w)[seg[..., 0].reshape(cam_h, cam_w) == marker_id]
    if marker_depth.size > 0:
      self.assertGreater(float(np.min(marker_depth)), 1.0)

  @absltest.skipIf(not _HAS_RENDERER, "MuJoCo rendering requires OpenGL")
  @parameterized.named_parameters(
    (f"{case[0]}_{backend}", *case[1:], backend) for case in _BACKFACE_CULL_PRIMITIVES for backend in _BACKENDS
  )
  def test_backface_cull_matches_mujoco(self, asset: str, enclosure: str, backend: str):
    """Backface-cull behavior must match native MuJoCo for every geom type."""
    xml = self._BACKFACE_CULL_SCENE.format(asset=asset, enclosure=enclosure)
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=1, overrides={"vis.quality.offsamples": 0})

    cam_w, cam_h = 16, 16
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(cam_w, cam_h),
      render_seg=[True],
      backend=backend,
    )
    mjw.render(m, d, rc)
    warp_seg = rc.seg_data.numpy()[0].reshape(-1, 2)

    with mujoco.Renderer(mjm, height=cam_h, width=cam_w) as renderer:
      renderer.update_scene(mjd, camera=0)
      renderer.enable_segmentation_rendering()
      mj_seg = renderer.render().reshape(-1, 2)

    np.testing.assert_array_equal(warp_seg, mj_seg)

  @parameterized.named_parameters(
    (f"{case[0]}_{backend}", *case[1:], backend) for case in _BACKFACE_CULL_PRIMITIVES for backend in _BACKENDS
  )
  def test_backface_cull_disabled_keeps_enclosure(self, asset: str, enclosure: str, backend: str):
    """When `enable_backface_culling=False`, the enclosure must reappear."""
    xml = self._BACKFACE_CULL_SCENE.format(asset=asset, enclosure=enclosure)
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=1)

    cam_w, cam_h = 16, 16
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(cam_w, cam_h),
      render_seg=True,
      enable_backface_culling=False,
      backend=backend,
    )
    mjw.render(m, d, rc)

    seg = rc.seg_data.numpy()[0]
    geom_mask = seg[..., 1] == int(mjw.ObjType.GEOM)
    hit_ids = seg[..., 0][geom_mask]

    self.assertTrue(
      np.any(hit_ids == mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "enclosure")),
      "with cull disabled, enclosing geom should appear in segmentation",
    )

  @parameterized.product(backend=_BACKENDS)
  def test_per_world_skybox_textures(self, backend: str):
    """Verifies that different skybox textures can be assigned to different worlds."""
    # Load checkerboard skybox fixture (contains skybox and grid textures)
    mjm, mjd, m, d = test_data.fixture("skybox/checker.xml", nworld=2)

    rc = mjw.create_render_context(
      mjm,
      nworld=2,
      cam_res=(32, 32),
      render_rgb=True,
      render_skybox=True,
      backend=backend,
    )

    # Manually configure world 0 to use the skybox texture,
    # and world 1 to use a different texture (e.g. the checkerboard grid texture)
    tex_ids = np.array([0, 1], dtype=np.int32)
    widths = np.array([mjm.tex_width[0], mjm.tex_width[1]], dtype=np.int32)
    rc.skybox_tex_id = wp.array(tex_ids, dtype=int)
    rc.skybox_face_width = wp.array(widths, dtype=int)

    mjw.render(m, d, rc)

    rgb = rc.rgb_data.numpy()
    rgb_w0 = _unpack_rgb(rgb[0])
    rgb_w1 = _unpack_rgb(rgb[1])

    # Verify that the two worlds rendered different skybox backgrounds
    self.assertFalse(np.array_equal(rgb_w0, rgb_w1))

  @parameterized.product(backend=_BACKENDS)
  def test_mesh_bounds_contain_offcentre_mesh(self, backend: str):
    # Recentred on its centroid the pyramid (height 0.4) spans -0.1 to 0.3, but a
    # half-extent of 0.5 * (pmax - pmin) reaches only 0.2, cutting the apex off.
    # The camera sits on that cut (z = 0.3) looking along the horizon, so rays
    # above the centre row reach the apex only if it is inside the bounds.
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <mesh name="pyramid" vertex="-0.1 -0.1 0  0.1 -0.1 0  0.1 0.1 0  -0.1 0.1 0  0 0 0.4"/>
      </asset>
      <worldbody>
        <light pos="0 -1 2"/>
        <camera pos="0 -0.5 0.3" xyaxes="1 0 0 0 0 1" fovy="30"/>
        <geom type="mesh" mesh="pyramid" rgba="1 0 0 1"/>
      </worldbody>
    </mujoco>
    """
    )
    rc = mjw.create_render_context(mjm, cam_res=(64, 64), render_seg=True, backend=backend)
    mjw.render(m, d, rc)
    seg = rc.seg_data.numpy()[0].reshape(64, 64, 2)[..., 0]

    self.assertGreater(np.count_nonzero(seg[:32] >= 0), 100)

  @parameterized.named_parameters(
    ("box", 'type="box" size="0.2 0.2 0.2"'),
    ("mesh", 'type="mesh" mesh="cube"'),
  )
  def test_coincident_geoms_resolve_to_higher_index(self, geom: str):
    # Two geoms in the same place: MuJoCo's GL depth test (GL_LEQUAL) leaves the
    # last-drawn geom on top, so the higher index must win every pixel, not
    # whichever the BVH reaches first. OptiX resolves ties in any order.
    mjm, _, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <asset>
        <mesh name="cube" vertex="-0.2 -0.2 -0.2  -0.2 -0.2 0.2  -0.2 0.2 -0.2  -0.2 0.2 0.2
                                  0.2 -0.2 -0.2  0.2 -0.2 0.2  0.2 0.2 -0.2  0.2 0.2 0.2"/>
      </asset>
      <worldbody>
        <light pos="0 -1 1"/>
        <camera pos="0 -1.5 0" xyaxes="1 0 0 0 0 1"/>
        <geom {geom} rgba="1 0 0 1"/>
        <geom {geom} rgba="0 1 0 1"/>
      </worldbody>
    </mujoco>
    """
    )
    rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_seg=True)
    mjw.render(m, d, rc)
    seg = rc.seg_data.numpy()[0].reshape(-1, 2)[..., 0]

    self.assertGreater(np.count_nonzero(seg == 1), 0)
    self.assertEqual(np.count_nonzero(seg == 0), 0)

  _RING = """
        <geom type="sphere" size="0.05" pos="0.700 0.000 0" rgba="0.5 0.5 0.9 1"/>
        <geom type="sphere" size="0.05" pos="0.536 0.321 0" rgba="0.5 0.5 0.9 1"/>
        <geom type="sphere" size="0.05" pos="0.122 0.492 0" rgba="0.5 0.5 0.9 1"/>
        <geom type="sphere" size="0.05" pos="-0.350 0.433 0" rgba="0.5 0.5 0.9 1"/>
        <geom type="sphere" size="0.05" pos="-0.658 0.171 0" rgba="0.5 0.5 0.9 1"/>
        <geom type="sphere" size="0.05" pos="-0.658 -0.171 0" rgba="0.5 0.5 0.9 1"/>
        <geom type="sphere" size="0.05" pos="-0.350 -0.433 0" rgba="0.5 0.5 0.9 1"/>
        <geom type="sphere" size="0.05" pos="0.122 -0.492 0" rgba="0.5 0.5 0.9 1"/>
        <geom type="sphere" size="0.05" pos="0.536 -0.321 0" rgba="0.5 0.5 0.9 1"/>"""

  @parameterized.parameters(False, True)
  def test_coincident_geoms_with_roundoff_resolve_to_higher_index(self, extra_geoms: bool):
    # The lower-index box sits nearer by less than the tie tolerance: roundoff
    # must not let it win. The extra geoms reshuffle the BVH traversal order so
    # both visit orders of the pair are exercised.
    mjm, _, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <worldbody>
        <light pos="0 -1 1"/>
        <camera pos="0 -2 0" xyaxes="1 0 0 0 0 1"/>{self._RING if extra_geoms else ""}
        <geom type="box" size="0.2 0.2 0.2" rgba="1 0 0 1"/>
        <geom type="box" pos="0 1e-7 0" size="0.2 0.2 0.2" rgba="0 1 0 1"/>
      </worldbody>
    </mujoco>
    """
    )
    rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_seg=True)
    mjw.render(m, d, rc)
    seg = rc.seg_data.numpy()[0].reshape(-1, 2)[..., 0]
    nbox = mjm.ngeom - 2, mjm.ngeom - 1

    self.assertGreater(np.count_nonzero(seg == nbox[1]), 0)
    self.assertEqual(np.count_nonzero(seg == nbox[0]), 0)

  @parameterized.product(backend=_BACKENDS)
  def test_backface_cull_skips_culled_triangles(self, backend: str):
    # An inside-out tetra: like GL, culling must drop its near faces yet still
    # draw the far face behind them, not drop the whole mesh.
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset><mesh name="tetra" vertex="1 1 1  1 -1 -1  -1 1 -1  -1 -1 1" face="0 2 1  0 1 3  0 3 2  1 2 3"/></asset>
      <worldbody>
        <light pos="0 -3 1"/>
        <camera pos="0 -3 0" xyaxes="1 0 0 0 0 1"/>
        <geom name="tetra" type="mesh" mesh="tetra"/>
        <geom name="marker" type="box" size="0.5 0.5 0.5" pos="0 5 0"/>
      </worldbody>
    </mujoco>
    """
    )
    rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_seg=True, enable_backface_culling=True, backend=backend)
    mjw.render(m, d, rc)
    seg = rc.seg_data.numpy()[0].reshape(-1, 2)[..., 0]

    self.assertGreater(np.count_nonzero(seg == 0), 0)

  @parameterized.product(backend=_BACKENDS)
  def test_backfaces_are_shaded_two_sided(self, backend: str):
    # Camera inside the box: every visible face points away from it. Shading
    # those hits with an unflipped normal leaves the interior at zero diffuse.
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <light pos="0 0 0.5" diffuse="1 1 1"/>
        <camera pos="0 0 0" xyaxes="1 0 0 0 0 1"/>
        <geom type="box" size="1 1 1" rgba="0.8 0.8 0.8 1"/>
      </worldbody>
    </mujoco>
    """
    )
    rc = mjw.create_render_context(
      mjm,
      cam_res=(32, 32),
      render_rgb=True,
      enable_backface_culling=False,
      use_ambient_lighting=False,
      backend=backend,
    )
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()[0])

    self.assertGreater(int(rgb.min()), 0)

  @parameterized.product(backend=_BACKENDS)
  def test_unusable_vertex_normals_fall_back_to_the_face(self, backend: str):
    # A bare-vertex hull has no authored normals: at a cube corner MuJoCo's face
    # contributions cancel and it stores the [0, 0, 1] sentinel. Rejecting those
    # against the face normal must render the hull exactly like the primitive.
    rgb = []
    for geom in ('type="mesh" mesh="cube"', 'type="box" size="0.3 0.3 0.3"'):
      mjm, _, m, d = test_data.fixture(
        xml=f"""
      <mujoco>
        <asset>
          <mesh name="cube" vertex="-0.3 -0.3 -0.3  -0.3 -0.3 0.3  -0.3 0.3 -0.3  -0.3 0.3 0.3
                                    0.3 -0.3 -0.3  0.3 -0.3 0.3  0.3 0.3 -0.3  0.3 0.3 0.3"/>
        </asset>
        <worldbody>
          <light pos="0 -2 1" dir="0 0.9 -0.45" directional="true" diffuse="0.55 0.55 0.55"/>
          <camera pos="0 -3 0" xyaxes="1 0 0 0 0 1" fovy="25"/>
          <geom {geom} euler="20 0 30" rgba="0.8 0.8 0.8 1"/>
        </worldbody>
      </mujoco>
      """
      )
      rc = mjw.create_render_context(mjm, cam_res=(64, 64), render_rgb=True, use_ambient_lighting=False, backend=backend)
      mjw.render(m, d, rc)
      rgb.append(_unpack_rgb(rc.rgb_data.numpy()[0]))

    np.testing.assert_array_equal(rgb[0], rgb[1])

  @parameterized.product(backend=_BACKENDS)
  def test_authored_normals_shade_smoothly_unless_disabled(self, backend: str):
    # On a sphere hull neighbouring faces stay inside the tolerance, so MuJoCo
    # keeps real vertex normals: interpolating them must leave no flat facet,
    # while enable_vertex_normals=False must collapse back to facet levels.
    n, r = 64, 0.3
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0**0.5) * i
    pts = r * np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=-1)
    mjm, _, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <asset><mesh name="sphere" vertex="{" ".join(f"{x:.5f}" for x in pts.ravel())}"/></asset>
      <worldbody>
        <light pos="0 -2 1" dir="0 0.9 -0.45" directional="true" diffuse="0.55 0.55 0.55"/>
        <camera pos="0 -1.6 0" xyaxes="1 0 0 0 0 1" fovy="30"/>
        <geom type="mesh" mesh="sphere" rgba="0.8 0.8 0.8 1"/>
      </worldbody>
    </mujoco>
    """
    )

    values, counts = [], []
    for enable_vertex_normals in (True, False):
      rc = mjw.create_render_context(
        mjm,
        cam_res=(64, 64),
        render_rgb=True,
        render_seg=True,
        use_ambient_lighting=False,
        enable_vertex_normals=enable_vertex_normals,
        backend=backend,
      )
      mjw.render(m, d, rc)
      red = _unpack_rgb(rc.rgb_data.numpy()[0])[..., 0]
      seg = rc.seg_data.numpy()[0].reshape(-1, 2)[..., 0]
      value, count = np.unique(red[seg == 0], return_counts=True)
      values.append(value)
      counts.append(count)

    self.assertGreater(len(values[0]), 120)
    self.assertLess(int(counts[0].max()), 40)
    self.assertGreater(len(values[0]), len(values[1]))
    self.assertGreater(int(counts[1].max()), int(counts[0].max()))

  def test_megakernel_cached_across_renders(self):
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <light pos="0 0 2"/>
        <camera pos="0 -2 0" xyaxes="1 0 0 0 0 1"/>
        <geom type="sphere" size="0.2" rgba="1 0 0 1"/>
      </worldbody>
    </mujoco>
    """
    )
    rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_rgb=True)
    self.assertIsNone(rc._megakernel)
    mjw.render(m, d, rc)
    kernel = rc._megakernel
    self.assertIsNotNone(kernel)
    mjw.render(m, d, rc)
    self.assertIs(rc._megakernel, kernel)

  @parameterized.product(backend=_BACKENDS)
  def test_render_context_freed_without_gc(self, backend: str):
    """RenderContext must be freed by refcounting once dropped (no kernel closure cycle)."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <light pos="0 0 2"/>
          <camera pos="0 -2 0" xyaxes="1 0 0 0 0 1"/>
          <geom size="0.2" rgba="1 0 0 1"/>
        </worldbody>
      </mujoco>
      """
    )
    gc.collect()
    self.addCleanup(gc.enable)
    gc.disable()
    rc = mjw.create_render_context(mjm, cam_res=(32, 32), render_rgb=True, backend=backend)
    ref = weakref.ref(rc)
    optix_ref = weakref.ref(rc.optix) if rc.optix is not None else None
    mjw.render(m, d, rc)
    del rc
    self.assertIsNone(ref())
    if optix_ref is not None:
      self.assertIsNone(optix_ref())

  @parameterized.product(backend=_BACKENDS, fraction=(0.0, 0.3, 1.0))
  def test_shadow_light_fraction_scales_shadowed_light(self, fraction: float, backend: str):
    # How much of a light survives its own shadow: 0 renders the shadowed floor
    # black, 1 erases the shadow, and mid-fractions sit strictly between.
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <visual><headlight active="0"/></visual>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1" directional="true" diffuse="1 1 1" castshadow="true"/>
        <camera pos="0 -1.2 1.2" xyaxes="1 0 0 0 0.7 0.7" fovy="60"/>
        <geom type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>
        <geom type="box" pos="0 0 0.5" size="0.25 0.25 0.02" rgba="0.2 0.2 0.9 1"/>
      </worldbody>
    </mujoco>
    """
    )
    rc = mjw.create_render_context(
      mjm,
      cam_res=(64, 64),
      render_rgb=True,
      render_seg=True,
      use_shadows=True,
      use_ambient_lighting=False,
      enable_specular=False,
      shadow_light_fraction=fraction,
      backend=backend,
    )
    mjw.render(m, d, rc)
    red = _unpack_rgb(rc.rgb_data.numpy()[0])[..., 0]
    seg = rc.seg_data.numpy()[0].reshape(-1, 2)[..., 0]
    floor = red[seg == 0]

    if fraction == 0.0:
      self.assertEqual(int(floor.min()), 0)
      self.assertGreater(int(floor.max()), 0)
    elif fraction == 1.0:
      self.assertEqual(int(floor.min()), int(floor.max()))
    else:
      self.assertGreater(int(floor.min()), 0)
      self.assertLess(int(floor.min()), int(floor.max()))

  @parameterized.product(backend=_BACKENDS)
  def test_supersampling_antialiases_edges(self, backend: str):
    # At one sample a slanted silhouette is binary: geom or background, nothing
    # between. More samples must add blends without moving those two levels.
    xml = """
    <mujoco>
      <worldbody>
        <light pos="0 -2 2" dir="0 1 -1" directional="true" diffuse="1 1 1"/>
        <camera pos="0 -2 0" xyaxes="1 0 0 0 0 1" fovy="30"/>
        <geom type="box" size="0.3 0.3 0.3" euler="0 22 0" rgba="0.9 0.9 0.9 1"/>
      </worldbody>
    </mujoco>
    """
    blended = []
    for samples in (1, 2, 3):
      mjm, _, m, d = test_data.fixture(xml=xml)
      rc = mjw.create_render_context(mjm, cam_res=(64, 64), render_rgb=True, samples_per_pixel=samples, backend=backend)
      mjw.render(m, d, rc)
      red = _unpack_rgb(rc.rgb_data.numpy()[0])[..., 0].astype(int)
      value, count = np.unique(red, return_counts=True)
      flat = value[count > 40]
      blended.append(int(np.count_nonzero((red > flat.min() + 2) & (red < flat.max() - 2))))
      self.assertEqual(flat.tolist(), [0, 255])

    self.assertEqual(blended[0], 0)
    self.assertGreater(blended[1], 50)
    self.assertGreater(blended[2], blended[1])

  @parameterized.product(backend=_BACKENDS)
  def test_supersampling_preserves_segmentation_and_depth(self, backend: str):
    # Depth and seg come from a single sample: extra samples must not dilate the
    # segmentation silhouette or disturb the background depth.
    coverage = []
    for samples in (1, 2):
      mjm, _, m, d = test_data.fixture(
        xml="""
      <mujoco>
        <worldbody>
          <light pos="0 -2 2" dir="0 1 -1" directional="true"/>
          <camera pos="0 -2 0" xyaxes="1 0 0 0 0 1" fovy="30"/>
          <geom type="box" size="0.3 0.3 0.3" euler="0 22 0" rgba="0.9 0.9 0.9 1"/>
        </worldbody>
      </mujoco>
      """
      )
      rc = mjw.create_render_context(
        mjm,
        cam_res=(64, 64),
        render_rgb=True,
        render_depth=True,
        render_seg=True,
        samples_per_pixel=samples,
        backend=backend,
      )
      mjw.render(m, d, rc)
      hits = rc.seg_data.numpy()[0][:, 0] >= 0
      coverage.append(int(np.count_nonzero(hits)))
      self.assertTrue(np.all(rc.depth_data.numpy()[0][~hits] == 0.0))

    self.assertLess(abs(coverage[1] - coverage[0]), 10)

  def test_optix_backend_falls_back_without_warp_optix(self):
    mjm, _, _, _ = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <camera pos="0 -1 0" xyaxes="1 0 0 0 0 1"/>
        <geom type="sphere" size="0.1"/>
      </worldbody>
    </mujoco>
    """
    )
    # Fake a missing warp-optix install.
    with mock.patch.object(render_optix, "get_wo", return_value=None):
      with self.assertWarnsRegex(UserWarning, "warp-optix is not installed"):
        rc = mjw.create_render_context(mjm, backend="optix")
    self.assertEqual(rc.backend, "warp")

  @absltest.skipIf(warp_optix is None, "warp-optix is not installed")
  def test_optix_backend_falls_back_on_unsupported_device(self):
    mjm, _, _, _ = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <camera pos="0 -1 0" xyaxes="1 0 0 0 0 1"/>
        <geom type="sphere" size="0.1"/>
      </worldbody>
    </mujoco>
    """
    )
    # Fake a device without OptiX support.
    with mock.patch.object(warp_optix, "get_context", side_effect=RuntimeError("no OptiX")):
      with self.assertWarnsRegex(UserWarning, "OptiX is not supported on device"):
        rc = mjw.create_render_context(mjm, backend="optix")
    self.assertEqual(rc.backend, "warp")

  @parameterized.product(nworld=(1, 2), override_center=(False, True))
  @absltest.skipIf("optix" not in _BACKENDS, "warp-optix is not installed")
  def test_optix_off_origin_scene(self, nworld: int, override_center: bool):
    """OptiX renders and ray-casts scenes centered far from the origin."""
    center_attr = 'center="0 0 0" ' if override_center else ""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag contact="disable"/>
        </option>
        <statistic {center_attr}extent="1"/>
        <visual>
          <headlight active="0"/>
        </visual>
        <asset>
          <mesh name="tet" vertex="0 0 0 0.4 0 0 0 0.4 0 0 0 0.4"/>
          <hfield name="hf" nrow="2" ncol="2" elevation="0 1 1 0" size="0.3 0.3 0.1 0.1"/>
        </asset>
        <worldbody>
          <light pos="50 0 3" directional="true" diffuse="1 1 1"/>
          <camera pos="50.1 -2.5 0.6" xyaxes="1 0 0 0 0.25 1"/>
          <geom name="floor" type="plane" pos="50 0 -0.5" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>
          <geom name="hf" type="hfield" hfield="hf" pos="49.5 0 -0.3" rgba="0 0 1 1"/>
          <body pos="50 0 0">
            <freejoint/>
            <geom name="ball" size="0.25" rgba="1 0 0 1"/>
            <geom name="tet" type="mesh" mesh="tet" pos="0.35 0 -0.1" rgba="0 1 0 1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if not override_center:
      self.assertGreater(float(mjm.stat.center[0]), 40.0)

    kwargs = dict(nworld=nworld, cam_res=(32, 32), render_rgb=True, render_depth=True, render_seg=True, use_shadows=True)
    rc = mjw.create_render_context(mjm, backend="optix", **kwargs)
    self.assertEqual(rc.backend, "optix")
    rc_warp = mjw.create_render_context(mjm, **kwargs)

    # Render directly after create_render_context to check initial cell placement.
    outputs = []
    for ctx in (rc_warp, rc):
      ctx.rgb_data.fill_(wp.uint32(0xDEADBEEF))
      ctx.depth_data.fill_(wp.inf)
      ctx.seg_data.fill_(wp.vec2i(-99, -99))
      mjw.render(m, d, ctx)
      outputs.append((_unpack_rgb(ctx.rgb_data.numpy()), ctx.depth_data.numpy().copy(), ctx.seg_data.numpy().copy()))
    (rgb_warp, depth_warp, seg_warp), (rgb, depth, seg) = outputs

    hf_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "hf")
    ball_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    tet_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "tet")
    for gid in (hf_id, ball_id, tet_id):
      self.assertGreater(np.count_nonzero(seg[..., 0] == gid), 0)
    np.testing.assert_array_equal(seg, seg_warp)
    np.testing.assert_allclose(depth, depth_warp, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(rgb.astype(int), rgb_warp.astype(int), atol=1)

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] += 0.2
      d.qpos.assign(qpos)
      mjw.kinematics(m, d)
      for ctx in (rc_warp, rc):
        mjw.refit_bvh(m, d, ctx)
        ctx.seg_data.fill_(wp.vec2i(-99, -99))
        ctx.depth_data.fill_(wp.inf)
        mjw.render(m, d, ctx)
      seg_after = rc.seg_data.numpy()
      np.testing.assert_array_equal(seg_after, rc_warp.seg_data.numpy())
      np.testing.assert_allclose(rc.depth_data.numpy(), rc_warp.depth_data.numpy(), rtol=1e-4, atol=1e-4)
      self.assertFalse(np.array_equal(seg_after[0], seg_after[1]))

    # Check rays() hits the off-origin sphere, mesh, and heightfield identically to Warp BVH.
    pnt = wp.array(np.tile([[[50.0, -2.5, 0.0], [50.45, -2.5, 0.0], [49.4, 0.05, 1.0]]], (nworld, 1, 1)), dtype=wp.vec3)
    vec = wp.array(np.tile([[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]], (nworld, 1, 1)), dtype=wp.vec3)
    ray_outputs = []
    for ctx in (rc_warp, rc):
      dist = wp.full((nworld, 3), wp.inf, dtype=float)
      geomid = wp.full((nworld, 3), -99, dtype=int)
      normal = wp.full((nworld, 3), wp.vec3(wp.inf), dtype=wp.vec3)
      mjw.rays(m, d, pnt, vec, vec6(-1, -1, -1, -1, -1, -1), True, wp.full(3, -1, dtype=int), dist, geomid, normal, rc=ctx)
      ray_outputs.append((dist.numpy(), geomid.numpy(), normal.numpy()))
    (dist_warp, geomid_warp, normal_warp), (dist, geomid, normal) = ray_outputs
    np.testing.assert_array_equal(geomid[0], [ball_id, tet_id, hf_id])
    np.testing.assert_array_equal(geomid, geomid_warp)
    np.testing.assert_allclose(dist, dist_warp, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(normal, normal_warp, rtol=1e-3, atol=1e-3)

    if nworld == 2 and not override_center:
      self.assertEqual(float(rc.optix.cell_extent.numpy()[0]), rc.optix.extent)

  @parameterized.parameters((1, 50.0), (8, 0.0), (8, 50.0))
  @absltest.skipIf("optix" not in _BACKENDS, "warp-optix is not installed")
  def test_optix_dynamic_world_isolation(self, nworld: int, origin_x: float):
    """Dynamic geoms moving past 2 * extent stay visible in their own world without bleeding."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag contact="disable"/>
        </option>
        <statistic extent="1"/>
        <visual>
          <headlight active="0"/>
        </visual>
        <asset>
          <mesh name="cube"
                vertex="-0.15 -0.15 -0.15  0.15 -0.15 -0.15  0.15 0.15 -0.15  -0.15 0.15 -0.15
                        -0.15 -0.15  0.15  0.15 -0.15  0.15  0.15 0.15  0.15  -0.15 0.15  0.15"/>
        </asset>
        <worldbody>
          <light pos="{origin_x} 0 3" directional="true" diffuse="1 1 1"/>
          <camera name="home" pos="{origin_x} -2.5 0.3" xyaxes="1 0 0 0 0.15 1"/>
          <geom name="floor" type="plane" pos="{origin_x} 0 -0.5" size="30 30 0.1" rgba="0.8 0.8 0.8 1"/>
          <body name="mover" pos="{origin_x} 0 0">
            <freejoint/>
            <camera name="follow" pos="0.12 -2.5 0" xyaxes="1 0 0 0 0 1"/>
            <geom name="ball" size="0.3" rgba="1 0 0 1"/>
            <geom name="cube" type="mesh" mesh="cube" pos="0.5 0 0" rgba="0 1 0 1"/>
            <geom name="cap" type="capsule" pos="-0.45 0 0" size="0.08 0.15" rgba="0 0 1 1"/>
            <geom name="cyl" type="cylinder" pos="0 0.6 0" size="0.08 0.12" rgba="1 1 0 1"/>
            <geom name="ell" type="ellipsoid" pos="-0.45 0.6 0" size="0.12 0.08 0.06" rgba="0 1 1 1"/>
            <geom name="box" type="box" pos="0.5 0.6 0" size="0.08 0.08 0.08" rgba="1 0 1 1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    cam_w, cam_h = 32, 32
    kwargs = dict(
      nworld=nworld,
      cam_res=[(cam_w, cam_h), (cam_w, cam_h)],
      render_rgb=True,
      render_depth=True,
      render_seg=True,
      use_shadows=True,
    )
    rc = mjw.create_render_context(mjm, backend="optix", **kwargs)
    self.assertEqual(rc.backend, "optix")
    rc_warp = mjw.create_render_context(mjm, **kwargs)

    # Shift by one full initial grid spacing (3 * extent > 2 * extent) into neighbor cells.
    shift = 3.0 * rc.optix.extent
    qpos0 = d.qpos.numpy().copy()
    qpos = qpos0.copy()
    qpos[0, :3] += [shift, -0.8, 0.0]
    if nworld == 8:
      qpos[2, :3] += [0.0, -shift, 0.0]
      qpos[4, :3] += [0.0, 0.0, -shift + 1.0]
      qpos[7, :3] += [-shift, -shift, -shift]
    d.qpos.assign(qpos)
    mjw.kinematics(m, d)
    mjw.camlight(m, d)

    outputs = []
    for ctx in (rc_warp, rc):
      mjw.refit_bvh(m, d, ctx)
      ctx.rgb_data.fill_(wp.uint32(0xDEADBEEF))
      ctx.depth_data.fill_(wp.inf)
      ctx.seg_data.fill_(wp.vec2i(-99, -99))
      mjw.render(m, d, ctx)
      outputs.append((_unpack_rgb(ctx.rgb_data.numpy()), ctx.depth_data.numpy().copy(), ctx.seg_data.numpy().copy()))
    (rgb_warp, depth_warp, seg_warp), (rgb, depth, seg) = outputs

    ball_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    cube_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    floor_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    seg_cams = seg.reshape(nworld, 2, cam_h * cam_w, 2)[..., 0]

    # World 0's home camera sees no foreign mover, while its follow camera sees its own mover.
    self.assertTrue(np.all(np.isin(seg_cams[0, 0], (-1, floor_id))))
    self.assertGreater(np.count_nonzero(seg_cams[0, 1] == ball_id), 0)
    self.assertGreater(np.count_nonzero(seg_cams[0, 1] == cube_id), 0)
    if nworld == 8:
      self.assertGreater(np.count_nonzero(seg_cams[1, 0] == ball_id), 0)
      self.assertFalse(np.array_equal(seg_cams[0, 0], seg_cams[1, 0]))
    np.testing.assert_array_equal(seg, seg_warp)
    np.testing.assert_allclose(depth, depth_warp, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(rgb.astype(int), rgb_warp.astype(int), atol=1)

    # Check rays() across both the home position and world 0's shifted position.
    pnt = wp.array(
      np.tile(
        [[[origin_x, -2.5, 0.0], [origin_x + shift, -2.5, 0.0], [origin_x + shift + 0.5, -2.5, 0.0]]],
        (nworld, 1, 1),
      ),
      dtype=wp.vec3,
    )
    vec = wp.array(np.tile([[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]], (nworld, 1, 1)), dtype=wp.vec3)
    ray_outputs = []
    for ctx in (rc_warp, rc):
      dist = wp.full((nworld, 3), wp.inf, dtype=float)
      geomid = wp.full((nworld, 3), -99, dtype=int)
      normal = wp.full((nworld, 3), wp.vec3(wp.inf), dtype=wp.vec3)
      mjw.rays(m, d, pnt, vec, vec6(-1, -1, -1, -1, -1, -1), True, wp.full(3, -1, dtype=int), dist, geomid, normal, rc=ctx)
      ray_outputs.append((dist.numpy(), geomid.numpy(), normal.numpy()))
    (dist_warp, geomid_warp, normal_warp), (dist, geomid, normal) = ray_outputs
    np.testing.assert_array_equal(geomid[0], [-1, ball_id, cube_id])
    np.testing.assert_array_equal(geomid, geomid_warp)
    np.testing.assert_allclose(dist, dist_warp, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(normal, normal_warp, rtol=1e-3, atol=1e-3)

    # Returning all worlds to qpos0 shrinks the cell extent back to the base extent.
    if nworld == 8:
      d.qpos.assign(qpos0)
      mjw.kinematics(m, d)
      mjw.camlight(m, d)
      for ctx in (rc_warp, rc):
        mjw.refit_bvh(m, d, ctx)
        ctx.seg_data.fill_(wp.vec2i(-99, -99))
        mjw.render(m, d, ctx)
      self.assertEqual(float(rc.optix.cell_extent.numpy()[0]), rc.optix.extent)
      np.testing.assert_array_equal(rc.seg_data.numpy(), rc_warp.seg_data.numpy())

      # Fully transparent geoms are invisible and must not expand the shared cell extent.
      geom_rgba = m.geom_rgba.numpy()
      geom_rgba[:, floor_id + 1 :, 3] = 0.0
      m.geom_rgba.assign(geom_rgba)
      d.qpos.assign(qpos)
      mjw.kinematics(m, d)
      mjw.refit_bvh(m, d, rc)
      self.assertEqual(float(rc.optix.cell_extent.numpy()[0]), rc.optix.extent)

  @absltest.skipIf("optix" not in _BACKENDS, "warp-optix is not installed")
  def test_optix_flex_off_origin_and_drift(self):
    """OptiX centers flexes on stat.center and isolates flexes drifting past 2 * extent."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag contact="disable"/>
        </option>
        <statistic extent="1"/>
        <worldbody>
          <camera name="home" pos="50 0 2"/>
          <camera name="shifted" pos="62 0 2"/>
          <flexcomp name="cloth" count="3 3 1" spacing="0.2 0.2 0.2" pos="50 0 0.5" rgba="0 1 0 1"/>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
    )
    cam_w, cam_h = 32, 32
    kwargs = dict(nworld=2, cam_res=[(cam_w, cam_h), (cam_w, cam_h)], render_rgb=False, render_depth=True, render_seg=True)
    rc = mjw.create_render_context(mjm, backend="optix", **kwargs)
    self.assertEqual(rc.backend, "optix")
    rc_warp = mjw.create_render_context(mjm, **kwargs)

    # Shift world 0's cloth by 3 * extent (12) and slightly up, above world 1's old cell.
    self.assertEqual(float(rc.optix.cell_extent.numpy()[0]), rc.optix.extent)
    shift = 3.0 * rc.optix.extent
    self.assertEqual(shift, 12.0)
    flexvert_xpos = d.flexvert_xpos.numpy()
    flexvert_xpos[0] += [shift, 0.0, 0.2]
    d.flexvert_xpos.assign(flexvert_xpos)

    outputs = []
    for ctx in (rc_warp, rc):
      mjw.refit_bvh(m, d, ctx)
      ctx.depth_data.fill_(wp.inf)
      ctx.seg_data.fill_(wp.vec2i(-99, -99))
      mjw.render(m, d, ctx)
      outputs.append((ctx.depth_data.numpy().copy(), ctx.seg_data.numpy().copy()))
    (depth_warp, seg_warp), (depth, seg) = outputs

    seg_cams = seg.reshape(2, 2, cam_h * cam_w, 2)[..., 1]
    self.assertEqual(np.count_nonzero(seg_cams[0, 0] == int(mjw.ObjType.FLEX)), 0)
    self.assertGreater(np.count_nonzero(seg_cams[0, 1] == int(mjw.ObjType.FLEX)), 0)
    self.assertGreater(np.count_nonzero(seg_cams[1, 0] == int(mjw.ObjType.FLEX)), 0)
    self.assertEqual(np.count_nonzero(seg_cams[1, 1] == int(mjw.ObjType.FLEX)), 0)
    np.testing.assert_array_equal(seg, seg_warp)
    np.testing.assert_allclose(depth, depth_warp, rtol=1e-4, atol=1e-4)

  @absltest.skipIf("optix" not in _BACKENDS, "warp-optix is not installed")
  def test_optix_nonfinite_and_overflow_extent_ignored(self):
    """Partial-NaN and float32-overflowing poses, sizes, and flex vertices do not expand or corrupt cells."""
    # nworld=9 uses an odd grid (3x3x3) so center-plane worlds have zero grid offset (0.0 * inf -> NaN if extent overflows).
    nworld = 9
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag contact="disable"/>
        </option>
        <statistic extent="1"/>
        <worldbody>
          <camera pos="0 0 3"/>
          <geom name="ball" size="0.25" pos="-0.5 0 0" rgba="1 0 0 1"/>
          <geom name="ell" type="ellipsoid" size="0.25 0.15 0.1" pos="0.5 0 0" rgba="0 0 1 1"/>
          <flexcomp name="cloth" count="3 3 1" spacing="0.2 0.2 0.2" pos="0 0 0.5" rgba="0 1 0 1"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      batch_sizes={"geom_size": nworld},
    )
    rc = mjw.create_render_context(
      mjm, nworld=nworld, cam_res=(16, 16), render_rgb=False, render_depth=True, render_seg=True, backend="optix"
    )
    self.assertEqual(rc.backend, "optix")
    self.assertEqual(rc.optix.grid, 3)

    ball_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    ell_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "ell")
    geom_xpos0 = d.geom_xpos.numpy().copy()
    geom_size0 = m.geom_size.numpy().copy()
    flexvert_xpos0 = d.flexvert_xpos.numpy().copy()
    center_world = 4  # (1, 1, 1) in the 3x3x3 grid

    # Partial NaN in geom pose must not slip past fmax and expand cell_extent.
    geom_xpos = geom_xpos0.copy()
    geom_xpos[0, ball_id] = [1e6, np.nan, 0.0]
    d.geom_xpos.assign(geom_xpos)
    mjw.refit_bvh(m, d, rc)
    self.assertEqual(float(rc.optix.cell_extent.numpy()[0]), rc.optix.extent)
    d.geom_xpos.assign(geom_xpos0)

    # Partial NaN in ellipsoid size must not slip past fmax and expand cell_extent.
    geom_size = geom_size0.copy()
    geom_size[0, ell_id] = [1e6, np.nan, 0.1]
    m.geom_size.assign(geom_size)
    mjw.refit_bvh(m, d, rc)
    self.assertEqual(float(rc.optix.cell_extent.numpy()[0]), rc.optix.extent)
    m.geom_size.assign(geom_size0)

    # Finite geom pose above FLT_MAX / (3 * grid) must not overflow 3 * cell_extent or corrupt center-plane worlds.
    geom_xpos = geom_xpos0.copy()
    geom_xpos[0, ball_id] = [2e38, 0.0, 0.0]
    d.geom_xpos.assign(geom_xpos)
    mjw.refit_bvh(m, d, rc)
    self.assertEqual(float(rc.optix.cell_extent.numpy()[0]), rc.optix.extent)
    rc.depth_data.fill_(wp.inf)
    rc.seg_data.fill_(wp.vec2i(-99, -99))
    mjw.render(m, d, rc)
    center_seg = rc.seg_data.numpy()[center_world]
    center_depth = rc.depth_data.numpy()[center_world]
    self.assertTrue(np.all(np.isfinite(center_depth)))
    self.assertGreater(np.count_nonzero(center_seg[..., 0] == ball_id), 0)
    self.assertGreater(np.count_nonzero(center_seg[..., 0] == ell_id), 0)
    d.geom_xpos.assign(geom_xpos0)

    # Partial NaN and overflowing finite flex vertices must not expand cell_extent.
    for bad_vert in ([1e6, np.nan, 0.0], [2e38, 0.0, 0.0]):
      flexvert_xpos = flexvert_xpos0.copy()
      flexvert_xpos[0, 0] = bad_vert
      d.flexvert_xpos.assign(flexvert_xpos)
      mjw.refit_bvh(m, d, rc)
      self.assertEqual(float(rc.optix.cell_extent.numpy()[0]), rc.optix.extent)
    d.flexvert_xpos.assign(flexvert_xpos0)
    mjw.refit_bvh(m, d, rc)
    rc.depth_data.fill_(wp.inf)
    rc.seg_data.fill_(wp.vec2i(-99, -99))
    mjw.render(m, d, rc)
    center_seg = rc.seg_data.numpy()[center_world]
    center_depth = rc.depth_data.numpy()[center_world]
    self.assertTrue(np.all(np.isfinite(center_depth)))
    self.assertGreater(np.count_nonzero(center_seg[..., 1] == int(mjw.ObjType.FLEX)), 0)

  @parameterized.product(backend=_BACKENDS)
  def test_supersampling_validation(self, backend: str):
    mjm, _, _, _ = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <camera pos="0 -1 0" xyaxes="1 0 0 0 0 1"/>
        <geom type="sphere" size="0.1"/>
      </worldbody>
    </mujoco>
    """
    )
    with self.assertRaisesRegex(ValueError, "at least 1"):
      mjw.create_render_context(mjm, samples_per_pixel=0, backend=backend)

    with self.assertRaisesRegex(ValueError, "render_rgb"):
      mjw.create_render_context(mjm, samples_per_pixel=2, render_rgb=False, backend=backend)

  @parameterized.product(orthographic=(False, True), backend=_BACKENDS)
  def test_supersampling_dynamic_rays_matches_precomputed(self, orthographic: bool, backend: str):
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <light pos="0 -2 2" dir="0 1 -1" directional="true"/>
          <camera pos="0 -2 0" xyaxes="1 0 0 0 0 1" projection="{"orthographic" if orthographic else "perspective"}" fovy="{1.5 if orthographic else 30}"/>
          <geom type="box" size="0.3 0.3 0.3" euler="0 22 0" rgba="0.9 0.9 0.9 1"/>
        </worldbody>
      </mujoco>
      """
    )
    outputs = []
    for use_precomputed_rays in (True, False):
      rc = mjw.create_render_context(
        mjm,
        cam_res=(32, 32),
        render_rgb=True,
        render_depth=True,
        render_seg=True,
        samples_per_pixel=2,
        use_precomputed_rays=use_precomputed_rays,
        backend=backend,
      )
      rc.rgb_data.fill_(wp.uint32(0xDEADBEEF))
      rc.depth_data.fill_(wp.inf)
      rc.seg_data.fill_(wp.vec2i(-99, -99))
      mjw.render(m, d, rc)
      outputs.append((rc.rgb_data.numpy().copy(), rc.depth_data.numpy().copy(), rc.seg_data.numpy().copy()))

    rgb_pre = _unpack_rgb(outputs[0][0]).astype(int)
    rgb_dyn = _unpack_rgb(outputs[1][0]).astype(int)
    np.testing.assert_allclose(rgb_pre, rgb_dyn, atol=1)
    same_hit = outputs[0][2][..., 0] == outputs[1][2][..., 0]
    self.assertGreaterEqual(float(np.mean(same_hit)), 0.995)
    np.testing.assert_allclose(outputs[0][1][same_hit], outputs[1][1][same_hit], atol=1e-5)

  @parameterized.product(backend=_BACKENDS)
  def test_supersampling_multi_camera_mixed_outputs(self, backend: str):
    # RGB buffer spans only the RGB camera pixels; a depth-only camera must not widen it.
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <camera pos="0 -2 0" xyaxes="1 0 0 0 0 1" fovy="30"/>
        <camera pos="0 0 2" xyaxes="1 0 0 0 1 0" fovy="30"/>
        <geom type="box" size="0.2 0.2 0.2" rgba="1 0 0 1"/>
      </worldbody>
    </mujoco>
    """
    )
    rc = mjw.create_render_context(
      mjm,
      cam_res=[(32, 32), (32, 32)],
      render_rgb=[True, False],
      render_depth=[False, True],
      samples_per_pixel=2,
      backend=backend,
    )
    mjw.render(m, d, rc)

    self.assertEqual(rc.rgb_data.shape, (1, 32 * 32))
    self.assertGreater(np.count_nonzero(rc.rgb_data.numpy()[0]), 0)
    self.assertGreater(np.count_nonzero(rc.depth_data.numpy()[0]), 0)

  @parameterized.product(backend=_BACKENDS)
  def test_supersampling_batched_worlds(self, backend: str):
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <light pos="0 -2 2" dir="0 1 -1" directional="true"/>
        <camera pos="0 -2 0" xyaxes="1 0 0 0 0 1" fovy="30"/>
        <geom type="box" size="0.3 0.3 0.3" euler="0 22 0" rgba="0.9 0.9 0.9 1"/>
      </worldbody>
    </mujoco>
    """,
      nworld=4,
    )
    rc = mjw.create_render_context(mjm, nworld=4, cam_res=(32, 32), render_rgb=True, samples_per_pixel=2, backend=backend)
    mjw.render(m, d, rc)

    for world in range(4):
      red = _unpack_rgb(rc.rgb_data.numpy()[world])[..., 0]
      self.assertGreater(len(np.unique(red)), 2)

  @absltest.skipIf(not _HAS_RENDERER, "MuJoCo rendering requires OpenGL")
  @parameterized.named_parameters(
    (f"{case[0]}_{backend}", *case[1:], backend)
    for case in (
      ("box", "box", "0.4 0.4 0.4"),
      ("sphere", "sphere", "0.4"),
      ("cylinder", "cylinder", "0.3 0.4"),
      ("capsule", "capsule", "0.25 0.3"),
      ("ellipsoid", "ellipsoid", "0.4 0.3 0.2"),
    )
    for backend in _BACKENDS
  )
  def test_render_primitive_canonical_textures_match_mujoco(self, geom_type: str, geom_size: str, backend: str):
    """Primitive shapes textured with checker pattern must match native MuJoCo."""
    cam_w, cam_h = 48, 48
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <asset>
        <texture name="checker" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 0 1" width="64" height="64"/>
        <material name="mat" texture="checker" texrepeat="2 2" texuniform="false"/>
      </asset>
      <worldbody>
        <camera pos="0 -2.5 0" xyaxes="1 0 0 0 0 1" fovy="45"/>
        <geom type="{geom_type}" size="{geom_size}" material="mat"/>
      </worldbody>
    </mujoco>
    """,
      nworld=1,
      overrides={"vis.quality.offsamples": 0},
    )

    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(cam_w, cam_h),
      render_rgb=True,
      use_textures=True,
      enable_specular=False,
      backend=backend,
    )
    mjw.render(m, d, rc)
    warp_rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(cam_h, cam_w, 3)

    with mujoco.Renderer(mjm, height=cam_h, width=cam_w) as renderer:
      renderer.update_scene(mjd, camera=0)
      mj_rgb = renderer.render()

    # Verify both red and blue from the checkerboard appear on the shape
    self.assertGreater(np.count_nonzero(warp_rgb[..., 0] > 100), 20, "Should contain red checker tiles")
    self.assertGreater(np.count_nonzero(warp_rgb[..., 2] > 100), 20, "Should contain blue checker tiles")

    # Segment foreground object
    geom_mask = (mj_rgb.sum(axis=-1) > 0) & (warp_rgb.sum(axis=-1) > 0)
    self.assertGreater(np.count_nonzero(geom_mask), 50)

    # Dominant channel correlation between MuJoCo and Warp (red vs blue tiles)
    mj_dom = mj_rgb[geom_mask, 0] > mj_rgb[geom_mask, 2]
    warp_dom = warp_rgb[geom_mask, 0] > warp_rgb[geom_mask, 2]
    agreement = float(np.mean(mj_dom == warp_dom))
    self.assertGreater(agreement, 0.85, f"Checker pattern agreement {agreement:.3f} below threshold for {geom_type}")

  @absltest.skipIf(not _HAS_RENDERER, "MuJoCo rendering requires OpenGL")
  @parameterized.named_parameters(
    (f"{case[0]}_{backend}", *case[1:], backend)
    for case in (
      ("finite", "2 2 0.1"),
      ("infinite", "0 0 0.1"),
      ("mixed", "2 0 0.1"),
    )
    for backend in _BACKENDS
  )
  def test_plane_checkerboard_parity(self, size: str, backend: str):
    """Finite, infinite, and mixed planes textured with checkerboard match MuJoCo."""
    cam_w, cam_h = 32, 32
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <asset>
        <texture name="checker" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 0 1" width="64" height="64"/>
        <material name="mat" texture="checker" texrepeat="2 2" texuniform="false"/>
      </asset>
      <worldbody>
        <camera name="cam" pos="0 0 5" xyaxes="1 0 0 0 1 0" fovy="45"/>
        <geom name="plane" type="plane" size="{size}" pos="0 0 0" material="mat"/>
      </worldbody>
    </mujoco>
    """,
      nworld=1,
      overrides={"vis.quality.offsamples": 0},
    )
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(cam_w, cam_h),
      render_rgb=True,
      use_textures=True,
      enable_specular=False,
      backend=backend,
    )
    mjw.render(m, d, rc)
    warp_rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(cam_h, cam_w, 3)

    with mujoco.Renderer(mjm, height=cam_h, width=cam_w) as renderer:
      renderer.update_scene(mjd, camera=0)
      mj_rgb = renderer.render()

    geom_mask = (mj_rgb.sum(axis=-1) > 0) & (warp_rgb.sum(axis=-1) > 0)
    mj_dom = mj_rgb[geom_mask, 0] > mj_rgb[geom_mask, 2]
    warp_dom = warp_rgb[geom_mask, 0] > warp_rgb[geom_mask, 2]
    agreement = float(np.mean(mj_dom == warp_dom))
    self.assertGreater(agreement, 0.90, f"Plane ({size}) checkerboard agreement {agreement:.3f} below 0.90")

  @parameterized.product(backend=_BACKENDS)
  def test_mat_texuniform_spatial_scaling(self, backend: str):
    """texuniform=True causes texture repeats to scale with object physical size."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <texture name="checker" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 1 0" width="32" height="32"/>
        <material name="mat_u" texture="checker" texrepeat="2 2" texuniform="true"/>
        <material name="mat_nu" texture="checker" texrepeat="2 2" texuniform="false"/>
      </asset>
      <worldbody>
        <camera pos="0 -5 0" xyaxes="1 0 0 0 0 1" fovy="45"/>
        <geom name="box_small" type="box" size="0.5 0.5 0.5" pos="-1 0 0" material="mat_u"/>
        <geom name="box_large" type="box" size="1.0 1.0 1.0" pos="1 0 0" material="mat_u"/>
      </worldbody>
    </mujoco>
    """,
      nworld=1,
    )
    self.assertTrue(m.mat_texuniform.numpy()[0, 0], "mat_u should have texuniform=True")
    self.assertFalse(m.mat_texuniform.numpy()[0, 1], "mat_nu should have texuniform=False")

    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(64, 64),
      render_rgb=True,
      use_textures=True,
      enable_specular=False,
      backend=backend,
    )
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(64, 64, 3)
    # Assert both boxes are hit and have textured channels
    self.assertGreater(np.count_nonzero(rgb[..., 0] > 100), 50)
    self.assertGreater(np.count_nonzero(rgb[..., 1] > 100), 50)

  @parameterized.product(backend=_BACKENDS)
  def test_ellipsoid_anisotropic_texuniform(self, backend: str):
    """Ellipsoid with anisotropic radii scales S by size[0] and T by size[1]."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <texture name="checker" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 0 1" width="32" height="32"/>
        <material name="mat_u" texture="checker" texuniform="true"/>
      </asset>
      <worldbody>
        <camera pos="0 -6 0" xyaxes="1 0 0 0 0 1" fovy="45"/>
        <geom type="ellipsoid" size="1 3 1" material="mat_u"/>
      </worldbody>
    </mujoco>
    """,
      nworld=1,
    )
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(64, 64),
      render_rgb=True,
      use_textures=True,
      enable_specular=False,
      backend=backend,
    )
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(64, 64, 3)
    self.assertFalse(np.any(np.isnan(rc.rgb_data.numpy())))
    # Both red and blue checker tiles should appear
    self.assertGreater(np.count_nonzero(rgb[..., 0] > 100), 50)
    self.assertGreater(np.count_nonzero(rgb[..., 2] > 100), 50)

  @parameterized.named_parameters(
    (f"{case[0]}_{backend}", *case[1:], backend)
    for case in (
      ("mesh", "mesh"),
      ("sdf", "sdf"),
    )
    for backend in _BACKENDS
  )
  def test_mesh_and_sdf_rendering(self, geom_type: str, backend: str):
    """Mesh and SDF geoms render using the underlying mesh geometry."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <asset>
        <texture name="checker" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 0 1" width="32" height="32"/>
        <material name="mat" texture="checker"/>
        <mesh name="tetra" vertex="1 1 1  1 -1 -1  -1 1 -1  -1 -1 1"/>
      </asset>
      <worldbody>
        <camera pos="0 -4 0" xyaxes="1 0 0 0 0 1" fovy="45"/>
        <geom type="{geom_type}" mesh="tetra" material="mat"/>
      </worldbody>
    </mujoco>
    """,
      nworld=1,
    )
    self.assertEqual(list(mjm.geom_size[0]), [1.0, 1.0, 1.0])

    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(32, 32),
      render_rgb=True,
      render_seg=True,
      use_textures=True,
      enable_specular=False,
      backend=backend,
    )
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(32, 32, 3)
    seg = rc.seg_data.numpy()[0].reshape(32, 32, 2)

    self.assertFalse(np.any(np.isnan(rc.rgb_data.numpy())))
    self.assertGreater(np.count_nonzero(seg[..., 0] == 0), 10)
    self.assertGreater(np.count_nonzero(rgb > 40), 10)

  @parameterized.product(backend=_BACKENDS, has_asset=(False, True))
  def test_geom_without_dataid(self, backend: str, has_asset: bool):
    """SDF and hfield geoms with geom_dataid == -1 are skipped instead of indexing at -1."""
    if has_asset:
      # Include an off-camera active hfield so its BVH/GAS is built and -1 wraparound would hit it.
      mjm, _, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option>
            <flag contact="disable"/>
          </option>
          <asset>
            <mesh name="cube" vertex="-0.5 -0.5 -0.5  0.5 -0.5 -0.5  0.5 0.5 -0.5  -0.5 0.5 -0.5
                                      -0.5 -0.5 0.5   0.5 -0.5 0.5   0.5 0.5 0.5   -0.5 0.5 0.5"/>
            <hfield name="hf" nrow="2" ncol="2" size="0.5 0.5 0.2 0.1"/>
          </asset>
          <worldbody>
            <light pos="0 0 3"/>
            <camera pos="0 0 2"/>
            <geom name="sdf" type="sdf" mesh="cube" rgba="1 0 0 1"/>
            <geom name="hf" type="hfield" hfield="hf" pos="0.1 0.05 0" rgba="1 0 0 1"/>
            <geom type="hfield" hfield="hf" pos="4 0 0"/>
            <geom name="wall" type="plane" pos="0 0 -2" size="5 5 0.1" rgba="0 1 0 1"/>
          </worldbody>
        </mujoco>
        """,
      )
    else:
      mjm, _, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option>
            <flag contact="disable"/>
          </option>
          <worldbody>
            <light pos="0 0 3"/>
            <camera pos="0 0 2"/>
            <geom name="sdf" size="0.5" rgba="1 0 0 1"/>
            <geom name="hf" size="0.5" pos="0.1 0.05 0" rgba="1 0 0 1"/>
            <geom name="wall" type="plane" pos="0 0 -2" size="5 5 0.1" rgba="0 1 0 1"/>
          </worldbody>
        </mujoco>
        """,
      )

    # MJCF requires backing assets, whereas runtime/binary models can set geom_dataid == -1.
    sdf_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "sdf")
    hf_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "hf")
    wall_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "wall")
    mjm.geom_type[sdf_id] = int(mujoco.mjtGeom.mjGEOM_SDF)
    mjm.geom_type[hf_id] = int(mujoco.mjtGeom.mjGEOM_HFIELD)
    mjm.geom_dataid[[sdf_id, hf_id]] = -1
    m.geom_type.assign(mjm.geom_type)
    m.geom_dataid.assign(mjm.geom_dataid[None])
    self.assertEqual(mjm.nmesh, 1 if has_asset else 0)
    self.assertEqual(mjm.nhfield, 1 if has_asset else 0)

    # Odd resolution sends the center primary and shadow rays straight through (0, 0, 0).
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(3, 3),
      render_rgb=True,
      render_depth=True,
      render_seg=True,
      use_shadows=True,
      shadow_light_fraction=0.0,
      enable_specular=False,
      backend=backend,
    )
    self.assertEqual(rc.backend, backend)
    if has_asset:
      self.assertNotEqual(int(rc.mesh_bvh_id.numpy()[0]), 0)
      self.assertNotEqual(int(rc.hfield_bvh_id.numpy()[0]), 0)

    mjw.refit_bvh(m, d, rc)
    rc.rgb_data.fill_(wp.uint32(0xFFFFFFFF))
    rc.depth_data.fill_(wp.inf)
    rc.seg_data.fill_(wp.vec2i(-2, -2))
    mjw.render(m, d, rc)

    rgb = _unpack_rgb(rc.rgb_data.numpy())
    depth = rc.depth_data.numpy()
    seg = rc.seg_data.numpy()
    expected_seg = np.broadcast_to([wall_id, int(mjw.ObjType.GEOM)], (1, 9, 2))
    np.testing.assert_array_equal(seg, expected_seg)
    np.testing.assert_allclose(depth[0], 4.0, rtol=1e-5, atol=1e-5)
    # Disabled geoms must neither render red nor shadow the green wall behind them.
    np.testing.assert_array_equal(rgb[..., 0], 0)
    self.assertGreater(rgb[0, 4, 1], 200)
    self.assertGreaterEqual(rgb[0, 4, 1], rgb[0, 0, 1])

  @parameterized.product(backend=_BACKENDS)
  def test_batched_missing_dataid(self, backend: str):
    """Clearing batched geom_dataid to -1 skips hits before and after refitting the BVH."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag contact="disable"/>
        </option>
        <asset>
          <mesh name="cube" vertex="-0.5 -0.5 -0.5  0.5 -0.5 -0.5  0.5 0.5 -0.5  -0.5 0.5 -0.5
                                    -0.5 -0.5 0.5   0.5 -0.5 0.5   0.5 0.5 0.5   -0.5 0.5 0.5"/>
          <hfield name="hf" nrow="2" ncol="2" size="0.5 0.5 0.2 0.1"/>
        </asset>
        <worldbody>
          <camera pos="0 0 2"/>
          <camera pos="4.1 0.05 2"/>
          <geom name="sdf" type="sdf" mesh="cube"/>
          <geom name="hf" type="hfield" hfield="hf" pos="4 0 0"/>
          <geom name="wall" type="plane" pos="0 0 -2" size="10 10 0.1"/>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
      batch_sizes={"geom_dataid": 2},
    )
    sdf_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "sdf")
    hf_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "hf")
    wall_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "wall")

    # Build the BVH with both assets active so the first render hits stale geom_dataid == -1 slots.
    rc = mjw.create_render_context(
      mjm,
      nworld=2,
      cam_res=(3, 3),
      render_rgb=False,
      render_depth=True,
      render_seg=True,
      backend=backend,
    )
    self.assertEqual(rc.backend, backend)

    dataid = np.tile(mjm.geom_dataid, (2, 1))
    dataid[0, [sdf_id, hf_id]] = -1
    m.geom_dataid.assign(dataid)

    depth_centers = rc.depth_adr.numpy() + 4
    seg_centers = rc.seg_adr.numpy() + 4
    geom_obj = int(mjw.ObjType.GEOM)
    for refit in (False, True):
      if refit:
        mjw.refit_bvh(m, d, rc)
      rc.depth_data.fill_(wp.inf)
      rc.seg_data.fill_(wp.vec2i(-2, -2))
      mjw.render(m, d, rc)

      depth = rc.depth_data.numpy()
      seg = rc.seg_data.numpy()
      np.testing.assert_array_equal(seg[0, seg_centers], [[wall_id, geom_obj], [wall_id, geom_obj]])
      np.testing.assert_array_equal(seg[1, seg_centers], [[sdf_id, geom_obj], [hf_id, geom_obj]])
      np.testing.assert_allclose(depth[0, depth_centers], [4.0, 4.0], rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(depth[1, depth_centers], [1.5, 2.0], rtol=1e-5, atol=1e-5)

  @parameterized.product(backend=_BACKENDS)
  def test_skybox_only_texture_materialization(self, backend: str):
    """When use_textures=False and render_skybox=True, only the skybox texture is uploaded."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <texture name="sky" type="skybox" builtin="gradient" rgb1="0 0 1" rgb2="1 1 1" width="64" height="64"/>
        <texture name="surface" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 1 0" width="32" height="32"/>
        <material name="mat" texture="surface"/>
      </asset>
      <worldbody>
        <camera pos="0 -5 0" xyaxes="1 0 0 0 0 1"/>
        <geom type="box" size="0.5 0.5 0.5" rgba="0.5 0.5 0.5 1" material="mat"/>
      </worldbody>
    </mujoco>
    """,
      nworld=1,
    )
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(32, 32),
      render_rgb=True,
      use_textures=False,
      render_skybox=True,
      backend=backend,
    )
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(32, 32, 3)
    self.assertFalse(np.any(np.isnan(rc.rgb_data.numpy())))

  @absltest.skipIf(not _HAS_RENDERER, "MuJoCo rendering requires OpenGL")
  @parameterized.product(backend=_BACKENDS)
  def test_capsule_dome_and_mantle_uv_parity(self, backend: str):
    """Capsule dome and mantle texture coordinates match MuJoCo OpenGL."""
    cam_w, cam_h = 64, 64
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <texture name="checker" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 0 1" width="128" height="128"/>
        <material name="mat" texture="checker" texrepeat="2 2" texuniform="false"/>
      </asset>
      <worldbody>
        <camera pos="0 -3.0 0" xyaxes="1 0 0 0 0 1" fovy="45"/>
        <geom type="capsule" size="0.3 0.4" material="mat"/>
      </worldbody>
    </mujoco>
    """,
      nworld=1,
      overrides={"vis.quality.offsamples": 0},
    )
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(cam_w, cam_h),
      render_rgb=True,
      use_textures=True,
      enable_specular=False,
      backend=backend,
    )
    mjw.render(m, d, rc)
    warp_rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(cam_h, cam_w, 3)

    with mujoco.Renderer(mjm, height=cam_h, width=cam_w) as renderer:
      renderer.update_scene(mjd, camera=0)
      mj_rgb = renderer.render()

    geom_mask = (mj_rgb.sum(axis=-1) > 0) & (warp_rgb.sum(axis=-1) > 0)
    self.assertGreater(np.count_nonzero(geom_mask), 100)

    mj_dom = mj_rgb[geom_mask, 0] > mj_rgb[geom_mask, 2]
    warp_dom = warp_rgb[geom_mask, 0] > warp_rgb[geom_mask, 2]
    agreement = float(np.mean(mj_dom == warp_dom))
    self.assertGreater(agreement, 0.95, f"Capsule texture agreement {agreement:.3f} below 0.95")

  @parameterized.named_parameters(
    (f"{case[0]}_{backend}", *case[1:], backend)
    for case in (
      ("top", "0 0 4", "1 0 0 0 1 0"),
      ("bottom", "0 0 -4", "1 0 0 0 -1 0"),
    )
    for backend in _BACKENDS
  )
  def test_cylinder_cap_orientation(self, cam_pos: str, xyaxes: str, backend: str):
    """Cylinder top and bottom caps have consistent texture orientation."""
    cam_w, cam_h = 64, 64
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <asset>
        <texture name="checker" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 0 1" width="64" height="64"/>
        <material name="mat" texture="checker" texrepeat="2 4"/>
      </asset>
      <worldbody>
        <camera pos="{cam_pos}" xyaxes="{xyaxes}" fovy="45"/>
        <geom type="cylinder" size="1 0.5" material="mat"/>
      </worldbody>
    </mujoco>
    """,
      nworld=1,
      overrides={"vis.quality.offsamples": 0},
    )
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(cam_w, cam_h),
      render_rgb=True,
      use_textures=True,
      enable_specular=False,
      backend=backend,
    )
    mjw.render(m, d, rc)
    warp_rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(cam_h, cam_w, 3)
    self.assertFalse(np.any(np.isnan(rc.rgb_data.numpy())))
    self.assertGreater(np.count_nonzero(warp_rgb > 20), 100)

    if _HAS_RENDERER:
      with mujoco.Renderer(mjm, height=cam_h, width=cam_w) as renderer:
        renderer.update_scene(mjd, camera=0)
        mj_rgb = renderer.render()

      geom_mask = (mj_rgb.sum(axis=-1) > 0) & (warp_rgb.sum(axis=-1) > 0)
      mj_dom = mj_rgb[geom_mask, 0] > mj_rgb[geom_mask, 2]
      warp_dom = warp_rgb[geom_mask, 0] > warp_rgb[geom_mask, 2]
      agreement = float(np.mean(mj_dom == warp_dom))
      self.assertGreater(agreement, 0.95, f"Cylinder cap agreement {agreement:.3f} below 0.95")

  @parameterized.product(backend=_BACKENDS)
  def test_heightfield_texture_parity(self, backend: str):
    """Heightfield surfaces sample texture coordinates across horizontal extent."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <texture name="checker" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 1 0" width="32" height="32"/>
        <material name="mat" texture="checker"/>
        <hfield name="hf" nrow="3" ncol="3" size="2 2 0.5 0.1"
                elevation="0 1 0  1 2 1  0 1 0"/>
      </asset>
      <worldbody>
        <camera pos="0 -6 4" xyaxes="1 0 0 0 0.7071 0.7071" fovy="45"/>
        <geom type="hfield" hfield="hf" material="mat"/>
      </worldbody>
    </mujoco>
    """,
      nworld=1,
    )
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(64, 64),
      render_rgb=True,
      use_textures=True,
      enable_specular=False,
      backend=backend,
    )
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(64, 64, 3)
    self.assertFalse(np.any(np.isnan(rc.rgb_data.numpy())))
    self.assertGreater(np.count_nonzero(rgb[..., 0] > 100), 20)
    self.assertGreater(np.count_nonzero(rgb[..., 1] > 100), 20)

  @parameterized.product(
    (dict(geom_rgba_attr='rgba="1 0 0 1"', exp_channel=0), dict(geom_rgba_attr="", exp_channel=2)), backend=_BACKENDS
  )
  def test_geom_rgba_precedence_over_material(self, geom_rgba_attr: str, exp_channel: int, backend: str):
    """Custom geom rgba overrides material rgba and rgba[3] == 0 objects do not occlude."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <visual>
        <headlight active="0"/>
      </visual>
      <asset>
        <material name="blue_mat" rgba="0 0 1 1"/>
        <material name="transparent_mat" rgba="0 1 0 0"/>
      </asset>
      <worldbody>
        <light pos="0 -4 0" dir="0 1 0" directional="true"/>
        <camera pos="0 -4 0" xyaxes="1 0 0 0 0 1" fovy="45"/>
        <geom name="occluder_geom" type="box" pos="0 -3 0" size="0.5 0.1 0.5" rgba="0 1 0 0"/>
        <geom name="occluder_mat" type="box" pos="0 -2.5 0" size="0.5 0.1 0.5" material="transparent_mat"/>
        <geom name="occluder_override" type="box" pos="0 -2 0" size="0.5 0.1 0.5" material="blue_mat" rgba="0 1 0 0"/>
        <geom name="target" type="box" size="0.5 0.5 0.5" {geom_rgba_attr} material="blue_mat"/>
        <flexcomp name="occluder_flex" count="2 2 1" spacing="1 1 1" pos="0 -1.5 0" euler="90 0 0" rgba="0 1 0 0">
          <edge damping="0.1"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """,
      nworld=1,
    )
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(32, 32),
      render_rgb=True,
      render_depth=True,
      render_seg=True,
      use_textures=False,
      use_shadows=True,
      use_ambient_lighting=False,
      enable_specular=False,
      shadow_light_fraction=0.0,
      backend=backend,
    )
    rc.rgb_data.fill_(wp.uint32(0))
    rc.depth_data.fill_(wp.inf)
    rc.seg_data.fill_(wp.vec2i(-1, -1))
    mjw.render(m, d, rc)

    rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(32, 32, 3)
    self.assertGreater(np.count_nonzero(rgb[..., exp_channel] > 100), 50)
    other_channel = 2 if exp_channel == 0 else 0
    box_pixels = rgb[..., exp_channel] > 100
    self.assertTrue(np.all(rgb[box_pixels, other_channel] == 0))
    self.assertTrue(np.all(rgb[box_pixels, 1] == 0))

    target_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "target")
    center_idx = 16 * 32 + 16
    np.testing.assert_array_equal(rc.seg_data.numpy()[0, center_idx], [target_id, int(mjw.ObjType.GEOM)])
    _assert_eq(rc.depth_data.numpy()[0, center_idx], 3.5, "depth")

  @parameterized.product(
    use_precomputed_rays=(False, True),
    orthographic=(False, True),
    znear=(0.1, 0.5),
  )
  def test_znear_clipping(self, use_precomputed_rays: bool, orthographic: bool, znear: float):
    """Near clipping reveals the next surface and preserves camera-axis depth."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <statistic extent="1"/>
        <visual>
          <map znear="{znear}" zfar="3"/>
          <headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>
        </visual>
        <worldbody>
          <camera name="camera" projection="{"orthographic" if orthographic else "perspective"}"
                  fovy="{1 if orthographic else 90}"/>
          <geom name="blocker" type="box" pos="0 0 -0.2" size="10 10 0.01" rgba="1 0 0 1"/>
          <geom name="target" type="box" pos="0 0 -2" size="10 10 0.1" rgba="0 1 0 1"/>
        </worldbody>
      </mujoco>
      """,
    )
    rc = mjw.create_render_context(
      mjm,
      cam_res=(32, 24),
      render_rgb=True,
      render_depth=True,
      render_seg=True,
      use_shadows=False,
      use_precomputed_rays=use_precomputed_rays,
    )
    rc.depth_data.fill_(wp.inf)
    rc.seg_data.fill_(-1)
    mjw.render(m, d, rc)
    clipped = znear > 0.21
    expected_name = "target" if clipped else "blocker"
    expected_depth = 1.9 if clipped else 0.19
    expected_color = [0, 255, 0] if clipped else [255, 0, 0]
    expected_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, expected_name)
    np.testing.assert_allclose(rc.depth_data.numpy(), expected_depth, atol=1e-5)
    np.testing.assert_array_equal(rc.seg_data.numpy()[..., 0], expected_id)
    rgb = _unpack_rgb(rc.rgb_data.numpy())
    np.testing.assert_allclose(rgb, np.broadcast_to(expected_color, rgb.shape), atol=1)

  @parameterized.product(znear=(0.1, 0.5), background_only=(False, True))
  def test_znear_clipping_splat(self, znear: float, background_only: bool):
    """Clipping splats preserves depth with geometry or background behind them."""
    # Background-only views keep a box behind the camera so the scene BVH is nonempty.
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <statistic extent="1"/>
        <visual>
          <map znear="{znear}" zfar="3"/>
          <headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>
        </visual>
        <worldbody>
          <camera name="camera"/>
          <geom type="box" pos="0 0 {1 if background_only else -2}" size="10 10 0.1" rgba="0 1 0 1"/>
        </worldbody>
      </mujoco>
      """,
    )
    rc = mjw.create_render_context(
      mjm,
      cam_res=(3, 3),
      render_rgb=True,
      render_depth=True,
      use_shadows=False,
      **_sample_splats([0.0, 0.0, -0.2], [0.02, 0.02, 0.02], [1.0, 0.0, 0.0, 1.0]),
    )
    rc.depth_data.fill_(wp.inf)
    mjw.render(m, d, rc)
    expected_depth = 0.2
    expected_color = [255, 0, 0]
    if znear > 0.2:
      expected_depth = 0.0 if background_only else 1.9
      expected_color = [0, 0, 0] if background_only else [0, 255, 0]
    np.testing.assert_allclose(rc.depth_data.numpy()[0, 4], expected_depth, atol=1e-5)
    np.testing.assert_allclose(_unpack_rgb(rc.rgb_data.numpy())[0, 4], expected_color, atol=1)

  @parameterized.named_parameters(
    (f"{name}_{backend}_{nworld}", dist, zfar, is_visible, nworld, backend)
    for name, dist, zfar, is_visible in (
      ("inside", 0.5, 1.0, True),
      ("clipped", 5.0, 1.0, False),
      ("outside_cell", 6.0, 100.0, True),
    )
    for nworld in (1, 2)
    for backend in _BACKENDS
  )
  def test_zfar_clipping(self, dist: float, zfar: float, is_visible: bool, nworld: int, backend: str):
    """Clip distant geometry and handle cameras outside the scene bounds."""
    # extent="1" makes zfar absolute instead of relative to the model extent.
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <statistic extent="1"/>
        <visual>
          <map zfar="{zfar}"/>
        </visual>
        <worldbody>
          <camera pos="0 {-dist} 0" xyaxes="1 0 0 0 0 1" fovy="45"/>
          <geom type="box" size="0.1 0.1 0.1" rgba="1 0 0 1"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    rc = mjw.create_render_context(
      mjm, nworld=nworld, cam_res=(32, 32), render_rgb=True, render_depth=True, render_seg=True, backend=backend
    )
    if nworld == 2:
      geom_xpos = d.geom_xpos.numpy()
      geom_xpos[1, 0, 0] = 0.2
      d.geom_xpos.assign(geom_xpos)
    mjw.refit_bvh(m, d, rc)
    rc.rgb_data.fill_(wp.uint32(0xFFFFFFFF))
    rc.depth_data.fill_(wp.inf)
    rc.seg_data.fill_(wp.vec2i(-2, -2))
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy())
    mask = rc.seg_data.numpy()[..., 0] == 0
    if is_visible:
      self.assertTrue(np.any(mask))
      # The front face is the nearest hit; the shifted box in world 1 also shows a side face.
      np.testing.assert_allclose(rc.depth_data.numpy()[mask].min(), dist - 0.1, rtol=1e-5, atol=1e-5)
      self.assertGreater(np.count_nonzero(rgb[..., 0] > 100), 0)
      if nworld == 2:
        self.assertFalse(np.array_equal(rgb[0], rgb[1]))
    else:
      self.assertFalse(np.any(mask))
      self.assertEqual(np.count_nonzero(rgb[..., 0] > 100), 0)

  @parameterized.product((dict(dist=0.0, is_visible=True), dict(dist=-5.0, is_visible=False)), backend=_BACKENDS)
  def test_zfar_clipping_flex(self, dist: float, is_visible: bool, backend: str):
    """Flex geometry past the far clipping plane (zfar) is clipped."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <statistic extent="2.0"/>
      <visual>
        <map zfar="1.0"/>
      </visual>
      <worldbody>
        <camera pos="0 0 1" xyaxes="1 0 0 0 1 0" fovy="45"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1" pos="0 0 {dist}" rgba="0 1 0 1">
          <edge damping="0.1"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """,
      nworld=1,
    )
    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(32, 32),
      render_rgb=True,
      backend=backend,
    )
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(32, 32, 3)
    green_count = np.count_nonzero(rgb[..., 1] > 100)
    if is_visible:
      self.assertGreater(green_count, 0, f"Flex at dist {dist} should be visible")
    else:
      self.assertEqual(green_count, 0, f"Flex at dist {dist} should be clipped")

  @parameterized.parameters(1, 2)
  @absltest.skipIf("optix" not in _BACKENDS, "warp-optix is not installed")
  def test_flex_optix_matches_warp(self, nworld: int):
    """OptiX renders 2D and 3D flexes like the Warp BVH, and rays() still ignores them."""
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <camera pos="0 -1.5 1.2" xyaxes="1 0 0 0 0.6 0.8"/>
        <geom type="plane" size="2 2 0.1" rgba="0.5 0.5 0.5 1"/>
        <flexcomp name="cloth" type="grid" count="8 8 1" spacing="0.06 0.06 0.06" dim="2" mass="1" pos="0 0 0.6"
                  radius="0.005" rgba="0 1 0 1">
          <edge equality="true"/>
        </flexcomp>
        <flexcomp name="cube" type="grid" count="3 3 3" spacing="0.05 0.05 0.05" dim="3" mass="1" pos="-0.4 0 0.3"
                  radius="0.005" rgba="0 0 1 1">
          <edge equality="true"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """,
      nworld=nworld,
    )
    kwargs = dict(nworld=nworld, cam_res=(64, 48), render_rgb=True, render_depth=True, render_seg=True)
    rc = mjw.create_render_context(mjm, backend="optix", **kwargs)
    self.assertEqual(rc.backend, "optix")
    rc_warp = mjw.create_render_context(mjm, **kwargs)

    # Move the flexes so the refit moves them, differently per world.
    flexvert_xpos = d.flexvert_xpos.numpy()
    flexvert_xpos[:, :, 2] -= 0.1 * (1 + np.arange(nworld))[:, None]
    d.flexvert_xpos.assign(flexvert_xpos)

    outputs = []
    for ctx in (rc_warp, rc):
      mjw.refit_bvh(m, d, ctx)
      ctx.rgb_data.fill_(wp.uint32(0))
      ctx.seg_data.fill_(wp.vec2i(-1, -1))
      ctx.depth_data.fill_(wp.inf)
      mjw.render(m, d, ctx)
      outputs.append((ctx.rgb_data.numpy(), ctx.seg_data.numpy(), ctx.depth_data.numpy()))
    (rgb_warp, seg_warp, depth_warp), (rgb, seg, depth) = outputs

    self.assertGreater(np.count_nonzero(seg[..., 1] == int(mjw.ObjType.FLEX)), 0)
    np.testing.assert_array_equal(seg, seg_warp)
    np.testing.assert_array_equal(rgb, rgb_warp)
    np.testing.assert_allclose(depth, depth_warp, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.array_equal(seg[0], seg[1]))

    # A ray down through the cloth hits the plane, as rays() casts against geoms only.
    pnt = wp.array(np.tile([[[0.0, 0.0, 2.0]]], (nworld, 1, 1)), dtype=wp.vec3)
    vec = wp.array(np.tile([[[0.0, 0.0, -1.0]]], (nworld, 1, 1)), dtype=wp.vec3)
    dist = wp.empty((nworld, 1), dtype=float)
    geomid = wp.full((nworld, 1), -1, dtype=int)
    normal = wp.empty((nworld, 1), dtype=wp.vec3)
    mjw.rays(m, d, pnt, vec, vec6(-1, -1, -1, -1, -1, -1), True, wp.full(1, -1, dtype=int), dist, geomid, normal, rc)
    np.testing.assert_array_equal(geomid.numpy(), 0)

  @parameterized.product(backend=_BACKENDS)
  def test_authored_frame_mesh_bvh_parity(self, backend: str):
    """Reframed mesh BVHs match inertia-frame BVHs for rendering and ray casts."""
    # Symmetric cube precedes the L-shaped mesh to exercise non-zero mesh_vertadr / mesh_faceadr
    # offsets and mixed un-reframed (mesh 0) + reframed (mesh 1) mesh_bvh_rot indexing.
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="cube"
                vertex="-0.1 -0.1 -0.1  0.1 -0.1 -0.1  0.1 0.1 -0.1  -0.1 0.1 -0.1
                        -0.1 -0.1 0.1   0.1 -0.1 0.1   0.1 0.1 0.1   -0.1 0.1 0.1"/>
          <mesh name="l_shape"
                vertex="0 0 0  0.6 0 0  0.6 0.15 0  0.15 0.15 0  0.15 0.5 0  0 0.5 0
                        0 0 0.12  0.6 0 0.12  0.6 0.15 0.12  0.15 0.15 0.12  0.15 0.5 0.12  0 0.5 0.12"
                face="0 2 1  0 3 2  0 4 3  0 5 4
                      6 7 8  6 8 9  6 9 10  6 10 11
                      0 1 7  0 7 6  1 2 8  1 8 7  2 3 9  2 9 8
                      3 4 10  3 10 9  4 5 11  4 11 10  5 0 6  5 6 11"/>
        </asset>
        <worldbody>
          <light pos="0.2 -1.5 1.5" dir="0 1 -1" directional="true"/>
          <camera pos="0.2 -1.2 0.4" xyaxes="1 0 0 0 0.3 1"/>
          <geom type="plane" size="2 2 0.1" pos="0 0 -0.2" rgba="0.7 0.7 0.7 1"/>
          <geom type="mesh" mesh="cube" pos="-0.25 0.1 0.1" rgba="0.2 0.6 0.9 1"/>
          <geom type="mesh" mesh="l_shape" euler="15 -20 35" rgba="0.9 0.3 0.2 1"/>
        </worldbody>
      </mujoco>
      """
    )
    rc = mjw.create_render_context(
      mjm,
      cam_res=(48, 48),
      render_rgb=True,
      render_depth=True,
      render_seg=True,
      use_shadows=True,
      backend=backend,
    )
    self.assertTrue(rc.has_reframed_meshes)
    np.testing.assert_allclose(rc.mesh_bvh_rot.numpy()[0], np.eye(3), atol=1e-6)
    self.assertFalse(np.allclose(rc.mesh_bvh_rot.numpy()[1], np.eye(3)))
    rc.rgb_data.fill_(wp.uint32(0xDEADBEEF))
    rc.depth_data.fill_(wp.inf)
    rc.seg_data.fill_(wp.vec2i(-99, -99))
    mjw.render(m, d, rc)
    rgb_reframed = rc.rgb_data.numpy().copy()
    depth_reframed = rc.depth_data.numpy().copy()
    seg_reframed = rc.seg_data.numpy().copy()

    # Build an un-reframed context in inertia frame and verify output parity.
    orig_gain = bvh._REFRAME_MIN_GAIN
    try:
      bvh._REFRAME_MIN_GAIN = float("inf")
      rc_inertia = mjw.create_render_context(
        mjm,
        cam_res=(48, 48),
        render_rgb=True,
        render_depth=True,
        render_seg=True,
        use_shadows=True,
        backend=backend,
      )
    finally:
      bvh._REFRAME_MIN_GAIN = orig_gain

    self.assertFalse(rc_inertia.has_reframed_meshes)
    rc_inertia.rgb_data.fill_(wp.uint32(0xDEADBEEF))
    rc_inertia.depth_data.fill_(wp.inf)
    rc_inertia.seg_data.fill_(wp.vec2i(-99, -99))
    mjw.render(m, d, rc_inertia)

    seg_inertia = rc_inertia.seg_data.numpy()
    same_hit = seg_reframed[..., 0] == seg_inertia[..., 0]
    self.assertGreaterEqual(float(np.mean(same_hit)), 0.995)
    rgb_ref = _unpack_rgb(rgb_reframed).astype(int)
    rgb_in = _unpack_rgb(rc_inertia.rgb_data.numpy()).astype(int)
    np.testing.assert_allclose(rgb_ref[same_hit], rgb_in[same_hit], atol=1)
    np.testing.assert_allclose(depth_reframed[same_hit], rc_inertia.depth_data.numpy()[same_hit], atol=1e-4)

    # Also verify mjw.ray with rc uses mesh_bvh_rot and matches un-reframed ray casts.
    if backend == "optix":
      return  # ray casts do not take OptiX render contexts
    pnt = wp.array([[[0.2, -1.2, 0.2]]], dtype=wp.vec3)
    vec = wp.array([[[0.0, 1.0, -0.05]]], dtype=wp.vec3)
    dist_rc, geomid_rc, normal_rc = mjw.ray(m, d, pnt, vec, rc=rc)
    dist_no_rc, geomid_no_rc, normal_no_rc = mjw.ray(m, d, pnt, vec, rc=None)
    np.testing.assert_array_equal(geomid_rc.numpy(), geomid_no_rc.numpy())
    np.testing.assert_allclose(dist_rc.numpy(), dist_no_rc.numpy(), atol=1e-5)
    np.testing.assert_allclose(normal_rc.numpy(), normal_no_rc.numpy(), atol=1e-5)

  @parameterized.product(size=((7, 5), (19, 13), (33, 17)), backend=_BACKENDS)
  def test_tiled_dispatch_non_multiple_resolutions(self, size: tuple[int, int], backend: str):
    """Cameras with non-multiple-of-8 dimensions preserve exact row-major pixel order."""
    width, height = size
    mjm, _, m, d = test_data.fixture(xml=self._ORTHOGRAPHIC_SCENE)
    outputs = []
    for use_precomputed_rays in (True, False):
      rc = mjw.create_render_context(
        mjm,
        cam_res=(width, height),
        render_rgb=True,
        render_depth=True,
        render_seg=True,
        use_precomputed_rays=use_precomputed_rays,
        backend=backend,
      )
      rc.rgb_data.fill_(wp.uint32(0xDEADBEEF))
      rc.depth_data.fill_(wp.inf)
      rc.seg_data.fill_(wp.vec2i(-99, -99))
      mjw.render(m, d, rc)
      outputs.append((rc.rgb_data.numpy().copy(), rc.depth_data.numpy().copy(), rc.seg_data.numpy().copy()))

    rgb_pre = _unpack_rgb(outputs[0][0]).astype(int)
    rgb_dyn = _unpack_rgb(outputs[1][0]).astype(int)
    np.testing.assert_allclose(rgb_pre, rgb_dyn, atol=1)
    same_hit = outputs[0][2][..., 0] == outputs[1][2][..., 0]
    self.assertGreaterEqual(float(np.mean(same_hit)), 0.995)
    np.testing.assert_allclose(outputs[0][1][same_hit], outputs[1][1][same_hit], atol=1e-5)

    # Verify against a plain row-major orthographic ray grid that does not use tile_pixel.
    sensor_h = 10.0
    sensor_w = sensor_h * (width / height)
    px_grid, py_grid = np.meshgrid(np.arange(width), np.arange(height), indexing="xy")
    xs = -0.5 * sensor_w + sensor_w * ((px_grid + 0.5) / width)
    zs = 0.5 * sensor_h - sensor_h * ((py_grid + 0.5) / height)
    nray = width * height
    pnts_np = np.stack([xs.ravel(), np.full(nray, -10.0), zs.ravel()], axis=-1).astype(np.float32)[None, ...]
    vecs_np = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), (1, nray, 3)).copy()
    ref_dist = wp.empty((1, nray), dtype=float)
    ref_geomid = wp.empty((1, nray), dtype=int)
    ref_normal = wp.empty((1, nray), dtype=wp.vec3)
    mjw.rays(
      m,
      d,
      wp.array(pnts_np, dtype=wp.vec3),
      wp.array(vecs_np, dtype=wp.vec3),
      vec6(-1, -1, -1, -1, -1, -1),
      True,
      wp.full(nray, -1, dtype=int),
      ref_dist,
      ref_geomid,
      ref_normal,
    )

    seg = outputs[0][2][0].reshape(height, width, 2)
    np.testing.assert_array_equal(seg[..., 0], ref_geomid.numpy()[0].reshape(height, width))

  @parameterized.named_parameters(("precomputed_rays", True), ("dynamic_rays", False))
  def test_lens_distortion_sees_behind_image_plane(self, use_precomputed_rays: bool):
    """A fisheye camera sees a target more than 90 degrees from its optical axis."""
    # the cameras look along +y and the target is 95 degrees from that axis, towards +x
    theta = np.deg2rad(95.0)
    dist, size = 2.0, 0.1
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <worldbody>
        <camera name="pinhole" pos="0 0 0" xyaxes="1 0 0 0 0 1" fovy="120"/>
        <camera name="fisheye" pos="0 0 0" xyaxes="1 0 0 0 0 1" fovy="120" projection="fisheye"/>
        <geom name="target" type="sphere" size="{size}" pos="{dist * np.sin(theta)} {dist * np.cos(theta)} 0"/>
      </worldbody>
    </mujoco>
    """
    )
    width, height = 65, 65
    rc = mjw.create_render_context(
      mjm,
      cam_res=(width, height),
      render_rgb=False,
      render_depth=True,
      render_seg=True,
      use_precomputed_rays=use_precomputed_rays,
    )
    mjw.render(m, d, rc)
    seg = rc.seg_data.numpy()[0].reshape(2, height, width, 2)
    depth = rc.depth_data.numpy()[0].reshape(2, height, width)

    # a pinhole camera only sees rays less than 90 degrees from its optical axis
    np.testing.assert_array_equal(seg[0], -1)

    # with zero coefficients the distorted radius is the angle from the optical axis:
    # the target is on the middle row, in the column that sees the angle theta
    half_width = np.tan(np.deg2rad(60.0))
    px = int(width * (theta / half_width + 1.0) / 2.0)
    py = height // 2
    target_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "target")
    np.testing.assert_array_equal(seg[1, py, px], [target_id, int(mjw.ObjType.GEOM)])

    # planar depth of the point hit by the ray of that pixel, which is behind the image plane
    theta_px = half_width * (2.0 * (px + 0.5) / width - 1.0)
    along = dist * np.cos(theta - theta_px)
    hit = along - np.sqrt(along**2 - dist**2 + size**2)
    self.assertLess(depth[1, py, px], 0.0)
    _assert_eq(depth[1, py, px], hit * np.cos(theta_px), "depth")

  def test_lens_distortion_pixels_without_ray(self):
    """Pixels that see no ray are black, with per-world lens distortion coefficients."""
    nworld = 2
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <camera xyaxes="1 0 0 0 0 1" fovy="90" projection="fisheye"/>
          <geom name="wall" type="plane" size="10 10 0.1" pos="0 1 0" zaxis="0 -1 0" rgba="1 0 0 1"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      batch_sizes={"cam_distortion": nworld},
    )

    # world 0: the distorted radius is the angle theta, and every pixel sees the wall
    # world 1: the distorted radius theta - 0.5 * theta^3 peaks at theta = sqrt(2 / 3),
    # where the image folds over itself: pixels at a larger radius see no ray
    coef = m.cam_distortion.numpy()
    coef[1, 0, 0] = -0.5
    m.cam_distortion.assign(coef)
    radius_max = np.sqrt(2.0 / 3.0) * (2.0 / 3.0)

    width, height = 16, 16
    rc = mjw.create_render_context(
      mjm,
      nworld=nworld,
      cam_res=(width, height),
      render_rgb=True,
      render_depth=True,
      render_seg=True,
      use_precomputed_rays=False,
      background_color=(0.0, 0.0, 1.0, 1.0),
    )
    mjw.render(m, d, rc)
    rgb = _unpack_rgb(rc.rgb_data.numpy()).reshape(nworld, height, width, 3)
    depth = rc.depth_data.numpy().reshape(nworld, height, width)
    seg = rc.seg_data.numpy().reshape(nworld, height, width, 2)

    # normalized image coordinates of the pixel centers: tan(fovy / 2) = 1
    coord = 2.0 * (np.arange(width) + 0.5) / width - 1.0
    no_ray = np.hypot(*np.meshgrid(coord, coord)) > radius_max
    self.assertTrue(np.any(no_ray))
    self.assertFalse(np.all(no_ray))

    wall_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "wall")
    for worldid, mask in enumerate((np.zeros_like(no_ray), no_ray)):
      # the wall is perpendicular to the optical axis, at planar depth 1
      np.testing.assert_array_equal(seg[worldid][~mask][:, 0], wall_id)
      np.testing.assert_array_equal(seg[worldid][~mask][:, 1], int(mjw.ObjType.GEOM))
      _assert_eq(depth[worldid][~mask], 1.0, f"depth (world {worldid})")
      self.assertTrue(np.all(rgb[worldid][~mask][:, 0] > 0))

      np.testing.assert_array_equal(seg[worldid][mask], -1)
      np.testing.assert_array_equal(depth[worldid][mask], 0.0)
      np.testing.assert_array_equal(rgb[worldid][mask], 0)

  @parameterized.named_parameters(("precomputed_rays", True), ("dynamic_rays", False))
  def test_lens_distortion_explicit_intrinsics(self, use_precomputed_rays: bool):
    """Fisheye camera honors explicit sensorsize, focalpixel, and principalpixel."""
    width, height = 65, 49
    fx_px, fy_px = 24.0, 20.0
    cx_px, cy_px = 6.0, -4.0
    k1, k2 = -0.1, 0.02
    theta = np.deg2rad(50.0)
    phi = np.deg2rad(30.0)
    dist, size = 2.0, 0.08
    off_pos = (
      dist * np.sin(theta) * np.cos(phi),
      dist * np.cos(theta),
      dist * np.sin(theta) * np.sin(phi),
    )
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <camera name="fisheye" xyaxes="1 0 0 0 0 1" projection="fisheye"
                  resolution="{width} {height}" sensorsize="0.0065 0.0049"
                  focalpixel="{fx_px} {fy_px}" principalpixel="{cx_px} {cy_px}"
                  distortion="{k1} {k2} 0 0"/>
          <geom name="axis" type="sphere" size="{size}" pos="0 {dist} 0"/>
          <geom name="off_axis" type="sphere" size="{size}" pos="{off_pos[0]} {off_pos[1]} {off_pos[2]}"/>
        </worldbody>
      </mujoco>
      """
    )
    rc = mjw.create_render_context(
      mjm,
      cam_res=(width, height),
      render_rgb=False,
      render_depth=True,
      render_seg=True,
      use_precomputed_rays=use_precomputed_rays,
    )
    mjw.render(m, d, rc)
    seg = rc.seg_data.numpy()[0].reshape(height, width, 2)
    depth = rc.depth_data.numpy()[0].reshape(height, width)

    axis_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "axis")
    off_axis_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "off_axis")

    # Optical axis intersects at (width/2 - cx_px, height/2 - cy_px), not image center.
    px0 = int(0.5 * width - cx_px)
    py0 = int(0.5 * height - cy_px)
    np.testing.assert_array_equal(seg[py0, px0], [axis_id, int(mjw.ObjType.GEOM)])
    np.testing.assert_array_equal(seg[height // 2, width // 2], [-1, -1])
    _assert_eq(depth[py0, px0], dist - size, "axis depth")

    # Off-axis sphere projects through Kannala-Brandt distortion + explicit intrinsics.
    rd = theta * (1.0 + theta**2 * (k1 + theta**2 * k2))
    xd = rd * np.cos(phi)
    yd = rd * np.sin(phi)
    px = int(0.5 * width - cx_px + fx_px * xd)
    py = int(0.5 * height - cy_px - fy_px * yd)
    np.testing.assert_array_equal(seg[py, px], [off_axis_id, int(mjw.ObjType.GEOM)])
    self.assertGreater(depth[py, px], 0.0)

  @parameterized.named_parameters(("precomputed_rays", True), ("dynamic_rays", False))
  def test_lens_distortion_supersampling_no_ray_mixed_rgb(self, use_precomputed_rays: bool):
    """Supersampling no-ray pixels in a non-RGB fisheye camera does not overwrite RGB output."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <visual>
          <headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>
        </visual>
        <worldbody>
          <camera name="rgb_cam" xyaxes="1 0 0 0 0 1" fovy="90"/>
          <camera name="depth_fisheye" xyaxes="1 0 0 0 0 1" fovy="90" projection="fisheye" distortion="-0.5 0 0 0"/>
          <camera name="rgb_fisheye" xyaxes="1 0 0 0 0 1" fovy="90" projection="fisheye" distortion="-0.5 0 0 0"/>
          <geom name="wall" type="plane" size="10 10 0.1" pos="0 1 0" zaxis="0 -1 0" rgba="1 0 0 1"/>
        </worldbody>
      </mujoco>
      """
    )
    width, height = 16, 16
    rc = mjw.create_render_context(
      mjm,
      cam_res=[(width, height)] * 3,
      render_rgb=[True, False, True],
      render_depth=[False, True, True],
      render_seg=[False, True, True],
      samples_per_pixel=2,
      use_precomputed_rays=use_precomputed_rays,
      background_color=(0.0, 0.0, 1.0, 1.0),
    )
    mjw.render(m, d, rc)

    rgb = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(2, height, width, 3)
    depth = rc.depth_data.numpy()[0].reshape(2, height, width)
    seg = rc.seg_data.numpy()[0].reshape(2, height, width, 2)
    wall_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "wall")

    # rgb_cam's pixel (0, 0) must stay red and not be overwritten by depth_fisheye's no-ray pixels.
    self.assertGreater(rgb[0, 0, 0, 0], 0)
    self.assertTrue(np.all(rgb[0, ..., 0] > 0))

    # Corner (0, 0) has all subsamples outside radius_max = (2/3)*sqrt(2/3) (~0.544 < sqrt(2)).
    for cam_idx in (0, 1):
      np.testing.assert_array_equal(seg[cam_idx, 0, 0], [-1, -1])
      self.assertEqual(depth[cam_idx, 0, 0], 0.0)
      np.testing.assert_array_equal(seg[cam_idx, height // 2, width // 2], [wall_id, int(mjw.ObjType.GEOM)])
      _assert_eq(depth[cam_idx, height // 2, width // 2], 1.0, f"center depth cam {cam_idx}")

    # rgb_fisheye renders black on all-no-ray pixels and red on center wall hits.
    np.testing.assert_array_equal(rgb[1, 0, 0], [0, 0, 0])
    self.assertGreater(rgb[1, height // 2, width // 2, 0], 0)

  @parameterized.named_parameters(("precomputed_rays", True), ("dynamic_rays", False))
  def test_lens_distortion_zfar_clipping(self, use_precomputed_rays: bool):
    """Fisheye rays clip forward hits past zfar while keeping hits at >= 90 degrees."""
    zfar = 1.5
    theta_far = np.deg2rad(20.0)
    dist_far = 2.5
    theta_behind = np.deg2rad(95.0)
    dist_behind = 2.5
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <statistic extent="1"/>
        <visual>
          <map zfar="{zfar}"/>
        </visual>
        <worldbody>
          <camera xyaxes="1 0 0 0 0 1" fovy="120" projection="fisheye"/>
          <geom name="near_front" type="sphere" size="0.1" pos="0 1.0 0"/>
          <geom name="far_front" type="sphere" size="0.2"
                pos="{-dist_far * np.sin(theta_far)} {dist_far * np.cos(theta_far)} 0"/>
          <geom name="behind_plane" type="sphere" size="0.2"
                pos="{dist_behind * np.sin(theta_behind)} {dist_behind * np.cos(theta_behind)} 0"/>
        </worldbody>
      </mujoco>
      """
    )
    width, height = 65, 65
    rc = mjw.create_render_context(
      mjm,
      cam_res=(width, height),
      render_rgb=False,
      render_depth=True,
      render_seg=True,
      use_precomputed_rays=use_precomputed_rays,
    )
    mjw.render(m, d, rc)
    seg = rc.seg_data.numpy()[0].reshape(height, width, 2)
    depth = rc.depth_data.numpy()[0].reshape(height, width)

    half_width = np.tan(np.deg2rad(60.0))
    py = height // 2
    near_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "near_front")
    behind_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "behind_plane")

    # Near forward target is visible.
    px_near = width // 2
    np.testing.assert_array_equal(seg[py, px_near], [near_id, int(mjw.ObjType.GEOM)])
    _assert_eq(depth[py, px_near], 0.9, "near_front depth")

    # Forward target with planar depth > zfar is clipped.
    px_far = int(width * (-theta_far / half_width + 1.0) / 2.0)
    np.testing.assert_array_equal(seg[py, px_far], [-1, -1])
    self.assertEqual(depth[py, px_far], 0.0)

    # Target at 95 degrees (distance > zfar, planar depth < 0) is NOT clipped.
    px_behind = int(width * (theta_behind / half_width + 1.0) / 2.0)
    np.testing.assert_array_equal(seg[py, px_behind], [behind_id, int(mjw.ObjType.GEOM)])
    self.assertLess(depth[py, px_behind], 0.0)

  @parameterized.parameters(1, 2)
  def test_batched_cam_sensorsize(self, nworld: int):
    """Tests batched cam_sensorsize with dynamic ray generation."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <camera name="cam" pos="0 0 2" resolution="32 32" sensorsize="0.01 0.01" focal="0.01 0.01"/>
          <geom name="box" type="box" size="0.5 0.5 0.1"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      batch_sizes={"cam_sensorsize": nworld},
    )
    sensorsize = np.tile(mjm.cam_sensorsize, (nworld, 1, 1))
    if nworld == 2:
      sensorsize[1, 0] = [0.04, 0.04]
    m.cam_sensorsize.assign(sensorsize)

    rc = mjw.create_render_context(
      mjm,
      nworld=nworld,
      cam_res=(32, 32),
      render_rgb=False,
      render_depth=False,
      render_seg=True,
      use_precomputed_rays=False,
    )
    mjw.render(m, d, rc)
    seg = rc.seg_data.numpy().reshape(nworld, 32, 32, 2)[..., 0]
    self.assertGreater(np.count_nonzero(seg[0] == 0), 0)
    if nworld == 2:
      # Wider sensor size widens the FOV, so the box occupies fewer pixels in world 1.
      self.assertGreater(np.count_nonzero(seg[0] == 0), np.count_nonzero(seg[1] == 0))

  # TODO(team): remove version check once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1.dev0"), "Requires MuJoCo >= 4.2.1")
  def test_flex_dim0_sphere_render(self):
    """dim=0 particle flexes render as spheres via create_render_context, refit_bvh, and render."""
    xml = """
    <mujoco>
      <worldbody>
        <light pos="0 -2 2" dir="0 1 -1"/>
        <camera pos="0 -2 0" xyaxes="1 0 0 0 0 1" fovy="45"/>
        <flexcomp name="pts" type="direct" dim="0" radius="0.2" mass="0.2"
                  rgba="1 0 0 1" point="0 0 0   0.5 0 0">
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=2)
    qpos = d.qpos.numpy().copy()
    qpos[1, 0] = -0.35  # shift world 1's first particle to the left
    d.qpos.assign(qpos)
    mjw.fwd_position(m, d)

    width, height = 64, 64
    rc = mjw.create_render_context(
      mjm,
      nworld=2,
      cam_res=(width, height),
      render_rgb=True,
      render_depth=True,
      enable_specular=False,
    )
    mjw.refit_bvh(m, d, rc)
    mjw.render(m, d, rc)

    rgb0 = _unpack_rgb(rc.rgb_data.numpy()[0]).reshape(height, width, 3)
    rgb1 = _unpack_rgb(rc.rgb_data.numpy()[1]).reshape(height, width, 3)
    depth0 = rc.depth_data.numpy()[0].reshape(height, width)

    # Center pixel hits particle 0 at (0, 0, 0) from camera at (0, -2, 0): depth = 2.0 - 0.2 = 1.8.
    cy, cx = height // 2, width // 2
    self.assertGreater(int(rgb0[cy, cx, 0]), 100)
    self.assertEqual(int(rgb0[cy, cx, 1]), 0)
    self.assertEqual(int(rgb0[cy, cx, 2]), 0)
    self.assertAlmostEqual(float(depth0[cy, cx]), 1.8, delta=2e-2)
    self.assertFalse(np.allclose(rgb0, rgb1))

    # Move world 0's first particle away from center and verify refit_bvh updates the render.
    qpos[0, 2] = 0.6
    d.qpos.assign(qpos)
    mjw.fwd_position(m, d)
    mjw.refit_bvh(m, d, rc)
    mjw.render(m, d, rc)
    depth0_moved = rc.depth_data.numpy()[0].reshape(height, width)
    self.assertEqual(depth0_moved[cy, cx], 0.0)


if __name__ == "__main__":
  wp.init()
  absltest.main()
