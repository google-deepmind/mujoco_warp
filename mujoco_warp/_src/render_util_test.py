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
"""Tests for render utility functions."""

import os

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import render_util
from mujoco_warp._src import types


def _assert_eq(a, b, name):
  tol = 5e-4
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


def _untiled_rays_and_grid(rc, width: int, height: int, fovy: float):
  """Untile precomputed rays and return (ray, x, y) pixel centers in MuJoCo y-up coords."""
  ray_tiled = rc.ray.numpy().astype(np.float64)
  ray = np.zeros((height, width, 3), dtype=np.float64)
  tile_rows = render_util.TILE_ROWS[rc.backend]
  for rayid_local in range(width * height):
    px, py, _ = render_util.tile_pixel(rayid_local, width, height, tile_rows)
    ray[py, px] = ray_tiled[rayid_local]

  half_height = np.tan(0.5 * np.deg2rad(fovy))
  half_width = half_height * width / height
  x, y = np.meshgrid(
    half_width * (2.0 * (np.arange(width) + 0.5) / width - 1.0),
    half_height * (1.0 - 2.0 * (np.arange(height) + 0.5) / height),
  )
  return ray, x, y


# TODO: Add more cameras for testing projection and intrinsics
_CAMERA_TEST_XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <camera name="cam1" pos="0 -3 2" xyaxes="1 0 0 0 0.6 0.8" resolution="64 64" output="rgb"/>
    <camera name="cam2" pos="0 3 2" xyaxes="-1 0 0 0 0.6 0.8" resolution="32 32" output="depth"/>
    <camera name="cam3" pos="3 0 2" xyaxes="0 1 0 -0.6 0 0.8" resolution="16 16" output="rgb depth"/>
    <geom type="plane" size="5 5 0.1"/>
    <geom type="sphere" size="0.5" pos="0 0 1"/>
  </worldbody>
</mujoco>
"""

# A camera with Kannala-Brandt lens distortion at the origin, looking along +y.
_LENS_DISTORTION_XML = """
<mujoco>
  <worldbody>
    <camera pos="0 0 0" xyaxes="1 0 0 0 0 1" fovy="{fovy}" projection="fisheye" distortion="{coef}"/>
    <geom type="sphere" size="0.1" pos="0 2 0"/>
  </worldbody>
</mujoco>
"""


class RenderUtilTest(parameterized.TestCase):
  def test_create_warp_texture(self):
    """Tests that create_warp_texture creates a valid texture."""
    mjm, mjd, m, d = test_data.fixture("ray.xml")
    texture = render_util.create_warp_texture(mjm, 0)

    self.assertNotEqual(texture.id, wp.uint64(0), "texture id")
    self.assertFalse(np.array_equal(np.array(texture), np.array([0.0, 0.0, 0.0])), "texture")

  def test_compute_ray(self):
    """Tests that compute_ray computes correct rays for both projections."""
    img_w, img_h = 2, 2
    px, py = 1, 1
    fovy = 90.0
    znear = 1.0
    sensorsize = wp.vec2(0.0, 0.0)
    intrinsic = wp.vec4(0.0, 0.0, 0.0, 0.0)

    persp_dir, persp_offset = render_util.compute_ray(
      int(types.ProjectionType.PERSPECTIVE),
      fovy,
      sensorsize,
      intrinsic,
      img_w,
      img_h,
      px,
      py,
      znear,
    )
    ortho_dir, ortho_offset = render_util.compute_ray(
      int(types.ProjectionType.ORTHOGRAPHIC),
      fovy,
      sensorsize,
      intrinsic,
      img_w,
      img_h,
      px,
      py,
      znear,
    )

    mag = np.sqrt(0.5**2 + 0.5**2 + 1.0**2)
    expected_persp = np.array([0.5 / mag, -0.5 / mag, -1.0 / mag])
    np.testing.assert_allclose(np.array(persp_dir), expected_persp, atol=1e-5)

    expected_ortho = np.array([0.0, 0.0, -1.0])
    np.testing.assert_allclose(np.array(ortho_dir), expected_ortho, atol=1e-5)

    self.assertFalse(
      np.allclose(np.array(persp_dir), np.array(ortho_dir)),
      "perspective != orthographic raydir",
    )

    # Perspective rays all originate at the camera center: no offset, for any pixel.
    np.testing.assert_allclose(np.array(persp_offset), [0.0, 0.0, 0.0], atol=1e-5)

    # Orthographic rays are parallel, so the per-pixel fan-out that perspective
    # puts in the direction shows up in the offset instead.
    self.assertFalse(
      np.allclose(np.array(ortho_offset), [0.0, 0.0, 0.0]),
      "orthographic offset should vary with pixel position",
    )

  @parameterized.named_parameters(
    ("equidistant", 90.0, "0 0 0 0", False),
    ("barrel", 90.0, "-0.05 0.01 -0.002 0.0005", False),
    ("pincushion", 90.0, "0.1 0.02 0 0", False),
    ("behind_image_plane", 120.0, "0 0 0 0", False),
    ("fold_over", 90.0, "-0.5 0 0 0", True),
  )
  def test_kannala_brandt_rays(self, fovy: float, coef: str, fold_over: bool):
    """Rays of a Kannala-Brandt camera are imaged at the centers of their pixels."""
    width, height = 16, 12
    mjm = mujoco.MjModel.from_xml_string(_LENS_DISTORTION_XML.format(fovy=fovy, coef=coef))
    rc = mjw.create_render_context(mjm, cam_res=(width, height))
    self.assertTrue(rc.has_lens_distortion)
    ray, x, y = _untiled_rays_and_grid(rc, width, height, fovy)

    def kannala_brandt_radius(theta):
      k = mjm.cam_distortion[0].astype(np.float64)
      theta2 = theta * theta
      return theta * (1.0 + theta2 * (k[0] + theta2 * (k[1] + theta2 * (k[2] + theta2 * k[3]))))

    # pixels see a ray up to the radius where the image folds over itself: the
    # largest radius reached while the radius increases with the angle
    radius = kannala_brandt_radius(np.linspace(0.0, np.pi, 100001))
    decreasing = np.nonzero(np.diff(radius) <= 0.0)[0]
    self.assertEqual(decreasing.size > 0, fold_over)
    radius_max = radius[decreasing[0]] if fold_over else radius[-1]
    valid = np.hypot(x, y) < radius_max
    self.assertEqual(bool(np.all(valid)), not fold_over)
    self.assertTrue(np.any(valid))
    np.testing.assert_array_equal(ray[~valid], 0.0)
    ray = ray[valid]
    np.testing.assert_allclose(np.linalg.norm(ray, axis=-1), 1.0, atol=1e-6)

    # image the rays with the Kannala-Brandt model
    ray_xy = np.linalg.norm(ray[:, :2], axis=-1)
    radius = kannala_brandt_radius(np.arctan2(ray_xy, -ray[:, 2]))
    np.testing.assert_allclose(radius * ray[:, 0] / ray_xy, x[valid], atol=1e-5, err_msg="x")
    np.testing.assert_allclose(radius * ray[:, 1] / ray_xy, y[valid], atol=1e-5, err_msg="y")

  @parameterized.named_parameters(
    ("barrel", 90.0, "-0.25 0.05 0 0 0 0 0 0", False),
    ("pincushion", 90.0, "0.3 0.05 0 0 0 0 0 0", False),
    ("rational", 90.0, "0.4 -0.1 0 0 0.02 0.7 -0.05 0.01", False),
    ("rational_pole", 90.0, "0.1 0 0 0 0 -1.0 0 0", False),
    ("rational_pole_tangential", 90.0, "0.1 0 0.05 0 0 -1.0 0 0", False),
    ("tangential", 90.0, "0 0 0.04 -0.03 0 0 0 0", False),
    ("full_radtan8", 60.0, "-0.1 0.04 0.015 -0.01 0.005 0.2 0.03 0.002", False),
    ("fold_over_radial", 90.0, "-0.5 0.08 0 0 0 0 0 0", True),
    ("fold_over_tangential", 90.0, "0 0 0.25 0 0 0 0 0", True),
    ("fold_over_full_radtan8", 90.0, "-0.2 0.04 0.015 -0.01 -0.005 0.3 -0.05 0.01", True),
  )
  def test_brown_conrady_rays(self, fovy: float, coef: str, fold_over: bool):
    """Rays of a distorted perspective camera project to pixel centers under OpenCV radtan."""
    width, height = 16, 12
    mjm = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <worldbody>
        <camera xyaxes="1 0 0 0 0 1" fovy="{fovy}" distortion="{coef}"/>
        <geom size="0.1" pos="0 2 0"/>
      </worldbody>
    </mujoco>
    """)
    rc = mjw.create_render_context(mjm, cam_res=(width, height))
    self.assertTrue(rc.has_lens_distortion)
    self.assertTrue(rc.has_perspective_distortion)
    self.assertFalse(rc.has_fisheye_camera)
    ray, x_mj, y_mj = _untiled_rays_and_grid(rc, width, height, fovy)

    k1, k2, p1, p2, k3, k4, k5, k6 = mjm.cam_distortion[0].astype(np.float64)
    valid = np.linalg.norm(ray, axis=-1) > 0.0
    if p1 == 0.0 and p2 == 0.0:
      # Exact analytical valid mask on the principal radial branch (eliminates false negatives).
      r_grid = np.tan(np.linspace(0.0, 0.49 * np.pi, 100001))
      r2_grid = r_grid * r_grid
      num_grid = 1.0 + r2_grid * (k1 + r2_grid * (k2 + r2_grid * k3))
      den_grid = 1.0 + r2_grid * (k4 + r2_grid * (k5 + r2_grid * k6))
      rd_grid = np.where(den_grid > 1e-6, r_grid * num_grid / np.where(den_grid > 1e-6, den_grid, 1.0), 0.0)
      stop = np.nonzero((den_grid[:-1] <= 1e-6) | (num_grid[:-1] <= 0.0) | (np.diff(rd_grid) <= 0.0))[0]
      # A denominator pole shoots rd -> +inf before den hits zero, so no finite radius is cut off.
      if stop.size > 0 and den_grid[stop[0] + 1] <= 1e-6 and num_grid[stop[0]] > 0.0:
        radius_max = np.inf
      else:
        radius_max = rd_grid[stop[0]] if stop.size > 0 else rd_grid[-1]
      expected_valid = np.hypot(x_mj, y_mj) < radius_max
      np.testing.assert_array_equal(valid, expected_valid)
    else:
      # Near-axis pixels must always be valid even when outer pixels fold over.
      self.assertTrue(np.all(valid[np.hypot(x_mj, y_mj) < 0.25]))
    self.assertTrue(np.any(valid))
    self.assertEqual(bool(np.all(valid)), not fold_over)
    np.testing.assert_array_equal(ray[~valid], 0.0)

    # Every valid perspective ray has unit length and points strictly into -z.
    ray_valid = ray[valid]
    np.testing.assert_allclose(np.linalg.norm(ray_valid, axis=-1), 1.0, atol=1e-6)
    self.assertTrue(np.all(ray_valid[:, 2] < 0.0))

    # Reproject valid rays through exact OpenCV y-down Brown-Conrady distortion.
    xu = ray_valid[:, 0] / (-ray_valid[:, 2])
    yu = -ray_valid[:, 1] / (-ray_valid[:, 2])
    r2 = xu * xu + yu * yu
    s = (1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1.0 + r2 * (k4 + r2 * (k5 + r2 * k6)))
    xd_cv = s * xu + 2.0 * p1 * xu * yu + p2 * (r2 + 2.0 * xu * xu)
    yd_cv = s * yu + p1 * (r2 + 2.0 * yu * yu) + 2.0 * p2 * xu * yu
    np.testing.assert_allclose(xd_cv, x_mj[valid], atol=1e-5, err_msg="x")
    np.testing.assert_allclose(-yd_cv, y_mj[valid], atol=1e-5, err_msg="y")

    # Verify every valid ray lies on the principal non-folded branch from the origin.
    for t in np.linspace(0.0, 1.0, 9)[1:]:
      xt = t * xu
      yt = t * yu
      rt2 = xt * xt + yt * yt
      num = 1.0 + rt2 * (k1 + rt2 * (k2 + rt2 * k3))
      den = 1.0 + rt2 * (k4 + rt2 * (k5 + rt2 * k6))
      st = num / den
      dnum = k1 + rt2 * (2.0 * k2 + 3.0 * rt2 * k3)
      dden = k4 + rt2 * (2.0 * k5 + 3.0 * rt2 * k6)
      two_ds = 2.0 * (dnum - st * dden) / den
      j00 = st + xt * xt * two_ds + 2.0 * p1 * yt + 6.0 * p2 * xt
      j01 = xt * yt * two_ds + 2.0 * p1 * xt + 2.0 * p2 * yt
      j11 = st + yt * yt * two_ds + 6.0 * p1 * yt + 2.0 * p2 * xt
      self.assertTrue(np.all(den > 0.0))
      self.assertTrue(np.all(j00 > 0.0))
      self.assertTrue(np.all(j00 * j11 - j01 * j01 > 0.0))

  def test_lens_distortion_context(self):
    """The render context flags lens distortion for the active cameras only."""
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <camera name="pinhole"/>
        <camera name="fisheye" projection="fisheye" distortion="0.1"/>
        <camera name="radtan" distortion="-0.1 0.02"/>
        <geom type="sphere" size="0.1" pos="0 0 -1"/>
      </worldbody>
    </mujoco>
    """)
    rc_all = mjw.create_render_context(mjm, cam_res=(8, 8))
    self.assertTrue(rc_all.has_lens_distortion)
    self.assertTrue(rc_all.has_fisheye_camera)
    self.assertTrue(rc_all.has_perspective_distortion)

    rc_fisheye = mjw.create_render_context(mjm, cam_res=(8, 8), cam_active=["fisheye"])
    self.assertTrue(rc_fisheye.has_lens_distortion)
    self.assertTrue(rc_fisheye.has_fisheye_camera)
    self.assertFalse(rc_fisheye.has_perspective_distortion)

    rc_radtan = mjw.create_render_context(mjm, cam_res=(8, 8), cam_active=["radtan"])
    self.assertTrue(rc_radtan.has_lens_distortion)
    self.assertFalse(rc_radtan.has_fisheye_camera)
    self.assertTrue(rc_radtan.has_perspective_distortion)

    rc_pinhole = mjw.create_render_context(mjm, cam_res=(8, 8), cam_active=["pinhole"])
    self.assertFalse(rc_pinhole.has_lens_distortion)
    self.assertFalse(rc_pinhole.has_fisheye_camera)
    self.assertFalse(rc_pinhole.has_perspective_distortion)

  def test_get_segmentation(self):
    """Tests that get_segmentation extracts MuJoCo-style typed IDs."""
    mjm, mjd, m, d = test_data.fixture("primitives.xml", nworld=2)

    rc = mjw.create_render_context(
      mjm,
      nworld=2,
      cam_res=(32, 32),
      render_seg=True,
    )

    mjw.render(m, d, rc)

    seg_out = wp.zeros((2, 32, 32), dtype=wp.vec2i)
    mjw.get_segmentation(rc, 0, seg_out)

    seg_np = seg_out.numpy()
    self.assertEqual(seg_np.shape, (2, 32, 32, 2))
    self.assertTrue(np.any(seg_np[..., 1] == int(types.ObjType.GEOM)))

    geom_mask = seg_np[..., 1] == int(types.ObjType.GEOM)
    self.assertTrue(np.any(geom_mask), "Expected at least one geom hit")
    self.assertGreater(np.unique(seg_np[..., 0][geom_mask]).shape[0], 1)

    background_mask = seg_np[..., 1] == -1
    np.testing.assert_array_equal(seg_np[..., 0][background_mask], -1)

  def test_get_segmentation_preserves_flex_ids(self):
    """Tests that flex hits keep their real flex ids and type tags."""
    mjm, mjd, m, d = test_data.fixture("flex/multiflex.xml", nworld=1)

    rc = mjw.create_render_context(
      mjm,
      nworld=1,
      cam_res=(64, 64),
      render_seg=True,
    )

    mjw.render(m, d, rc)

    seg_out = wp.zeros((1, 64, 64), dtype=wp.vec2i)
    mjw.get_segmentation(rc, 0, seg_out)
    seg_np = seg_out.numpy()[0]

    flex_mask = seg_np[..., 1] == int(types.ObjType.FLEX)
    self.assertTrue(np.any(flex_mask), "Expected at least one flex hit")
    self.assertTrue(np.all(seg_np[..., 0][flex_mask] >= 0))
    self.assertGreater(np.unique(seg_np[..., 0][flex_mask]).shape[0], 1)

  @parameterized.parameters(1, 4)
  def test_bvh_creation(self, nworld):
    """Test that the BVH is created correctly for single world and multiple worlds."""
    mjm, mjd, m, d = test_data.fixture("primitives.xml", nworld=nworld)
    rc = mjw.create_render_context(mjm, nworld=nworld, cam_res=(64, 64), use_textures=False)

    self.assertIsNotNone(rc)
    self.assertEqual(rc.nrender, mjm.ncam)

    self.assertEqual(rc.lower.shape, (nworld * rc.bvh_ngeom,), "lower")
    self.assertEqual(rc.upper.shape, (nworld * rc.bvh_ngeom,), "upper")
    self.assertEqual(rc.group.shape, (nworld * rc.bvh_ngeom,), "group")
    self.assertEqual(rc.group_root.shape, (nworld,), "group_root")

    self.assertIsNotNone(rc.bvh_id)
    self.assertNotEqual(rc.bvh_id, 0, "bvh_id")

    group_np = rc.group.numpy()
    _assert_eq(group_np, np.repeat(np.arange(nworld), rc.bvh_ngeom), "render context group values")

  def test_use_textures_flag(self):
    """create_render_context honors use_textures: skip texture materialization when False."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <texture name="tex" type="2d" builtin="flat" rgb1="1 0 0" width="4" height="4"/>
        <material name="mat" texture="tex"/>
      </asset>
      <worldbody>
        <camera name="cam" pos="0 -3 2" xyaxes="1 0 0 0 0.6 0.8" resolution="16 16" output="rgb"/>
        <geom type="plane" size="5 5 0.1" material="mat"/>
        <geom type="sphere" size="0.5" pos="0 0 1" material="mat"/>
      </worldbody>
    </mujoco>
    """
    )
    self.assertGreater(mjm.ntex, 0, "test model must contain at least one texture")

    rc_off = mjw.create_render_context(mjm, cam_res=(16, 16), use_textures=False)
    self.assertEqual(len(rc_off.textures_registry), 0, "no textures should be created when use_textures=False")
    self.assertFalse(rc_off.use_textures)

    rc_on = mjw.create_render_context(mjm, cam_res=(16, 16), use_textures=True)
    self.assertEqual(len(rc_on.textures_registry), mjm.ntex, "all model textures should be created when use_textures=True")
    self.assertTrue(rc_on.use_textures)

  def test_output_buffers(self):
    """Test that the output rgb and depth buffers have correct shapes and addresses."""
    mjm, mjd, m, d = test_data.fixture(xml=_CAMERA_TEST_XML)
    width, height = 32, 24
    rc = mjw.create_render_context(mjm, cam_res=(width, height), render_rgb=True, render_depth=True)

    expected_total = 3 * width * height

    self.assertEqual(rc.nrender, 3, "nrender")
    self.assertEqual(rc.rgb_data.shape, (1, expected_total), "rgb_data")
    self.assertEqual(rc.depth_data.shape, (1, expected_total), "depth_data")

    rgb_adr = rc.rgb_adr.numpy()
    depth_adr = rc.depth_adr.numpy()
    _assert_eq(rgb_adr, [0, width * height, 2 * width * height], "rgb_adr")
    _assert_eq(depth_adr, [0, width * height, 2 * width * height], "depth_adr")

  def test_heterogeneous_camera(self):
    """Tests render context with different resolutions and output."""
    mjm, mjd, m, d = test_data.fixture(xml=_CAMERA_TEST_XML)
    cam_res = [(64, 64), (32, 32), (16, 16)]
    rc = mjw.create_render_context(mjm, cam_res=cam_res, render_rgb=True, render_depth=True)

    self.assertEqual(rc.nrender, 3, "nrender")
    _assert_eq(rc.cam_res.numpy(), cam_res, "cam_res")

    expected_total = 64 * 64 + 32 * 32 + 16 * 16
    self.assertEqual(rc.rgb_data.shape, (1, expected_total), "rgb_data")
    self.assertEqual(rc.depth_data.shape, (1, expected_total), "depth_data")

    rgb_adr = rc.rgb_adr.numpy()
    depth_adr = rc.depth_adr.numpy()
    _assert_eq(rgb_adr, [0, 64 * 64, 64 * 64 + 32 * 32], "rgb_adr")
    _assert_eq(depth_adr, [0, 64 * 64, 64 * 64 + 32 * 32], "depth_adr")

    # Test that results are same when reading from mjmodel fields loaded through xml
    rc_xml = mjw.create_render_context(mjm, render_rgb=True, render_depth=True)
    self.assertEqual(rc.rgb_data.shape, rc_xml.rgb_data.shape, "rgb_data")
    self.assertEqual(rc.depth_data.shape, rc_xml.depth_data.shape, "depth_data")
    _assert_eq(rc.rgb_adr.numpy(), rc_xml.rgb_adr.numpy(), "rgb_adr")
    _assert_eq(rc.depth_adr.numpy(), rc_xml.depth_adr.numpy(), "depth_adr")

  def test_cam_active_filtering(self):
    mjm, mjd, m, d = test_data.fixture(xml=_CAMERA_TEST_XML)
    width, height = 32, 32

    rc = mjw.create_render_context(mjm, cam_res=(width, height), cam_active=[True, False, True])

    self.assertEqual(rc.nrender, 2, "nrender")

    expected_total = 2 * width * height
    self.assertEqual(rc.rgb_data.shape, (1, expected_total), "rgb_data")

  def test_cam_active_empty(self):
    """Tests that an empty cam_active selects no cameras, whether or not the model has any."""
    mjm_nocam = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <geom type="sphere" size="0.5"/>
      </worldbody>
    </mujoco>
    """)
    self.assertEqual(mjm_nocam.ncam, 0, "ncam")
    self.assertEqual(mjw.create_render_context(mjm_nocam, cam_active=[]).nrender, 0, "nrender")

    mjm = mujoco.MjModel.from_xml_string(_CAMERA_TEST_XML)
    self.assertEqual(mjw.create_render_context(mjm, cam_active=[]).nrender, 0, "nrender")
    self.assertEqual(mjw.create_render_context(mjm, cam_active=[False] * mjm.ncam).nrender, 0, "nrender")

  def test_rgb_only_and_depth_only(self):
    """Test that disabling rgb or depth correctly reduces the shape and invalidates the address."""
    mjm, mjd, m, d = test_data.fixture(xml=_CAMERA_TEST_XML)
    width, height = 32, 32
    pixels = width * height

    rc = mjw.create_render_context(
      mjm,
      cam_res=(width, height),
      render_rgb=[True, False, True],
      render_depth=[False, True, True],
    )

    self.assertEqual(rc.rgb_data.shape, (1, 2 * pixels), "rgb_data")
    self.assertEqual(rc.depth_data.shape, (1, 2 * pixels), "depth_data")
    _assert_eq(rc.rgb_adr.numpy(), [0, -1, pixels], "rgb_adr")
    _assert_eq(rc.depth_adr.numpy(), [-1, 0, pixels], "depth_adr")
    _assert_eq(rc.render_rgb.numpy(), [True, False, True], "render_rgb")
    _assert_eq(rc.render_depth.numpy(), [False, True, True], "render_depth")

    # Test that results are same when reading from mjmodel fields loaded through xml
    rc_xml = mjw.create_render_context(mjm, cam_res=(width, height))
    self.assertEqual(rc.rgb_data.shape, rc_xml.rgb_data.shape, "rgb_data")
    self.assertEqual(rc.depth_data.shape, rc_xml.depth_data.shape, "depth_data")
    _assert_eq(rc.rgb_adr.numpy(), rc_xml.rgb_adr.numpy(), "rgb_adr")
    _assert_eq(rc.depth_adr.numpy(), rc_xml.depth_adr.numpy(), "depth_adr")
    _assert_eq(rc.render_rgb.numpy(), rc_xml.render_rgb.numpy(), "render_rgb")
    _assert_eq(rc.render_depth.numpy(), rc_xml.render_depth.numpy(), "render_depth")

  def test_segmentation_from_camera_output(self):
    """Segmentation auto-detected from camera output attribute in XML."""
    xml = """
    <mujoco>
      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <geom type="plane" size="10 10 0.1"/>
        <geom type="sphere" size="0.2" pos="0 0 0.5" rgba="1 0 0 1"/>
        <flexcomp type="grid" count="2 2 1" spacing="0.1 0.1 0.1" pos="-0.1 -0.1 0.7"
                  radius="0.02" name="cloth" dim="2" mass="0.1">
          <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001"
                   selfcollide="none" conaffinity="1" contype="1"/>
          <edge damping="0.01"/>
        </flexcomp>
        <camera name="cam" pos="0 -1 0.5" xyaxes="1 0 0 0 0 1"
                resolution="32 32" output="segmentation"/>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    self.assertEqual(mjm.nflex, 1, "nflex")
    rc = mjw.create_render_context(mjm, nworld=1, cam_res=(32, 32))
    pixels = 32 * 32

    self.assertEqual(rc.seg_data.shape, (1, pixels), "seg_data")
    _assert_eq(rc.seg_adr.numpy(), [0], "seg_adr")
    _assert_eq(rc.render_seg.numpy(), [True], "render_seg")

  def test_render_context_with_textures(self):
    mjm, mjd, m, d = test_data.fixture("mug/mug.xml")
    rc = mjw.create_render_context(mjm, render_rgb=True, render_depth=True, use_textures=True)
    self.assertTrue(rc.use_textures, "use_textures")
    self.assertEqual(rc.textures.shape, (mjm.ntex,), "textures")

  def test_splat_transmittance_configuration(self):
    mjm, _, _, _ = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <camera/>
          <geom size="0.1"/>
        </worldbody>
      </mujoco>
    """
    )
    rc = mjw.create_render_context(mjm)
    self.assertEqual(rc.splat_min_transmittance, 0.005)
    self.assertEqual(rc.splat_depth_transmittance_threshold, 0.1)

    rc = mjw.create_render_context(
      mjm,
      splat_min_transmittance=np.float32(0.01),
      splat_depth_transmittance_threshold=np.float32(0.25),
    )
    self.assertAlmostEqual(rc.splat_min_transmittance, 0.01)
    self.assertAlmostEqual(rc.splat_depth_transmittance_threshold, 0.25)
    self.assertIsInstance(rc.splat_min_transmittance, float)
    self.assertIsInstance(rc.splat_depth_transmittance_threshold, float)

    for parameter in ("splat_min_transmittance", "splat_depth_transmittance_threshold"):
      for value in (-0.1, 0.0, 1.0, 1.1, np.nan, np.inf):
        with self.subTest(parameter=parameter, value=value):
          with self.assertRaisesRegex(ValueError, "strictly between 0 and 1"):
            mjw.create_render_context(mjm, **{parameter: value})

    with self.assertRaisesRegex(ValueError, "greater than or equal to"):
      mjw.create_render_context(
        mjm,
        splat_min_transmittance=0.2,
        splat_depth_transmittance_threshold=0.1,
      )

  def test_texture_by_reference(self):
    """A by-reference texture uploads the same pixels as its eager compile."""
    path = os.path.join(os.path.dirname(test_data.__file__), "mug", "mug.xml")
    mjm = mujoco.MjModel.from_xml_path(path)
    spec = mujoco.MjSpec.from_file(path)
    spec.compiler.passthrough = mujoco.mjtPassthrough.mjPASSTHROUGH_TEXTURES
    mjm_ref = spec.compile()
    self.assertEqual(mjm_ref.tex_adr[0], -1, "tex_adr")
    self.assertEqual(mjm_ref.ntexdata, 0, "ntexdata")

    np.testing.assert_array_equal(render_util.texture_pixels(mjm_ref, 0), render_util.texture_pixels(mjm, 0))
    tex, tex_ref = render_util.create_warp_texture(mjm, 0), render_util.create_warp_texture(mjm_ref, 0)
    self.assertEqual((tex_ref.width, tex_ref.height), (tex.width, tex.height), "texture size")
    data, data_ref = (np.zeros((tex.height, tex.width, 4), dtype=np.float32) for _ in range(2))
    tex.copy_to(data)
    tex_ref.copy_to(data_ref)
    self.assertGreater(np.count_nonzero(data), 0, "texture data")
    np.testing.assert_array_equal(data_ref, data)

    rc = mjw.create_render_context(mjm_ref, render_rgb=True, use_textures=True)
    self.assertEqual(rc.textures.shape, (mjm.ntex,), "textures")

    # a file that cannot be loaded raises with the error text
    mjm_missing = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <compiler passthrough="textures"/>
      <asset>
        <texture name="tex" type="2d" file="/nonexistent/missing.png"/>
        <material name="mat" texture="tex"/>
      </asset>
      <worldbody>
        <camera pos="0 -3 2" xyaxes="1 0 0 0 0.6 0.8"/>
        <geom type="sphere" size="0.5" material="mat"/>
      </worldbody>
    </mujoco>
    """)
    with self.assertRaisesRegex(ValueError, "missing.png"):
      mjw.create_render_context(mjm_missing, cam_res=(16, 16), use_textures=True)

  def test_render_context_lighting_flags(self):
    mjm, _, _, _ = test_data.fixture(
      xml="""
      <mujoco>
        <visual>
          <headlight active="0" ambient="0.2 0.3 0.4" diffuse="0.5 0.6 0.7" specular="0.8 0.9 1.0"/>
        </visual>
        <worldbody>
          <light pos="0 0 3" dir="0 0 -1" attenuation="1 0.1 0.05" cutoff="25"/>
          <geom type="sphere" size="0.3"/>
        </worldbody>
      </mujoco>
      """
    )
    rc = mjw.create_render_context(
      mjm,
      cam_res=(32, 32),
      render_rgb=True,
      use_shadows=False,
      use_ambient_lighting=False,
      enable_specular=False,
      enable_emission=False,
      enable_per_light_ambient=False,
    )
    self.assertFalse(rc.use_shadows)
    self.assertFalse(rc.use_ambient_lighting)
    self.assertFalse(rc.enable_specular)
    self.assertFalse(rc.enable_emission)
    self.assertFalse(rc.enable_per_light_ambient)
    self.assertFalse(rc.headlight_active)
    self.assertFalse(rc.light_attenuation_is_default)
    self.assertTrue(rc.has_spot_lights)
    _assert_eq(np.asarray(rc.headlight_ambient), mjm.vis.headlight.ambient, "headlight_ambient")
    _assert_eq(np.asarray(rc.headlight_diffuse), mjm.vis.headlight.diffuse, "headlight_diffuse")
    _assert_eq(np.asarray(rc.headlight_specular), mjm.vis.headlight.specular, "headlight_specular")


if __name__ == "__main__":
  wp.init()
  absltest.main()
