# Copyright 2025 The Newton Developers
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
"""Tests the collision driver."""

import dataclasses
from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import BroadphaseType
from mujoco_warp import DisableBit
from mujoco_warp import GeomType
from mujoco_warp import test_data
from mujoco_warp._src import collision_convex
from mujoco_warp._src import collision_sdf
from mujoco_warp._src import types
from mujoco_warp._src import util_pkg
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_driver import MJ_COLLISION_TABLE
from mujoco_warp._src.collision_driver import prepare_collision_context
from mujoco_warp._src.collision_primitive import plane_convex
from mujoco_warp._src.collision_sdf import VolumeData
from mujoco_warp._src.collision_sdf import _find_oct_leaf
from mujoco_warp._src.collision_sdf import _oct_dist_grad_box
from mujoco_warp._src.collision_sdf import box_project
from mujoco_warp._src.collision_sdf import ellipsoid
from mujoco_warp._src.collision_sdf import get_sdf_params
from mujoco_warp._src.collision_sdf import grad_box
from mujoco_warp._src.collision_sdf import grad_ellipsoid
from mujoco_warp._src.collision_sdf import sample_volume_grad
from mujoco_warp._src.collision_sdf import sample_volume_sdf
from mujoco_warp._src.collision_sdf import sdf
from mujoco_warp._src.collision_sdf import sdf_grad
from mujoco_warp._src.math import upper_trid_index
from mujoco_warp._src.types import CollisionType
from mujoco_warp.test_data.collision_sdf.utils import register_sdf_plugins

_TOLERANCE = 5e-5
_UNIT_CUBE_VERTS = (
  "-0.5 -0.5 -0.5  0.5 -0.5 -0.5  -0.5 0.5 -0.5  0.5 0.5 -0.5  -0.5 -0.5 0.5  0.5 -0.5 0.5  -0.5 0.5 0.5  0.5 0.5 0.5"
)


def _run_collision(m, d):
  d.nacon.fill_(-1)
  d.contact.dist.fill_(wp.inf)
  d.contact.pos.fill_(wp.inf)
  d.contact.frame.fill_(wp.inf)
  mjw.collision(m, d)
  nacon = int(d.nacon.numpy()[0])
  return (
    nacon,
    d.contact.dist.numpy()[:nacon],
    d.contact.pos.numpy()[:nacon],
    d.contact.frame.numpy()[:nacon, 0],
  )


@wp.kernel(enable_backward=False)
def plane_convex_test(convex_in: Geom, dist_out: wp.array[wp.vec4]):
  dist, pos, normal = plane_convex(wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0), convex_in, 0.0)
  dist_out[0] = dist


@wp.kernel(enable_backward=False)
def volume_gradient_test(volume: VolumeData, result_out: wp.array[wp.vec3]):
  result_out[0] = sample_volume_grad(wp.vec3(0.0), volume)


@wp.kernel(enable_backward=False)
def volume_missing_octree_test(
  # Model:
  oct_child: wp.array[types.vec8i],
  oct_aabb: wp.array2d[wp.vec3],
  oct_coeff: wp.array[types.vec8],
  mesh_octadr: wp.array[int],
  plugin: wp.array[int],
  plugin_attr: wp.array[types.vec_pluginattr],
  # Out:
  valid_out: wp.array[int],
  dist_out: wp.array[float],
  grad_out: wp.array[wp.vec3],
  oob_node_out: wp.array[int],
  neg_root_node_out: wp.array[int],
  oob_dist_out: wp.array[float],
  oob_grad_out: wp.array[wp.vec3],
):
  attr, plugin_idx, volume_data, mesh_data = get_sdf_params(
    oct_child,
    oct_aabb,
    oct_coeff,
    mesh_octadr,
    plugin,
    plugin_attr,
    types.GeomType.SDF,
    wp.vec3(1.0),
    -1,
    0,
  )
  valid_out[0] = 1 if volume_data.valid else 0
  dist_out[0] = sdf(types.GeomType.SDF, wp.vec3(0.0), attr, plugin_idx, volume_data, mesh_data)
  grad_out[0] = sdf_grad(types.GeomType.SDF, wp.vec3(0.0), attr, plugin_idx, volume_data, mesh_data)

  # Construct oob_volume in-kernel; passing VolumeData as a kernel param with multiple
  # sample_volume_sdf call sites triggers CUDA illegal memory access in NVRTC 12.9.
  oob_volume = VolumeData()
  oob_volume.center = wp.vec3(0.0)
  oob_volume.half_size = wp.vec3(0.1)
  oob_volume.oct_child = oct_child
  oob_volume.oct_aabb = oct_aabb
  oob_volume.oct_coeff = oct_coeff
  oob_volume.root = 0
  oob_volume.valid = True

  oob_node_out[0] = _find_oct_leaf(oob_volume.oct_child, oob_volume.oct_aabb, wp.vec3(0.0), 0)
  neg_root_node_out[0] = _find_oct_leaf(oob_volume.oct_child, oob_volume.oct_aabb, wp.vec3(0.0), -1)
  oob_dist_out[0] = sample_volume_sdf(wp.vec3(0.0), oob_volume)
  oob_grad_out[0] = sample_volume_grad(wp.vec3(0.0), oob_volume)


@wp.kernel(enable_backward=False)
def oct_dist_grad_box_test(
  # Model:
  oct_child: wp.array[types.vec8i],
  oct_aabb: wp.array2d[wp.vec3],
  oct_coeff: wp.array[types.vec8],
  # In:
  center: wp.vec3,
  half_size: wp.vec3,
  pts: wp.array[wp.vec3],
  max_dists: wp.array[float],
  # Out:
  dist_out: wp.array[float],
  grad_out: wp.array[wp.vec3],
  ref_dist_out: wp.array[float],
  ref_grad_out: wp.array[wp.vec3],
):
  i = wp.tid()
  volume = VolumeData()
  volume.center = center
  volume.half_size = half_size
  volume.oct_child = oct_child
  volume.oct_aabb = oct_aabb
  volume.oct_coeff = oct_coeff
  volume.root = 0
  volume.valid = True

  d, g = _oct_dist_grad_box(oct_child, oct_aabb, oct_coeff, center, half_size, pts[i], 0, max_dists[i])
  dist_out[i] = d
  grad_out[i] = g
  ref_dist_out[i] = sample_volume_sdf(pts[i], volume)
  ref_grad_out[i] = sample_volume_grad(pts[i], volume)


@wp.kernel(enable_backward=False)
def primitive_sdf_singularities_test(
  # In:
  box_pts: wp.array[wp.vec3],
  # Out:
  box_grads_out: wp.array[wp.vec3],
  ellipsoid_dist_out: wp.array[float],
  ellipsoid_grad_out: wp.array[wp.vec3],
):
  size = wp.vec3(1.0, 2.0, 3.0)
  ellipsoid_dist_out[0] = ellipsoid(wp.vec3(0.0), size)
  ellipsoid_grad_out[0] = grad_ellipsoid(wp.vec3(0.0), size)
  for i in range(box_pts.shape[0]):
    box_grads_out[i] = grad_box(box_pts[i], size)


@wp.kernel(enable_backward=False)
def box_project_test(
  # In:
  center: wp.vec3,
  half_size: wp.vec3,
  pts: wp.array[wp.vec3],
  # Out:
  dists_out: wp.array[float],
  projected_out: wp.array[wp.vec3],
):
  tid = wp.tid()
  dist, projected = box_project(center, half_size, pts[tid])
  dists_out[tid] = dist
  projected_out[tid] = projected


@wp.kernel(enable_backward=False)
def oct_query_test(
  # Model:
  oct_child: wp.array[types.vec8i],
  oct_aabb: wp.array2d[wp.vec3],
  oct_coeff: wp.array[types.vec8],
  # In:
  root: int,
  check_node: bool,
  pts: wp.array[wp.vec3],
  # Out:
  node_out: wp.array[int],
  dist_out: wp.array[float],
  grad_out: wp.array[wp.vec3],
  vol_dist_out: wp.array[float],
  vol_grad_out: wp.array[wp.vec3],
):
  tid = wp.tid()
  p = pts[tid]
  if check_node:
    node_out[tid] = _find_oct_leaf(oct_child, oct_aabb, p, root)
  else:
    node_out[tid] = -1
  dist_out[tid] = collision_sdf._oct_distance(oct_child, oct_aabb, oct_coeff, p, root)
  _, grad = collision_sdf._oct_dist_grad(oct_child, oct_aabb, oct_coeff, p, root, types.MJ_MAXVAL)
  grad_out[tid] = grad

  # Construct VolumeData in-kernel to avoid the NVRTC 12.9 issue on struct array params.
  volume = VolumeData()
  volume.center = oct_aabb[root, 0]
  volume.half_size = oct_aabb[root, 1]
  volume.oct_child = oct_child
  volume.oct_aabb = oct_aabb
  volume.oct_coeff = oct_coeff
  volume.root = root
  volume.valid = True
  vol_dist_out[tid] = sample_volume_sdf(p, volume)
  vol_grad_out[tid] = sample_volume_grad(p, volume)


def _query_depth1_octree(center, half_size, phi_fn, pts, check_node=False):
  """Builds a depth-1 octree at root=1 (float64 split, float32 AABBs) and queries pts."""
  c = np.asarray(center, dtype=np.float64)
  h = np.asarray(half_size, dtype=np.float64)
  lo = c - h
  hi = c + h
  mid = 0.5 * (lo + hi)

  # Prepend a dummy node at index 0 so the tested octree exercises a non-zero root offset.
  children = [[-1] * 8, list(range(1, 9))]
  aabbs = [
    [[1e4, 1e4, 1e4], [1.0, 1.0, 1.0]],
    [0.5 * (lo + hi), 0.5 * (hi - lo)],
  ]
  root_corners = np.array([[hi[k] if (j & (1 << k)) else lo[k] for k in range(3)] for j in range(8)])
  coeffs = [[999.0] * 8, phi_fn(root_corners)]

  for s in range(8):
    clo = np.array([mid[k] if (s & (1 << k)) else lo[k] for k in range(3)])
    chi = np.array([hi[k] if (s & (1 << k)) else mid[k] for k in range(3)])
    corners = np.array([[chi[k] if (j & (1 << k)) else clo[k] for k in range(3)] for j in range(8)])
    children.append([-1] * 8)
    aabbs.append([0.5 * (clo + chi), 0.5 * (chi - clo)])
    coeffs.append(phi_fn(corners))

  pts_arr = np.asarray(pts, dtype=np.float32)
  n = len(pts_arr)
  oct_child = wp.array(np.asarray(children, dtype=np.int32), dtype=types.vec8i)
  oct_aabb = wp.array(np.asarray(aabbs, dtype=np.float32), dtype=wp.vec3)
  oct_coeff = wp.array(np.asarray(coeffs, dtype=np.float32), dtype=types.vec8)
  node_out = wp.full(n, -2, dtype=int)
  dist_out = wp.full(n, wp.inf, dtype=float)
  grad_out = wp.full(n, wp.vec3(wp.inf), dtype=wp.vec3)
  vol_dist_out = wp.full(n, wp.inf, dtype=float)
  vol_grad_out = wp.full(n, wp.vec3(wp.inf), dtype=wp.vec3)
  wp.launch(
    oct_query_test,
    dim=n,
    inputs=[oct_child, oct_aabb, oct_coeff, 1, check_node, wp.array(pts_arr, dtype=wp.vec3)],
    outputs=[node_out, dist_out, grad_out, vol_dist_out, vol_grad_out],
  )
  return node_out.numpy(), dist_out.numpy(), grad_out.numpy(), vol_dist_out.numpy(), vol_grad_out.numpy()


@wp.kernel(enable_backward=False)
def mesh_closest_signed_point_test(
  # Model:
  bvh_child: wp.array[wp.vec2i],
  bvh_nodeid: wp.array[int],
  bvh_aabb: wp.array2d[wp.vec3],
  mesh_vertadr: wp.array[int],
  mesh_faceadr: wp.array[int],
  mesh_bvhadr: wp.array[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_face: wp.array[wp.vec3i],
  # In:
  mesh_ids: wp.array[int],
  pts: wp.array[wp.vec3],
  max_dist: float,
  r_ref: float,
  # Out:
  ok_out: wp.array[int],
  dist_out: wp.array[float],
  normal_out: wp.array[wp.vec3],
):
  tid = wp.tid()
  mid = mesh_ids[tid]
  ok, dist, normal = collision_sdf._mesh_closest_signed_point(
    bvh_child,
    bvh_nodeid,
    bvh_aabb,
    mesh_vertadr,
    mesh_faceadr,
    mesh_vert,
    mesh_face,
    mid,
    mesh_bvhadr[mid],
    pts[tid],
    max_dist,
    r_ref,
  )
  ok_out[tid] = ok
  dist_out[tid] = dist
  normal_out[tid] = normal


def _assert_eq(a, b, name):
  tol = _TOLERANCE * 10
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


class CollisionTest(parameterized.TestCase):
  """Tests the collision contact functions."""

  _SDF_SDF = {
    "_NUT_NUT": """
<mujoco>
  <extension>
    <plugin plugin="mujoco.sdf.nut">
      <instance name="nut1">
        <config key="radius" value="0.27"/>
      </instance>
      <instance name="nut2">
        <config key="radius" value="0.27"/>
      </instance>
    </plugin>
  </extension>
  <compiler autolimits="true"/>
  <option sdf_iterations="10"/> <!-- Increased for better collision accuracy -->
  <asset>
    <mesh name="nut_mesh1">
      <plugin instance="nut1"/>
    </mesh>
    <mesh name="nut_mesh2">
      <plugin instance="nut2"/>
    </mesh>
  </asset>
  <worldbody>
    <!-- First nut (floating) -->
    <body pos="0 0 0.5">
      <joint type="free"/>
      <geom type="sdf" name="nut1" mesh="nut_mesh1" rgba="0.83 0.68 0.4 1">
        <plugin instance="nut1"/>
      </geom>
    </body>
    <!-- Second nut (positioned to intersect) -->
    <body pos="0 0 0.4">
      <geom type="sdf" name="nut2" mesh="nut_mesh2" rgba="0.9 0.4 0.2 1">
        <plugin instance="nut2"/>
      </geom>
    </body>
    <light name="left" pos="-1 0 2" cutoff="80"/>
    <light name="right" pos="1 0 2" cutoff="80"/>
  </worldbody>
</mujoco>
""",
    "NUT_BOLT": """<mujoco>
  <extension>
    <plugin plugin="mujoco.sdf.nut">
      <instance name="nut">
        <config key="radius" value="0.26"/>
      </instance>
    </plugin>
    <plugin plugin="mujoco.sdf.bolt">
      <instance name="bolt">
        <config key="radius" value="0.255"/>
      </instance>
    </plugin>
  </extension>

  <compiler autolimits="true"/>


  <visual>
    <map force="0.05"/>
  </visual>

  <asset>
    <mesh name="nut">
      <plugin instance="nut"/>
    </mesh>
    <mesh name="bolt">
      <plugin instance="bolt"/>
    </mesh>
  </asset>

  <option sdf_iterations="10" sdf_initpoints="20"/>

  <default>
    <geom solref="0.01 1" solimp=".95 .99 .0001" friction="0.01"/>
  </default>

  <statistic meansize=".1"/>

  <worldbody>
    <body pos="-0.0012496 0.00329058 0.830362" quat="-0.000212626 0.999996 -0.00200453 0.00185878">
      <joint type="free" damping="30"/>
      <geom type="sdf" name="nut" mesh="nut" rgba="0.83 0.68 0.4 1">
        <plugin instance="nut"/>
      </geom>
    </body>
    <body euler="180 0 0">
      <geom type="sdf" name="bolt" mesh="bolt" rgba="0.7 0.7 0.7 1">
        <plugin instance="bolt"/>
      </geom>
    </body>
    <light name="left" pos="-1 0 2" cutoff="80"/>
    <light name="right" pos="1 0 2" cutoff="80"/>
  </worldbody>
</mujoco>
""",
  }
  _FIXTURES = {
    "box_plane": """
        <mujoco>
          <worldbody>
            <geom size="40 40 40" type="plane"/>
            <body pos="0 0 0.3" euler="45 0 0">
              <freejoint/>
              <geom size="0.5 0.5 0.5" type="box"/>
            </body>
          </worldbody>
        </mujoco>
      """,
    "box_box_vf": """
        <mujoco>
          <worldbody>
            <body pos="0 -0.2 1.2" euler="44 46 0">
              <freejoint/>
              <geom size="0.6 0.4 0.7" type="box"/>
            </body>
            <body pos="0 0 0" euler="0 0 0">
              <geom size="0.5 0.5 0.5" type="box"/>
            </body>
          </worldbody>
        </mujoco>
      """,
    "box_box_vf_flat": """
        <mujoco>
          <worldbody>
            <body pos="0 0 0" >
              <geom size="0.6 0.6 0.5" type="box"/>
            </body>
            <body pos="-.28 0.4 1.199" >
              <freejoint/>
              <geom size="0.6 0.4 0.7" type="box"/>
            </body>
          </worldbody>
        </mujoco>
      """,
    "box_box_ee": """
        <mujoco>
          <worldbody>
            <body pos="0 0 0" euler="0 45 0">
              <geom size="0.5 0.5 0.5" type="box"/>
            </body>
            <body pos="0 0 1.6" euler="44 0 90">
              <freejoint/>
              <geom size="0.6 0.4 0.7" type="box"/>
            </body>
          </worldbody>
        </mujoco>
      """,
    "box_box_ee_deep": """
        <mujoco>
          <worldbody>
            <body pos="0 0 0" euler="0 74 0">
              <geom size="0.4 0.45 0.4" type="box"/>
            </body>
            <body pos="0 0 1.2" euler="24 0 90">
              <freejoint/>
              <geom size="0.6 0.4 0.7" type="box"/>
            </body>
          </worldbody>
        </mujoco>
      """,
    "plane_sphere": """
        <mujoco>
          <worldbody>
            <geom size="40 40 40" type="plane"/>
            <body pos="0 0 0.2" euler="45 0 0">
              <freejoint/>
              <geom size="0.5" type="sphere"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "plane_ellipsoid": """
        <mujoco>
          <worldbody>
            <geom type="plane" size="10 10 .001"/>
            <body pos="0 0 .299">
              <geom type="ellipsoid" size=".1 .2 .3"/>
              <freejoint/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "plane_capsule": """
        <mujoco>
          <worldbody>
            <geom size="40 40 40" type="plane"/>
            <body pos="0 0 0.0" euler="30 30 0">
              <freejoint/>
              <geom size="0.05 0.05" type="capsule"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "plane_capsule_steep": """
        <mujoco>
          <worldbody>
            <geom size="40 40 40" type="plane"/>
            <body euler="15 10 0">
              <freejoint/>
              <geom size="0.05 0.05" type="capsule"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "plane_capsule_vertical": """
        <mujoco>
          <worldbody>
            <geom size="40 40 40" type="plane"/>
            <body pos="0 0 0.02">
              <freejoint/>
              <geom size="0.05 0.05" type="capsule"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "convex_convex": """
        <mujoco>
          <asset>
            <mesh name="poly"
            vertex="0.3 0 0  0 0.5 0  -0.3 0 0  0 -0.5 0  0 -1 1  0 1 1"
            face="0 1 5  0 5 4  0 4 3  3 4 2  2 4 5  1 2 5  0 2 1  0 3 2"/>
          </asset>
          <worldbody>
            <body pos="0.0 2.0 0.35" euler="0 0 90">
              <freejoint/>
              <geom size="0.2 0.2 0.2" type="mesh" mesh="poly"/>
            </body>
            <body pos="0.0 2.0 2.281" euler="180 0 0">
              <freejoint/>
              <geom size="0.2 0.2 0.2" type="mesh" mesh="poly"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "capsule_capsule": """
        <mujoco model="two_capsules">
          <worldbody>
            <body>
              <joint type="free"/>
              <geom fromto="0.62235904  0.58846647 0.651046 1.5330081 0.33564585 0.977849"
               size="0.05" type="capsule"/>
            </body>
            <body>
              <joint type="free"/>
              <geom fromto="0.5505271 0.60345304 0.476661 1.3900293 0.30709633 0.932082"
               size="0.05" type="capsule"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "capsule_capsule_parallel_axes": """
        <mujoco>
          <worldbody>
            <body pos="-0.09 0 0">
              <joint type="free"/>
              <geom size="0.1 1" type="capsule"/>
            </body>
            <body pos="0.09 0 0">
              <joint type="free"/>
              <geom size="0.1 1" type="capsule"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "sphere_sphere": """
        <mujoco>
          <worldbody>
            <body>
              <joint type="free"/>
              <geom pos="0 0 0" size="0.2" type="sphere"/>
            </body>
            <body >
              <joint type="free"/>
              <geom pos="0 0.3 0" size="0.11" type="sphere"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "sphere_capsule": """
        <mujoco>
          <worldbody>
            <body>
              <joint type="free"/>
              <geom pos="0 0 0" size="0.25" type="sphere"/>
            </body>
            <body>
              <joint type="free"/>
              <geom fromto="0.3 0 0 0.7 0 0" size="0.1" type="capsule"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "sphere_cylinder_corner": """
        <mujoco>
          <worldbody>
            <body>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
              <geom size="0.1" type="sphere" pos=".33 0 0"/>
            </body>
            <body>
              <geom size="0.15 0.2" type="cylinder" euler="30 45 0"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "sphere_cylinder_cap": """
        <mujoco>
          <worldbody>
            <body>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
              <geom size="0.1" type="sphere" pos=".26 -.14 .1"/>
            </body>
            <body>
              <geom size="0.15 0.2" type="cylinder" euler="30 45 0"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "sphere_cylinder_side": """
        <mujoco>
          <worldbody>
            <body>
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide" axis="0 0 1"/>
              <geom size="0.1" type="sphere" pos="0 -.26 0"/>
            </body>
            <body>
              <geom size="0.15 0.2" type="cylinder" euler="30 45 0"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "plane_cylinder_1": """
        <mujoco>
          <worldbody>
            <geom size="40 40 40" type="plane" euler="3 0 0"/>
            <body pos="0 0 0.1" euler="30 30 0">
              <freejoint/>
              <geom size="0.05 0.1" type="cylinder"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "plane_cylinder_2": """
        <mujoco>
          <worldbody>
            <geom size="40 40 40" type="plane" euler="3 0 0"/>
            <body pos="0.2 0 0.04" euler="90 0 0">
              <freejoint/>
              <geom size="0.05 0.1" type="cylinder"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "plane_cylinder_3": """
        <mujoco>
          <worldbody>
            <geom size="40 40 40" type="plane" euler="3 0 0"/>
            <body pos="0.5 0 0.1" euler="3 0 0">
              <freejoint/>
              <geom size="0.05 0.1" type="cylinder"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "mesh_plane_simple": """
        <mujoco>
          <asset>
            <mesh name="cube" vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
          </asset>
          <worldbody>
            <geom size="40 40 40" type="plane"/>
            <body pos="0 0 1" euler="45 0 0">
              <freejoint/>
              <geom type="mesh" mesh="cube"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "mesh_plane_complex": """
        <mujoco>
          <asset>
            <mesh name="poly"
            vertex="
              0.5 0.0 0.0   0.4 0.3 0.0   0.2 0.45 0.0   0.0 0.5 0.0
              -0.2 0.45 0.0  -0.4 0.3 0.0  -0.5 0.0 0.0  -0.4 -0.3 0.0
              -0.2 -0.45 0.0  0.0 -0.5 0.0  0.2 -0.45 0.0  0.4 -0.3 0.0
              0.0 0.0 1.0
            "
            face="
              0 1 12  1 2 12  2 3 12  3 4 12  4 5 12  5 6 12
              6 7 12  7 8 12  8 9 12  9 10 12  10 11 12  11 0 12
              0 1 2  0 2 3  0 3 4  0 4 5  0 5 6  0 6 7  0 7 8  0 8 9  0 9 10  0 10 11  0 11 1
            "/>
          </asset>
          <worldbody>
            <geom size="40 40 40" type="plane"/>
            <!-- Avoid equally aligned faces whose normals tie in float32. -->
            <body pos="0.0 2.0 0.0" euler="89 88 0">
              <freejoint/>
              <geom size="0.2 0.2 0.2" type="mesh" mesh="poly"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    # bottom face 0.2 mm into the plane, a wider rim 0.3 mm above it:
    # the rim is within 1 mm of the deepest vertex
    "mesh_plane_rim_above_plane": """
        <mujoco>
          <asset>
            <mesh name="plate"
            vertex="
              -0.01 -0.01 -0.0002  0.01 -0.01 -0.0002  0.01 0.01 -0.0002  -0.01 0.01 -0.0002
              -0.05 -0.05 0.0003   0.05 -0.05 0.0003   0.05 0.05 0.0003   -0.05 0.05 0.0003
            "/>
          </asset>
          <worldbody>
            <geom size="40 40 40" type="plane"/>
            <body>
              <freejoint/>
              <geom type="mesh" mesh="plate"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    # a plate tilted 3 degrees, its bottom face 1 to 6 mm into the plane:
    # the shallow edge is more than 1 mm above the deepest vertex
    "mesh_plane_tilted_plate": """
        <mujoco>
          <asset>
            <mesh name="plate"
            vertex="
              -0.05 -0.05 -0.005  0.05 -0.05 -0.005  0.05 0.05 -0.005  -0.05 0.05 -0.005
              -0.05 -0.05 0.005   0.05 -0.05 0.005   0.05 0.05 0.005   -0.05 0.05 0.005
            "/>
          </asset>
          <worldbody>
            <geom size="40 40 40" type="plane"/>
            <body pos="0 0 0.0014" euler="3 0 0">
              <freejoint/>
              <geom type="mesh" mesh="plate"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    # the same plate with an octagonal top face: 12 vertices, the graph search
    "mesh_plane_tilted_plate_graph": """
        <mujoco>
          <asset>
            <mesh name="plate"
            vertex="
              -0.05 -0.05 -0.005  0.05 -0.05 -0.005  0.05 0.05 -0.005  -0.05 0.05 -0.005
              0.045 0.0 0.005  0.0318 0.0318 0.005  0.0 0.045 0.005  -0.0318 0.0318 0.005
              -0.045 0.0 0.005  -0.0318 -0.0318 0.005  0.0 -0.045 0.005  0.0318 -0.0318 0.005
            "/>
          </asset>
          <worldbody>
            <geom size="40 40 40" type="plane"/>
            <body pos="0 0 0.0014" euler="3 0 0">
              <freejoint/>
              <geom type="mesh" mesh="plate"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "sphere_box_shallow": """
        <mujoco>
          <worldbody>
            <geom type="box" pos="0 0 0" size=".5 .5 .5" />
            <body pos="-0.6 -0.6 0.7">
              <geom type="sphere" size="0.5"/>
              <freejoint/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "sphere_box_deep": """
        <mujoco>
          <worldbody>
            <geom type="box" pos="0 0 0" size=".5 .5 .5" />
            <body pos="-0.6 -0.6 0.7">
              <geom type="sphere" size="0.5"/>
              <freejoint/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "capsule_box_edge": """
        <mujoco>
          <worldbody>
            <geom type="box" pos="0 0 0" size=".5 .4 .9" />
            <body pos="0.4 0.2 0.8" euler="0 -40 0" >
              <geom type="capsule" size="0.5 0.8"/>
              <freejoint/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "capsule_box_corner": """
        <mujoco>
          <worldbody>
            <geom type="box" pos="0 0 0" size=".5 .55 .6" />
            <body pos="0.55 0.6 0.65" euler="0 0 0" >
              <geom type="capsule" size="0.4 0.6"/>
              <freejoint/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "capsule_box_face_tip": """
        <mujoco>
          <worldbody>
            <geom type="box" pos="0 0 0" size=".5 .4 .9" />
            <body pos="0 0 1.5" >
              <geom type="capsule" size="0.5 0.8"/>
              <freejoint/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "capsule_box_face_flat": """
        <mujoco>
          <worldbody>
            <geom type="box" pos="0 0 0" size=".5 .7 .9" />
            <body pos="0.5 0.2 0.0" euler="0 0 0" >
              <geom type="capsule" size="0.2 0.4"/>
              <freejoint/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "capsule_box_skewer_face": """
        <mujoco>
          <worldbody>
            <geom type="box" size="0.4 0.3 0.2"/>
            <body pos="0 0.01 0.05">
              <geom type="capsule" size="0.1 0.5"/>
              <freejoint/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "capsule_box_skewer_edge": """
        <mujoco>
          <worldbody>
            <geom type="box" size="1 0.1 0.1"/>
            <body pos="0 0.01 0">
              <geom type="capsule" size="0.05 1" euler="45 0 0"/>
              <freejoint/>
            </body>
          </worldbody>
        </mujoco>
        """,
  }

  @classmethod
  def setUpClass(cls):
    register_sdf_plugins(mjw)

  def test_collision_func_table(self):
    """Tests that the collision table is in order."""
    in_order = True
    prev_idx = -1
    for pair in MJ_COLLISION_TABLE.keys():
      idx = upper_trid_index(len(GeomType), pair[0].value, pair[1].value)
      if pair[1] < pair[0] or idx <= prev_idx:
        in_order = False
      prev_idx = idx
    self.assertTrue(in_order)

  def test_ccd_grid_reuses_launch_module(self):
    """The occupancy query and CCD launch must share one compiled module."""
    device = wp.get_device()
    if not device.is_cuda:
      self.skipTest("CUDA occupancy queries are not used on CPU")

    # Match the production pure BOX-BOX cache key to reuse the already-compiled kernel.
    block_dim = types.BlockDim().convex_ccd
    warn_overflow = int(types.OverflowType.ALL)
    box = GeomType.BOX.value
    kernel = collision_convex.ccd_kernel_builder(box, box, 35, 16, True, block_dim, warn_overflow, False, False)
    collision_convex.ccd_grid_size(kernel, 1, device)
    occupancy_module = kernel.module.load(device)
    launch_module = kernel.module.load(device, block_dim=block_dim)
    self.assertIs(occupancy_module, launch_module)

  @absltest.skipIf(not wp.get_device().is_cuda, "the CPU keeps a scratch row per candidate")
  def test_ccd_scratch_row_per_thread(self):
    """Threads that reuse their scratch row find the contacts of a row per candidate."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <replicate count="6" offset=".15 0 0" euler="0 0 10">
            <body>
              <freejoint/>
              <geom type="box" size=".1 .1 .1"/>
            </body>
          </replicate>
          <replicate count="6" offset=".205 0 0">
            <body pos="0 1 0">
              <freejoint/>
              <geom type="box" size=".1 .1 .1" margin=".01"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
      nworld=128,
      nconmax=64,
    )
    device = d.ncollision.device

    qpos = d.qpos.numpy()
    qpos[:, 2::7] += np.linspace(0.0, 0.05, d.nworld)[:, None]
    d.qpos.assign(qpos)
    mjw.kinematics(m, d)

    contact = []
    for sm_count in (device.sm_count, 1):
      with mock.patch.object(device, "sm_count", sm_count):
        nrow = collision_convex._ccd_scratch_rows(m, d)
        d.contact.pos.fill_(wp.inf)
        d.contact.dist.fill_(wp.inf)
        mjw.collision(m, d)
      nacon = d.nacon.numpy()[0]
      worldid, pos, dist = d.contact.worldid.numpy()[:nacon], d.contact.pos.numpy()[:nacon], d.contact.dist.numpy()[:nacon]
      order = np.lexsort((*pos.T, worldid))
      contact.append((worldid[order], pos[order], dist[order]))

    # fewer rows than candidates, some penetrating and some within the margin
    self.assertLess(nrow, d.ncollision.numpy()[0])
    self.assertLess(contact[0][2].min(), 0.0)
    self.assertGreater(contact[0][2].max(), 0.0)
    for expected, actual in zip(*contact):
      np.testing.assert_array_equal(actual, expected)

  def test_hfield_scratch_row_per_thread(self):
    """Heightfield scan/resolve threads reusing scratch rows match one row per candidate."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <hfield name="hf" nrow="3" ncol="3" size="2 2 0.2 0.1"
                  elevation="0 0.2 0 0.2 0.5 0.2 0 0.2 0"/>
        </asset>
        <worldbody>
          <geom type="hfield" hfield="hf"/>
          <replicate count="4" offset="0.35 0 0">
            <body pos="-0.5 0 0.12">
              <freejoint/>
              <geom type="box" size="0.12 0.12 0.12"/>
            </body>
          </replicate>
          <replicate count="2" offset="0.5 0 0">
            <body pos="-0.2 0.5 0.08">
              <freejoint/>
              <geom type="capsule" size="0.06 0.15" euler="0 90 0"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
      nworld=4,
      nconmax=64,
    )

    qpos = d.qpos.numpy()
    qpos[:, 2::7] -= np.linspace(0.0, 0.04, d.nworld)[:, None]
    d.qpos.assign(qpos)
    mjw.kinematics(m, d)

    # On CUDA, _ccd_scratch_rows caps heightfield scratch rows by grid width, not naccdmax.
    d_cuda = mock.MagicMock(ncollision=mock.MagicMock(device=mock.MagicMock(is_cpu=False, sm_count=1)), naccdmax=1_000_000)
    self.assertLess(collision_convex._ccd_scratch_rows(m, d_cuda), d_cuda.naccdmax)

    contact = []
    for thread_rows in (False, True):
      with mock.patch.object(collision_convex, "_ccd_scratch_rows", lambda m_, d_: 2 if thread_rows else d_.naccdmax):
        d.contact.pos.fill_(wp.inf)
        d.contact.dist.fill_(wp.inf)
        d.contact.geom.fill_(-1)
        d.contact.worldid.fill_(-1)
        mjw.collision(m, d)
      nacon = int(d.nacon.numpy()[0])
      worldid = d.contact.worldid.numpy()[:nacon]
      geom = d.contact.geom.numpy()[:nacon]
      pos = d.contact.pos.numpy()[:nacon]
      dist = d.contact.dist.numpy()[:nacon]
      order = np.lexsort((dist, *pos.T, geom[:, 1], geom[:, 0], worldid))
      contact.append((worldid[order], geom[order], pos[order], dist[order]))

    hf_mask = contact[0][1][:, 0] == 0
    self.assertGreater(int(np.sum(hf_mask)), 24)
    self.assertLess(contact[0][3][hf_mask].min(), 0.0)
    for expected, actual in zip(*contact):
      np.testing.assert_array_equal(actual, expected)

  def test_native_ccd_disable_does_not_mutate_global_table(self):
    initial_type = MJ_COLLISION_TABLE[(GeomType.BOX, GeomType.BOX)]
    self.assertEqual(initial_type, CollisionType.CONVEX)

    _, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="body1" pos="0 0 0.51">
            <freejoint/>
            <geom name="box1" type="box" size="0.5 0.5 0.5"/>
          </body>
          <body name="body2" pos="0 0 1.49">
            <freejoint/>
            <geom name="box2" type="box" size="0.5 0.5 0.5"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    m.opt.disableflags |= DisableBit.NATIVECCD
    mjw.collision(m, d)

    self.assertEqual(MJ_COLLISION_TABLE[(GeomType.BOX, GeomType.BOX)], initial_type)

    m.opt.disableflags &= ~DisableBit.NATIVECCD
    d.nacon.fill_(-1)
    mjw.collision(m, d)
    self.assertEqual(d.nacon.numpy()[0], mjd.ncon)

  @parameterized.parameters(_SDF_SDF.keys())
  def test_sdf_collision(self, fixture):
    """Tests collisions with different geometries."""
    mjm, mjd, m, d = test_data.fixture(xml=self._SDF_SDF[fixture])

    mujoco.mj_collision(mjm, mjd)
    mjw.collision(m, d)
    self.assertGreater(d.nacon.numpy()[0], 0)
    # TODO(team): remove version check once mujoco >= 4.1.1 is required.
    if not util_pkg.check_version("mujoco>=4.1.1"):
      return
    for i in range(min(mjd.ncon, d.nacon.numpy()[0])):
      actual_dist = mjd.contact.dist[i]
      actual_pos = mjd.contact.pos[i]
      actual_frame = mjd.contact.frame[i][0:3]
      result = False
      test_dist = d.contact.dist.numpy()[i]
      test_pos = d.contact.pos.numpy()[i, :]
      test_frame = d.contact.frame.numpy()[i].flatten()[0:3]
      check_dist = np.allclose(actual_dist, test_dist, rtol=5e-2, atol=1.0e-1)
      check_frame = np.allclose(actual_frame, test_frame, rtol=5e-2, atol=1.0e-1)
      check_pos = np.allclose(actual_pos, test_pos, rtol=5e-2, atol=1.0e-1)
      result = check_dist
      np.testing.assert_equal(result, True, f"Contact {i} not found in Gjk results")

  @parameterized.parameters(_FIXTURES.keys())
  def test_collision(self, fixture):
    """Tests collisions with different geometries."""
    mjm, mjd, m, d = test_data.fixture(xml=self._FIXTURES[fixture])

    mujoco.mj_collision(mjm, mjd)
    mjw.collision(m, d)

    self.assertGreater(d.nacon.numpy()[0], 0)
    self.assertGreater(mjd.ncon, 0)

    for i in range(mjd.ncon):
      actual_dist = mjd.contact.dist[i]
      actual_pos = mjd.contact.pos[i]
      actual_frame = mjd.contact.frame[i]
      result = False
      for j in range(d.nacon.numpy()[0]):
        test_dist = d.contact.dist.numpy()[j]
        test_pos = d.contact.pos.numpy()[j, :]
        test_frame = d.contact.frame.numpy()[j].flatten()

        check_dist = np.allclose(actual_dist, test_dist, rtol=5e-2, atol=1.0e-2)
        check_pos = np.allclose(actual_pos, test_pos, rtol=5e-2, atol=1.0e-2)
        check_frame = np.allclose(actual_frame, test_frame, rtol=5e-2, atol=1.0e-2)
        if check_dist and check_pos and check_frame:
          result = True
          break
      np.testing.assert_equal(result, True, f"Contact {i} not found in Gjk results")

    self.assertEqual(d.nacon.numpy()[0], mjd.ncon)

  @parameterized.product(
    nworld=(1, 2),
    axes=(
      ("0 0 1", ".3 -.2 .9327"),
      (".4 .3 .866", ".47 .1 .877"),
      (".4 .3 .866", ".401 .3 .866"),
      ("0 0 1", "0 0 1"),
      ("1 1 1", "1 1 1"),
    ),
  )
  def test_plane_capsule_friction_frame(self, nworld, axes):
    """Match contacts by position and verify the entire orthonormal frame."""
    plane, capsule = axes
    # MuJoCo's (1, 0, 0) fallback tangent is not orthogonal to a tilted normal; compare the normal.
    frame_rows = 1 if axes == ("1 1 1", "1 1 1") else 3
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <default>
          <geom margin="1"/>
        </default>
        <worldbody>
          <geom type="plane" size="1 1 .1" zaxis="{plane}"/>
          <body pos="0 0 .1">
            <freejoint/>
            <geom type="capsule" size=".08 .2" zaxis="{capsule}" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    positions = d.qpos.numpy().copy()
    positions[:, :3] += np.arange(nworld)[:, None] * np.array([0.03, -0.01, 0.01])
    d.qpos.assign(positions)
    d.contact.pos.fill_(wp.inf)
    d.contact.dist.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    d.contact.worldid.fill_(-1)
    d.nacon.fill_(-1)
    mjw.forward(m, d)
    ncon = int(d.nacon.numpy()[0])
    worlds = d.contact.worldid.numpy()[:ncon]
    contact_pos = d.contact.pos.numpy()[:ncon]
    contact_dist = d.contact.dist.numpy()[:ncon]
    contact_frame = d.contact.frame.numpy()[:ncon]
    for world in range(nworld):
      ref = mujoco.MjData(mjm)
      ref.qpos[:] = positions[world]
      mujoco.mj_forward(mjm, ref)
      ids = np.flatnonzero(worlds == world)
      self.assertEqual(len(ids), ref.ncon)
      self.assertGreater(len(ids), 0)
      for index in ids:
        nearest = min(range(ref.ncon), key=lambda i: np.linalg.norm(ref.contact[i].pos - contact_pos[index]))
        contact = ref.contact[nearest]
        frame = contact_frame[index]
        np.testing.assert_allclose(contact_dist[index], contact.dist, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(contact_pos[index], contact.pos, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(frame[:frame_rows], contact.frame.reshape(3, 3)[:frame_rows], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-5, rtol=1e-5)

    if nworld == 2:
      self.assertFalse(np.allclose(contact_pos[worlds == 0], contact_pos[worlds == 1]))

  def test_plane_capsule_aligned_frame(self):
    """A capsule along a tilted normal gets MuJoCo's (1, 0, 0) tangent, projected, at any twist."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <default>
          <geom margin="1"/>
        </default>
        <worldbody>
          <geom type="plane" size="1 1 .1" zaxis="1 1 1"/>
          <body>
            <freejoint/>
            <geom type="capsule" size=".08 .2" zaxis="1 1 1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=8,
    )
    normal = np.ones(3) / np.sqrt(3)
    tangent = np.array([2.0, -1.0, -1.0]) / np.sqrt(6)  # (1, 0, 0) projected onto the plane
    # Twist each world's capsule about its own axis; rounding leaves it parallel to the normal.
    qpos, quat = d.qpos.numpy(), np.empty(4)
    for w in range(8):
      mujoco.mju_axisAngle2Quat(quat, normal, 0.4 * w)
      qpos[w, 3:7] = quat
    d.qpos.assign(qpos)
    d.contact.frame.fill_(wp.inf)
    d.contact.worldid.fill_(-1)
    d.nacon.fill_(-1)
    mjw.forward(m, d)
    ncon = int(d.nacon.numpy()[0])
    self.assertEqual(ncon, 16)
    frame = d.contact.frame.numpy()[:ncon]
    np.testing.assert_allclose(frame @ np.transpose(frame, (0, 2, 1)), np.broadcast_to(np.eye(3), frame.shape), atol=1e-5)
    np.testing.assert_allclose(frame[:, 0], np.broadcast_to(normal, (ncon, 3)), atol=1e-5)
    np.testing.assert_allclose(frame[:, 1], np.broadcast_to(tangent, (ncon, 3)), atol=1e-5)

  @parameterized.product(euler=((17, 23, 9), (11, 78, 4), (3, 0, 0)), nworld=(1, 2))
  def test_aligned_plane_cylinder_parity(self, euler, nworld):
    """Contact depth, position, and frame agree for rotated aligned pairs in each world."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0"/>
        <default>
          <geom condim="1"/>
        </default>
        <worldbody>
          <geom type="plane" size="2 2 .1" euler="{" ".join(map(str, euler))}"/>
          <body>
            <freejoint/>
            <geom type="cylinder" size=".05 .1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=8,
      njmax=32,
    )
    # Align the cylinder axis with the plane normal; world 1 sits higher along it.
    quat = mjm.geom_quat[0].copy()
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, quat)
    qpos = d.qpos.numpy()
    references = []
    for w in range(nworld):
      qpos[w, :3] = 0.015 * w * mat.reshape(3, 3)[:, 2]
      qpos[w, 3:7] = quat
      ref = mujoco.MjData(mjm)
      ref.qpos[:] = qpos[w]
      # Keep the reference exactly aligned; the float32-rounded quaternion would tilt it slightly.
      ref.qpos[3:7] = quat
      mujoco.mj_forward(mjm, ref)
      references.append((ref.contact.dist.copy(), ref.contact.pos.copy(), ref.contact.frame.copy().reshape(-1, 3, 3)))
    d.qpos.assign(qpos)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    d.contact.worldid.fill_(-1)
    d.nacon.fill_(-1)
    mjw.forward(m, d)
    count = int(d.nacon.numpy()[0])
    self.assertEqual(count, 3 * nworld)
    worldid = d.contact.worldid.numpy()[:count]
    contact_dist = d.contact.dist.numpy()[:count]
    contact_pos = d.contact.pos.numpy()[:count]
    contact_frame = d.contact.frame.numpy()[:count]
    for w, (ref_dist, ref_pos, ref_frame) in enumerate(references):
      rows = np.flatnonzero(worldid == w)
      np.testing.assert_allclose(contact_dist[rows], ref_dist, rtol=1e-5, atol=2e-6)
      np.testing.assert_allclose(contact_pos[rows], ref_pos, rtol=1e-5, atol=2e-6)
      np.testing.assert_allclose(contact_frame[rows], ref_frame, rtol=1e-5, atol=2e-6)
    if nworld == 2:
      self.assertFalse(np.allclose(contact_dist[worldid == 0], contact_dist[worldid == 1]))

  @parameterized.named_parameters(
    (
      "sphere_sphere_coincident",
      """
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom size="0.1" euler="90 0 0"/>
          </body>
          <body>
            <freejoint/>
            <geom size="0.1" euler="0 90 0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
    ),
    (
      "sphere_sphere_coincident_parallel_axes",
      """
      <mujoco>
        <worldbody>
          <body euler="30 45 60">
            <joint type="slide"/>
            <geom size="0.1"/>
          </body>
          <body euler="30 0 0">
            <body euler="0 45 60">
              <joint type="slide"/>
              <geom size="0.1"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
    ),
    (
      "sphere_capsule_on_axis",
      """
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom size="0.05" pos="0 0.1 0" euler="0 90 0"/>
          </body>
          <body>
            <freejoint/>
            <geom size="0.05 0.3" type="capsule" euler="90 0 0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
    ),
    (
      "capsule_capsule_crossing_axes",
      """
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom size="0.05 0.3" type="capsule" euler="0 90 0"/>
          </body>
          <body>
            <freejoint/>
            <geom size="0.05 0.3" type="capsule" euler="90 0 0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
    ),
    (
      "sphere_cylinder_side_on_axis",
      """
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom size="0.05" euler="90 0 0"/>
          </body>
          <body>
            <geom size="0.1 0.3" type="cylinder" euler="0 90 0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
    ),
  )
  def test_coincident_sphere_contacts(self, xml):
    """Coincident sphere centers take the normal from the geom z-axes, as in MuJoCo C."""
    mjm, mjd, m, d = test_data.fixture(xml=xml)
    mujoco.mj_collision(mjm, mjd)

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)

    self.assertEqual(mjd.ncon, 1)
    self.assertEqual(d.nacon.numpy()[0], 1)
    np.testing.assert_allclose(d.contact.dist.numpy()[0], mjd.contact.dist[0], atol=1e-5)
    np.testing.assert_allclose(d.contact.pos.numpy()[0], mjd.contact.pos[0], atol=1e-5)
    np.testing.assert_allclose(d.contact.frame.numpy()[0].flatten(), mjd.contact.frame[0], atol=1e-5)

  @parameterized.named_parameters((fixture, fixture) for fixture in _FIXTURES if fixture.startswith("mesh_plane"))
  def test_plane_mesh_contact_selection(self, fixture):
    """Matches MuJoCo's contact face and order; the whole-mesh spread heuristic fails."""
    mjm, mjd, m, d = test_data.fixture(xml=self._FIXTURES[fixture])
    self._assert_plane_mesh_contacts(mjm, mjd, m, d)

  def test_plane_mesh_center_filter(self):
    """Rejects vertices above the mesh center (mutant: without_mesh_center_filter)."""
    xml = self._FIXTURES["mesh_plane_complex"].replace('pos="0.0 2.0 0.0"', 'pos="0.0 2.0 -0.1"')
    mjm, mjd, m, d = test_data.fixture(xml=xml)
    self._assert_plane_mesh_contacts(mjm, mjd, m, d)
    self.assertEqual(mjd.ncon, 2)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(top_center=[False, True], height=[-0.00005, 0.000005])
  def test_plane_mesh_interior_vertex(self, top_center, height):
    """Ignores vertices interior to merged polygons (exhaustive search and hill climbing)."""
    # slab whose bottom (and top) center vertex is offset by 1e-5, so it is interior to the merged
    # bottom (top) polygon; the bottom corners are at the given height above the plane; a dummy mesh
    # before it gives non-zero mesh addresses
    top = "0 0 0.04001" if top_center else ""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="dummy" vertex="0 0 0  0.01 0 0  0 0.01 0  0 0 0.01"/>
          <mesh name="domed" vertex="-0.1 -0.1 0  0.1 -0.1 0  0.1 0.1 0  -0.1 0.1 0
                                     -0.1 -0.1 0.04  0.1 -0.1 0.04  0.1 0.1 0.04  -0.1 0.1 0.04
                                     0 0 -0.00001 {top}"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="dummy" pos="0 0 2" contype="0" conaffinity="0"/>
          <geom type="plane" size="5 5 1"/>
          <body pos="0 0 {height}">
            <freejoint/>
            <geom type="mesh" mesh="domed"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    if height < 0:
      # the 4 bottom corners penetrate
      self._assert_plane_mesh_contacts(mjm, mjd, m, d)
      self.assertEqual(mjd.ncon, 4)
      np.testing.assert_allclose(np.abs(d.contact.pos.numpy()[:4, :2]), 0.1, atol=1e-5)
    else:
      # the center vertex penetrates while the corners do not: the merged polygon is flat
      mujoco.mj_collision(mjm, mjd)
      d.nacon.fill_(-1)
      mjw.collision(m, d)
      self.assertEqual(mjd.ncon, 0)
      self.assertEqual(d.nacon.numpy()[0], 0)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(False, True)
  def test_plane_mesh_interior_vertex_non_planar_outline(self, back):
    """Replaces an interior support vertex with the deepest vertex of a non-planar outline."""
    # the front polygon outline (x = 0.001, -0.002, 0, -0.002) is not planar; its interior vertex
    # (0.003, 0, 0) penetrates by 3 mm and the deepest outline vertex (0, 0, 1) by 2 mm; the back
    # vertex (-0.8, 0, 0) switches from exhaustive search to hill climbing
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="dummy" vertex="0 0 0  0.01 0 0  0 0.01 0  0 0 0.01"/>
          <mesh name="diamond" vertex="0.001 0 -1  -0.002 1 0  0 0 1  -0.002 -1 0
                                       -0.5 0 -1  -0.5 1 0  -0.5 0 1  -0.5 -1 0
                                       0.003 0 0  {"-0.8 0 0" if back else ""}"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="dummy" pos="0 0 2" contype="0" conaffinity="0"/>
          <geom type="plane" zaxis="-1 0 -0.002" size="5 5 1"/>
          <body>
            <freejoint/>
            <geom type="mesh" mesh="diamond"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    self._assert_plane_mesh_contacts(mjm, mjd, m, d)
    self.assertEqual(mjd.ncon, 1)
    self.assertAlmostEqual(mjd.contact.dist[0], -0.002, places=5)

  @parameterized.named_parameters(
    ("graph", False, 0.014, 0.0, 0.0, 0.0),
    ("exhaustive", True, 0.014, 0.0, 0.0, 0.0),
    ("margin_gap", False, 0.024, 0.003, 0.005, 0.0),
    ("far_plane_origin", False, 0.014, 0.0, 0.0, 1e6),
  )
  def test_plane_mesh_polygon_contacts(self, exhaustive, height, margin, gap, plane_x):
    """Prunes an offset hexagonal face, including separated contacts and a distant plane origin."""
    face = [(-0.07, -0.04), (0.03, -0.05), (0.08, -0.01), (0.06, 0.04), (-0.01, 0.065), (-0.065, 0.025)]
    vertices = " ".join(f"{x} {y} {z}" for z in (-0.02, 0.02) for x, y in face)
    xml = f"""
      <mujoco>
        <asset>
          <mesh name="dummy" vertex="0 0 0  0.01 0 0  0 0.01 0  0 0 0.01"/>
          <mesh name="prism" vertex="{vertices}"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="dummy" pos="0 0 2" contype="0" conaffinity="0"/>
          <geom type="plane" size="0 0 0.01" pos="{plane_x} 0 0"/>
          <body pos="0 0 {height}" euler="1 1.5 0">
            <freejoint/>
            <geom type="mesh" mesh="prism" margin="{margin}" gap="{gap}"/>
          </body>
        </worldbody>
      </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)
    mesh_id = mjm.mesh("prism").id
    self.assertGreater(mjm.mesh_vertadr[mesh_id], 0)
    self.assertGreater(mjm.mesh_polyadr[mesh_id], 0)
    poly_start = mjm.mesh_polyadr[mesh_id]
    poly_stop = poly_start + mjm.mesh_polynum[mesh_id]
    self.assertEqual(max(mjm.mesh_polyvertnum[poly_start:poly_stop]), len(face))
    if exhaustive:
      m.mesh_graphadr.fill_(-1)

    self._assert_plane_mesh_contacts(mjm, mjd, m, d)
    self.assertEqual(mjd.ncon, 4)
    if margin:
      self.assertGreater(min(mjd.contact.dist), 0.0)
      self.assertLess(min(mjd.contact.dist), margin)
      self.assertGreater(max(mjd.contact.dist), margin)
      self.assertLess(max(mjd.contact.dist), margin + gap)

  @parameterized.named_parameters(("hull_blocks", False), ("exhaustive", True))
  def test_mesh_hull_blocks(self, exhaustive):
    """Matches MuJoCo mesh contacts using hull blocks, with an 8-vertex mesh and without a graph."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="cube" vertex="-1 -1 -1  1 -1 -1  -1 1 -1  1 1 -1  -1 -1 1  1 -1 1  -1 1 1  1 1 1" scale=".1 .1 .1"/>
          <mesh name="ico" vertex="0 1 1.618  0 -1 1.618  0 1 -1.618  0 -1 -1.618
                                   1 1.618 0  -1 1.618 0  1 -1.618 0  -1 -1.618 0
                                   1.618 0 1  -1.618 0 1  1.618 0 -1  -1.618 0 -1" scale=".06 .06 .06"/>
          <mesh name="ico2" vertex="0 1 1.618  0 -1 1.618  0 1 -1.618  0 -1 -1.618
                                    1 1.618 0  -1 1.618 0  1 -1.618 0  -1 -1.618 0
                                    1.618 0 1  -1.618 0 1  1.618 0 -1  -1.618 0 -1" scale=".06 .06 .06"/>
        </asset>
        <worldbody>
          <geom type="plane" size="0 0 1"/>
          <body pos="0 0 .08" euler="10 20 30">
            <freejoint/>
            <geom type="mesh" mesh="ico"/>
          </body>
          <body pos=".02 .01 .25" euler="40 10 70">
            <freejoint/>
            <geom type="mesh" mesh="ico2"/>
          </body>
          <body pos="-.17 .03 .09" euler="5 15 25">
            <freejoint/>
            <geom type="mesh" mesh="cube"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    self.assertEqual(mjm.mesh_vertnum[mjm.mesh("cube").id], 8)
    self.assertGreaterEqual(mjm.mesh_graphadr[mjm.mesh("ico").id], 0)
    self.assertGreater(m.mesh_hullvertadr.numpy()[mjm.mesh("ico2").id], 0)
    if exhaustive:
      m.mesh_graphadr.fill_(-1)

    mujoco.mj_collision(mjm, mjd)
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    d.contact.geom.fill_(-1)
    mjw.collision(m, d)

    # the scene has plane-mesh, mesh-mesh and small mesh contacts
    pairs = {tuple(sorted(g)) for g in mjd.contact.geom[: mjd.ncon]}
    self.assertContainsSubset({(0, 1), (0, 3), (1, 2), (1, 3)}, pairs)

    nacon = d.nacon.numpy()[0]
    self.assertEqual(nacon, mjd.ncon)
    geom = d.contact.geom.numpy()[:nacon]
    dist = d.contact.dist.numpy()[:nacon]
    pos = d.contact.pos.numpy()[:nacon]
    normal = d.contact.frame.numpy()[:nacon, 0]
    for pair in pairs:
      ref = [i for i in range(mjd.ncon) if tuple(sorted(mjd.contact.geom[i])) == pair]
      act = [i for i in range(nacon) if tuple(sorted(geom[i])) == pair]
      self.assertLen(act, len(ref), f"geom pair {pair}")
      ref = sorted(ref, key=lambda i: mjd.contact.dist[i])
      act = sorted(act, key=lambda i: dist[i])
      np.testing.assert_allclose(dist[act], mjd.contact.dist[ref], atol=1e-4, err_msg=f"{pair}")
      np.testing.assert_allclose(pos[act], mjd.contact.pos[ref], atol=1e-4, err_msg=f"{pair}")
      np.testing.assert_allclose(normal[act], mjd.contact.frame[ref, :3], atol=1e-4, err_msg=f"{pair}")

  @parameterized.parameters(1, 2)
  def test_mesh_extrema_seeding(self, nworld):
    """Compares extrema-seeded hull climbing against seed-0 baseline and MuJoCo C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="ico" vertex="0 1 1.618  0 -1 1.618  0 1 -1.618  0 -1 -1.618
                                   1 1.618 0  -1 1.618 0  1 -1.618 0  -1 -1.618 0
                                   1.618 0 1  -1.618 0 1  1.618 0 -1  -1.618 0 -1" scale=".06 .06 .06"/>
          <mesh name="antiprism" vertex="0 0 1  .9165 0 .4  0 .9165 .4  -.9165 0 .4  0 -.9165 .4
                                         0 0 -1  .6481 .6481 -.4  -.6481 .6481 -.4  -.6481 -.6481 -.4  .6481 -.6481 -.4"
                scale=".09 .09 .09"/>
        </asset>
        <worldbody>
          <geom type="plane" size="0 0 1"/>
          <body pos="0 0 .08" euler="17 31 53">
            <freejoint/>
            <geom type="mesh" mesh="ico"/>
          </body>
          <body pos=".01 .02 .23" euler="71 23 11">
            <freejoint/>
            <geom type="mesh" mesh="antiprism"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1, 3:7] = np.array([0.5, 0.5, -0.5, 0.5])
      qpos[1, 2] -= 0.01
      qpos[1, 7:10] = np.array([0.02, -0.01, 0.21])
      qpos[1, 10:14] = np.array([0.6, -0.4, 0.6, 0.3])
      qpos[1, 10:14] /= np.linalg.norm(qpos[1, 10:14])
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mujoco.mj_kinematics(mjm, mjd1)
      mjw.kinematics(m, d)
      mjds.append(mjd1)

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    d.contact.geom.fill_(-1)
    d.contact.worldid.fill_(-1)
    mjw.collision(m, d)

    nacon = d.nacon.numpy()[0]
    wid = d.contact.worldid.numpy()[:nacon]
    geom = d.contact.geom.numpy()[:nacon]
    dist = d.contact.dist.numpy()[:nacon]
    pos = d.contact.pos.numpy()[:nacon]
    normal = d.contact.frame.numpy()[:nacon, 0]

    for w in range(nworld):
      mujoco.mj_collision(mjm, mjds[w])
      w_idx = [i for i in range(nacon) if wid[i] == w]
      self.assertLen(w_idx, mjds[w].ncon, f"world {w}")
      pairs = {tuple(sorted(g)) for g in mjds[w].contact.geom[: mjds[w].ncon]}
      self.assertContainsSubset({(0, 1), (1, 2)}, pairs)
      for pair in pairs:
        ref = sorted(
          [i for i in range(mjds[w].ncon) if tuple(sorted(mjds[w].contact.geom[i])) == pair],
          key=lambda i: mjds[w].contact.dist[i],
        )
        act = sorted([i for i in w_idx if tuple(sorted(geom[i])) == pair], key=lambda i: dist[i])
        self.assertLen(act, len(ref), f"world {w} pair {pair}")
        np.testing.assert_allclose(dist[act], mjds[w].contact.dist[ref], atol=1e-4)
        np.testing.assert_allclose(pos[act], mjds[w].contact.pos[ref], atol=1e-4)
        np.testing.assert_allclose(normal[act], mjds[w].contact.frame[ref, :3], atol=1e-4)

    if nworld == 2:
      d0 = np.sort(dist[wid == 0])
      d1 = np.sort(dist[wid == 1])
      self.assertFalse(d0.shape == d1.shape and np.allclose(d0, d1))

    # Force-enable CCD mesh_extrema seeding on tiny hulls so both gate paths match CPU.
    m_seeded = dataclasses.replace(m, mesh_hullvert_p75=32, mesh_hullvert_max=32)
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.worldid.fill_(-1)
    mjw.collision(m_seeded, d)
    self.assertEqual(d.nacon.numpy()[0], nacon)
    dist_s = d.contact.dist.numpy()[:nacon]
    wid_s = d.contact.worldid.numpy()[:nacon]
    for w in range(nworld):
      np.testing.assert_allclose(np.sort(dist_s[wid_s == w]), np.sort(dist[wid == w]), atol=1e-6)

    # Zeroed extrema reproduces vertex-0 seeding and matches the same contacts.
    m.mesh_extrema.fill_(0)
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.worldid.fill_(-1)
    mjw.collision(m_seeded, d)
    self.assertEqual(d.nacon.numpy()[0], nacon)
    dist0 = d.contact.dist.numpy()[:nacon]
    wid0 = d.contact.worldid.numpy()[:nacon]
    for w in range(nworld):
      np.testing.assert_allclose(np.sort(dist0[wid0 == w]), np.sort(dist[wid == w]), atol=1e-6)

  def test_should_use_mesh_extrema(self):
    """Tests the compile-time CCD mesh_extrema gate across hull sizes and archs."""
    gate = collision_convex.should_use_mesh_extrema
    # 0 meshes / no hill-climb meshes (e.g. humanoid): always False.
    for is_cuda, arch in ((False, 0), (True, 80), (True, 90), (True, 100), (True, 120)):
      self.assertFalse(gate(0, 0, is_cuda, arch))
    # CPU has no register-spill penalty: enabled for any hill-climb mesh.
    self.assertTrue(gate(10, 10, False, 0))
    self.assertTrue(gate(16, 405, False, 0))
    # Small 12v / 16v uniform and skewed franka-like (p75=16, max=405) distributions.
    for arch in (80, 90):
      self.assertFalse(gate(12, 12, True, arch))
      self.assertFalse(gate(16, 16, True, arch))
      self.assertFalse(gate(16, 405, True, arch))
      self.assertFalse(gate(31, 405, True, arch))
      self.assertTrue(gate(32, 32, True, arch))
      self.assertTrue(gate(60, 120, True, arch))
    # Blackwell (sm >= 100): +0 B local-memory spill, wins down to 16-vert hulls.
    for arch in (100, 120):
      self.assertFalse(gate(12, 12, True, arch))
      self.assertTrue(gate(16, 16, True, arch))
      self.assertTrue(gate(16, 405, True, arch))
      self.assertTrue(gate(60, 120, True, arch))
    # Real bundled models: humanoid -> False, aloha_pot -> True on all archs.
    _, _, m_hum, _ = test_data.fixture("humanoid/humanoid.xml")
    self.assertEqual((m_hum.mesh_hullvert_p75, m_hum.mesh_hullvert_max), (0, 0))
    self.assertFalse(gate(m_hum.mesh_hullvert_p75, m_hum.mesh_hullvert_max, True, 90))
    _, _, m_pot, _ = test_data.fixture("aloha_pot/scene.xml")
    self.assertGreaterEqual(m_pot.mesh_hullvert_p75, 32)
    self.assertTrue(gate(m_pot.mesh_hullvert_p75, m_pot.mesh_hullvert_max, True, 80))
    self.assertTrue(gate(m_pot.mesh_hullvert_p75, m_pot.mesh_hullvert_max, True, 90))
    self.assertTrue(gate(m_pot.mesh_hullvert_p75, m_pot.mesh_hullvert_max, True, 100))

  @absltest.skipIf(not wp.get_device().is_cuda, "CUDA kernel local-memory check requires a GPU.")
  def test_ccd_extrema_gate_local_memory(self):
    """Tests that compile-time enable_extrema=False avoids local-memory spill in ccd_kernel."""
    dev = wp.get_device()
    block_dim = types.BlockDim().convex_ccd
    mesh = GeomType.MESH.value
    warn_overflow = int(types.OverflowType.ALL)
    k_off = collision_convex.ccd_kernel_builder(mesh, mesh, 35, 35, True, block_dim, warn_overflow, False, False)
    k_on = collision_convex.ccd_kernel_builder(mesh, mesh, 35, 35, True, block_dim, warn_overflow, False, True)
    p_off = wp.get_cuda_kernel_properties(k_off, dev, block_dim=block_dim)
    p_on = wp.get_cuda_kernel_properties(k_on, dev, block_dim=block_dim)
    if dev.arch < 100:
      self.assertLess(p_off["local_memory_size"], p_on["local_memory_size"])
      self.assertEqual(p_off["register_count"], p_on["register_count"])
    else:
      self.assertLessEqual(p_off["local_memory_size"], p_on["local_memory_size"])

  def _assert_plane_mesh_contacts(self, mjm, mjd, m, d):
    """Compares contact geometry in order with MuJoCo's independent C implementation."""
    mujoco.mj_collision(mjm, mjd)
    # Discard the contacts put_data copied from MuJoCo: the assertions must read Warp's own.
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)

    ncon = mjd.ncon
    self.assertGreater(ncon, 0)
    self.assertEqual(d.nacon.numpy()[0], ncon)
    dist = d.contact.dist.numpy()[:ncon]
    pos = d.contact.pos.numpy()[:ncon]
    normal = d.contact.frame.numpy()[:ncon, 0]
    self.assertTrue(np.isfinite(dist).all())
    self.assertTrue(np.isfinite(pos).all())
    self.assertTrue(np.isfinite(normal).all())
    # the hull starts at the deepest vertex; between vertices tied in depth, float32 rounding may
    # pick another start than MuJoCo, which rotates the otherwise identical cyclic order
    shift = next((s for s in range(ncon) if np.allclose(np.roll(pos, -s, axis=0), mjd.contact.pos[:ncon], atol=1e-4)), 0)
    np.testing.assert_allclose(dist[0], mjd.contact.dist[0], atol=1e-4)
    dist, pos, normal = (np.roll(a, -shift, axis=0) for a in (dist, pos, normal))
    np.testing.assert_allclose(dist, mjd.contact.dist[:ncon], atol=1e-4)
    np.testing.assert_allclose(pos, mjd.contact.pos[:ncon], atol=1e-4)
    np.testing.assert_allclose(normal, mjd.contact.frame[:ncon, :3], atol=1e-4)

  def test_mesh_mesh_common_translation(self):
    """Test collision against translation."""
    vertices = np.array(
      [
        [0.0, 0.0, -0.3],
        [0.2, 0.0, -0.2],
        [-0.2, 0.0, -0.2],
        [-0.1, -0.2, -0.2],
        [0.0, -0.2, -0.2],
      ],
      dtype=np.float32,
    )

    def scene(y_offset):
      vertex_list = " ".join(str(value) for value in vertices.reshape(-1))
      return f"""
        <mujoco>
          <option cone="elliptic"/>
          <asset>
            <mesh name="a" vertex="{vertex_list}"/>
            <mesh name="b" vertex="{vertex_list}"/>
          </asset>
          <worldbody>
            <body pos="0 {y_offset} 0.5">
              <freejoint/>
              <geom type="mesh" mesh="a" gap="0.01"/>
            </body>
            <body pos="0.2 {y_offset} 0.5">
              <freejoint/>
              <geom type="mesh" mesh="b" gap="0.01"/>
            </body>
          </worldbody>
        </mujoco>
        """

    def contact_distances(xml):
      _, _, m, d = test_data.fixture(xml=xml)
      mjw.forward(m, d)
      nacon = int(d.nacon.numpy()[0])
      return d.contact.dist.numpy()[:nacon]

    dists0 = contact_distances(scene(0.0))
    dists1 = contact_distances(scene(1.0))

    self.assertGreater(len(dists0), 0)
    self.assertGreater(len(dists1), 0)
    np.testing.assert_allclose(dists0, dists1, atol=1e-5)
    np.testing.assert_array_less(dists1, 0.0)

  @parameterized.named_parameters(
    ("one_world", 1, 0.0),
    ("separated_1um", 2, 1e-6),
    ("separated_10um", 2, 1e-5),
    ("separated_1mm", 2, 1e-3),
  )
  def test_mesh_mesh_gjk_tuned_direction(self, nworld, gap):
    """Matches MuJoCo where GJK tunes its support direction near the origin.

    The Minkowski difference's vertices lie 0.2 m from the origin, so in float32 GJK's iterate is
    tilted 0.3 deg off the face normal its support point is searched along. Read along the iterate,
    the duality gap of that support point, 0.13 m to the side, turned negative: GJK stopped 2 um
    short of the origin and no contact was written. World 1 is moved out along MuJoCo's contact
    normal to `gap` from the board, where neither reports a contact.
    """
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="board" vertex="-.007 -.0946 -.153  .007 -.0946 -.153  -.007 .0946 -.153  .007 .0946 -.153
                                     -.007 -.0946  .153  .007 -.0946  .153  -.007 .0946  .153  .007 .0946  .153"/>
          <mesh name="object" vertex="-.0007394 .002954 -.05126  .00003213 .002986 -.04854  -.0004383 .003374 .04446
                                      -.00002483 .003162 .04452  -.0005316 .003203 .04785  .001198 .001637 .04815"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="board"/>
          <body pos=".0096252 -.0027355 -.021315" quat=".51669 .01087 -.015833 .85596">
            <freejoint/>
            <geom type="mesh" mesh="object"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = np.tile(mjd.qpos, (nworld, 1))
    if nworld == 2:
      qpos[1, :3] += (gap - mjd.contact.dist.min()) * mjd.contact.frame[0, :3]
      d.qpos.assign(qpos)
      mjw.kinematics(m, d)

    # Discard the contacts put_data copied from MuJoCo: the assertions must read Warp's own.
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    d.contact.worldid.fill_(-1)
    mjw.collision(m, d)

    nacon = d.nacon.numpy()[0]
    worldid = d.contact.worldid.numpy()[:nacon]
    dist = d.contact.dist.numpy()[:nacon]
    pos = d.contact.pos.numpy()[:nacon]
    frame = d.contact.frame.numpy()[:nacon].reshape(-1, 9)
    for i in range(nworld):
      mjd.qpos[:] = qpos[i]
      mujoco.mj_forward(mjm, mjd)
      self.assertEqual(mjd.ncon, 3 if i == 0 else 0)
      self.assertEqual((worldid == i).sum(), mjd.ncon)
      # float32: depths and positions to 0.1 um; the normal, from points 0.14 mm apart, to 1e-4
      np.testing.assert_allclose(dist[worldid == i], mjd.contact.dist, atol=1e-7)
      np.testing.assert_allclose(pos[worldid == i], mjd.contact.pos, atol=1e-7)
      np.testing.assert_allclose(frame[worldid == i], mjd.contact.frame, atol=1e-4)

  def test_box_mesh_gjk_tuned_direction(self):
    """Matches MuJoCo for a mesh resting on a table-sized box, where GJK tunes its direction.

    The box's top face spans 1.2 m, so in float32 GJK's iterate, 19 um from the origin, is tilted
    1.6 mrad off the face normal; read along the iterate, the duality gap turned negative and GJK
    stopped short of the 46 um deep contact.
    """
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="chip" vertex="-.03 -.02 -.006  .03 -.02 -.006  -.03 .02 -.006  .03 .02 -.006
                                    -.03 -.02  .006  .03 -.02  .006  -.03 .02  .006  .03 .02  .006"/>
        </asset>
        <worldbody>
          <geom type="box" size=".61 .37 .1"/>
          <body pos=".43669 .13521 .11072" quat="-.71431 -.088377 .081303 .68945">
            <freejoint/>
            <geom type="mesh" mesh="chip"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = d.nacon.numpy()[0]
    self.assertEqual(mjd.ncon, 1)
    self.assertEqual(nacon, mjd.ncon)
    np.testing.assert_allclose(d.contact.dist.numpy()[:nacon], mjd.contact.dist, atol=1e-7)
    np.testing.assert_allclose(d.contact.pos.numpy()[:nacon], mjd.contact.pos, atol=1e-7)
    np.testing.assert_allclose(d.contact.frame.numpy()[:nacon].reshape(-1, 9), mjd.contact.frame, atol=1e-4)

  _HFIELD_FIXTURES = {
    "hfield_box": """
        <mujoco>
          <asset>
            <hfield name="terrain" nrow="2" ncol="2" size="1 1 0.1 0.1"
            elevation="0 0
                       0 0"/>
          </asset>
          <worldbody>
            <geom type="hfield" hfield="terrain" pos="0 0 0"/>
            <body pos=".0 .0 .1">
              <freejoint/>
              <geom type="box" size=".1 .1 .11"/>
            </body>
          </worldbody>
        </mujoco>
        """,
    "hfield_mesh": """
        <mujoco>
          <asset>
            <hfield name="terrain" nrow="3" ncol="3" size="1 1 0.1 0.1"/>
            <mesh name="box"
              vertex="-1 -1 -1
                       1 -1 -1
                       1  1 -1
                      -1  1 -1
                      -1 -1  1
                       1 -1  1
                       1  1  1
                      -1  1  1"/>
          </asset>
          <worldbody>
            <geom type="hfield" hfield="terrain" pos="0 0 0"/>
            <body pos=".0 .0 .15">
              <freejoint/>
              <geom type="mesh" mesh="box" size=".1 .1 .1"/>
            </body>
          </worldbody>
        </mujoco>
        """,
  }

  @parameterized.parameters(_HFIELD_FIXTURES.keys())
  def test_hfield_collision(self, fixture):
    """Tests hfield collision with different geometries."""
    mjm, mjd, m, d = test_data.fixture(xml=self._HFIELD_FIXTURES[fixture])

    mujoco.mj_collision(mjm, mjd)
    mjw.collision(m, d)

    self.assertEqual(mjd.ncon > 0, d.nacon.numpy()[0] > 0, "If MJ collides, MJW should too")

  @parameterized.parameters(1, 2)
  def test_hfield_exterior_projection_and_dedup(self, nworld):
    """Tests hfield exterior-face projection (cut wall, buried, ridge) and seam deduplication."""
    # Include a dummy first hfield so the tested hfields exercise hfield_adr > 0.
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <asset>
          <hfield name="pad" nrow="2" ncol="2" size="0.1 0.1 0.1 0.1"/>
          <hfield name="flat" nrow="3" ncol="3" size="1 1 0.1 0.1"/>
          <hfield name="ridge" nrow="2" ncol="2" size="0.5 0.5 0.5 0.1" elevation="1 0 0 1"/>
          <hfield name="peak" nrow="7" ncol="7" size="2 2 0.35 0.15"
                  elevation="0.3 0.2 0.1 0.0 0.1 0.2 0.3
                             0.2 0.3 0.2 0.1 0.2 0.3 0.2
                             0.1 0.2 0.4 0.3 0.4 0.2 0.1
                             0.0 0.1 0.3 0.5 0.3 0.1 0.0
                             0.1 0.2 0.4 0.3 0.4 0.2 0.1
                             0.2 0.3 0.2 0.1 0.2 0.3 0.2
                             0.3 0.2 0.1 0.0 0.1 0.2 0.3"/>
        </asset>
        <worldbody>
          <geom name="hf_flat" type="hfield" hfield="flat"/>
          <geom name="hf_ridge" type="hfield" hfield="ridge" pos="5 0 0"/>
          <geom name="hf_peak" type="hfield" hfield="peak" pos="10 0 0"/>
          <body name="shared_vert" pos="0 0 0.04">
            <freejoint/>
            <geom size="0.05"/>
          </body>
          <body name="buried" pos="-0.5 -0.48 -0.05">
            <freejoint/>
            <geom size="0.01"/>
          </body>
          <body name="ridge_ball" pos="5 0 0.04">
            <freejoint/>
            <geom size="0.05"/>
          </body>
          <body name="peak_box" pos="11.229153 -1.301833 0.211121" quat="0.703197 0.050449 0.056606 -0.706939">
            <freejoint/>
            <geom type="box" size="0.18 0.14 0.10"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qpos = d.qpos.numpy()
      # Shift world 1's shared_vert sphere deeper to verify distinct per-world outputs.
      qpos[1, 2] = 0.02
      d.qpos.assign(qpos)
      mjw.kinematics(m, d)

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    d.contact.geom.fill_(-1)
    d.contact.worldid.fill_(-1)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0)
    dists = d.contact.dist.numpy()[:nacon]
    frames = d.contact.frame.numpy()[:nacon]
    geoms = d.contact.geom.numpy()[:nacon]
    worldids = d.contact.worldid.numpy()[:nacon]

    for w in range(nworld):
      mask_w = worldids == w
      # shared_vert (geom 3) on flat hfield (geom 0): deduplicated to 1 upward contact.
      m_sv = mask_w & (geoms[:, 0] == 0) & (geoms[:, 1] == 3)
      self.assertEqual(int(np.sum(m_sv)), 1)
      expected_dist = -0.01 if w == 0 else -0.03
      np.testing.assert_allclose(dists[m_sv][0], expected_dist, atol=1e-5)
      np.testing.assert_allclose(frames[m_sv][0, 0], np.array([0.0, 0.0, 1.0]), atol=1e-5)

      # buried (geom 4) near internal cut wall: recovered out the top face (+Z).
      m_buried = mask_w & (geoms[:, 0] == 0) & (geoms[:, 1] == 4)
      self.assertEqual(int(np.sum(m_buried)), 1)
      np.testing.assert_allclose(dists[m_buried][0], -0.06, atol=1e-5)
      np.testing.assert_allclose(frames[m_buried][0, 0], np.array([0.0, 0.0, 1.0]), atol=1e-5)

      # ridge_ball (geom 5) in diagonal V-groove (geom 1): keeps 2 distinct normals.
      m_ridge = mask_w & (geoms[:, 0] == 1) & (geoms[:, 1] == 5)
      self.assertEqual(int(np.sum(m_ridge)), 2)
      self.assertLess(float(np.dot(frames[m_ridge][0, 0], frames[m_ridge][1, 0])), 0.9)

      # peak_box (geom 6) on gentle convex peak (geom 2): projected upward, not sideways.
      m_peak = mask_w & (geoms[:, 0] == 2) & (geoms[:, 1] == 6)
      self.assertGreaterEqual(int(np.sum(m_peak)), 1)
      self.assertLess(float(np.min(dists[m_peak])), -0.1)
      self.assertTrue(np.all(frames[m_peak, 0, 2] > 0.95))

    if nworld == 2:
      d0 = dists[(worldids == 0) & (geoms[:, 0] == 0) & (geoms[:, 1] == 3)]
      d1 = dists[(worldids == 1) & (geoms[:, 0] == 0) & (geoms[:, 1] == 3)]
      self.assertFalse(np.allclose(d0, d1))

  @parameterized.parameters((0.0, False), (0.002, False), (0.002, True))
  def test_hfield_slot_insertion_bottom_contact(self, margin, disable_multiccd):
    """Tests straddle-probe exterior projection for a thin box on fine floor prisms."""
    option = '<option><flag multiccd="disable"/></option>' if disable_multiccd else ""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        {option}
        <asset>
          <hfield name="slot" nrow="13" ncol="13" size="0.006 0.006 0.08 0.02"
                  elevation="1 1 1 1 1 1 1 1 1 1 1 1 1
                             1 0 0 0 0 0 0 0 0 0 0 0 1
                             1 0 0 0 0 0 0 0 0 0 0 0 1
                             1 0 0 0 0 0 0 0 0 0 0 0 1
                             1 0 0 0 0 0 0 0 0 0 0 0 1
                             1 0 0 0 0 0 0 0 0 0 0 0 1
                             1 0 0 0 0 0 0 0 0 0 0 0 1
                             1 0 0 0 0 0 0 0 0 0 0 0 1
                             1 0 0 0 0 0 0 0 0 0 0 0 1
                             1 0 0 0 0 0 0 0 0 0 0 0 1
                             1 0 0 0 0 0 0 0 0 0 0 0 1
                             1 0 0 0 0 0 0 0 0 0 0 0 1
                             1 1 1 1 1 1 1 1 1 1 1 1 1"/>
        </asset>
        <worldbody>
          <geom name="socket" type="hfield" hfield="slot" margin="{margin}"/>
          <body name="peg" pos="0 0 0.042">
            <freejoint/>
            <geom name="peg_geom" type="box" size="0.0045 0.0045 0.05" margin="{margin}"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0)
    dists = d.contact.dist.numpy()[:nacon]
    pos = d.contact.pos.numpy()[:nacon]
    frames = d.contact.frame.numpy()[:nacon]
    floor = frames[:, 0, 2] > 0.999
    self.assertTrue(np.any(floor))
    np.testing.assert_allclose(np.min(dists[floor]), -0.008, atol=1e-4)
    # the contact position is midway between the floor and the bottom of the box
    np.testing.assert_allclose(pos[floor, 2], -0.004, atol=1e-4)
    if margin == 0.0:
      np.testing.assert_allclose(frames[:, 0, 2], np.ones(nacon), atol=1e-4)

  def test_hfield_tilted_no_duplicates(self):
    """Tests deduplication of coincident contacts across shared edges on a tilted hfield."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <asset>
          <hfield name="hf" nrow="4" ncol="4" size="0.5 0.5 0.1 0.1"/>
        </asset>
        <worldbody>
          <geom type="hfield" hfield="hf" pos="0.3 -0.7 0.2" euler="6 12 18"/>
          <body pos="0.3 -0.7 0.249" euler="6 12 18">
            <freejoint/>
            <geom type="box" size="0.2 0.15 0.05"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    d.nacon.fill_(-1)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0)
    pos = d.contact.pos.numpy()[:nacon]
    normals = d.contact.frame.numpy()[:nacon, 0]
    for i in range(nacon):
      for j in range(i + 1, nacon):
        if np.linalg.norm(pos[i] - pos[j]) < 1e-4:
          self.assertLess(float(np.dot(normals[i], normals[j])), 0.99)

  @parameterized.product(nworld=[1, 2], disable_multiccd=[False, True])
  def test_hfield_box_multicontact(self, nworld, disable_multiccd):
    """Tests box resting strictly inside a single hfield prism with and without multiccd."""
    flag = '<option><flag multiccd="disable"/></option>' if disable_multiccd else ""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        {flag}
        <asset>
          <hfield name="hf" nrow="2" ncol="2" size="2 2 0.1 0.1"/>
        </asset>
        <worldbody>
          <geom name="terrain" type="hfield" hfield="hf"/>
          <body pos="-0.6 0.6 0.095">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] = 0.09
      d.qpos.assign(qpos)
      mjw.kinematics(m, d)

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    d.contact.geom.fill_(-1)
    d.contact.worldid.fill_(-1)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    expected_per_world = 1 if disable_multiccd else 4
    self.assertEqual(nacon, expected_per_world * nworld)
    dists = d.contact.dist.numpy()[:nacon]
    frames = d.contact.frame.numpy()[:nacon]
    worldids = d.contact.worldid.numpy()[:nacon]
    for w in range(nworld):
      mask = worldids == w
      self.assertEqual(int(np.sum(mask)), expected_per_world)
      expected_dist = -0.005 if w == 0 else -0.01
      np.testing.assert_allclose(dists[mask], expected_dist, atol=1e-5)
      np.testing.assert_allclose(frames[mask, 0, 2], 1.0, atol=1e-5)

  @parameterized.parameters(
    (
      "capsule",
      '<body pos="-0.6 0.6 0.045"><freejoint/><geom type="capsule" size="0.05 0.15" euler="0 90 0"/></body>',
      "",
      2,
      -0.005,
    ),
    (
      "cylinder",
      '<body pos="-0.6 0.6 0.095"><freejoint/><geom type="cylinder" size="0.1 0.1"/></body>',
      "",
      4,
      -0.005,
    ),
    (
      "mesh",
      '<body pos="-0.6 0.6 0.095"><freejoint/><geom type="mesh" mesh="cube"/></body>',
      (
        '<mesh name="cube" vertex="0.1 0.1 0.1  0.1 0.1 -0.1  0.1 -0.1 0.1  0.1 -0.1 -0.1'
        ' -0.1 0.1 0.1  -0.1 0.1 -0.1  -0.1 -0.1 0.1  -0.1 -0.1 -0.1"/>'
      ),
      4,
      -0.005,
    ),
    (
      "box_margin_shallow",
      '<body pos="-0.6 0.6 0.105"><freejoint/><geom type="box" size="0.1 0.1 0.1" margin="0.02"/></body>',
      "",
      4,
      0.005,
    ),
  )
  def test_hfield_multicontact_geoms(self, name, body_xml, mesh_xml, expected_ncon, expected_dist):
    """Tests hfield prism multicontact for capsule, cylinder, mesh, and shallow-margin box."""
    del name
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <hfield name="hf" nrow="2" ncol="2" size="2 2 0.1 0.1"/>
          {mesh_xml}
        </asset>
        <worldbody>
          <geom name="terrain" type="hfield" hfield="hf"/>
          {body_xml}
        </worldbody>
      </mujoco>
      """
    )

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, expected_ncon)
    np.testing.assert_allclose(d.contact.dist.numpy()[:nacon], expected_dist, atol=1e-5)
    np.testing.assert_allclose(d.contact.frame.numpy()[:nacon, 0, 2], 1.0, atol=1e-5)

  @parameterized.named_parameters(
    (
      "edge_clipped",
      '<body pos="-1.5 0.6 0.045" euler="0 90 0"><freejoint/><geom type="capsule" size="0.05 0.8"/></body>',
      2,
      -0.005,
      1.0,
    ),
    (
      "bottom_face",
      '<body pos="-0.6 0.6 -0.145" euler="0 90 0"><freejoint/><geom type="capsule" size="0.05 0.2"/></body>',
      2,
      -0.005,
      -1.0,
    ),
    (
      "positive_margin",
      '<body pos="-0.6 0.6 0.055" euler="0 90 0"><freejoint/><geom type="capsule" size="0.05 0.2" margin="0.02"/></body>',
      2,
      0.005,
      1.0,
    ),
  )
  def test_hfield_capsule_multicontact_cases(self, body_xml, expected_ncon, expected_dist, expected_nz):
    """Tests hfield-capsule multicontact edge clipping, bottom face, and positive margin."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <hfield name="hf" nrow="2" ncol="2" size="2 2 0.1 0.1"/>
        </asset>
        <worldbody>
          <geom name="terrain" type="hfield" hfield="hf"/>
          {body_xml}
        </worldbody>
      </mujoco>
      """
    )

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, expected_ncon)
    np.testing.assert_allclose(d.contact.dist.numpy()[:nacon], expected_dist, atol=1e-5)
    np.testing.assert_allclose(d.contact.frame.numpy()[:nacon, 0, 2], expected_nz, atol=1e-5)
    # Clipped capsule contacts should stay within the hfield x bounds [-2, 2].
    pos = d.contact.pos.numpy()[:nacon]
    self.assertTrue(np.all(pos[:, 0] >= -2.0 - 1e-4))
    self.assertTrue(np.all(pos[:, 0] <= 2.0 + 1e-4))
    # Verify parity with MuJoCo C contact count and distance.
    self.assertEqual(nacon, mjd.ncon)
    np.testing.assert_allclose(np.sort(d.contact.dist.numpy()[:nacon]), np.sort(mjd.contact.dist[: mjd.ncon]), atol=1e-4)

  def test_hfield_hit_buffer_overflow(self):
    """Stage 1 heightfield hit-pool and per-pair raw-hit overflows set OverflowType.HFIELD."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <hfield name="hf" nrow="15" ncol="15" size="2 2 0.1 0.1"/>
        </asset>
        <worldbody>
          <geom type="hfield" hfield="hf"/>
          <body pos="0 0 0.08">
            <freejoint/>
            <geom type="box" size="1.5 1.5 0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    m.opt.warn_overflow = 0
    # Shared hit-pool overflow (nhitmax=2).
    with mock.patch.object(collision_convex, "_hfield_scratch_dims", lambda *_: (True, 2, True)):
      d.overflow.fill_(0)
      d.nacon.fill_(-1)
      mjw.collision(m, d)
    self.assertTrue(int(d.overflow.numpy()[0]) & int(types.OverflowType.HFIELD))
    # Per-pair raw-hit cap overflow (> 256 prisms hit on 15x15 grid without overflowing shared pool).
    d.overflow.fill_(0)
    d.nacon.fill_(-1)
    mjw.collision(m, d)
    self.assertTrue(int(d.overflow.numpy()[0]) & int(types.OverflowType.HFIELD))

  def test_hfield_tilted_multicontact(self):
    """Tests multicontact for a box resting on a tilted hfield prism."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <hfield name="hf" nrow="2" ncol="2" size="2 2 0.1 0.1"/>
        </asset>
        <worldbody>
          <body pos="0.3 -0.2 0.5" euler="15 -10 25">
            <geom name="terrain" type="hfield" hfield="hf"/>
          </body>
          <body pos="0.3 -0.2 0.5" euler="15 -10 25">
            <body pos="-0.6 0.6 0.095">
              <joint type="slide" axis="0 0 1"/>
              <geom type="box" size="0.1 0.1 0.1"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)

    g_hf = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
    expected_normal = mjd.geom_xmat[g_hf].reshape(3, 3)[:, 2]

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 4)
    np.testing.assert_allclose(d.contact.dist.numpy()[:nacon], -0.005, atol=1e-5)
    frames = d.contact.frame.numpy()[:nacon, 0]
    for i in range(nacon):
      np.testing.assert_allclose(frames[i], expected_normal, atol=1e-5)

  def test_hfield_edge_cases(self):
    """Tests hfield margin/gap, bottom face, cliff margin, far-origin dedup, and mesh."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <asset>
          <hfield name="elev1" nrow="3" ncol="3" size="0.5 0.5 0.1 0.2"
                  elevation="0 1 1  0 1 1  0 0 0"/>
          <hfield name="flat9" nrow="9" ncol="9" size="1 1 0.2 0.3"/>
          <hfield name="cliff" nrow="2" ncol="2" size="0.5 0.5 0.1 0.2"/>
          <mesh name="pointy"
                vertex="-.1 -.07 -.05  .1 -.07 -.05  .1 .07 -.05  -.1 .07 -.05
                        -.06 -.04 .06  .06 -.04 .06  .06 .04 .06  -.06 .04 .06
                        0 0 -.08"/>
        </asset>
        <worldbody>
          <!-- 0: elevation=1 plateau on [0, 0.5]x[0, 0.5] at z=0.1 for gap/pair margin culling + bottom face -->
          <geom name="hf_elev1" type="hfield" hfield="elev1" pos="0 0 0"/>
          <!-- 1: 9x9 flat hfield for pointy mesh deep contact -->
          <geom name="hf_flat9" type="hfield" hfield="flat9" pos="5 0 0"/>
          <!-- 2: cliff hfield for large-margin lateral separation -->
          <geom name="hf_cliff" type="hfield" hfield="cliff" pos="10 0 0" margin="0.2"/>
          <!-- 3: far-from-origin hfield for float32 local-frame deduplication -->
          <geom name="hf_far" type="hfield" hfield="flat9" pos="1000 1000 0"/>

          <!-- 4: sphere hovering 0.015 above z=0.1 top with gap=0.03 (margin=0) -->
          <body pos="0.15 0.15 0.165"><freejoint/><geom name="gap_sphere" size="0.05" gap="0.03"/></body>
          <!-- 5: box hovering 0.015 above z=0.1 top via explicit pair margin=0.03 -->
          <body pos="0.35 0.35 0.215"><freejoint/><geom name="pair_box" type="box" size="0.05 0.05 0.1"/></body>
          <!-- 6: box underneath bottom face z=-0.2 (-Z multicontact + above_bottom guard) -->
          <body pos="-0.2 0.2 -0.295"><freejoint/><geom name="under_box" type="box" size="0.05 0.05 0.1"/></body>
          <!-- 7: sphere underneath bottom face z=-0.2 -->
          <body pos="0.02 0.02 -0.22"><freejoint/><geom name="under_sphere" size="0.025"/></body>
          <!-- 8: pointy mesh deep contact on flat 9x9 hfield -->
          <body pos="4.98163418 -0.39639542 0.07834918" quat="0.11216143 0.24399636 -0.05615624 0.96162990">
            <freejoint/><geom name="pointy_geom" type="mesh" mesh="pointy"/>
          </body>
          <!-- 9: large-margin sphere laterally outside x=10.5 cliff edge -->
          <body pos="10.62 0 0.08"><freejoint/><geom name="cliff_sphere" size="0.05" margin="0.2"/></body>
          <!-- 10: far-from-origin shared-vertex sphere -->
          <body pos="1000 1000 0.04"><freejoint/><geom name="far_sphere" size="0.05"/></body>
        </worldbody>
        <contact>
          <pair geom1="hf_elev1" geom2="pair_box" margin="0.03"/>
        </contact>
      </mujoco>
      """
    )

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    d.contact.geom.fill_(-1)
    d.contact.worldid.fill_(-1)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    dists = d.contact.dist.numpy()[:nacon]
    frames = d.contact.frame.numpy()[:nacon, 0]
    geoms = d.contact.geom.numpy()[:nacon]

    # gap > 0 above elevation=1 hfield: must not be culled by _hfield_filter
    m_gap = (geoms[:, 0] == 0) & (geoms[:, 1] == 4)
    self.assertEqual(int(np.sum(m_gap)), 1)
    np.testing.assert_allclose(dists[m_gap][0], 0.015, atol=1e-4)
    np.testing.assert_allclose(frames[m_gap][0, 2], 1.0, atol=1e-4)

    # explicit <pair margin=0.03> above elevation=1 hfield: 4 multicontact corners
    m_pair = (geoms[:, 0] == 0) & (geoms[:, 1] == 5)
    self.assertEqual(int(np.sum(m_pair)), 4)
    np.testing.assert_allclose(dists[m_pair], 0.015, atol=1e-4)
    np.testing.assert_allclose(frames[m_pair, 2], 1.0, atol=1e-4)

    # box underneath bottom face: 4 downward (-Z) contacts
    m_ubox = (geoms[:, 0] == 0) & (geoms[:, 1] == 6)
    self.assertEqual(int(np.sum(m_ubox)), 4)
    np.testing.assert_allclose(dists[m_ubox], -0.005, atol=1e-4)
    np.testing.assert_allclose(frames[m_ubox, 2], -1.0, atol=1e-4)

    # sphere underneath bottom face: pushed downward (-Z), not pulled up through top
    m_usph = (geoms[:, 0] == 0) & (geoms[:, 1] == 7)
    self.assertEqual(int(np.sum(m_usph)), 1)
    np.testing.assert_allclose(dists[m_usph][0], -0.005, atol=1e-4)
    np.testing.assert_allclose(frames[m_usph][0, 2], -1.0, atol=1e-4)

    # pointy mesh deep contact: not dropped by 7x cap
    m_pt = (geoms[:, 0] == 1) & (geoms[:, 1] == 8)
    self.assertGreater(int(np.sum(m_pt)), 0)
    np.testing.assert_allclose(np.min(dists[m_pt]), -0.0173, atol=1e-3)
    self.assertTrue(np.all(frames[m_pt, 2] > 0.99))

    # large-margin sphere outside cliff edge: diagonal cliff contact, not plateau projection
    m_cliff = (geoms[:, 0] == 2) & (geoms[:, 1] == 9)
    self.assertEqual(int(np.sum(m_cliff)), 1)
    expected_cliff_dist = np.sqrt(0.12**2 + 0.08**2) - 0.05
    np.testing.assert_allclose(dists[m_cliff][0], expected_cliff_dist, atol=1e-4)
    self.assertGreater(float(frames[m_cliff][0, 0]), 0.8)
    self.assertLess(float(frames[m_cliff][0, 2]), 0.6)

    # far-from-origin shared-vertex sphere: deduplicated cleanly to 1 contact in local frame
    m_far = (geoms[:, 0] == 3) & (geoms[:, 1] == 10)
    self.assertEqual(int(np.sum(m_far)), 1)
    np.testing.assert_allclose(dists[m_far][0], -0.01, atol=1e-4)
    np.testing.assert_allclose(frames[m_far][0, 2], 1.0, atol=1e-4)

  def test_contact_exclude(self):
    """Tests contact exclude."""
    _, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="body1">
            <freejoint/>
            <geom type="sphere" size=".1"/>
          </body>
          <body name="body2">
            <freejoint/>
            <geom type="sphere" size=".1"/>
          </body>
          <body name="body3">
            <freejoint/>
            <geom type="sphere" size=".1"/>
          </body>
        </worldbody>
        <contact>
          <exclude body1="body1" body2="body2"/>
        </contact>
      </mujoco>
    """
    )
    self.assertEqual(m.nxn_geom_pair.numpy().shape[0], 3)
    np.testing.assert_equal(m.nxn_pairid.numpy()[:][:, 0], np.array([-2, -1, -1]))

  @parameterized.product(scale=[1.0, 0.001], sphere_pos=[(0, 0.15, 0), (1, 0.15, 0), (1.1, 0.1, 0), (0, 0.3, 0)])
  def test_sphere_capsule_scale(self, scale, sphere_pos):
    """Sphere-capsule contacts match MuJoCo for ordinary and millimeter-scale segments."""
    pos = " ".join(str(value * scale) for value in sphere_pos)
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <geom type="capsule" size="{0.1 * scale}" fromto="{-scale} 0 0 {scale} 0 0"/>
          <body pos="{pos}">
            <freejoint/>
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <geom size="{0.1 * scale}"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nconmax=8,
      njmax=32,
    )
    # Discard contacts copied by put_data: these assertions must check freshly
    # computed Warp contacts, including their geometry and normal.
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.collision(m, d)

    expected_ncon = 0 if sphere_pos[1] > 0.2 else 1
    self.assertEqual(mjd.ncon, expected_ncon)
    self.assertEqual(d.nacon.numpy()[0], mjd.ncon)
    if mjd.ncon:
      np.testing.assert_allclose(d.contact.dist.numpy()[0], mjd.contact.dist[0], atol=2e-6 * scale, rtol=1e-5)
      np.testing.assert_allclose(d.contact.pos.numpy()[0], mjd.contact.pos[0], atol=2e-6 * scale, rtol=1e-5)
      np.testing.assert_allclose(d.contact.frame.numpy()[0, 0], mjd.contact.frame[0, :3], atol=2e-5)

  def test_plane_meshtet(self):
    # tetrahedron, separated in z by 0.1
    convex = Geom()
    convex.pos = wp.vec3(0.0)
    convex.rot = wp.mat33(np.eye(3))
    convex.graphadr = -1
    convex.vertnum = 4
    convex.vertadr = 0
    verts = np.array(
      [
        [-1, 0, 0.1],
        [1, 0, 0.1],
        [0, 1, 0.1],
        [0, 0.5, 1.1],
      ]
    )
    convex.vert = wp.array(verts, dtype=wp.vec3)

    dist = wp.empty(1, dtype=wp.vec4)
    wp.launch(plane_convex_test, inputs=[convex], outputs=[dist], dim=1)
    self.assertTrue((dist.numpy() > 0.05).all())

  @parameterized.named_parameters(
    ("pruned", 0.205, 4),
    ("early_exit", 0.214, 3),
  )
  def test_plane_convex_tilted_prism(self, z: float, expected_ncon: int):
    """Tests plane_convex pruning (7 -> 4) and n <= 4 early exit (3) on a 16-gon prism."""
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="prism" builtin="cone" params="16 1" scale="1 1 0.2"/>
        </asset>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          <body pos="0 0 {z}" euler="1 0 0">
            <freejoint/>
            <geom type="mesh" mesh="prism"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nconmax=8,
    )
    nacon, dist, pos, frame = _run_collision(m, d)
    self.assertEqual(nacon, expected_ncon)
    self.assertTrue((dist <= 0.0).all())
    np.testing.assert_allclose(frame, np.tile([0.0, 0.0, 1.0], (expected_ncon, 1)), atol=1e-5)
    for i in range(expected_ncon):
      for j in range(i + 1, expected_ncon):
        self.assertGreater(np.linalg.norm(pos[i] - pos[j]), 0.1)
    # TODO(team): remove version check once mujoco >= 4.2.1 is required.
    if util_pkg.check_version("mujoco>=4.2.1"):
      self.assertEqual(mjd.ncon, expected_ncon)
      np.testing.assert_allclose(np.sort(dist), np.sort(mjd.contact.dist[:expected_ncon]), atol=1e-4)

  def test_plane_convex_rounded_square_max_area(self):
    """Tests plane_convex keeps a near-max-area quad on a 40-vertex rounded square."""
    r = 0.05
    corners = (
      (1.0 - r, 1.0 - r, 0.0, 0.5 * np.pi),
      (r, 1.0 - r, 0.5 * np.pi, np.pi),
      (r, r, np.pi, 1.5 * np.pi),
      (1.0 - r, r, 1.5 * np.pi, 2.0 * np.pi),
    )
    ring = [
      (cx + r * np.cos(th) - 0.5, cy + r * np.sin(th) - 0.5) for cx, cy, a0, a1 in corners for th in np.linspace(a0, a1, 10)
    ]

    def _quad_area(pts: np.ndarray) -> float:
      p0, p1, p2, p3 = pts.astype(np.float64)
      return 0.5 * max(
        float(np.linalg.norm(np.cross(p0 - p1, p2 - p3))),
        float(np.linalg.norm(np.cross(p0 - p2, p1 - p3))),
        float(np.linalg.norm(np.cross(p0 - p3, p1 - p2))),
      )

    for shift in (0, 3, 7, 15, 29):
      with self.subTest(shift=shift):
        verts = " ".join(f"{x:.6f} {y:.6f} -0.1 {x:.6f} {y:.6f} 0.1" for x, y in (ring[(i + shift) % 40] for i in range(40)))
        _, mjd, m, d = test_data.fixture(
          xml=f"""
          <mujoco>
            <asset>
              <mesh name="rsq" vertex="{verts}"/>
            </asset>
            <worldbody>
              <geom type="plane" size="5 5 0.1"/>
              <body pos="0 0 0.09">
                <freejoint/>
                <geom type="mesh" mesh="rsq"/>
              </body>
            </worldbody>
          </mujoco>
          """,
          nconmax=8,
        )
        nacon, dist, pos, frame = _run_collision(m, d)
        self.assertEqual(nacon, 4)
        np.testing.assert_allclose(dist, -0.01, atol=1e-4)
        np.testing.assert_allclose(frame, np.tile([0.0, 0.0, 1.0], (4, 1)), atol=1e-5)
        # Exact anchored max quad area spans [0.9320, 0.9418] across all 40 vertices.
        area = _quad_area(pos)
        self.assertGreater(area, 0.931)
        self.assertLess(area, 0.9425)
        # TODO(team): remove version check once mujoco >= 4.2.1 is required.
        if util_pkg.check_version("mujoco>=4.2.1"):
          self.assertEqual(mjd.ncon, 4)
          np.testing.assert_allclose(dist, mjd.contact.dist[:4], atol=1e-4)
          self.assertGreater(_quad_area(mjd.contact.pos[:4]), 0.931)

  @parameterized.product(
    margin_type=["geom", "pair"],
    multiccd=["enable", "disable"],
    z=[0.195, 0.205],  # penetrating, within margin
  )
  def test_box_box_margin(self, margin_type, multiccd, z):
    """Box-box contacts with margin use CCD multicontact (4-point quad subset of mjc_BoxBox)."""
    geom_margin = 'margin="0.01"' if margin_type == "geom" else ""
    pair = '<pair geom1="box1" geom2="box2" margin="0.01"/>' if margin_type == "pair" else ""
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag multiccd="{multiccd}"/>
        </option>
        <worldbody>
          <body>
            <freejoint/>
            <geom name="box1" type="box" size=".1 .1 .1" {geom_margin}/>
          </body>
          <body pos="0.02 0.01 {z}" euler="0 0 10">
            <freejoint/>
            <geom name="box2" type="box" size=".1 .1 .1" {geom_margin}/>
          </body>
        </worldbody>
        <contact>
          {pair}
        </contact>
      </mujoco>
      """
    )

    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    d.contact.includemargin.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 4)
    self.assertGreaterEqual(mjd.ncon, nacon)

    dist = d.contact.dist.numpy()[:nacon]
    pos = d.contact.pos.numpy()[:nacon]
    frame = d.contact.frame.numpy()[:nacon].reshape((nacon, 9))
    includemargin = d.contact.includemargin.numpy()[:nacon]
    mj_dist = mjd.contact.dist[: mjd.ncon]
    mj_pos = mjd.contact.pos[: mjd.ncon]
    for j in range(nacon):
      # CCD multicontact prunes the clipped polygon to 4 contacts
      # (a subset of mjc_BoxBox's contacts)
      match = np.isclose(mj_dist, dist[j], atol=1e-6) & np.all(np.isclose(mj_pos, pos[j], atol=1e-6), axis=1)
      self.assertTrue(match.any(), f"MJWarp contact {j} not found in MuJoCo contacts")
      i = int(np.nonzero(match)[0][0])
      np.testing.assert_allclose(frame[j][:3], mjd.contact.frame[i][:3], atol=1e-6)
      np.testing.assert_allclose(includemargin[j], mjd.contact.includemargin[i], atol=1e-6)

  @parameterized.product(nworld=(1, 2), case=("single", "multiple", "unaligned"))
  def test_clipped_contact_distance(self, nworld, case):
    """A single clipped witness must use its own distance, just like multiple witnesses."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="cube" vertex="-.01 -.01 -.01  -.01 -.01 .01  -.01 .01 -.01  -.01 .01 .01
                                    .01 -.01 -.01   .01 -.01 .01   .01 .01 -.01   .01 .01 .01"/>
        </asset>
        <default>
          <geom type="mesh" mesh="cube" margin=".0005"/>
        </default>
        <worldbody>
          <geom/>
          <body pos="0 0 .03">
            <freejoint/>
            <geom/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=8,
    )
    corners = np.array([[x, y, z] for x in (-0.01, 0.01) for y in (-0.01, 0.01) for z in (-0.01, 0.01)])
    qpos, references = [], []
    for world in range(nworld):
      tilt, axis, gap, x, y = ((4.49, 5.676, 0.885, 2.13, 3.64), (4.43, 4.010, 0.881, 3.53, -0.31))[world]
      if case == "multiple":
        tilt, axis, gap, x, y = 2.5, 3 * np.pi / 4 + 0.05, 0.10 + 0.02 * world, 1.0, -2.0
      elif case == "unaligned":
        tilt = 20.0
      angle = np.deg2rad(tilt)
      quat = np.array([np.cos(angle / 2), np.sin(angle / 2) * np.cos(axis), np.sin(angle / 2) * np.sin(axis), 0])
      rot = np.empty(9)
      mujoco.mju_quat2Mat(rot, quat)
      low = (corners @ rot.reshape(3, 3).T)[:, 2].min()
      mjd.qpos[:] = np.concatenate(([x * 0.001, y * 0.001, 0.01 - low + gap * 0.001], quat))
      mujoco.mj_forward(mjm, mjd)
      self.assertEqual(mjd.ncon, 3 if case == "multiple" else 1)
      if case == "single":
        # Ensure this scene distinguishes clipped distance from the GJK distance.
        gjk_dist = mujoco.mj_geomDistance(mjm, mjd, 0, 1, 0.01, None)
        self.assertGreater(abs(gjk_dist - mjd.contact.dist[0]), 2e-6)
      qpos.append(mjd.qpos.copy())
      references.append((mjd.contact.dist.copy(), mjd.contact.pos.copy(), mjd.contact.includemargin.copy()))

    d.qpos.assign(np.array(qpos))
    mjw.kinematics(m, d)
    d.nacon.fill_(-1)
    d.contact.worldid.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.includemargin.fill_(wp.inf)
    mjw.collision(m, d)

    ncon = int(d.nacon.numpy()[0])
    self.assertEqual(ncon, sum(len(ref[0]) for ref in references))
    worldids = d.contact.worldid.numpy()[:ncon]
    distances = d.contact.dist.numpy()[:ncon]
    positions = d.contact.pos.numpy()[:ncon]
    margins = d.contact.includemargin.numpy()[:ncon]
    for world, (ref_dist, ref_pos, ref_margin) in enumerate(references):
      mask = worldids == world
      order = np.argsort(distances[mask])
      ref_order = np.argsort(ref_dist)
      self.assertEqual(mask.sum(), len(ref_dist))
      # At this 2 cm scale float32 distance errors are a few nanometres; 1e-5
      # would hide the 2.7 micrometre single-clipped-point regression.
      np.testing.assert_allclose(distances[mask][order], ref_dist[ref_order], atol=1e-7, rtol=0)
      np.testing.assert_allclose(positions[mask][order], ref_pos[ref_order], atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(margins[mask][order], ref_margin[ref_order], atol=1e-5, rtol=1e-5)
    if nworld == 2:
      self.assertFalse(np.array_equal(distances[worldids == 0], distances[worldids == 1]))

  @parameterized.parameters(
    (2.05, 4),  # shallow (within margin)
    (1.95, 4),  # deep (overlapping)
  )
  def test_mesh_mesh_multiccd_margin(self, z, expected_ncon):
    """Mesh-mesh contacts with margin and MULTICCD produce expected multicontacts."""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag multiccd="enable"/>
        </option>
        <asset>
          <mesh name="box" vertex="-1 -1 -1  1 -1 -1  1 1 -1  -1 1 -1  -1 -1 1  1 -1 1  1 1 1  -1 1 1"/>
        </asset>
        <worldbody>
          <body>
            <freejoint/>
            <geom name="m1" type="mesh" mesh="box" margin="0.05"/>
          </body>
          <body pos="0 0 {z}">
            <freejoint/>
            <geom name="m2" type="mesh" mesh="box" margin="0.05"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    d.contact.includemargin.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, expected_ncon)
    dist = d.contact.dist.numpy()[:nacon]
    includemargin = d.contact.includemargin.numpy()[:nacon]
    np.testing.assert_allclose(dist, z - 2.0, atol=1e-5)
    np.testing.assert_allclose(includemargin, 0.1, atol=1e-5)

  @parameterized.parameters(
    (
      """
      <mujoco>
        <statistic meansize="0.15"/>
        <option>
          <flag gravity="disable" multiccd="enable"/>
        </option>
        <worldbody>
          <body pos="0 0 .265">
            <freejoint/>
            <geom type="box" size=".05 .05 .05" margin="0.1" gap="0.1"/>
          </body>
          <body mocap="true">
            <geom name="geom2" type="cylinder" size=".2 .2"/>
          </body>
        </worldbody>
      </mujoco>
      """,
    ),
    (
      """
      <mujoco>
        <statistic meansize="0.15"/>
        <option>
          <flag gravity="disable" multiccd="enable"/>
        </option>
        <worldbody>
          <body pos="0 0 .265">
            <freejoint/>
            <geom name="box" type="box" size=".05 .05 .05" margin="0.005"/>
          </body>
          <body mocap="true">
            <geom name="cyl" type="cylinder" size=".2 .2"/>
          </body>
        </worldbody>
        <contact>
          <pair geom1="box" geom2="cyl" margin="0.1" gap="0.1"/>
        </contact>
      </mujoco>
      """,
    ),
  )
  def test_cylinder_box_margin_multiccd(self, xml):
    """Cylinder-box face-face contacts with margin and MULTICCD (geom margin and pair override)."""
    _, _, m, d = test_data.fixture(xml=xml)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    mjw.collision(m, d)
    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 4)
    np.testing.assert_allclose(d.contact.dist.numpy()[:nacon], 0.015, atol=1e-5)
    np.testing.assert_allclose(d.contact.pos.numpy()[:nacon, 2], 0.2075, atol=1e-5)

  @parameterized.parameters((0.17, 0.02, 0.11), (0.08, -0.07, 0.065))
  def test_cylinder_box_side_edge_margin_multiccd(self, z, expected_dist, expected_z):
    """Cylinder-box side-edge contacts with margin and MULTICCD."""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag multiccd="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="box" size="1 1 0.1" margin="0.05"/>
          <body pos="0 0 {z}">
            <freejoint/>
            <geom name="cyl" type="cylinder" zaxis="1 0 0" size="0.05 0.2" margin="0.05"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    mjw.collision(m, d)
    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 2)
    np.testing.assert_allclose(d.contact.dist.numpy()[:nacon], expected_dist, atol=1e-5)
    np.testing.assert_allclose(d.contact.pos.numpy()[:nacon, 2], expected_z, atol=1e-5)

  @parameterized.parameters((0.17, 0.02, 0.11), (0.08, -0.07, 0.065))
  def test_capsule_mesh_margin_multiccd(self, z, expected_dist, expected_z):
    """Capsule-mesh contacts with margin and MULTICCD (shallow and deep penetration)."""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag multiccd="enable"/>
        </option>
        <asset>
          <mesh name="boxmesh"
                vertex="-1 -1 -0.1   1 -1 -0.1   1  1 -0.1  -1  1 -0.1
                        -1 -1  0.1   1 -1  0.1   1  1  0.1  -1  1  0.1"/>
        </asset>
        <worldbody>
          <geom name="floor" type="mesh" mesh="boxmesh" margin="0.05"/>
          <body pos="0 0 {z}">
            <freejoint/>
            <geom name="cap" type="capsule" zaxis="1 0 0" size="0.05 0.2" margin="0.05"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    mjw.collision(m, d)
    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 2)
    np.testing.assert_allclose(d.contact.dist.numpy()[:nacon], expected_dist, atol=1e-5)
    np.testing.assert_allclose(d.contact.pos.numpy()[:nacon, 2], expected_z, atol=1e-5)

  def test_tilted_box_mesh_margin_multiccd(self):
    """Tilted box-mesh contacts with margin and MULTICCD."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag multiccd="enable"/>
        </option>
        <asset>
          <mesh name="floor"
                vertex="-1 -1 -0.1   1 -1 -0.1   1  1 -0.1  -1  1 -0.1
                        -1 -1  0.0   1 -1  0.0   1  1  0.0  -1  1  0.0"/>
        </asset>
        <worldbody>
          <geom name="floor" type="mesh" mesh="floor" margin="0.05"/>
          <body pos="0 0 0.13" euler="5 0 0">
            <freejoint/>
            <geom name="box" type="box" size="0.1 0.1 0.1" margin="0.05"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    mjw.collision(m, d)
    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 4)

    cos5 = np.cos(np.deg2rad(5.0))
    sin5 = np.sin(np.deg2rad(5.0))
    y_lower = -0.1 * cos5 + 0.1 * sin5
    z_lower = 0.13 - 0.1 * sin5 - 0.1 * cos5
    y_upper = 0.1 * cos5 + 0.1 * sin5
    z_upper = 0.13 + 0.1 * sin5 - 0.1 * cos5

    pos = d.contact.pos.numpy()[:nacon]
    dist = d.contact.dist.numpy()[:nacon]
    np.testing.assert_allclose(np.abs(pos[:, 0]), 0.1, atol=1e-5)
    lower = pos[:, 1] < 0
    self.assertEqual(int(np.sum(lower)), 2)
    np.testing.assert_allclose(pos[lower, 1], y_lower, atol=1e-5)
    np.testing.assert_allclose(pos[lower, 2], 0.5 * z_lower, atol=1e-5)
    np.testing.assert_allclose(dist[lower], z_lower, atol=1e-5)
    np.testing.assert_allclose(pos[~lower, 1], y_upper, atol=1e-5)
    np.testing.assert_allclose(pos[~lower, 2], 0.5 * z_upper, atol=1e-5)
    np.testing.assert_allclose(dist[~lower], z_upper, atol=1e-5)

  @parameterized.named_parameters(
    ("mesh_plate_first", '<geom type="mesh" mesh="plate"/>', True),
    ("mesh_bar_first", '<geom type="mesh" mesh="plate"/>', False),
    ("box_plate", '<geom type="box" size=".05 .05 .005"/>', True),
    ("cylinder_plate", '<geom type="cylinder" size=".05 .005"/>', True),
  )
  def test_multiccd_edge_face_either_geom(self, plate_geom, plate_first):
    """MULTICCD finds an edge-face contact whichever geom has the edge, as MuJoCo does."""
    # a square bar lies level on one edge across the raised border of a plate tilted by 3
    # degrees: the two edges cross at the deepest point, and only the edge of the bar lies
    # along a face
    plate = f'<body euler="0 -3 0">{plate_geom}</body>'
    bar = '<body pos=".07 0 .0207" euler="45 0 0"><freejoint/><geom type="mesh" mesh="bar"/></body>'
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="plate" scale=".05 .05 .005"
                vertex="-1 -1 -1  1 -1 -1  -1 1 -1  1 1 -1  -1 -1 1  1 -1 1  -1 1 1  1 1 1"/>
          <mesh name="bar" scale=".03 .01 .01"
                vertex="-1 -1 -1  1 -1 -1  -1 1 -1  1 1 -1  -1 -1 1  1 -1 1  -1 1 1  1 1 1"/>
        </asset>
        <worldbody>
          {plate + bar if plate_first else bar + plate}
        </worldbody>
      </mujoco>
      """
    )
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)

    # MuJoCo makes one contact where the edges cross and one at the end of the bar
    self.assertEqual(mjd.ncon, 2)
    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, mjd.ncon)
    order = np.argsort(d.contact.pos.numpy()[:nacon, 0])
    mj_order = np.argsort(mjd.contact.pos[:, 0])
    np.testing.assert_allclose(d.contact.dist.numpy()[order], mjd.contact.dist[mj_order], atol=1e-5)
    np.testing.assert_allclose(d.contact.pos.numpy()[order], mjd.contact.pos[mj_order], atol=1e-5)
    np.testing.assert_allclose(d.contact.frame.numpy()[order, 0], mjd.contact.frame[mj_order, :3], atol=1e-4)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.named_parameters(
    ("box_mesh", 'type="box" size=".02 .015 .01"'),
    ("mesh_mesh", 'type="mesh" mesh="box"'),
  )
  def test_multiccd_edge_face_random(self, geom1):
    """Box-mesh and mesh-mesh MULTICCD contact counts match MuJoCo in random near-aligned poses."""
    npose = 100
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="box" scale=".02 .015 .01"
                vertex="-1 -1 -1  1 -1 -1  -1 1 -1  1 1 -1  -1 -1 1  1 -1 1  -1 1 1  1 1 1"/>
        </asset>
        <worldbody>
          <body>
            <freejoint/>
            <geom {geom1}/>
          </body>
          <body>
            <freejoint/>
            <geom type="mesh" mesh="box"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=npose,
    )

    # rotations by multiples of 90 degrees, tilted by a few degrees, with geom 2 lowered onto
    # geom 1 until they overlap by 0.1 to 2 mm
    rng = np.random.default_rng(0)
    fromto = np.zeros(6)
    qpos = np.zeros((npose, mjm.nq))
    ncon = np.zeros(npose, dtype=int)
    for i in range(npose):
      for adr in (3, 10):
        mujoco.mju_mat2Quat(qpos[i, adr : adr + 4], _random_near_aligned_rotation(rng, 3.0).flatten())
      qpos[i, 7:9] = rng.uniform(-0.01, 0.01, size=2)
      lo, hi = 0.0, 0.1
      for _ in range(50):
        qpos[i, 9] = 0.5 * (lo + hi)
        mjd.qpos[:] = qpos[i]
        mujoco.mj_kinematics(mjm, mjd)
        if mujoco.mj_geomDistance(mjm, mjd, 0, 1, 1.0, fromto) > 0.0:
          hi = qpos[i, 9]
        else:
          lo = qpos[i, 9]
      qpos[i, 9] = hi - rng.uniform(1e-4, 2e-3)
      mjd.qpos[:] = qpos[i]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      ncon[i] = mjd.ncon

    d.qpos.assign(qpos.astype(np.float32))
    d.nacon.fill_(-1)
    d.contact.worldid.fill_(-1)
    mjw.kinematics(m, d)
    mjw.collision(m, d)
    nacon = int(d.nacon.numpy()[0])
    worldid = d.contact.worldid.numpy()[:nacon]
    # about 0.1% of such poses differ from MuJoCo for other reasons, so one pose may differ
    differ = np.nonzero(np.bincount(worldid, minlength=npose) != ncon)[0]
    self.assertLessEqual(len(differ), 1, f"contact counts differ from MuJoCo in poses {differ.tolist()}")
    # the poses include face-face, edge-face and single-point contacts
    self.assertGreater(np.sum(ncon == 4), 10)
    self.assertGreater(np.sum(ncon == 2), 10)
    self.assertGreater(np.sum(ncon == 1), 10)

  @parameterized.product(
    broadphase=list(BroadphaseType),
    broadphase_filter=[
      types.BroadphaseFilter.PLANE | types.BroadphaseFilter.SPHERE,
      types.BroadphaseFilter.PLANE | types.BroadphaseFilter.AABB,
      types.BroadphaseFilter.PLANE | types.BroadphaseFilter.OBB,
    ],
    margins=[
      # (pair margin, pair gap, geom margin): explicit pair settings override the geom margins
      (0.1, 0.0, 0.0),
      (0.1, 0.05, 0.0),
      (0.0, 0.0, 0.1),
      (0.03, 0.0, 0.1),
    ],
  )
  def test_contact_pair_margin_broadphase(self, broadphase, broadphase_filter, margins):
    """Explicit contact pairs use the pair margin and gap in the broadphase, as in MuJoCo."""
    pair_margin, pair_gap, geom_margin = margins
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 .1" margin="{geom_margin}"/>
          <body pos="0 0 0.15">
            <freejoint/>
            <geom name="sphere1" size=".1" margin="{geom_margin}"/>
          </body>
          <body pos="0.25 0 0.15">
            <freejoint/>
            <geom name="sphere2" size=".1" margin="{geom_margin}"/>
          </body>
          <body pos="0.55 0.01 0.15" euler="0 0 20">
            <freejoint/>
            <geom name="box" type="box" size=".1 .1 .1" margin="{geom_margin}"/>
          </body>
        </worldbody>
        <contact>
          <pair geom1="sphere1" geom2="sphere2" margin="{pair_margin}" gap="{pair_gap}"/>
          <pair geom1="sphere2" geom2="box" margin="{pair_margin}" gap="{pair_gap}"/>
          <pair geom1="floor" geom2="sphere1" margin="{pair_margin}" gap="{pair_gap}"/>
          <pair geom1="floor" geom2="box" margin="{pair_margin}" gap="{pair_gap}"/>
        </contact>
      </mujoco>
      """,
      overrides={
        "opt.broadphase": broadphase,
        "opt.broadphase_filter": broadphase_filter,
      },
    )

    d.contact.dist.fill_(wp.inf)
    d.contact.includemargin.fill_(wp.inf)
    d.contact.geom.fill_(-1)
    mjw.collision(m, d)

    nacon = d.nacon.numpy()[0]
    self.assertEqual(nacon, mjd.ncon)
    geom = d.contact.geom.numpy()[:nacon]
    dist = d.contact.dist.numpy()[:nacon]
    includemargin = d.contact.includemargin.numpy()[:nacon]
    for i in range(mjd.ncon):
      match = np.all(np.sort(geom, axis=1) == np.sort(mjd.contact.geom[i]), axis=1)
      match &= np.isclose(dist, mjd.contact.dist[i], atol=1e-5)
      self.assertTrue(
        match.any(),
        f"MuJoCo contact {i} (geoms {mjd.contact.geom[i]}) not found in MJWarp contacts",
      )
      j = int(np.nonzero(match)[0][0])
      np.testing.assert_allclose(includemargin[j], mjd.contact.includemargin[i], atol=1e-6)

  @parameterized.parameters(list(BroadphaseType))
  def test_contact_pair(self, broadphase):
    """Tests contact pair."""
    # no pairs
    _, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="sphere" size=".1"/>
          </body>
        </worldbody>
      </mujoco>
    """,
      overrides={"opt.broadphase": broadphase},
    )
    self.assertTrue((m.nxn_pairid.numpy()[:][:, 0] == -1).all())

    # 1 pair
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom name="geom1" type="sphere" size=".1"/>
          </body>
          <body>
            <freejoint/>
            <geom name="geom2" type="sphere" size=".1"/>
          </body>
        </worldbody>
        <contact>
          <pair geom1="geom1" geom2="geom2" margin="-1" gap="3" condim="6" friction="5 4 3 2 1" solref="-.25 -.5" solreffriction="2 4" solimp=".1 .2 .3 .4 .5"/>
        </contact>
      </mujoco>
    """
    )
    self.assertTrue((m.nxn_pairid.numpy()[:][:, 0] == 0).all())

    d.nacon.zero_()
    d.contact.dim.zero_()

    for arr in (
      d.contact.includemargin,
      d.contact.friction,
      d.contact.solref,
      d.contact.solreffriction,
      d.contact.solimp,
    ):
      arr.fill_(wp.inf)

    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], 1)
    self.assertEqual(d.contact.includemargin.numpy()[0], -1)
    self.assertEqual(d.contact.dim.numpy()[0], 6)
    np.testing.assert_allclose(d.contact.friction.numpy()[0], np.array([5, 4, 3, 2, 1]))
    np.testing.assert_allclose(d.contact.solref.numpy()[0], np.array([-0.25, -0.5]))
    np.testing.assert_allclose(d.contact.solreffriction.numpy()[0], np.array([2.0, 4.0]))
    np.testing.assert_allclose(d.contact.solimp.numpy()[0], np.array([0.1, 0.2, 0.3, 0.4, 0.5]))

    # 1 pair: override contype and conaffinity
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body name="body1">
            <freejoint/>
            <geom name="geom1" type="sphere" size=".1" contype="0" conaffinity="0"/>
          </body>
          <body name="body2">
            <freejoint/>
            <geom name="geom2" type="sphere" size=".1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <contact>
          <pair geom1="geom1" geom2="geom2" margin="-1" gap="3" condim="6" friction="5 4 3 2 1" solref="-.25 -.5" solreffriction="2 4" solimp=".1 .2 .3 .4 .5"/>
        </contact>
      </mujoco>
    """
    )
    self.assertTrue((m.nxn_pairid.numpy()[:][:, 0] == 0).all())

    d.nacon.zero_()
    d.contact.dim.zero_()

    for arr in (
      d.contact.includemargin,
      d.contact.friction,
      d.contact.solref,
      d.contact.solreffriction,
      d.contact.solimp,
    ):
      arr.fill_(wp.inf)

    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], 1)
    self.assertEqual(d.contact.includemargin.numpy()[0], -1)
    self.assertEqual(d.contact.dim.numpy()[0], 6)
    np.testing.assert_allclose(d.contact.friction.numpy()[0], np.array([5, 4, 3, 2, 1]))
    np.testing.assert_allclose(d.contact.solref.numpy()[0], np.array([-0.25, -0.5]))
    np.testing.assert_allclose(d.contact.solreffriction.numpy()[0], np.array([2.0, 4.0]))
    np.testing.assert_allclose(d.contact.solimp.numpy()[0], np.array([0.1, 0.2, 0.3, 0.4, 0.5]))

    # 1 pair: override exclude
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body name="body1">
            <freejoint/>
            <geom name="geom1" type="sphere" size=".1"/>
          </body>
          <body name="body2">
            <freejoint/>
            <geom name="geom2" type="sphere" size=".1"/>
          </body>
        </worldbody>
        <contact>
          <exclude body1="body1" body2="body2"/>
          <pair geom1="geom1" geom2="geom2" margin="-1" gap="3" condim="6" friction="5 4 3 2 1" solref="-.25 -.5" solreffriction="2 4" solimp=".1 .2 .3 .4 .5"/>
        </contact>
      </mujoco>
    """
    )
    self.assertTrue((m.nxn_pairid.numpy()[:][:, 0] == 0).all())

    d.nacon.zero_()
    d.contact.dim.zero_()

    for arr in (
      d.contact.includemargin,
      d.contact.friction,
      d.contact.solref,
      d.contact.solreffriction,
      d.contact.solimp,
    ):
      arr.fill_(wp.inf)

    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], 1)
    self.assertEqual(d.contact.includemargin.numpy()[0], -1)
    self.assertEqual(d.contact.dim.numpy()[0], 6)
    np.testing.assert_allclose(d.contact.friction.numpy()[0], np.array([5, 4, 3, 2, 1]))
    np.testing.assert_allclose(d.contact.solref.numpy()[0], np.array([-0.25, -0.5]))
    np.testing.assert_allclose(d.contact.solreffriction.numpy()[0], np.array([2.0, 4.0]))
    np.testing.assert_allclose(d.contact.solimp.numpy()[0], np.array([0.1, 0.2, 0.3, 0.4, 0.5]))

    # 1 pair 1 exclude
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body name="body1">
            <freejoint/>
            <geom name="geom1" type="sphere" size=".1"/>
          </body>
          <body name="body2">
            <freejoint/>
            <geom name="geom2" type="sphere" size=".1"/>
          </body>
          <body name="body3">
            <freejoint/>
            <geom name="geom3" type="sphere" size=".1"/>
          </body>
        </worldbody>
        <contact>
          <exclude body1="body1" body2="body2"/>
          <pair geom1="geom2" geom2="geom3" margin="-1" gap="3" condim="6" friction="5 4 3 2 1" solref="-.25 -.5" solreffriction="2 4" solimp=".1 .2 .3 .4 .5"/>
        </contact>
      </mujoco>
    """
    )
    np.testing.assert_equal(m.nxn_pairid.numpy()[:][:, 0], np.array([-2, -1, 0]))

    d.nacon.zero_()
    d.contact.dim.zero_()

    for arr in (
      d.contact.includemargin,
      d.contact.friction,
      d.contact.solref,
      d.contact.solreffriction,
      d.contact.solimp,
    ):
      arr.fill_(wp.inf)

    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], 2)
    self.assertEqual(d.contact.includemargin.numpy()[1], -1)
    self.assertEqual(d.contact.dim.numpy()[1], 6)
    np.testing.assert_allclose(d.contact.friction.numpy()[1], np.array([5, 4, 3, 2, 1]))
    np.testing.assert_allclose(d.contact.solref.numpy()[1], np.array([-0.25, -0.5]))
    np.testing.assert_allclose(d.contact.solreffriction.numpy()[1], np.array([2.0, 4.0]))
    np.testing.assert_allclose(d.contact.solimp.numpy()[1], np.array([0.1, 0.2, 0.3, 0.4, 0.5]))

  @parameterized.product(constraint=(0, DisableBit.CONSTRAINT), contact=(0, DisableBit.CONTACT))
  def test_collision_disableflags(self, constraint, contact):
    """Tests collision disableflags."""
    mjm, mjd, m, d = test_data.fixture(
      "humanoid/humanoid.xml", keyframe=0, overrides={"opt.disableflags": constraint | contact}
    )

    mujoco.mj_collision(mjm, mjd)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], mjd.ncon)

  def test_hfield_maxconpair(self):
    _XML = """
    <mujoco>
      <asset>
        <hfield name="hfield" nrow="10" ncol="10" size="1e-1 1e-1 1 1"/>
      </asset>
      <worldbody>
        <body>
          <joint type="slide" axis="0 0 1"/>
          <geom type="box" size="1 1 .1"/>
        </body>
        <geom type="hfield" hfield="hfield"/>
      </worldbody>
      <keyframe>
        <key qpos=".099"/>
      </keyframe>
    </mujoco>
    """

    _, _, m, d = test_data.fixture(xml=_XML, keyframe=0)

    mjw.collision(m, d)

    np.testing.assert_equal(d.nacon.numpy()[0], 4)
    self.assertTrue(d.overflow.numpy()[0] & types.OverflowType.HFIELD)

  @parameterized.parameters(1, 2)
  def test_hfield_sparse_subgrid_contacts(self, nworld):
    """Tests that non-colliding prisms in the subgrid do not starve active contacts."""
    # The box is rotated 45 deg, so its subgrid is a large square while the box itself only
    # occupies the diagonal: 1458 prisms, of which more than MJ_MAXCONPAIR are in contact.
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <hfield name="hfield" nrow="40" ncol="40" size="1 1 .1 .1"/>
        </asset>
        <worldbody>
          <body pos="0 0 .095" euler="0 0 45">
            <freejoint/>
            <geom type="box" size=".9 .02 .1"/>
          </body>
          <geom type="hfield" hfield="hfield"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      # Vary world 1 so it does not collide.
      qpos = d.qpos.numpy()
      qpos[1, 2] += 1.0
      d.qpos.assign(qpos)
      mjw.kinematics(m, d)

    d.nacon.fill_(-1)
    d.overflow.zero_()

    mjw.collision(m, d)

    nacon = d.nacon.numpy()[0]
    np.testing.assert_equal(nacon, 4)
    np.testing.assert_equal(d.contact.worldid.numpy()[:nacon], 0)
    self.assertTrue(d.overflow.numpy()[0] & types.OverflowType.HFIELD)

    if nworld == 2:
      self.assertFalse(d.overflow.numpy()[1] & types.OverflowType.HFIELD)

  @parameterized.parameters(1, 2)
  def test_hfield_sparse_subgrid_no_overflow(self, nworld):
    """Tests that non-colliding prisms in the subgrid do not report an overflow."""
    # As above at a coarser resolution: 72 prisms, far fewer than MJ_MAXCONPAIR in contact.
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <hfield name="hfield" nrow="9" ncol="9" size="1 1 .1 .1"/>
        </asset>
        <worldbody>
          <body pos="0 0 .095" euler="0 0 45">
            <freejoint/>
            <geom type="box" size=".9 .02 .1"/>
          </body>
          <geom type="hfield" hfield="hfield"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      # Vary world 1 so it does not collide.
      qpos = d.qpos.numpy()
      qpos[1, 2] += 1.0
      d.qpos.assign(qpos)
      mjw.kinematics(m, d)

    d.nacon.fill_(-1)
    d.overflow.zero_()

    mjw.collision(m, d)

    nacon = d.nacon.numpy()[0]
    np.testing.assert_equal(nacon, 4)
    np.testing.assert_equal(d.contact.worldid.numpy()[:nacon], 0)
    self.assertFalse(d.overflow.numpy()[0] & types.OverflowType.HFIELD)

    if nworld == 2:
      self.assertFalse(d.overflow.numpy()[1] & types.OverflowType.HFIELD)

  def test_hfield_contact_filtering(self):
    """Tests scale-consistent hfield contact filtering and duplicate rejection."""
    # 5 mm grid cells on a flat 60x60 mm hfield:
    # - 10x10x10 mm box covers 2x2 cells (area ~1e-4 m^2 < 1e-3) and needs 4 distinct contacts.
    # - 10 mm sphere centered on a shared grid vertex touches 6 prisms at the same point.
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <hfield name="hfield" nrow="13" ncol="13" size=".03 .03 .01 .01"/>
        </asset>
        <worldbody>
          <geom type="hfield" hfield="hfield"/>
          <body pos=".015 0 .0049">
            <freejoint/>
            <geom name="box" type="box" size=".005 .005 .005"/>
          </body>
          <body pos="0 0 .0049">
            <freejoint/>
            <geom name="sphere" size=".005"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    d.contact.geom.fill_(wp.vec2i(-1, -1))
    nacon, dist, pos, _ = _run_collision(m, d)
    geom = d.contact.geom.numpy()[:nacon]
    box_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "box")
    sphere_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "sphere")

    box_mask = geom[:, 1] == box_id
    box_pos = pos[box_mask]
    self.assertEqual(len(box_pos), 4)
    self.assertTrue((dist[box_mask] < 0).all())
    for i in range(4):
      for j in range(i + 1, 4):
        self.assertGreater(np.linalg.norm(box_pos[i] - box_pos[j]), 1e-3)

    sphere_mask = geom[:, 1] == sphere_id
    self.assertEqual(int(sphere_mask.sum()), 1)
    self.assertLess(dist[sphere_mask][0], 0)

  def test_min_friction(self):
    with self.assertWarns(UserWarning):
      _, _, _, d = test_data.fixture(
        xml="""
      <mujoco>
        <worldbody>
          <body>
            <geom type="sphere" size=".1" friction="0 0 0"/>
            <joint type="slide"/>
          </body>
          <body>
            <geom type="sphere" size=".1" friction="0 0 0"/>
            <joint type="slide"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0 .1"/>
        </keyframe>
      </mujoco>
      """,
        keyframe=0,
      )

    self.assertEqual(d.nacon.numpy()[0], 1)
    np.testing.assert_allclose(d.contact.friction.numpy()[0], types.MJ_MINMU)

  @parameterized.product(
    priority=[("1", "1"), ("1", "2"), ("2", "1")],
    solref=[(".02 1", ".03 .8"), ("-1000 -10", ".03 .8"), (".02 1", "-500 -20")],
  )
  def test_contact_parameter_mixing(self, priority, solref):
    priority1, priority2 = priority
    solref1, solref2 = solref
    _, mjd, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <worldbody>
        <geom type="plane" size="10 10 .001" friction=".01 .02 .03" priority="{priority1}" condim="1" margin=".002"
              solref="{solref1}" solimp=".8 .9 .01"/>
        <body>
          <geom type="sphere" size=".1" friction=".123 .456 .789" priority="{priority2}" condim="3" margin=".004"
                solref="{solref2}"/>
          <freejoint/>
        </body>
      </worldbody>
      <keyframe>
        <key qpos="0 0 .075 1 0 0 0"/>
      </keyframe>
    </mujoco>
    """,
      keyframe=0,
    )

    d.contact.solref.fill_(wp.inf)
    d.contact.solimp.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = d.nacon.numpy()[0]
    _assert_eq(nacon, 1, "nacon")
    _assert_eq(d.contact.friction.numpy()[0], mjd.contact.friction[0], "friction")
    _assert_eq(d.contact.solref.numpy()[0], mjd.contact.solref[0], "solref")
    _assert_eq(d.contact.solimp.numpy()[0], mjd.contact.solimp[0], "solimp")
    _assert_eq(d.contact.includemargin.numpy()[0], mjd.contact.includemargin[0], "includemargin")
    _assert_eq(d.contact.dim.numpy()[0], mjd.contact.dim[0], "dim")

  @parameterized.parameters(
    ("max", (0.64, 0.64, 0.16, 0.09, 0.09)),
    ("geometric", (0.32, 0.32, 0.08, 0.03, 0.03)),
    ("min", (0.16, 0.16, 0.04, 0.01, 0.01)),
  )
  def test_contact_fricmix(self, fricmix, expected):
    """Tests option.fricmix modes across primitive, convex, hfield, and sdf contacts."""
    # Primitive (plane-sphere), Convex (box-box), HField (hfield-sphere), SDF (sdf-sphere)
    # plus priority override and explicit pair override in a single collision pass.
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option fricmix="{fricmix}" sdf_iterations="10" sdf_initpoints="40"/>
        <asset>
          <hfield name="hf" nrow="5" ncol="5" size="1 1 0.1 0.1"/>
          <mesh name="cube"
                vertex="0.1 0.1 0.1  0.1 0.1 -0.1  0.1 -0.1 0.1  0.1 -0.1 -0.1
                        -0.1 0.1 0.1  -0.1 0.1 -0.1  -0.1 -0.1 0.1  -0.1 -0.1 -0.1"/>
        </asset>
        <worldbody>
          <!-- Primitive: plane vs sphere -->
          <geom name="prim1" type="plane" size="10 10 .001" friction="0.16 0.04 0.01"/>
          <body pos="0 0 0.09">
            <freejoint/>
            <geom name="prim2" size="0.1" friction="0.64 0.16 0.09"/>
          </body>
          <!-- Convex: box vs box -->
          <geom name="box1" type="box" pos="5 0 0" size="0.2 0.2 0.2" friction="0.16 0.04 0.01"/>
          <body pos="5 0 0.38">
            <freejoint/>
            <geom name="box2" type="box" size="0.2 0.2 0.2" friction="0.64 0.16 0.09"/>
          </body>
          <!-- HField: hfield vs sphere -->
          <geom name="hf1" type="hfield" hfield="hf" pos="10 0 0" friction="0.16 0.04 0.01"/>
          <body pos="10 0 0.08">
            <freejoint/>
            <geom name="hf2" size="0.1" friction="0.64 0.16 0.09"/>
          </body>
          <!-- SDF: sphere vs sdf -->
          <geom name="sdf1" type="sphere" pos="15 0 0" size="0.1" friction="0.16 0.04 0.01"/>
          <body pos="15 0 0.18">
            <freejoint/>
            <geom name="sdf2" type="sdf" mesh="cube" friction="0.64 0.16 0.09"/>
          </body>
          <!-- Priority override -->
          <geom name="prio1" type="sphere" pos="20 0 0" size="0.1" priority="1" friction="0.16 0.04 0.01"/>
          <body pos="20 0 0.18">
            <freejoint/>
            <geom name="prio2" size="0.1" priority="0" friction="0.64 0.16 0.09"/>
          </body>
          <!-- Explicit pair override -->
          <geom name="pair1" type="sphere" pos="25 0 0" size="0.1" friction="0.16 0.04 0.01"/>
          <body pos="25 0 0.18">
            <freejoint/>
            <geom name="pair2" size="0.1" friction="0.64 0.16 0.09"/>
          </body>
        </worldbody>
        <contact>
          <pair geom1="pair1" geom2="pair2" friction="0.9 0.9 0.3 0.2 0.2"/>
        </contact>
      </mujoco>
      """,
    )

    d.nacon.zero_()
    d.contact.friction.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = d.nacon.numpy()[0]
    self.assertGreater(nacon, 0)
    self.assertEqual(int(d.overflow.numpy()[0]), 0)

    c_geoms = {tuple(sorted(mjd.contact.geom[i])) for i in range(mjd.ncon)}
    w_geoms = d.contact.geom.numpy()[:nacon]
    w_fric = d.contact.friction.numpy()[:nacon]
    c_fric = {tuple(sorted(mjd.contact.geom[i])): mjd.contact.friction[i] for i in range(mjd.ncon)}
    expected_map = {
      ("prim1", "prim2"): expected,
      ("box1", "box2"): expected,
      ("hf1", "hf2"): expected,
      ("sdf1", "sdf2"): expected,
      ("prio1", "prio2"): (0.16, 0.16, 0.04, 0.01, 0.01),
      ("pair1", "pair2"): (0.9, 0.9, 0.3, 0.2, 0.2),
    }
    name_to_id = {mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, i): i for i in range(mjm.ngeom)}
    for (n1, n2), exp in expected_map.items():
      key = tuple(sorted((name_to_id[n1], name_to_id[n2])))
      self.assertIn(key, c_geoms)
      matches = [i for i in range(nacon) if tuple(sorted(w_geoms[i])) == key]
      self.assertNotEmpty(matches, f"Missing contact for {n1}-{n2}")
      for i in matches:
        _assert_eq(w_fric[i], c_fric[key], f"{n1}-{n2}")
        _assert_eq(w_fric[i], np.array(exp, dtype=np.float32), f"{n1}-{n2}_expected")

  def test_box_box_face_penetration_depth(self):
    """Tests box-box face-to-face penetration depth calculation."""
    _, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <geom type="box" size="0.5 0.5 0.5"/>
        </body>
        <body pos="0 0 0.8">
          <freejoint/>
          <geom type="box" size="0.5 0.5 0.5"/>
        </body>
      </worldbody>
    </mujoco>
    """
    )

    d.contact.dist.fill_(wp.inf)
    mjw.collision(m, d)

    # Both boxes have size 0.5, so faces are at z=0.5 and z=0.3 (0.8-0.5)
    # Penetration depth should be 0.5 - 0.3 = 0.2
    expected_penetration = -0.2

    nacon = d.nacon.numpy()[0]
    self.assertGreater(nacon, 0, "Should have contacts")
    self.assertGreater(mjd.ncon, 0, "MuJoCo should have contacts")

    for i in range(mjd.ncon):
      mj_dist = mjd.contact.dist[i]
      self.assertAlmostEqual(
        mj_dist,
        expected_penetration,
        places=2,
        msg=f"MuJoCo contact {i}: Expected penetration {expected_penetration:.4f}, got {mj_dist:.4f}",
      )

    mjw_dist = d.contact.dist.numpy()
    for i in range(nacon):
      self.assertAlmostEqual(
        mjw_dist[i],
        expected_penetration,
        places=2,
        msg=f"Contact {i}: Expected penetration {expected_penetration:.4f}, got {mjw_dist[i]:.4f}",
      )

  _SDF_VOLUME = {
    "sdf_plane": """
        <mujoco>
          <option sdf_iterations="10" sdf_initpoints="40"/>
          <asset>
            <mesh name="cube"
             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
          </asset>
          <worldbody>
            <geom size="40 40 40" type="plane"/>
            <body pos="0 0 1" euler="45 0 0">
              <freejoint/>
              <geom type="sdf" mesh="cube"/>
            </body>
          </worldbody>
        </mujoco>
    """,
    "sdf_sphere": """
        <mujoco>
          <option sdf_iterations="10" sdf_initpoints="40"/>
          <asset>
            <mesh name="cube"
             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
          </asset>
          <worldbody>
            <body pos="0 0 0">
              <geom type="sphere" size="0.5"/>
            </body>
            <body pos="0 0 1.3" euler="30 0 0">
              <freejoint/>
              <geom type="sdf" mesh="cube"/>
            </body>
          </worldbody>
        </mujoco>
    """,
    "sdf_sdf_two_cubes": """
        <mujoco>
          <option sdf_iterations="10" sdf_initpoints="40"/>
          <asset>
            <mesh name="cube1"
             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
            <mesh name="cube2"
             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
          </asset>
          <worldbody>
            <body pos="0 0 0">
              <geom type="sdf" mesh="cube1"/>
            </body>
            <body pos="0 0 1.8" euler="45 0 0">
              <freejoint/>
              <geom type="sdf" mesh="cube2"/>
            </body>
          </worldbody>
        </mujoco>
    """,
    "sdf_sdf_different_meshes": """
        <mujoco>
          <option sdf_iterations="10" sdf_initpoints="40"/>
          <asset>
            <mesh name="cube"
             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
            <mesh name="wedge"
             vertex="0 0 0  1 0 0  0.5 1 0  0 0 1  1 0 1  0.5 1 1"/>
          </asset>
          <worldbody>
            <body pos="0 0 0">
              <geom type="sdf" mesh="cube"/>
            </body>
            <body pos="0.5 0.5 1.8" euler="30 20 0">
              <freejoint/>
              <geom type="sdf" mesh="wedge"/>
            </body>
          </worldbody>
        </mujoco>
    """,
    "sdf_capsule": """
        <mujoco>
          <option sdf_iterations="10" sdf_initpoints="40"/>
          <asset>
            <mesh name="cube"
             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
          </asset>
          <worldbody>
            <body pos="0 0 0">
              <geom type="capsule" size="0.3 0.6"/>
            </body>
            <body pos="0 0 1.5" euler="30 0 0">
              <freejoint/>
              <geom type="sdf" mesh="cube"/>
            </body>
          </worldbody>
        </mujoco>
    """,
    "sdf_cylinder": """
        <mujoco>
          <option sdf_iterations="10" sdf_initpoints="40"/>
          <asset>
            <mesh name="cube"
             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
          </asset>
          <worldbody>
            <body pos="0 0 0">
              <geom type="cylinder" size="0.3 0.6"/>
            </body>
            <body pos="0 0 1.5" euler="30 0 0">
              <freejoint/>
              <geom type="sdf" mesh="cube"/>
            </body>
          </worldbody>
        </mujoco>
    """,
  }

  @parameterized.parameters(_SDF_VOLUME.keys())
  def test_sdf_volume_collision(self, fixture):
    """Tests volume SDF collisions (mesh-based octree, no plugin)."""
    mjm, mjd, m, d = test_data.fixture(xml=self._SDF_VOLUME[fixture])

    mujoco.mj_collision(mjm, mjd)
    mjw.collision(m, d)

    mj_ncon = mjd.ncon
    mjw_ncon = d.nacon.numpy()[0]

    # both should detect contacts (or both should not)
    self.assertEqual(mj_ncon > 0, mjw_ncon > 0, f"MJ ncon={mj_ncon}, MJW ncon={mjw_ncon}")

    # all detected contacts should have negative distance (penetration)
    for i in range(mjw_ncon):
      test_dist = d.contact.dist.numpy()[i]
      self.assertLess(test_dist, 0.1, f"Contact {i} dist={test_dist} not indicating penetration")

  def test_sdf_among_other_candidates(self):
    """SDF pairs give the same contacts with and without other collision candidates."""
    cube = '<body pos="{} 0 .9" euler="45 0 0"><freejoint/><geom type="sdf" mesh="cube"/></body>'
    sphere = '<body pos="{} 5 .9"><freejoint/><geom type="sphere" size="1"/></body>'
    xml = """
        <mujoco>
          <option sdf_iterations="10" sdf_initpoints="12"/>
          <asset>
            <mesh name="cube"
             vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
          </asset>
          <worldbody>
            <geom size="40 40 40" type="plane"/>
            {}
          </worldbody>
        </mujoco>
    """
    cubes = cube.format(-6) + cube.format(6)
    spheres = [sphere.format(3 * i - 9) for i in range(7)]
    nworld = 3

    contacts = []
    for bodies in (cubes, "".join(spheres[:3]) + cubes + "".join(spheres[3:])):
      mjm, _, m, d = test_data.fixture(xml=xml.format(bodies), nworld=nworld, nconmax=128)
      mjw.collision(m, d)
      nacon = d.nacon.numpy()[0]
      worldid = d.contact.worldid.numpy()[:nacon]
      geom = d.contact.geom.numpy()[:nacon, 1]
      sdf = mjm.geom_type[geom] == GeomType.SDF

      # a sphere on the plane gives one contact; a cube gives <= MJ_MAXCONPAIR deduplicated contacts
      self.assertEqual(nacon - sdf.sum(), nworld * (mjm.ngeom - 3))
      _, count = np.unique(np.stack([worldid[sdf], geom[sdf]], axis=1), axis=0, return_counts=True)
      self.assertEqual(len(count), nworld * 2)
      self.assertTrue(np.all((count > 0) & (count <= types.MJ_MAXCONPAIR)))

      con = np.concatenate([worldid[:, None], d.contact.dist.numpy()[:nacon, None], d.contact.pos.numpy()[:nacon]], axis=1)[sdf]
      contacts.append(con[np.lexsort(con.T[::-1])])

    np.testing.assert_array_equal(contacts[0], contacts[1])

  @parameterized.named_parameters(
    ("octree", True, "cube_mesh", 'pos="3 0 0"', "3 0 0.9"),
    ("bvh_mesh", False, "cube_sdf", 'pos="3 -2 1" euler="90 0 0"', "3 -2 1.9"),
  )
  def test_sdf_mesh_collision(self, use_octree, sdf_mesh, mesh_attrs, body_pos):
    """Mesh-SDF uses BVH closest signed points for mesh targets with or without octrees."""
    extra_mesh = "" if use_octree else f'<mesh name="cube_sdf" vertex="{_UNIT_CUBE_VERTS}"/>'
    mjm, _, m, d = test_data.fixture(
      xml=f"""
        <mujoco>
          <option sdf_iterations="15" sdf_initpoints="16"/>
          <asset>
            <mesh name="pad_mesh" vertex="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1"/>
            <mesh name="cube_mesh" vertex="{_UNIT_CUBE_VERTS}"/>
            {extra_mesh}
          </asset>
          <worldbody>
            <geom type="sdf" mesh="pad_mesh" pos="20 0 0"/>
            <geom type="mesh" mesh="cube_mesh" {mesh_attrs}/>
            <body pos="{body_pos}">
              <freejoint/>
              <geom type="sdf" mesh="{sdf_mesh}"/>
            </body>
          </worldbody>
        </mujoco>
      """,
      nconmax=64,
    )
    self.assertGreater(mjm.mesh_vertadr[1], 0)
    self.assertGreater(mjm.mesh_faceadr[1], 0)
    self.assertGreater(mjm.mesh_bvhadr[1], 0)
    if use_octree:
      self.assertGreater(mjm.mesh_octadr[1], 0)
    else:
      self.assertEqual(mjm.mesh_octadr[1], -1)
      self.assertGreater(mjm.mesh_octadr[2], 0)
    nacon, dists, _, normals = _run_collision(m, d)
    self.assertGreater(nacon, 0)
    self.assertLess(np.min(dists), -0.02)
    if not use_octree:
      self.assertGreater(np.min(dists), -0.2)
    self.assertGreater(np.max(normals[:, 2]), 0.9)

  def test_sdf_mesh_closest_signed_point_pseudonormal_and_overhang(self):
    """BVH closest point computes angle-weighted vertex pseudonormals and rejects overhangs."""
    mjm, _, m, _ = test_data.fixture(
      xml=f"""
        <mujoco>
          <asset>
            <mesh name="pad_mesh" vertex="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1"/>
            <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
            <mesh name="sheet" vertex="0 0 0  1 0 0  0 1 0  1 1 0.05" face="0 1 2  1 3 2"/>
          </asset>
          <worldbody>
            <geom type="mesh" mesh="pad_mesh" pos="20 0 0"/>
            <geom type="mesh" mesh="cube"/>
            <geom type="mesh" mesh="sheet" pos="0 5 0"/>
          </worldbody>
        </mujoco>
      """,
    )
    self.assertGreater(mjm.mesh_vertadr[1], 0)
    self.assertGreater(mjm.mesh_faceadr[1], 0)
    self.assertGreater(mjm.mesh_bvhadr[1], 0)
    self.assertGreater(mjm.mesh_bvhadr[2], 0)

    # Compute query points directly in the compiled (inertia-aligned) frame of sheet face 0.
    vadr2 = int(mjm.mesh_vertadr[2])
    f0 = mjm.mesh_face[int(mjm.mesh_faceadr[2])]
    sv0, sv1, sv2 = (mjm.mesh_vert[vadr2 + int(i)].astype(np.float64) for i in f0)
    fn2 = np.cross(sv1 - sv0, sv2 - sv0)
    fn2 /= np.linalg.norm(fn2)
    edge_out = np.cross(sv2 - sv0, fn2)
    edge_out /= np.linalg.norm(edge_out)
    if np.dot(edge_out, sv1 - sv0) > 0.0:
      edge_out = -edge_out
    p_sheet_hit = (sv0 + sv1 + sv2) / 3.0 + 0.05 * fn2
    p_sheet_overhang = 0.5 * (sv0 + sv2) + 0.1 * edge_out + 0.05 * fn2

    mesh_ids = wp.array([1, 1, 2, 2], dtype=int)
    pts = wp.array(
      [
        [0.6, 0.6, 0.6],  # outside cube corner (0.5, 0.5, 0.5)
        [0.4, 0.4, 0.4],  # inside cube near corner
        p_sheet_hit.tolist(),  # directly above open-sheet triangle interior
        p_sheet_overhang.tolist(),  # overhanging past open boundary edge
      ],
      dtype=wp.vec3,
    )
    ok_out = wp.full(4, -1, dtype=int)
    dist_out = wp.full(4, wp.inf, dtype=float)
    normal_out = wp.full(4, wp.vec3(wp.inf), dtype=wp.vec3)

    wp.launch(
      mesh_closest_signed_point_test,
      dim=4,
      inputs=[
        m.bvh_child,
        m.bvh_nodeid,
        m.bvh_aabb,
        m.mesh_vertadr,
        m.mesh_faceadr,
        m.mesh_bvhadr,
        m.mesh_vert,
        m.mesh_face,
        mesh_ids,
        pts,
        1.0,
        1.0,
      ],
      outputs=[ok_out, dist_out, normal_out],
    )

    ok = ok_out.numpy()
    dist = dist_out.numpy()
    normal = normal_out.numpy()

    self.assertEqual(ok[0], 1)
    np.testing.assert_allclose(dist[0], np.sqrt(3.0) * 0.1, atol=1e-5)
    np.testing.assert_allclose(normal[0], np.full(3, 1.0 / np.sqrt(3.0)), atol=1e-5)

    self.assertEqual(ok[1], 1)
    np.testing.assert_allclose(dist[1], -0.1, atol=1e-5)

    self.assertEqual(ok[2], 1)
    np.testing.assert_allclose(dist[2], 0.05, atol=1e-5)
    np.testing.assert_allclose(normal[2], fn2, atol=1e-5)

    self.assertEqual(ok[3], 0)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  def test_sdf_contact_pos_matches_mujoco(self):
    """SDF midpoint shift sign matches MuJoCo C (pos + n * dist / 2)."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
        <mujoco>
          <option sdf_iterations="20" sdf_initpoints="20"/>
          <asset>
            <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
          </asset>
          <worldbody>
            <geom type="sphere" size="0.5"/>
            <body pos="0 0 1.20" euler="45 35.264 0">
              <freejoint/>
              <geom type="sdf" mesh="cube"/>
            </body>
          </worldbody>
        </mujoco>
      """,
      nconmax=64,
    )
    mujoco.mj_collision(mjm, mjd)
    nacon, w_dists, w_pos, _ = _run_collision(m, d)
    self.assertGreater(mjd.ncon, 0)
    self.assertGreater(nacon, 0)
    c_pos = mjd.contact.pos[0]
    c_dist = mjd.contact.dist[0]
    best = int(np.argmin(np.abs(w_dists - c_dist)))
    np.testing.assert_allclose(w_dists[best], c_dist, atol=1e-2)
    np.testing.assert_allclose(w_pos[best], c_pos, atol=2e-2)

  def test_sdf_margin_gap_pads_aabb(self):
    """Separated SDF pairs within margin + gap are detected to match MuJoCo C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
        <mujoco>
          <asset>
            <mesh name="cube" scale=".01 .01 .01"
                  vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
          </asset>
          <worldbody>
            <geom type="sdf" mesh="cube" gap=".01"/>
            <body pos="0 0 .022">
              <freejoint/>
              <geom type="sdf" mesh="cube" gap=".01"/>
            </body>
          </worldbody>
        </mujoco>
      """,
      nconmax=64,
    )
    mujoco.mj_collision(mjm, mjd)
    nacon, dists, pos, _ = _run_collision(m, d)
    # TODO(team): remove version check once mujoco >= 4.1.1 is required.
    if util_pkg.check_version("mujoco>=4.1.1"):
      self.assertGreater(mjd.ncon, 0)
      np.testing.assert_array_equal(mjd.contact.exclude[: mjd.ncon], 1)
    self.assertGreater(nacon, 0)
    self.assertTrue(np.all((dists > 0.0) & (dists < 0.02)))
    np.testing.assert_allclose(np.min(dists), 0.002, atol=5e-4)
    best = int(np.argmin(dists))
    np.testing.assert_allclose(pos[best, 2], 0.011, atol=5e-4)

  def test_sdf_narrowphase_launch_dim_bounded(self):
    """sdf_narrowphase bounds its grid by nworld * max SDF pairs instead of naconmax."""
    _, _, m, d = test_data.fixture(
      xml=f"""
        <mujoco>
          <option sdf_iterations="5" sdf_initpoints="8"/>
          <asset>
            <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
          </asset>
          <worldbody>
            <geom type="plane" size="5 5 0.1"/>
            <body pos="0 0 0.4">
              <freejoint/>
              <geom type="sdf" mesh="cube"/>
            </body>
          </worldbody>
        </mujoco>
      """,
      nworld=2,
      nconmax=128,
    )
    dims = []
    orig_launch = wp.launch

    def record_launch(kernel, dim=None, *args, **kwargs):
      if kernel is collision_sdf._sdf_seed_oct_prim:
        dims.append(dim)
      return orig_launch(kernel, dim=dim, *args, **kwargs)

    with mock.patch.object(wp, "launch", side_effect=record_launch):
      mjw.collision(m, d)
    self.assertEqual(dims, [(2, collision_sdf._SEED_THREADS_PER_PAIR)])

  def test_sdf_hfield_excluded_and_zero_pairs_skips_launch(self):
    """HFIELD-SDF pairs are excluded in both sdf_narrowphase (nsdf_max==0) and _sdf_candidates."""
    # Case 1: HFIELD + SDF only -> max_sdf_per_world == 0, narrowphase skipped completely.
    _, _, m, d = test_data.fixture(
      xml=f"""
        <mujoco>
          <option sdf_iterations="5" sdf_initpoints="8"/>
          <asset>
            <hfield name="hf" nrow="2" ncol="2" elevation="0 0 0 0" size="2 2 0.1 0.1"/>
            <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
          </asset>
          <worldbody>
            <geom type="hfield" hfield="hf" margin="0.5"/>
            <body pos="0 0 0.2">
              <freejoint/>
              <geom type="sdf" mesh="cube" margin="0.5"/>
            </body>
          </worldbody>
        </mujoco>
      """,
      nconmax=64,
    )
    dims = []
    orig_launch = wp.launch

    def record_launch(kernel, dim=None, *args, **kwargs):
      if kernel is collision_sdf._sdf_seed_oct_prim:
        dims.append(dim)
      return orig_launch(kernel, dim=dim, *args, **kwargs)

    with mock.patch.object(wp, "launch", side_effect=record_launch):
      nacon, _, _, _ = _run_collision(m, d)
    self.assertEqual(dims, [])
    self.assertEqual(nacon, 0)

    # Case 2: HFIELD + SDF alongside a non-colliding plane -> _sdf_candidates runs and skips HFIELD.
    _, _, m2, d2 = test_data.fixture(
      xml=f"""
        <mujoco>
          <option sdf_iterations="5" sdf_initpoints="8"/>
          <asset>
            <hfield name="hf" nrow="2" ncol="2" elevation="0 0 0 0" size="2 2 0.1 0.1"/>
            <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
          </asset>
          <worldbody>
            <geom type="plane" pos="0 0 -10" size="5 5 0.1"/>
            <geom type="hfield" hfield="hf" margin="0.5"/>
            <body pos="0 0 0.2">
              <freejoint/>
              <geom type="sdf" mesh="cube" margin="0.5"/>
            </body>
          </worldbody>
        </mujoco>
      """,
      nconmax=64,
    )
    nacon2, _, _, _ = _run_collision(m2, d2)
    self.assertEqual(nacon2, 0)

  def test_sdf_iterations_zero_skips_polish_and_detects_contacts(self):
    """sdf_iterations=0 skips Phase 2 polish kernels while still emitting accurate contacts."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
        <mujoco>
          <option sdf_iterations="0" sdf_initpoints="16"/>
          <asset>
            <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
          </asset>
          <worldbody>
            <geom type="sphere" size="0.5"/>
            <body pos="0 0 0.95">
              <freejoint/>
              <geom type="sdf" mesh="cube"/>
            </body>
          </worldbody>
        </mujoco>
      """,
      nconmax=64,
    )
    launched = []
    orig_launch = wp.launch

    def record_launch(kernel, *args, **kwargs):
      launched.append(kernel)
      return orig_launch(kernel, *args, **kwargs)

    mujoco.mj_collision(mjm, mjd)
    with mock.patch.object(wp, "launch", side_effect=record_launch):
      nacon, dists, _, normals = _run_collision(m, d)
    self.assertNotIn(collision_sdf._sdf_select, launched)
    self.assertNotIn(collision_sdf._sdf_polish, launched)
    self.assertGreater(nacon, 0)
    # TODO(team): remove version check once mujoco >= 4.1.1 is required.
    if util_pkg.check_version("mujoco>=4.1.1"):
      self.assertGreater(mjd.ncon, 0)
      np.testing.assert_allclose(np.min(dists), np.min(mjd.contact.dist[: mjd.ncon]), atol=1e-2)
    self.assertGreater(np.min(normals[:, 2]), 0.9)

  def test_sdf_collision_sensor_reports_separated_distance(self):
    """SDF collision sensor pairs bypass detect_margin cutoff and emit ContactType.SENSOR."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
        <mujoco>
          <asset>
            <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
          </asset>
          <worldbody>
            <geom name="sph" type="sphere" size="0.5"/>
            <body pos="0 0 1.3">
              <freejoint/>
              <geom name="sdf" type="sdf" mesh="cube"/>
            </body>
          </worldbody>
          <sensor>
            <distance geom1="sph" geom2="sdf" cutoff="2.0"/>
          </sensor>
        </mujoco>
      """,
      nconmax=64,
    )
    d.nacon.zero_()
    d.contact.dist.fill_(wp.inf)
    d.contact.type.fill_(0)
    mjw.collision(m, d)
    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 1)
    ctypes = d.contact.type.numpy()[:nacon]
    dists = d.contact.dist.numpy()[:nacon]
    self.assertEqual(int(ctypes[0]), int(types.ContactType.SENSOR))
    np.testing.assert_allclose(dists[0], 0.3, atol=2e-2)

  @parameterized.product(
    geom0_attrs=('type="sdf" mesh="cube"', 'type="mesh" mesh="box"', 'size="0.5"'),
    sdf_iterations=(0, 3),
    nworld=(1, 2),
  )
  def test_sdf_collision_sensor_preserves_physics_contacts(self, geom0_attrs, sdf_iterations, nworld):
    """Attaching a collision sensor leaves colliding SDF physics contacts unchanged."""
    results = []
    for with_sensor in (False, True):
      sensor_xml = '<sensor><distance geom1="g0" geom2="g1" cutoff="5"/></sensor>' if with_sensor else ""
      _, _, m, d = test_data.fixture(
        xml=f"""
          <mujoco>
            <option sdf_iterations="{sdf_iterations}"/>
            <asset>
              <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
              <mesh name="box" vertex="{_UNIT_CUBE_VERTS}"/>
            </asset>
            <worldbody>
              <geom name="g0" {geom0_attrs}/>
              <body pos="0 0.3 1.08" euler="20 0 0">
                <freejoint/>
                <geom name="g1" type="sdf" mesh="cube"/>
              </body>
              <geom name="g2" pos="10 0 0" {geom0_attrs}/>
              <body pos="10 0 1.3">
                <freejoint/>
                <geom name="g3" type="sdf" mesh="cube"/>
              </body>
            </worldbody>
            {sensor_xml}
          </mujoco>
        """,
        nworld=nworld,
        nconmax=64,
        overrides={
          "opt.deterministic": types.DeterminismType.CONTACTS,
          # Use sphere-only broadphase so separated g2/g3 reaches sdf_narrowphase.
          "opt.broadphase_filter": types.BroadphaseFilter.SPHERE,
        },
      )
      if nworld == 2:
        # Separate world 1 to exercise colliding and fallback-sensor worlds in the same batch.
        qpos = d.qpos.numpy().copy()
        qpos[1, :7] = [0.0, 0.0, 1.3, 1.0, 0.0, 0.0, 0.0]
        d.qpos.assign(qpos)
        mjw.kinematics(m, d)

      d.nacon.fill_(-1)
      d.contact.dist.fill_(wp.inf)
      d.contact.pos.fill_(wp.inf)
      d.contact.frame.fill_(wp.inf)
      d.contact.type.fill_(-1)
      d.contact.worldid.fill_(-1)
      mjw.collision(m, d)
      # Both (g0, g1) and separated non-sensor (g2, g3) must reach narrowphase in every world.
      self.assertEqual(int(d.ncollision.numpy()[0]), 2 * nworld)
      nacon = int(d.nacon.numpy()[0])
      sensordata = None
      if with_sensor:
        d.sensordata.fill_(wp.inf)
        mjw.sensor_pos(m, d)
        sensordata = d.sensordata.numpy().copy()
      results.append(
        (
          d.contact.worldid.numpy()[:nacon].copy(),
          d.contact.type.numpy()[:nacon].copy(),
          d.contact.dist.numpy()[:nacon].copy(),
          d.contact.pos.numpy()[:nacon].copy(),
          d.contact.frame.numpy()[:nacon].copy(),
          sensordata,
        )
      )

    ref_w, ref_t, ref_d, ref_p, ref_f, _ = results[0]
    sen_w, sen_t, sen_d, sen_p, sen_f, sensordata = results[1]
    constraint_bit = int(types.ContactType.CONSTRAINT)
    sensor_bit = int(types.ContactType.SENSOR)

    # World 0 collides: physics contacts match identically with no extra sensor-only entries.
    ref_w0 = ref_w == 0
    sen_w0 = sen_w == 0
    self.assertGreater(int(np.sum(ref_w0)), 0)
    np.testing.assert_array_equal(ref_t[ref_w0], constraint_bit)
    np.testing.assert_array_equal(sen_t[sen_w0], constraint_bit | sensor_bit)
    np.testing.assert_array_equal(sen_d[sen_w0], ref_d[ref_w0])
    np.testing.assert_array_equal(sen_p[sen_w0], ref_p[ref_w0])
    np.testing.assert_array_equal(sen_f[sen_w0], ref_f[ref_w0])
    np.testing.assert_allclose(sensordata[0, 0], np.min(ref_d[ref_w0]), atol=1e-6)

    if nworld == 2:
      # World 1 is separated by 0.3: emit zero physics contacts and a single sensor-only contact.
      self.assertEqual(int(np.sum(ref_w == 1)), 0)
      sen_w1 = np.flatnonzero(sen_w == 1)
      self.assertLen(sen_w1, 1)
      self.assertEqual(int(sen_t[sen_w1[0]]), sensor_bit)
      np.testing.assert_allclose(sen_d[sen_w1[0]], 0.3, atol=2e-2)
      np.testing.assert_allclose(sensordata[1, 0], sen_d[sen_w1[0]], atol=1e-6)
      self.assertFalse(np.allclose(sensordata[0], sensordata[1]))

  @parameterized.product(sdf_iterations=(0, 3), nworld=(1, 2))
  def test_sdf_collision_sensor_only_emits_single_contact(self, sdf_iterations, nworld):
    """Sensor-only SDF pairs emit at most one ContactType.SENSOR entry per world."""
    _, _, m, d = test_data.fixture(
      xml=f"""
        <mujoco>
          <option sdf_iterations="{sdf_iterations}"/>
          <asset>
            <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
          </asset>
          <worldbody>
            <geom name="g0" type="sdf" mesh="cube" contype="0" conaffinity="0"/>
            <body pos="0 0 1.3">
              <freejoint/>
              <geom name="g1" type="sdf" mesh="cube" contype="0" conaffinity="0"/>
            </body>
          </worldbody>
          <sensor>
            <distance geom1="g0" geom2="g1" cutoff="5"/>
          </sensor>
        </mujoco>
      """,
      nworld=nworld,
      nconmax=64,
    )
    if nworld == 2:
      # Penetrate in world 1 while remaining sensor-only.
      qpos = d.qpos.numpy().copy()
      qpos[1, 2] = 0.9
      d.qpos.assign(qpos)
      mjw.kinematics(m, d)

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.type.fill_(-1)
    d.contact.worldid.fill_(-1)
    d.sensordata.fill_(wp.inf)
    mjw.collision(m, d)
    mjw.sensor_pos(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, nworld)
    wids = d.contact.worldid.numpy()[:nacon]
    ctypes = d.contact.type.numpy()[:nacon]
    dists = d.contact.dist.numpy()[:nacon]
    sensordata = d.sensordata.numpy()
    np.testing.assert_array_equal(ctypes, int(types.ContactType.SENSOR))
    expected = (0.3, -0.1)
    for w in range(nworld):
      idx = np.flatnonzero(wids == w)
      self.assertLen(idx, 1)
      np.testing.assert_allclose(dists[idx[0]], expected[w], atol=2e-2)
      np.testing.assert_allclose(sensordata[w, 0], dists[idx[0]], atol=1e-6)
    if nworld == 2:
      self.assertFalse(np.allclose(sensordata[0], sensordata[1]))

  def test_sdf_collision_sensor_obb_overlap_and_in_gap(self):
    """Dual SDF pairs fall back on OBB-only overlap and honor pair margin and gap."""
    # Sphere and SDF cube have overlapping AABBs but are separated by sqrt(0.32) - 0.5.
    _, _, m, d = test_data.fixture(
      xml=f"""
        <mujoco>
          <asset>
            <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
          </asset>
          <worldbody>
            <geom name="g0" size="0.5"/>
            <body pos="0.9 0.9 0">
              <freejoint/>
              <geom name="g1" type="sdf" mesh="cube"/>
            </body>
          </worldbody>
          <sensor>
            <distance geom1="g0" geom2="g1" cutoff="5"/>
          </sensor>
        </mujoco>
      """,
      nconmax=64,
    )
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.type.fill_(-1)
    mjw.collision(m, d)
    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 1)
    self.assertEqual(int(d.contact.type.numpy()[0]), int(types.ContactType.SENSOR))
    np.testing.assert_allclose(d.contact.dist.numpy()[0], np.sqrt(0.32) - 0.5, atol=2e-2)

    # Explicit pair margin + gap = 0.08 covers the 0.039 separation, skipping sensor fallback.
    in_gap = []
    for with_sensor in (False, True):
      sensor_xml = '<sensor><distance geom1="g0" geom2="g1" cutoff="5"/></sensor>' if with_sensor else ""
      _, _, mg, dg = test_data.fixture(
        xml=f"""
          <mujoco>
            <asset>
              <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
            </asset>
            <worldbody>
              <geom name="g0" type="sdf" mesh="cube"/>
              <body pos="0 0.3 1.18" euler="20 0 0">
                <freejoint/>
                <geom name="g1" type="sdf" mesh="cube"/>
              </body>
            </worldbody>
            <contact>
              <pair geom1="g0" geom2="g1" margin="0.02" gap="0.06"/>
            </contact>
            {sensor_xml}
          </mujoco>
        """,
        nconmax=64,
        overrides={"opt.deterministic": types.DeterminismType.CONTACTS},
      )
      dg.nacon.fill_(-1)
      dg.contact.dist.fill_(wp.inf)
      dg.contact.type.fill_(-1)
      mjw.collision(mg, dg)
      n = int(dg.nacon.numpy()[0])
      in_gap.append((dg.contact.type.numpy()[:n].copy(), dg.contact.dist.numpy()[:n].copy()))

    ref_t, ref_d = in_gap[0]
    sen_t, sen_d = in_gap[1]
    self.assertGreater(len(ref_d), 0)
    self.assertTrue(np.all((ref_d > 0.02) & (ref_d < 0.08)))
    np.testing.assert_array_equal(ref_t, int(types.ContactType.CONSTRAINT))
    np.testing.assert_array_equal(sen_t, int(types.ContactType.CONSTRAINT) | int(types.ContactType.SENSOR))
    np.testing.assert_array_equal(sen_d, ref_d)

  def test_sdf_candidate_truncation_falls_back_to_seeds(self):
    """When cand_cap truncates a pair in _sdf_select, _sdf_reduce_emit falls back to seeds."""
    mjm = mujoco.MjModel.from_xml_string(
      f"""
        <mujoco>
          <option sdf_iterations="3"/>
          <asset>
            <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}"/>
          </asset>
          <worldbody>
            <geom type="sphere" size="0.5"/>
            <body pos="0 0 0.99">
              <freejoint/>
              <geom type="sdf" mesh="cube"/>
            </body>
          </worldbody>
        </mujoco>
      """
    )
    mjd = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, mjd)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=16, nconmax=4)
    d.nacon.zero_()
    d.contact.worldid.fill_(-1)
    mjw.collision(m, d)
    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0)
    wids = set(d.contact.worldid.numpy()[:nacon].tolist())
    # All 16 worlds must produce contacts even when cand_cap (128) truncates later worlds' slices.
    self.assertEqual(len(wids), 16)

  def test_sdf_high_aspect_ratio_support_polygon(self):
    """High-aspect-ratio geoms preserve 2D support contacts across thin tangent axes."""
    for size_str, pos_str, min_span_x, min_span_y in [
      ("0.005 0.005 0.50", "0 0 0.499", 0.006, 0.006),
      ("0.50 0.005 0.10", "0 0 0.099", 0.5, 0.006),
    ]:
      _, _, m, d = test_data.fixture(
        xml=f"""
          <mujoco>
            <asset>
              <mesh name="slab" vertex="-1 -1 -0.1  1 -1 -0.1  1 1 -0.1  -1 1 -0.1
                                        -1 -1  0.0  1 -1  0.0  1 1  0.0  -1 1  0.0"/>
            </asset>
            <worldbody>
              <geom type="sdf" mesh="slab"/>
              <body pos="{pos_str}">
                <freejoint/>
                <geom type="box" size="{size_str}"/>
              </body>
            </worldbody>
          </mujoco>
        """,
        nconmax=64,
      )
      d.nacon.zero_()
      d.contact.pos.zero_()
      mjw.collision(m, d)
      nacon = int(d.nacon.numpy()[0])
      self.assertGreaterEqual(nacon, 4)
      pos = d.contact.pos.numpy()[:nacon]
      self.assertGreater(float(np.ptp(pos[:, 0])), min_span_x)
      self.assertGreater(float(np.ptp(pos[:, 1])), min_span_y)

  def test_sdf_volume_gradient_physical_coordinates(self):
    """A linear field's physical gradient is independent of anisotropic cell size."""
    half_size = np.array([0.002, 0.004, 0.008], dtype=np.float32)
    corners = np.array([[half_size[k] * (1 if i & (1 << k) else -1) for k in range(3)] for i in range(8)])
    expected = np.array([1.0, 2.0, 3.0])
    volume = VolumeData()
    volume.center = wp.vec3(0.0)
    volume.half_size = wp.vec3(*half_size)
    volume.oct_child = wp.array([[-1] * 8], dtype=types.vec8i)
    volume.oct_aabb = wp.array(np.array([[np.zeros(3), half_size]]), dtype=wp.vec3)
    volume.oct_coeff = wp.array([corners @ expected], dtype=types.vec8)
    volume.root = 0
    volume.valid = True
    result = wp.zeros(1, dtype=wp.vec3)
    wp.launch(volume_gradient_test, dim=1, inputs=[volume], outputs=[result])
    np.testing.assert_allclose(result.numpy()[0], expected, rtol=1e-6, atol=1e-6)

  def test_sdf_volume_missing_octree_and_invalid_node(self):
    """Missing octree (mesh_octadr == -1) and invalid _find_oct_leaf (-1) return zero safely."""
    oct_child = wp.array([[-1] * 8], dtype=types.vec8i)
    oct_aabb = wp.array(np.array([[[10.0, 10.0, 10.0], [0.1, 0.1, 0.1]]]), dtype=wp.vec3)
    oct_coeff = wp.array([[42.0] * 8], dtype=types.vec8)
    mesh_octadr = wp.array([-1], dtype=int)
    plugin = wp.array([-1], dtype=int)
    plugin_attr = wp.zeros(1, dtype=types.vec_pluginattr)

    valid_out = wp.full(1, -1, dtype=int)
    dist_out = wp.full(1, 99.0, dtype=float)
    grad_out = wp.array([[1.0, 2.0, 3.0]], dtype=wp.vec3)
    oob_node_out = wp.zeros(1, dtype=int)
    neg_root_node_out = wp.zeros(1, dtype=int)
    oob_dist_out = wp.full(1, 99.0, dtype=float)
    oob_grad_out = wp.array([[1.0, 2.0, 3.0]], dtype=wp.vec3)

    wp.launch(
      volume_missing_octree_test,
      dim=1,
      inputs=[oct_child, oct_aabb, oct_coeff, mesh_octadr, plugin, plugin_attr],
      outputs=[valid_out, dist_out, grad_out, oob_node_out, neg_root_node_out, oob_dist_out, oob_grad_out],
    )
    self.assertEqual(valid_out.numpy()[0], 0)
    self.assertEqual(dist_out.numpy()[0], 0.0)
    np.testing.assert_array_equal(grad_out.numpy()[0], [0.0, 0.0, 0.0])
    self.assertEqual(oob_node_out.numpy()[0], -1)
    self.assertEqual(neg_root_node_out.numpy()[0], -1)
    self.assertEqual(oob_dist_out.numpy()[0], 0.0)
    np.testing.assert_array_equal(oob_grad_out.numpy()[0], [0.0, 0.0, 0.0])

  def test_sdf_oct_dist_grad_box(self):
    """_oct_dist_grad_box matches trilinear interior/exterior values and respects max_dist."""
    center = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    half_size = np.array([0.2, 0.3, 0.4], dtype=np.float32)
    # Non-linear trilinear corner values so every term contributes to distance and gradient.
    coeffs = np.array([-0.15, 0.25, 0.10, -0.05, 0.30, -0.20, 0.45, 0.60], dtype=np.float32)
    oct_child = wp.array([[-1] * 8], dtype=types.vec8i)
    oct_aabb = wp.array(np.array([[center, half_size]]), dtype=wp.vec3)
    oct_coeff = wp.array([coeffs], dtype=types.vec8)

    p_int = np.array([0.16, -0.11, 0.42], dtype=np.float32)
    p_ext = np.array([0.55, 0.25, 0.90], dtype=np.float32)
    pts = wp.array([p_int, p_ext, p_int, p_ext], dtype=wp.vec3)

    # Analytic trilinear reference at p_int.
    u = (p_int - (center - half_size)) / (2.0 * half_size)
    v = 1.0 - u
    expected_int_dist = float(
      sum(
        coeffs[j] * (u[0] if j & 1 else v[0]) * (u[1] if j & 2 else v[1]) * (u[2] if j & 4 else v[2])
        for j in range(8)
      )
    )
    expected_int_grad = np.array(
      [
        sum(
          coeffs[j] * (1.0 if j & 1 else -1.0) * (u[1] if j & 2 else v[1]) * (u[2] if j & 4 else v[2])
          for j in range(8)
        )
        / (2.0 * half_size[0]),
        sum(
          coeffs[j] * (u[0] if j & 1 else v[0]) * (1.0 if j & 2 else -1.0) * (u[2] if j & 4 else v[2])
          for j in range(8)
        )
        / (2.0 * half_size[1]),
        sum(
          coeffs[j] * (u[0] if j & 1 else v[0]) * (u[1] if j & 2 else v[1]) * (1.0 if j & 4 else -1.0)
          for j in range(8)
        )
        / (2.0 * half_size[2]),
      ],
      dtype=np.float32,
    )

    max_dists = wp.array(
      [types.MJ_MAXVAL, types.MJ_MAXVAL, expected_int_dist - 0.1, -1.0],
      dtype=float,
    )
    dist_out = wp.full(4, wp.inf, dtype=float)
    grad_out = wp.full(4, wp.vec3(9.0), dtype=wp.vec3)
    ref_dist_out = wp.full(4, wp.inf, dtype=float)
    ref_grad_out = wp.full(4, wp.vec3(9.0), dtype=wp.vec3)

    wp.launch(
      oct_dist_grad_box_test,
      dim=4,
      inputs=[oct_child, oct_aabb, oct_coeff, wp.vec3(*center), wp.vec3(*half_size), pts, max_dists],
      outputs=[dist_out, grad_out, ref_dist_out, ref_grad_out],
    )

    dist_np = dist_out.numpy()
    grad_np = grad_out.numpy()
    ref_dist_np = ref_dist_out.numpy()
    ref_grad_np = ref_grad_out.numpy()

    # Interior: matches both analytic trilinear formula and sample_volume_sdf/grad.
    np.testing.assert_allclose(dist_np[0], expected_int_dist, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(grad_np[0], expected_int_grad, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dist_np[0], ref_dist_np[0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(grad_np[0], ref_grad_np[0], rtol=1e-6, atol=1e-6)

    # Exterior: matches sample_volume_sdf/grad and analytical exterior gradient.
    np.testing.assert_allclose(dist_np[1], ref_dist_np[1], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(grad_np[1], ref_grad_np[1], rtol=1e-6, atol=1e-6)
    r_ext = p_ext - center
    q_ext = np.abs(r_ext) - half_size
    expected_ext_grad = np.sign(r_ext) * q_ext / np.linalg.norm(q_ext)
    np.testing.assert_allclose(grad_np[1], expected_ext_grad, rtol=1e-5, atol=1e-5)

    # dist > max_dist early exit: still returns distance, skips gradient (zeros).
    np.testing.assert_allclose(dist_np[2], ref_dist_np[2], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(grad_np[2], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(dist_np[3], ref_dist_np[3], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(grad_np[3], [0.0, 0.0, 0.0])

  def test_sdf_primitive_singularities(self):
    """Ellipsoid origin and box surface/edge/corner SDF helpers match CPU MuJoCo."""
    pts = np.array(
      [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, -2.0, 0.0],
        [0.0, 0.0, 3.0],
        [0.0, 0.0, -3.0],
        [1.0, 2.0, 0.0],
        [-1.0, 2.0, -3.0],
        [2.0, 0.0, 0.0],
      ],
      dtype=np.float32,
    )
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    inv_sqrt3 = 1.0 / np.sqrt(3.0)
    expected_box_grads = np.array(
      [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [inv_sqrt2, inv_sqrt2, 0.0],
        [-inv_sqrt3, inv_sqrt3, -inv_sqrt3],
        [1.0, 0.0, 0.0],
      ],
      dtype=np.float32,
    )
    box_pts = wp.array(pts, dtype=wp.vec3)
    box_grads_out = wp.zeros(len(pts), dtype=wp.vec3)
    ellipsoid_dist_out = wp.zeros(1, dtype=float)
    ellipsoid_grad_out = wp.zeros(1, dtype=wp.vec3)
    wp.launch(
      primitive_sdf_singularities_test,
      dim=1,
      inputs=[box_pts],
      outputs=[box_grads_out, ellipsoid_dist_out, ellipsoid_grad_out],
    )
    np.testing.assert_allclose(ellipsoid_dist_out.numpy()[0], -1.0, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ellipsoid_grad_out.numpy()[0], [0.0, 0.0, 0.0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(box_grads_out.numpy(), expected_box_grads, rtol=1e-6, atol=1e-6)

  def test_sdf_box_project_far_point(self):
    """box_project clamps far points inside the box despite float32 cancellation."""
    center = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    half_size = np.array([0.05, 0.05, 0.05], dtype=np.float32)
    pts = np.array(
      [
        [400.0, -400.0, 400.0],
        [-10000.0, 10000.0, -10000.0],
        [10000.0, -10000.0, 10000.0],
        [0.11, -10000.0, 0.29],
        [0.11, -0.19, 0.31],
      ],
      dtype=np.float32,
    )
    pts_wp = wp.array(pts, dtype=wp.vec3)
    dists_out = wp.full(len(pts), wp.inf, dtype=float)
    projected_out = wp.full(len(pts), wp.vec3(wp.inf), dtype=wp.vec3)
    wp.launch(
      box_project_test,
      dim=len(pts),
      inputs=[wp.vec3(*center), wp.vec3(*half_size), pts_wp],
      outputs=[dists_out, projected_out],
    )
    lo = center - half_size
    hi = center + half_size
    projected = projected_out.numpy()
    self.assertTrue(np.all(projected >= lo))
    self.assertTrue(np.all(projected <= hi))
    np.testing.assert_array_equal(projected[-1], pts[-1])
    self.assertEqual(dists_out.numpy()[-1], 0.0)

  @parameterized.product(axis=(0, 1, 2), sign=(-1.0, 1.0))
  def test_sdf_octree_exterior_faces(self, axis, sign):
    """Exterior queries just outside all six root AABB faces avoid bias and zero gradients."""
    t1 = (axis + 1) % 3
    t2 = (axis + 2) % 3
    half = 1.0
    coord = float(np.float32(sign * (half + 1e-5)))
    pt = np.zeros((1, 3), dtype=np.float32)
    pt[0, axis] = coord

    def phi(p):
      return np.abs(p[:, axis]) - half + 0.25 * p[:, t1] - 0.5 * p[:, t2]

    _, dist, grad, vol_dist, vol_grad = _query_depth1_octree([0.0, 0.0, 0.0], [half, half, half], phi, pt)
    expected_dist = (abs(coord) - half) - 1e-6
    expected_grad = np.zeros(3, dtype=np.float32)
    expected_grad[axis] = sign
    expected_grad[t1] = 0.25
    expected_grad[t2] = -0.5

    self.assertGreater(dist[0], 0.0)
    np.testing.assert_allclose(dist[0], expected_dist, rtol=1e-5, atol=5e-7)
    np.testing.assert_allclose(vol_dist[0], expected_dist, rtol=1e-5, atol=5e-7)
    np.testing.assert_allclose(grad[0], expected_grad, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vol_grad[0], expected_grad, rtol=1e-5, atol=1e-5)

  def test_sdf_octree_exterior_gradient_regions(self):
    """Exterior octree gradient matches exact derivatives on oblique faces, edges, and corners."""

    def phi(p):
      return 0.5 * (np.abs(p[:, 0]) - 1.0) + 0.25 * p[:, 1] - 0.5 * p[:, 2]

    pts = np.array(
      [
        [-1.0 - 1e-5, 0.2, -0.3],
        [-1.3, 1.4, 0.2],
        [-1.1, -1.2, 1.2],
        [-1.1, 1.0, 0.2],
        [-0.5, 0.2, -0.3],
      ],
      dtype=np.float32,
    )
    expected_grad = np.array(
      [
        [-1.0, 0.25, -0.5],
        [-0.6, 0.8, -0.5],
        [-1.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0],
        [-1.0, 0.25, -0.5],
        [-0.5, 0.25, -0.5],
      ],
      dtype=np.float32,
    )
    _, dist, grad, vol_dist, vol_grad = _query_depth1_octree([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], phi, pts)
    np.testing.assert_allclose(grad, expected_grad, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vol_grad, expected_grad, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vol_dist, dist, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(dist[-1], -0.05, rtol=1e-5, atol=1e-5)

  @parameterized.parameters(2e-5, 4e-7)
  def test_sdf_octree_thin_box(self, thin_half):
    """Thin octrees project onto the queried side without overshooting to the opposite face."""
    half_size = np.array([thin_half, 1.0, 1.0], dtype=np.float32)
    delta = 1e-5
    pts = np.array([[-thin_half - delta, 0.0, 0.0], [thin_half + delta, 0.0, 0.0]], dtype=np.float32)
    eps = min(1e-6, 0.5 * float(half_size[0]))

    dists_out = wp.full(2, wp.inf, dtype=float)
    projected_out = wp.full(2, wp.vec3(wp.inf), dtype=wp.vec3)
    wp.launch(
      box_project_test,
      dim=2,
      inputs=[wp.vec3(0.0), wp.vec3(*half_size), wp.array(pts, dtype=wp.vec3)],
      outputs=[dists_out, projected_out],
    )
    projected = projected_out.numpy()
    expected_proj_x = float(half_size[0]) - eps
    np.testing.assert_allclose(projected[:, 0], [-expected_proj_x, expected_proj_x], rtol=1e-5, atol=1e-10)

    # Asymmetric field (0 on -x face, 1 on +x face) detects opposite-face sampling.
    def phi(p):
      return 0.5 * (p[:, 0] / thin_half) + 0.5

    _, dist, grad, vol_dist, vol_grad = _query_depth1_octree([0.0, 0.0, 0.0], [thin_half, 1.0, 1.0], phi, pts)
    frac = eps / (2.0 * float(half_size[0]))
    expected_dist = np.array([delta + frac, delta + (1.0 - frac)], dtype=np.float32)
    expected_grad = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(dist, expected_dist, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vol_dist, expected_dist, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(grad, expected_grad, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vol_grad, expected_grad, rtol=1e-5, atol=1e-5)

  def test_sdf_octree_large_coordinates(self):
    """find_oct tolerates float32 boundary rounding at large coordinates."""
    center = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    half = np.array([0.15, 0.15, 0.15], dtype=np.float64)
    vmin = np.float32(100.0) - np.float32(0.15)
    vmax = np.float32(100.0) + np.float32(0.15)

    def phi(p):
      return 2.0 + 0.5 * (p[:, 1] - 100.0)

    # At center=100, half=0.15, child outer bounds round 1 float32 ULP (7.63e-6) inward of root.
    boundary_pts = np.array([[vmin, 100.0, 100.0], [vmax, 100.0, 100.0]], dtype=np.float32)
    nodes, b_dist, _, b_vol_dist, _ = _query_depth1_octree(center, half, phi, boundary_pts, check_node=True)
    self.assertTrue(np.all(nodes >= 0), f"Expected valid leaf nodes, got {nodes}")
    np.testing.assert_allclose(b_dist, [2.0, 2.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(b_vol_dist, [2.0, 2.0], rtol=1e-5, atol=1e-5)

    ext_pts = np.array(
      [
        [99.0, 100.0, 100.0],
        [101.0, 100.0, 100.0],
        [np.float32(vmin - np.float32(1e-5)), 100.0, 100.0],
        [np.float32(vmax + np.float32(1e-5)), 100.0, 100.0],
      ],
      dtype=np.float32,
    )
    _, dist, grad, vol_dist, vol_grad = _query_depth1_octree(center, half, phi, ext_pts)
    expected_dist = np.array([2.85, 2.85, 2.0 + (vmin - ext_pts[2, 0]), 2.0 + (ext_pts[3, 0] - vmax)], dtype=np.float32)
    expected_grad = np.array(
      [[-1.0, 0.5, 0.0], [1.0, 0.5, 0.0], [-1.0, 0.5, 0.0], [1.0, 0.5, 0.0]],
      dtype=np.float32,
    )
    np.testing.assert_allclose(dist, expected_dist, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vol_dist, expected_dist, rtol=1e-5, atol=1e-5)
    # Child cell width 0.15 at coordinate 100 carries ~ulp(100)/0.15 (~5e-5) rounding in inv_cell.
    np.testing.assert_allclose(grad, expected_grad, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(vol_grad, expected_grad, rtol=1e-4, atol=1e-4)

    # Point 1 float32 ULP (3.81e-6) outside fl(c - h) where box_project sees q=0 (interior):
    # eps=1e-6 rounds p + eps back to p and rejects it, whereas eps=1e-5 accepts it.
    root_lo = np.float32(16.12) - np.float32(80.0)
    tol_pt = np.array([[np.nextafter(root_lo, np.float32(-np.inf)), 0.0, 0.0]], dtype=np.float32)
    tol_nodes, tol_dist, tol_grad, tol_vol_dist, tol_vol_grad = _query_depth1_octree(
      [16.12, 0.0, 0.0], [80.0, 1.0, 1.0], lambda p: 2.0 + 0.5 * p[:, 1], tol_pt, check_node=True
    )
    self.assertGreaterEqual(tol_nodes[0], 0)
    np.testing.assert_allclose(tol_dist[0], 2.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tol_vol_dist[0], 2.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tol_grad[0], [0.0, 0.5, 0.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(tol_vol_grad[0], [0.0, 0.5, 0.0], rtol=1e-5, atol=1e-5)

  @parameterized.parameters(1, 2)
  def test_sdf_disjoint_bounds_with_candidate_gap(self, nworld):
    """A candidate gap must not seed SDF minimization inside an empty AABB intersection."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <mesh name="cube" scale=".01 .01 .01"
          vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
      </asset>
      <worldbody>
        <geom type="sdf" mesh="cube" euler="0 0 45" gap=".005"/>
        <body pos=".025 .025 0">
          <freejoint/>
          <geom type="sdf" mesh="cube" gap=".005"/>
        </body>
      </worldbody>
    </mujoco>
    """,
      nworld=nworld,
    )
    mujoco.mj_collision(mjm, mjd)
    self.assertEqual(mjd.ncon, 0)

    if nworld == 2:
      mjd.qpos[:3] = [0.0, 0.0, 0.015]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertGreater(mjd.ncon, 0)
      qpos = d.qpos.numpy()
      qpos[1] = mjd.qpos
      d.qpos.assign(qpos)
      mjw.kinematics(m, d)

    d.nacon.fill_(-1)
    mjw.collision(m, d)
    nacon = d.nacon.numpy()[0]
    if nworld == 1:
      self.assertEqual(nacon, 0)
    else:
      self.assertGreater(nacon, 0)
      np.testing.assert_array_equal(d.contact.worldid.numpy()[:nacon], 1)
      self.assertLess(d.contact.dist.numpy()[:nacon].min(), 0)

  def test_ccd_margin_dist(self):
    """Tests that CCD contact dist matches MuJoCo when margin > 0.

    Two ellipsoids are placed 0.05 m apart (not touching). With margin=0.01
    and gap=0.2 on each geom, the pair margin is 0.02 and pair gap is 0.4.
    CCD inflates geometries by margin, detecting contacts within the
    speculative envelope. The reported dist must equal the true geometric
    separation (≈0.05), not the margin-biased value that the inflated
    GJK/EPA would produce.
    """
    xml = f"""
    <mujoco>
      <worldbody>
        <body pos="0 0 0">
          <freejoint/>
          <geom type="ellipsoid" size="0.15 0.15 0.25" margin="0.01" gap="0.2"/>
        </body>
        <body pos="0 0 0.35">
          <freejoint/>
          <geom type="ellipsoid" size="0.1 0.1 0.05" margin="0.01" gap="0.2"/>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)

    mj_ncon = mjd.ncon
    mjw_ncon = d.nacon.numpy()[0]

    self.assertGreater(mj_ncon, 0, "Classic MuJoCo should detect speculative contacts")
    self.assertGreater(mjw_ncon, 0, "MuJoCo Warp should detect speculative contacts")

    # All classic MuJoCo contacts should have positive dist (separated)
    for i in range(mj_ncon):
      self.assertGreater(mjd.contact.dist[i], 0.0)

    # Check that mujoco-warp dist matches classic MuJoCo dist
    for i in range(mj_ncon):
      mj_dist = mjd.contact.dist[i]
      # Find the matching contact in mujoco-warp
      found = False
      for j in range(mjw_ncon):
        mjw_dist = d.contact.dist.numpy()[j]
        if np.allclose(mj_dist, mjw_dist, atol=1e-2, rtol=5e-2):
          found = True
          break
      self.assertTrue(found, f"MJ contact {i} dist={mj_dist:.4f} not matched in MJW")

    # dist(≈0.05) > margin(0.02): contacts are in gap zone, no constraints
    self.assertEqual(mjd.nefc, 0, "Classic MuJoCo should have no active constraints")
    self.assertEqual(d.nefc.numpy()[0], 0, "MuJoCo Warp should have no active constraints")

  def test_adhesion_contacts(self):
    """Test adhesion contact resolution (priority, pair override, and in-gap dim reduction)."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="sphere" size="0.1" priority="1" adhesion="5.0"/>
          </body>
          <body pos="0 0 0.22">
            <freejoint/>
            <geom type="sphere" size="0.1" priority="2" gap="0.05" adhesion="3.0"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    mjw.collision(m, d)
    mjw.make_constraint(m, d)

    self.assertEqual(d.nacon.numpy()[0], 1)
    np.testing.assert_allclose(d.contact.adhesion.numpy()[0], 3.0)
    self.assertEqual(d.contact.dim.numpy()[0], 1)
    self.assertEqual(d.nefc.numpy()[0], 1)

  def test_adhesion_combination_and_pair_override(self):
    """Test explicit pair adhesion override against geom sum."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <contact>
          <pair geom1="g1" geom2="g2" adhesion="12.0"/>
        </contact>
        <worldbody>
          <body>
            <freejoint/>
            <geom name="g1" type="sphere" size="0.1" adhesion="5.0"/>
          </body>
          <body pos="0 0 0.15">
            <freejoint/>
            <geom name="g2" type="sphere" size="0.1" adhesion="3.0"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], 1)
    np.testing.assert_allclose(d.contact.adhesion.numpy()[0], 12.0)

  def test_adhesion_pulloff_and_tether(self):
    """Test inside contact (dim=3), in-gap tether (dim=1), and outside gap (nacon=0)."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="sphere" size="0.1" adhesion="5.0"/>
          <body pos="0 0 0.15">
            <freejoint/>
            <geom type="sphere" size="0.1" gap="0.05" adhesion="3.0"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    with wp.ScopedCapture() as capture:
      mjw.kinematics(m, d)
      mjw.collision(m, d)

    # Inside touching contact: pos="0 0 0.15" -> dist=-0.05
    wp.capture_launch(capture.graph)
    self.assertEqual(d.nacon.numpy()[0], 1)
    self.assertEqual(d.contact.dim.numpy()[0], 3)

    # In-gap band: pos="0 0 0.22" (dist=0.02, within margin+gap=0.05)
    qpos = d.qpos.numpy()
    qpos[0, :3] = np.array([0.0, 0.0, 0.22])
    d.qpos.assign(qpos)
    wp.capture_launch(capture.graph)
    self.assertEqual(d.nacon.numpy()[0], 1)
    self.assertEqual(d.contact.dim.numpy()[0], 1)

    # Outside gap band: pos="0 0 0.30" (dist=0.10, > gap=0.05) -> constraint released
    qpos[0, :3] = np.array([0.0, 0.0, 0.30])
    d.qpos.assign(qpos)
    wp.capture_launch(capture.graph)
    self.assertEqual(d.nacon.numpy()[0], 0)

  @parameterized.parameters(
    ("box", "box", 0.18, -0.02),
    ("box", "box", 0.205, 0.005),
    ("cylinder", "cylinder", 0.18, -0.02),
    ("cylinder", "cylinder", 0.205, 0.005),
    ("capsule", "cylinder", 0.25, -0.05),
  )
  def test_convex_contact_frame_parity(self, type1, type2, z2, expected_dist):
    """Test CCD contact frame normal and dist parity against MuJoCo C."""
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body pos="0 0 0">
            <geom type="{type1}" size="0.1 0.1 0.1" gap="0.01"/>
          </body>
          <body pos="0 0 {z2}">
            <freejoint/>
            <geom type="{type2}" size="0.1 0.1 0.1" gap="0.01"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    d.nacon.fill_(-1)
    d.contact.frame.fill_(wp.inf)
    d.contact.dist.fill_(wp.inf)
    mjw.forward(m, d)

    self.assertGreater(mjd.ncon, 0)
    self.assertGreater(int(d.nacon.numpy()[0]), 0)

    c_norm = mjd.contact.frame[0].reshape((3, 3))[0]
    w_norm = d.contact.frame.numpy()[0][0]
    dot = float(np.dot(c_norm, w_norm))
    self.assertAlmostEqual(dot, 1.0, places=4, msg=f"Frame normal misaligned for {type1}-{type2} at z={z2}")
    self.assertAlmostEqual(float(d.contact.dist.numpy()[0]), expected_dist, places=4)

  @parameterized.named_parameters(
    (
      "cylinder_box_face_to_face",
      "box",
      "1 1 1",
      "",
      "cylinder",
      "0.5 1",
      1.99,
      "",
      4,
      None,
    ),
    (
      "cylinder_box_horizontal_issue_1555",
      "box",
      "1 1 1",
      "",
      "cylinder",
      "0.5 1",
      1.49,
      ' euler="90 0 0"',
      2,
      (-1.0, 1.0),
    ),
    (
      "cylinder_cylinder_face_to_face",
      "cylinder",
      "1 1",
      "",
      "cylinder",
      "1 1",
      1.99,
      "",
      4,
      None,
    ),
    (
      "cylinder_cylinder_side_to_side",
      "cylinder",
      "1 1",
      ' euler="90 0 0"',
      "cylinder",
      "1 1",
      1.99,
      ' euler="90 0 0"',
      1,
      None,
    ),
    (
      "capsule_cylinder_horizontal_shallow",
      "cylinder",
      "2 1",
      "",
      "capsule",
      "0.5 0.5",
      1.4,
      ' euler="90 0 0"',
      2,
      (-0.5, 0.5),
    ),
    (
      "capsule_cylinder_horizontal_deep",
      "cylinder",
      "2 1",
      "",
      "capsule",
      "0.5 0.5",
      0.9,
      ' euler="90 0 0"',
      2,
      (-0.5, 0.5),
    ),
  )
  def test_cylinder_multiccd(
    self,
    geom1_type: str,
    geom1_size: str,
    geom1_euler: str,
    geom2_type: str,
    geom2_size: str,
    z2: float,
    geom2_euler: str,
    expected_ncon: int,
    expected_y_coords: tuple[float, float] | None,
  ):
    """Test cylinder MultiCCD contacts and fallback with MultiCCD disabled."""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <geom type="{geom1_type}" size="{geom1_size}" pos="0 0 0"{geom1_euler}/>
          <body pos="0 0 {z2}">
            <freejoint/>
            <geom type="{geom2_type}" size="{geom2_size}"{geom2_euler}/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)
    self.assertEqual(int(d.nacon.numpy()[0]), expected_ncon)
    self.assertTrue(np.all(np.isfinite(d.contact.dist.numpy()[:expected_ncon])))

    if expected_y_coords is not None:
      pos = d.contact.pos.numpy()[:expected_ncon]
      # Check that contact points are at the two ends of the horizontal cylinder axis
      y_coords = sorted([float(p[1]) for p in pos])
      self.assertAlmostEqual(y_coords[0], expected_y_coords[0], delta=0.05)
      self.assertAlmostEqual(y_coords[1], expected_y_coords[1], delta=0.05)

    # with MultiCCD disabled, should find 1 contact
    m.opt.disableflags |= int(types.DisableBit.MULTICCD)
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)
    self.assertEqual(int(d.nacon.numpy()[0]), 1)
    self.assertTrue(np.isfinite(float(d.contact.dist.numpy()[0])))

  @parameterized.named_parameters(
    ("shallow", 1.4, ' euler="90 0 0"', "0.5 0.5", False, 2, -0.1, (-0.5, 0.5)),
    ("deep", 0.9, ' euler="90 0 0"', "0.5 0.5", False, 2, -0.6, (-0.5, 0.5)),
    ("reversed", 1.4, ' euler="90 0 0"', "0.5 0.5", True, 2, -0.1, (-0.5, 0.5)),
    ("clipped", 1.4, ' euler="90 0 0"', "0.5 2.0", False, 2, -0.1, (-1.0, 1.0)),
    ("tilted", 1.4, ' euler="70 0 0"', "0.5 0.5", False, 1, None, None),
  )
  def test_capsule_mesh_multiccd(
    self,
    z2: float,
    euler: str,
    cap_size: str,
    reverse: bool,
    expected_ncon: int,
    expected_dist: float | None,
    expected_y_coords: tuple[float, float] | None,
  ):
    """Test capsule-mesh MultiCCD contacts and fallback with MultiCCD disabled."""
    geom_mesh = '<geom type="mesh" mesh="cube"/>'
    body_cap = f"""
      <body pos="0 0 {z2}">
        <freejoint/>
        <geom type="capsule" size="{cap_size}"{euler}/>
      </body>
    """
    bodies = f"{body_cap}\n          {geom_mesh}" if reverse else f"{geom_mesh}\n          {body_cap}"
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="cube"
            vertex="-1 -1 -1  1 -1 -1  1 1 -1  -1 1 -1
                    -1 -1  1  1 -1  1  1 1  1  -1 1  1"/>
        </asset>
        <worldbody>
          {bodies}
        </worldbody>
      </mujoco>
      """
    )
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)
    self.assertEqual(int(d.nacon.numpy()[0]), expected_ncon)
    dists = d.contact.dist.numpy()[:expected_ncon]
    self.assertTrue(np.all(np.isfinite(dists)))
    if expected_dist is not None:
      np.testing.assert_allclose(dists, expected_dist, atol=1e-4)

    if expected_y_coords is not None:
      pos = d.contact.pos.numpy()[:expected_ncon]
      y_coords = sorted([float(p[1]) for p in pos])
      self.assertAlmostEqual(y_coords[0], expected_y_coords[0], delta=0.05)
      self.assertAlmostEqual(y_coords[1], expected_y_coords[1], delta=0.05)

    # with MultiCCD disabled, should find 1 contact
    m.opt.disableflags |= int(types.DisableBit.MULTICCD)
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    mjw.collision(m, d)
    self.assertEqual(int(d.nacon.numpy()[0]), 1)
    self.assertTrue(np.isfinite(float(d.contact.dist.numpy()[0])))

  @parameterized.product(
    broadphase=list(BroadphaseType),
    nworld=(1, 2),
  )
  def test_mocap_collision_filter(self, broadphase, nworld):
    """Contacts between DOF-less bodies (mocap-static, mocap-mocap) are filtered."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="2 2 0.01"/>
          <body mocap="true" pos="0 0 0.05">
            <geom size="0.1"/>
          </body>
          <body mocap="true" pos="0.05 0 0.05">
            <geom size="0.1"/>
          </body>
          <body pos="0.5 0 0.08">
            <freejoint/>
            <geom size="0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.broadphase": broadphase},
      nworld=nworld,
    )
    self.assertEqual(mjd.ncon, 1)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1, 2] = 0.06
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mujoco.mj_forward(mjm, mjd1)
      self.assertEqual(mjd1.ncon, 1)
      mjds.append(mjd1)
      mjw.fwd_kinematics(m, d)

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, nworld)
    worldid = d.contact.worldid.numpy()[:nacon]
    dist = d.contact.dist.numpy()[:nacon]
    for w in range(nworld):
      conids = np.flatnonzero(worldid == w)
      self.assertLen(conids, 1)
      np.testing.assert_allclose(dist[conids[0]], mjds[w].contact[0].dist, atol=1e-5)

    if nworld == 2:
      self.assertFalse(np.allclose(dist[worldid == 0], dist[worldid == 1]))

  @parameterized.parameters(1, 2)
  def test_contact_surfacevel(self, nworld):
    """Populates contact.surfacevel from geom_surfacevel and zeroes contacts without surfacevel."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="belt" type="plane" size="2 2 0.01" condim="4" surfacevel="0.4 -0.2 0.1 0 0 1.5"/>
          <geom name="wall" size="0.1" pos="1 0 0.2"/>
          <body pos="0.1 -0.15 0.095">
            <freejoint/>
            <geom size="0.1" condim="4"/>
          </body>
          <body pos="1 0 0.35">
            <freejoint/>
            <geom size="0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertEqual(mjd.ncon, 2)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1, 0] = -0.25
      qpos[1, 1] = 0.3
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mujoco.mj_forward(mjm, mjd1)
      self.assertEqual(mjd1.ncon, 2)
      mjds.append(mjd1)
      mjw.fwd_kinematics(m, d)

    d.nacon.fill_(-1)
    d.contact.surfacevel.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 2 * nworld)
    worldid = d.contact.worldid.numpy()[:nacon]
    geom = d.contact.geom.numpy()[:nacon]
    surfacevel = d.contact.surfacevel.numpy()[:nacon]

    belt_sv = []
    for w in range(nworld):
      w_mask = worldid == w
      w_geom = geom[w_mask]
      w_sv = surfacevel[w_mask]
      self.assertLen(w_sv, 2)
      for c in range(2):
        mj_con = mjds[w].contact[c]
        match = np.nonzero((w_geom[:, 0] == mj_con.geom[0]) & (w_geom[:, 1] == mj_con.geom[1]))[0]
        self.assertLen(match, 1)
        np.testing.assert_allclose(w_sv[match[0]], mj_con.surfacevel, rtol=1e-5, atol=1e-5)
        if mj_con.geom[0] == 0:
          belt_sv.append(w_sv[match[0]])
        else:
          np.testing.assert_array_equal(w_sv[match[0]], np.zeros(3))

    if nworld == 2:
      self.assertFalse(np.allclose(belt_sv[0], belt_sv[1]))

  @staticmethod
  def _ccd_xml(bodies: str, include_hull: bool = False, extra_assets: str = "", extra: str = "") -> str:
    # Replicate 12 distant boxes so the model exceeds _PACK_MIN_CONVEX_PAIRS (64 pairs).
    assets = extra_assets
    if include_hull:
      assets = (
        '          <mesh name="pad" scale=".1 .1 .1" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>\n'
        '          <mesh name="hull" scale=".2 .2 .2"\n'
        '            vertex="-1 -1 -1  1 -1 -1  -1 1 -1  1 1 -1  -1 -1  1  1 -1  1  -1 1  1  1 1  1"/>'
        + (f"\n{assets}" if assets else "")
      )
    asset_block = f"<asset>\n{assets}\n        </asset>" if assets else ""
    return f"""
      <mujoco>
        <option>
          <flag nativeccd="enable"/>
        </option>
        {asset_block}
        <worldbody>
          {bodies}
          <replicate count="12" offset="0 -2 0">
            <body pos="0 -20 0">
              <joint type="slide"/>
              <geom type="box" size=".1 .1 .1"/>
            </body>
          </replicate>
        </worldbody>
        {extra}
      </mujoco>
    """

  @classmethod
  def _packed_ccd_xml(cls) -> str:
    # Exercises three convex CCD paths in one packed pass:
    # - geom 0 (box) vs geom 1 (mesh): aligned penetrating EPA + multiccd
    # - geom 2 (sphere) vs geom 1 (mesh): shallow non-EPA Stage 1 direct write
    # - geom 0 (box) vs geom 3 (box): shallow within-margin non-EPA multiccd
    return cls._ccd_xml(
      """
        <geom type="box" size=".2 .2 .2"/>
        <body pos="-.38 0 0">
          <freejoint/>
          <geom type="mesh" mesh="hull"/>
        </body>
        <body pos="-.75 0 0">
          <freejoint/>
          <geom size=".2"/>
        </body>
        <body pos=".42 0 0">
          <freejoint/>
          <geom type="box" size=".2 .2 .2" margin=".05"/>
        </body>
      """,
      include_hull=True,
    )

  @staticmethod
  def _clear_contacts(d):
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    d.contact.geom.fill_(-1)
    d.contact.worldid.fill_(-1)
    d.overflow.zero_()

  @staticmethod
  def _sort_contacts(worldid, geom, dist, pos, normal):
    if len(worldid) == 0:
      return 0, worldid, geom, dist, pos, normal
    order = np.lexsort(
      (
        np.round(dist, 4),
        np.round(pos[:, 2], 4),
        np.round(pos[:, 1], 4),
        np.round(pos[:, 0], 4),
        geom[:, 1],
        geom[:, 0],
        worldid,
      )
    )
    return len(worldid), worldid[order], geom[order], dist[order], pos[order], normal[order]

  @classmethod
  def _read_sorted_contacts(cls, d):
    nacon = int(d.nacon.numpy()[0])
    worldid = d.contact.worldid.numpy()[:nacon].copy()
    geom = d.contact.geom.numpy()[:nacon].copy()
    dist = d.contact.dist.numpy()[:nacon].copy()
    pos = d.contact.pos.numpy()[:nacon].copy()
    normal = d.contact.frame.numpy()[:nacon, 0, :].copy()
    return cls._sort_contacts(worldid, geom, dist, pos, normal)

  @classmethod
  def _run_warp_collision(cls, m, d, ctx, qpos=None):
    if qpos is not None:
      d.qpos.assign(qpos)
    mjw.kinematics(m, d)
    cls._clear_contacts(d)
    mjw.collision(m, d, ctx=ctx)
    return cls._read_sorted_contacts(d)

  def _assert_ccd_ctx(self, ctx, packed: bool, split: bool):
    if packed:
      self.assertIsNotNone(ctx.packed_candidate_indices)
    else:
      self.assertIsNone(ctx.packed_candidate_indices)
    if split:
      self.assertIsNotNone(ctx.epa_collisionid)
    else:
      self.assertIsNone(ctx.epa_collisionid)

  def _assert_contacts_match_cpu(self, mjm, qpos_batch, contacts, rtol=1e-4, atol=1e-4, exclude_geom: int = -1):
    mjd = mujoco.MjData(mjm)
    worldids, geoms, dists, poss, normals = [], [], [], [], []
    for w in range(qpos_batch.shape[0]):
      mjd.qpos[:] = qpos_batch[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      for c in range(mjd.ncon):
        con = mjd.contact[c]
        if exclude_geom >= 0 and (con.geom[0] == exclude_geom or con.geom[1] == exclude_geom):
          continue
        worldids.append(w)
        geoms.append((int(con.geom[0]), int(con.geom[1])))
        dists.append(float(con.dist))
        poss.append(con.pos.copy())
        normals.append(con.frame[:3].copy())
    if not worldids:
      self.assertEqual(contacts[0], 0)
      return
    _, cpu_wid, cpu_geom, cpu_dist, cpu_pos, cpu_normal = self._sort_contacts(
      np.asarray(worldids, dtype=int),
      np.asarray(geoms, dtype=int),
      np.asarray(dists, dtype=np.float32),
      np.asarray(poss, dtype=np.float32),
      np.asarray(normals, dtype=np.float32),
    )
    np.testing.assert_array_equal(contacts[1], cpu_wid)
    np.testing.assert_array_equal(contacts[2], cpu_geom)
    np.testing.assert_allclose(contacts[3], cpu_dist, rtol=rtol, atol=atol)
    np.testing.assert_allclose(contacts[4], cpu_pos, rtol=rtol, atol=atol)
    np.testing.assert_allclose(contacts[5], cpu_normal, rtol=rtol, atol=atol)

  @parameterized.product(nworld=(1, 2), nconmax=(16, 128))
  def test_bucketed_convex_ccd_context_reuse(self, nworld, nconmax):
    """Bucketed 1-stage and 2-stage split convex CCD replay cleanly and match MuJoCo CPU."""
    mjm, _, m, d = test_data.fixture(
      xml=self._packed_ccd_xml(),
      nworld=nworld,
      nconmax=nconmax,
    )
    near_qpos = np.tile(mjm.qpos0, (nworld, 1)).astype(np.float32)
    if nworld == 2:
      near_qpos[1, 0] -= 0.01  # shift mesh slightly
      near_qpos[1, 7] -= 0.01  # shift sphere slightly
      near_qpos[1, 14] += 0.01  # shift margin box slightly
    far_qpos = near_qpos.copy()
    far_qpos[:, 1] += 10.0
    far_qpos[:, 8] += 20.0
    far_qpos[:, 15] += 30.0

    ctx = prepare_collision_context(m, d)
    is_split = nconmax == 128
    self._assert_ccd_ctx(ctx, packed=True, split=is_split)

    first = self._run_warp_collision(m, d, ctx, near_qpos)
    self.assertGreater(first[0], 0)
    self.assertFalse(np.any(d.overflow.numpy()))
    if is_split:
      # box-mesh (EPA) + box-box (shallow multiccd) enqueue; sphere-mesh writes in Stage 1.
      nccd = ctx.nccd.numpy()
      n = len(GeomType)
      self.assertEqual(int(nccd[upper_trid_index(n, GeomType.BOX.value, GeomType.BOX.value)]), nworld)
      self.assertEqual(int(nccd[upper_trid_index(n, GeomType.BOX.value, GeomType.MESH.value)]), nworld)
      self.assertEqual(int(nccd.sum()), 2 * nworld)
    for w in range(nworld):
      pairs = {tuple(row) for row in first[2][first[1] == w]}
      self.assertEqual(pairs, {(0, 1), (2, 1), (0, 3)})
    if nworld == 2:
      w0_dist = first[3][first[1] == 0]
      w1_dist = first[3][first[1] == 1]
      self.assertFalse(len(w0_dist) == len(w1_dist) and np.allclose(w0_dist, w1_dist))

    self._assert_contacts_match_cpu(mjm, near_qpos, first)

    far = self._run_warp_collision(m, d, ctx, far_qpos)
    self.assertEqual(far[0], 0)
    self.assertFalse(np.any(d.overflow.numpy()))

    replayed = self._run_warp_collision(m, d, ctx, near_qpos)
    self.assertEqual(replayed[0], first[0])
    self.assertFalse(np.any(d.overflow.numpy()))
    for idx in (1, 2):
      np.testing.assert_array_equal(replayed[idx], first[idx])
    for idx in (3, 4, 5):
      np.testing.assert_allclose(replayed[idx], first[idx], rtol=1e-6, atol=1e-6)

    # Graph capture replay
    with wp.ScopedCapture() as capture:
      mjw.kinematics(m, d)
      mjw.collision(m, d, ctx=ctx)

    d.qpos.assign(far_qpos)
    self._clear_contacts(d)
    wp.capture_launch(capture.graph)
    self.assertEqual(int(d.nacon.numpy()[0]), 0)
    self.assertFalse(np.any(d.overflow.numpy()))

    d.qpos.assign(near_qpos)
    self._clear_contacts(d)
    wp.capture_launch(capture.graph)
    captured = self._read_sorted_contacts(d)
    self.assertEqual(captured[0], first[0])
    self.assertFalse(np.any(d.overflow.numpy()))
    for idx in (1, 2):
      np.testing.assert_array_equal(captured[idx], first[idx])
    for idx in (3, 4, 5):
      np.testing.assert_allclose(captured[idx], first[idx], rtol=1e-6, atol=1e-6)

  @parameterized.parameters((32, 2, False), (32, 1, False), (32, 0, False), (256, 2, True), (256, 1, True), (256, 0, True))
  def test_convex_ccd_overflow(self, naconmax, naccdmax, is_split):
    """Packed 1-stage and 2-stage CCD enforce per-pair-type naccdmax and keep Stage 1 writes."""
    mjm, mjd, m, _ = test_data.fixture(xml=self._packed_ccd_xml(), nworld=2)
    d = mjw.put_data(mjm, mjd, nworld=2, naconmax=naconmax, naccdmax=naccdmax)
    ctx = prepare_collision_context(m, d)
    self._assert_ccd_ctx(ctx, packed=True, split=is_split)
    contacts = self._run_warp_collision(m, d, ctx)
    if naccdmax == 2:
      # 4 total EPA/multiccd pairs (2 box-box + 2 box-mesh) fit in 2 slots per pair type.
      self.assertFalse(np.any(d.overflow.numpy()))
      self._assert_contacts_match_cpu(mjm, d.qpos.numpy(), contacts)
      return
    self.assertTrue(np.any(d.overflow.numpy() & int(mjw.OverflowType.CCD)))
    if naccdmax == 0:
      # Stage 1 direct sphere-mesh contacts still write even when Stage 2 / EPA overflows.
      self.assertEqual(contacts[0], 2)
      for w in range(2):
        pairs = {tuple(row) for row in contacts[2][contacts[1] == w]}
        self.assertEqual(pairs, {(2, 1)})

  def test_scatter_convex_pairs_bit_bounds(self):
    """Bucket packing handles boundary uint64 bits (0 and 63) and ignores buckets >= 64."""
    n = len(GeomType)
    by_bucket = {upper_trid_index(n, i, j): (i, j) for i in range(n) for j in range(i, n)}
    mid = upper_trid_index(n, GeomType.BOX.value, GeomType.MESH.value)
    active = (0, mid, 63)
    pattern = [0, mid, 63, 1, 64, 65]
    # Exceed _PACK_BLOCK_DIM (256) with a partial trailing block to exercise cross-block atomics.
    ncand = 600
    cand_buckets = [pattern[i % len(pattern)] for i in range(ncand)]
    candidates_np = np.array([by_bucket[b] for b in cand_buckets], dtype=np.int32)

    device = wp.get_device()
    block_dim = 1 if device.is_cpu else collision_convex._PACK_BLOCK_DIM
    num_blocks = (ncand + block_dim - 1) // block_dim
    eligible = wp.uint64(sum(1 << b for b in active))

    geom_type = wp.array(np.arange(n, dtype=np.int32), dtype=int)
    ncollision = wp.array(np.array([ncand], dtype=np.int32), dtype=int)
    candidates = wp.array(candidates_np, dtype=wp.vec2i)
    bucket_offsets = wp.zeros(collision_convex._PAIR_TYPE_COUNT + 1, dtype=int)
    packed = wp.full(ncand, -1, dtype=int)

    wp.launch_tiled(
      collision_convex._count_convex_pairs,
      dim=num_blocks,
      inputs=[geom_type, ncollision, candidates, eligible],
      outputs=[bucket_offsets],
      block_dim=block_dim,
    )
    wp.launch(collision_convex._convex_bucket_offsets, dim=1, outputs=[bucket_offsets])
    wp.launch_tiled(
      collision_convex._scatter_convex_pairs,
      dim=num_blocks,
      inputs=[geom_type, ncollision, candidates, eligible],
      outputs=[bucket_offsets, packed],
      block_dim=block_dim,
    )

    offsets = bucket_offsets.numpy()
    packed_np = packed.numpy()
    for b in range(collision_convex._PAIR_TYPE_COUNT):
      got = sorted(packed_np[offsets[b] : offsets[b + 1]].tolist())
      expected = [i for i, cb in enumerate(cand_buckets) if b in active and cb == b]
      self.assertEqual(got, expected)

  @parameterized.parameters(16, 128)
  def test_convex_ccd_many_pair_types(self, nconmax):
    """Models with >3 active convex pair types use packed and 2-stage split CCD and match CPU."""
    # Active convex CCD pair types: BOX-BOX, BOX-MESH, SPHERE-MESH, CAPSULE-MESH (4 > 3).
    mjm, _, m, d = test_data.fixture(
      xml=self._ccd_xml(
        """
          <geom type="box" size=".2 .2 .2"/>
          <body pos="-.38 0 0">
            <freejoint/>
            <geom type="mesh" mesh="hull"/>
          </body>
          <body pos="-.75 0 0">
            <freejoint/>
            <geom size=".2"/>
          </body>
          <body pos="-.38 0 .35">
            <freejoint/>
            <geom type="capsule" size=".1 .1"/>
          </body>
          <body pos=".38 0 0">
            <freejoint/>
            <geom type="box" size=".2 .2 .2"/>
          </body>
        """,
        include_hull=True,
      ),
      nworld=1,
      nconmax=nconmax,
    )
    ctx = prepare_collision_context(m, d)
    self._assert_ccd_ctx(ctx, packed=True, split=(nconmax == 128))
    contacts = self._run_warp_collision(m, d, ctx)
    self.assertFalse(np.any(d.overflow.numpy()))
    self.assertEqual(int(np.count_nonzero(np.diff(ctx.bucket_offsets.numpy()))), 4)
    self._assert_contacts_match_cpu(mjm, d.qpos.numpy(), contacts)

  @parameterized.parameters(1, 2)
  def test_convex_ccd_unpacked_split(self, nworld):
    """Single-type convex model with >= 64 pairs uses unpacked 2-stage split and matches CPU."""
    mjm, _, m, d = test_data.fixture(
      xml=self._ccd_xml(
        """
          <geom type="box" size=".2 .2 .2"/>
          <body pos=".35 0 0">
            <freejoint/>
            <geom type="box" size=".2 .2 .2"/>
          </body>
        """
      ),
      nworld=nworld,
      nconmax=128,
    )
    qpos = np.tile(mjm.qpos0, (nworld, 1)).astype(np.float32)
    if nworld == 2:
      qpos[1, 0] += 0.02
    ctx = prepare_collision_context(m, d)
    self._assert_ccd_ctx(ctx, packed=False, split=True)
    contacts = self._run_warp_collision(m, d, ctx, qpos)
    self.assertFalse(np.any(d.overflow.numpy()))
    self.assertGreater(contacts[0], 0)
    if nworld == 2:
      w0_dist = contacts[3][contacts[1] == 0]
      w1_dist = contacts[3][contacts[1] == 1]
      self.assertFalse(len(w0_dist) == len(w1_dist) and np.allclose(w0_dist, w1_dist))
    self._assert_contacts_match_cpu(mjm, qpos, contacts)

  @parameterized.parameters(16, 128)
  def test_convex_ccd_multiblock_and_scratch_reuse(self, nconmax):
    """Multi-block packed buckets and per-thread scratch row reuse match CPU."""
    nworld = 90
    mjm, _, m, d = test_data.fixture(xml=self._packed_ccd_xml(), nworld=nworld, nconmax=nconmax)
    qpos = np.tile(mjm.qpos0, (nworld, 1)).astype(np.float32)
    qpos[:, 0] -= np.linspace(0.0, 0.02, nworld, dtype=np.float32)
    qpos[:, 7] -= np.linspace(0.0, 0.02, nworld, dtype=np.float32)
    ctx = prepare_collision_context(m, d)
    self._assert_ccd_ctx(ctx, packed=True, split=(nconmax == 128))
    contacts = self._run_warp_collision(m, d, ctx, qpos)
    self.assertFalse(np.any(d.overflow.numpy()))
    self.assertGreater(int(d.ncollision.numpy()[0]), collision_convex._PACK_BLOCK_DIM)
    bucket_counts = np.diff(ctx.bucket_offsets.numpy())
    self.assertGreater(int(bucket_counts.max()), m.block_dim.convex_ccd)

    self._assert_contacts_match_cpu(mjm, qpos, contacts)

    device = d.ncollision.device
    if device.is_cuda:
      with (
        mock.patch.object(device, "sm_count", 1),
        mock.patch.object(collision_convex, "_CCD_OVERSUBSCRIBE_WAVES", 1),
        mock.patch.object(collision_convex, "_CCD_MIN_BLOCKS", 1),
      ):
        ctx_small = prepare_collision_context(m, d)
        self.assertEqual(ctx_small.epa_vert.shape[0], m.block_dim.convex_ccd)
        reused = self._run_warp_collision(m, d, ctx_small)
        self.assertFalse(np.any(d.overflow.numpy()))
      self.assertEqual(reused[0], contacts[0])
      for idx in (1, 2):
        np.testing.assert_array_equal(reused[idx], contacts[idx])
      for idx in (3, 4, 5):
        np.testing.assert_allclose(reused[idx], contacts[idx], rtol=1e-6, atol=1e-6)

  @parameterized.parameters(16, 128)
  def test_convex_ccd_edge_cases(self, nconmax):
    """Covers in-gap normals, distance sensors, heightfields, and polygon-less meshes."""
    # Separated in-gap normals (w2 - w1), distance sensor, and heightfield with packed/split CCD.
    mjm, mjd, m, d = test_data.fixture(
      xml=self._ccd_xml(
        """
          <geom name="hf" type="hfield" hfield="hf" pos="0 0 -1"/>
          <body pos="0 0 -.92">
            <freejoint/>
            <geom name="hf_sphere" size=".1"/>
          </body>
          <geom name="box0" type="box" size=".2 .2 .2"/>
          <body pos="-.56 0 0" euler="0 30 35">
            <freejoint/>
            <geom name="mesh_gap" type="mesh" mesh="hull" gap=".1"/>
          </body>
          <body pos=".44 0 0">
            <freejoint/>
            <geom name="sphere_gap" size=".2" gap=".1"/>
          </body>
        """,
        include_hull=True,
        extra_assets='          <hfield name="hf" nrow="4" ncol="4" size="1 1 .1 .1"/>',
        extra="""
          <sensor>
            <distance name="dist_bm" geom1="box0" geom2="mesh_gap" cutoff="1.0"/>
          </sensor>
        """,
      ),
      nworld=2,
      nconmax=nconmax,
    )
    qpos = np.tile(mjm.qpos0, (2, 1)).astype(np.float32)
    qpos[1, 7] -= 0.02  # mesh_gap slightly further in world 1
    qpos[1, 14] += 0.02  # sphere_gap slightly further in world 1
    ctx = prepare_collision_context(m, d)
    self._assert_ccd_ctx(ctx, packed=True, split=(nconmax == 128))
    d.sensordata.fill_(wp.inf)
    contacts = self._run_warp_collision(m, d, ctx, qpos)
    mjw.sensor_pos(m, d)
    self.assertFalse(np.any(d.overflow.numpy()))

    self.assertGreater(contacts[0], 0)
    # Verify heightfield contacts are produced alongside packed/split convex CCD,
    # and compare non-hfield in-gap convex contacts (including w2 - w1 normals) against CPU.
    hf_mask = (contacts[2][:, 0] == 0) | (contacts[2][:, 1] == 0)
    for w in range(2):
      self.assertTrue(np.any(hf_mask & (contacts[1] == w)))
    non_hf = ~hf_mask
    convex_contacts = (int(np.sum(non_hf)), *(arr[non_hf] for arr in contacts[1:]))
    self.assertGreater(convex_contacts[0], 0)
    self.assertTrue(np.all(convex_contacts[3] > 0.0))
    self._assert_contacts_match_cpu(mjm, qpos, convex_contacts, exclude_geom=0)

    # Distance sensor parity
    sensor_gpu = d.sensordata.numpy()
    self.assertFalse(np.allclose(sensor_gpu[0], sensor_gpu[1]))
    for w in range(2):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      mujoco.mj_sensorPos(mjm, mjd)
      np.testing.assert_allclose(sensor_gpu[w], mjd.sensordata, rtol=1e-4, atol=1e-4)

    # Polygon-less meshes (mesh_polyadr < 0) fall back cleanly without multiccd.
    _, _, m_nopoly, d_nopoly = test_data.fixture(xml=self._packed_ccd_xml(), nworld=2, nconmax=nconmax)
    m_nopoly.mesh_polyadr.fill_(-1)
    ctx_nopoly = prepare_collision_context(m_nopoly, d_nopoly)
    self._assert_ccd_ctx(ctx_nopoly, packed=True, split=(nconmax == 128))
    nopoly_contacts = self._run_warp_collision(m_nopoly, d_nopoly, ctx_nopoly)
    self.assertFalse(np.any(d_nopoly.overflow.numpy()))
    self.assertGreater(nopoly_contacts[0], 0)
    for w in range(2):
      pairs = {tuple(row) for row in nopoly_contacts[2][nopoly_contacts[1] == w]}
      self.assertEqual(pairs, {(0, 1), (2, 1), (0, 3)})

  @parameterized.parameters("average", "series")
  def test_solmix(self, solmix):
    """Tests option.solmix across primitive, convex CCD, hfield, and SDF collision paths."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solmix="{solmix}" sdf_iterations="10" sdf_initpoints="40"/>
        <asset>
          <hfield name="hf" nrow="2" ncol="2" size="0.5 0.5 0.1 0.1"
                  elevation="0 0  0 0"/>
          <mesh name="cube"
                vertex="0.1 0.1 0.1  0.1 0.1 -0.1  0.1 -0.1 0.1  0.1 -0.1 -0.1
                        -0.1 0.1 0.1  -0.1 0.1 -0.1  -0.1 -0.1 0.1  -0.1 -0.1 -0.1"/>
        </asset>
        <worldbody>
          <geom name="floor" type="plane" size="10 10 0.1" contype="9" conaffinity="9"
                solref="0.02 1" solimp="0.9 0.95 0.0 0.5 2"/>
          <!-- primitive: standard + standard, d0 = 0 differentiability -->
          <body pos="0 0 0.09">
            <freejoint/>
            <geom name="prim_std" type="sphere" size="0.1"
                  solref="0.004 0.5" solimp="0.0 0.8 0.01 0.3 3"/>
          </body>
          <!-- primitive: direct + standard -->
          <body pos="0.5 0 0.09">
            <freejoint/>
            <geom name="prim_dir" type="sphere" size="0.1"
                  solref="-1000 0" solimp="0.5 0.85 0.004 0.7 2"/>
          </body>
          <!-- primitive: pure damper -->
          <body pos="1.0 0 0.09">
            <freejoint/>
            <geom name="prim_damper" type="sphere" size="0.1"
                  solref="0 -15" solimp="0.6 0.9 0.002 0.5 2"/>
          </body>
          <!-- primitive: priority override -->
          <body pos="1.5 0 0.09">
            <freejoint/>
            <geom name="prim_pri" type="sphere" size="0.1" priority="1"
                  solref="0.01 0.8" solimp="0.4 0.7 0.003 0.4 2"/>
          </body>
          <!-- primitive: explicit pair -->
          <body pos="2.0 0 0.09">
            <freejoint/>
            <geom name="prim_pair" type="sphere" size="0.1"
                  solref="0.004 1" solimp="0.0 0.8 0.01 0.5 2"/>
          </body>
          <!-- convex CCD: ellipsoid-ellipsoid -->
          <body pos="0 2 0.5">
            <geom name="ccd1" type="ellipsoid" size="0.12 0.1 0.08" contype="2" conaffinity="2"
                  solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>
          </body>
          <body pos="0 2 0.64">
            <freejoint/>
            <geom name="ccd2" type="ellipsoid" size="0.1 0.12 0.08" contype="2" conaffinity="2"
                  solref="0.005 0.6" solimp="0.0 0.8 0.009 0.4 2"/>
          </body>
          <!-- hfield CCD -->
          <geom name="hf_geom" type="hfield" hfield="hf" pos="2 2 0.05" contype="4" conaffinity="4"
                solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>
          <body pos="2 2 0.14">
            <freejoint/>
            <geom name="hf_ball" type="sphere" size="0.1" contype="4" conaffinity="4"
                  solref="0.004 0.5" solimp="0.0 0.8 0.009 0.5 2"/>
          </body>
          <!-- SDF narrowphase -->
          <body pos="-2 2 0.09" euler="45 0 0">
            <freejoint/>
            <geom name="sdf_cube" type="sdf" mesh="cube" contype="8" conaffinity="8"
                  solref="0.004 0.5" solimp="0.0 0.8 0.01 0.5 2"/>
          </body>
        </worldbody>
        <contact>
          <pair geom1="floor" geom2="prim_pair"/>
        </contact>
      </mujoco>
      """,
    )

    d.nacon.fill_(-1)
    d.contact.solref.fill_(wp.inf)
    d.contact.solimp.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0)
    c_geom = d.contact.geom.numpy()[:nacon]
    c_solref = d.contact.solref.numpy()[:nacon]
    c_solimp = d.contact.solimp.numpy()[:nacon]

    # Verify every MuJoCo contact pair appears in MJWarp with matching solref and solimp
    mj_pairs = set(tuple(sorted(g)) for g in mjd.contact.geom)
    self.assertGreaterEqual(len(mj_pairs), 8)  # 5 prim + ccd + hfield + sdf
    for g_pair in mj_pairs:
      mj_idx = [i for i, g in enumerate(mjd.contact.geom) if tuple(sorted(g)) == g_pair]
      mjw_idx = [i for i, g in enumerate(c_geom) if tuple(sorted(g)) == g_pair]
      self.assertNotEmpty(mjw_idx, f"Missing contact pair {g_pair}")
      np.testing.assert_allclose(c_solref[mjw_idx[0]], mjd.contact.solref[mj_idx[0]], rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(c_solimp[mjw_idx[0]], mjd.contact.solimp[mj_idx[0]], rtol=1e-5, atol=1e-5)

  def test_reused_collision_context_reallocates(self):
    """Tests reused CollisionContext reallocates when MULTICCD or ccd_iterations grow."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option ccd_iterations="10">
          <flag multiccd="disable"/>
        </option>
        <worldbody>
          <geom type="box" size="1 1 0.1" pos="0 0 -0.1"/>
          <body pos="0 0 0.09">
            <freejoint/>
            <geom type="cylinder" size="0.2 0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    ctx = prepare_collision_context(m, d)
    self.assertEqual(ctx.multiccd_face1.shape[1], 0)
    self.assertEqual(ctx.epa_vert.shape[1], 10 + 2 * 10)

    # Unchanged dimensions reuse the existing scratch buffer without reallocation.
    prev_epa_vert = ctx.epa_vert
    d.nacon.fill_(-1)
    mjw.collision(m, d, ctx=ctx)
    self.assertIs(ctx.epa_vert, prev_epa_vert)
    self.assertEqual(int(d.nacon.numpy()[0]), 1)

    # Enabling MULTICCD reallocates multiccd scratch and emits 4 contacts.
    m.opt.disableflags &= ~int(DisableBit.MULTICCD)
    d.nacon.fill_(-1)
    mjw.collision(m, d, ctx=ctx)
    self.assertGreaterEqual(ctx.multiccd_face1.shape[1], 16)
    self.assertGreaterEqual(ctx.multiccd_idx1.shape[1], 3)
    self.assertEqual(int(d.nacon.numpy()[0]), 4)

    # Raising ccd_iterations reallocates EPA scratch to accommodate the larger budget.
    m.opt.ccd_iterations = 50
    d.nacon.fill_(-1)
    mjw.collision(m, d, ctx=ctx)
    self.assertGreaterEqual(ctx.epa_vert.shape[1], 10 + 2 * 50)
    self.assertGreaterEqual(ctx.epa_face.shape[1], 6 + types.MJ_MAX_EPAFACES * 50)
    self.assertEqual(int(d.nacon.numpy()[0]), 4)

    # Out-of-range ccd_iterations clamp to [0, 1000] instead of going negative or over-allocating.
    m.opt.ccd_iterations = -5
    ctx_neg = prepare_collision_context(m, d)
    self.assertEqual(ctx_neg.epa_vert.shape[1], 10)
    self.assertEqual(ctx_neg.epa_face.shape[1], 6)
    m.opt.ccd_iterations = 100000
    ctx_big = prepare_collision_context(m, d)
    self.assertEqual(ctx_big.epa_vert.shape[1], 10 + 2 * 1000)
    self.assertEqual(ctx_big.epa_face.shape[1], 6 + types.MJ_MAX_EPAFACES * 1000)

  @parameterized.parameters((False, 0, 0), (True, 2, 2))
  def test_reused_speculative_context_reallocates_multiccd(self, with_plane, init_poly, init_deg):
    """Tests reused speculative CollisionContext grows multiccd scratch when MULTICCD is enabled."""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.01">
          <flag speculative="enable" multiccd="disable"/>
        </option>
        <worldbody>
          {'<geom type="plane" size="5 5 0.1" pos="0 0 -10"/>' if with_plane else ""}
          <geom type="box" size="1 1 0.1" pos="0 0 -0.1" contype="2" conaffinity="2"/>
          <body pos="0 0 0.2">
            <freejoint/>
            <geom type="capsule" fromto="-0.2 0 0 0.2 0 0" size="0.05" contype="3" conaffinity="3"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    d.qvel.assign(np.array([[0.0, 0.0, -30.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    ctx = prepare_collision_context(m, d)
    self.assertIsNone(ctx.epa_vert)
    self.assertEqual(ctx.multiccd_face1.shape[1], init_poly)
    self.assertEqual(ctx.multiccd_n1.shape[1], init_deg)

    # With MULTICCD disabled, speculative capsule-box emits 1 contact and keeps existing scratch.
    prev_face1 = ctx.multiccd_face1
    d.nacon.fill_(-1)
    mjw.collision(m, d, ctx=ctx)
    self.assertIs(ctx.multiccd_face1, prev_face1)
    self.assertEqual(int(d.nacon.numpy()[0]), 1)

    # Enabling MULTICCD grows scratch from init_poly/init_deg to cover capsule-box (4, 3).
    m.opt.disableflags &= ~int(DisableBit.MULTICCD)
    d.nacon.fill_(-1)
    mjw.collision(m, d, ctx=ctx)
    self.assertGreaterEqual(ctx.multiccd_face1.shape[1], 4)
    self.assertGreaterEqual(ctx.multiccd_n1.shape[1], 3)
    self.assertEqual(int(d.nacon.numpy()[0]), 2)

    # Subsequent calls at the same dims do not reallocate.
    grown_face1 = ctx.multiccd_face1
    d.nacon.fill_(-1)
    mjw.collision(m, d, ctx=ctx)
    self.assertIs(ctx.multiccd_face1, grown_face1)
    self.assertEqual(int(d.nacon.numpy()[0]), 2)

  def test_mesh_zero_polynum_skips_multiccd(self):
    """Tests mesh with mesh_polynum == 0 and positive mesh_polyadr skips multicontact."""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="pad" vertex="{_UNIT_CUBE_VERTS}" scale="0.1 0.1 0.1"/>
          <mesh name="cube" vertex="{_UNIT_CUBE_VERTS}" scale="0.2 0.2 0.2"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="pad" pos="10 0 0" contype="0" conaffinity="0"/>
          <geom type="box" size="1 1 0.1" pos="0 0 -0.1"/>
          <body pos="0 0 0.09">
            <freejoint/>
            <geom type="mesh" mesh="cube"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    self.assertGreater(int(m.mesh_polyadr.numpy()[1]), 0)
    self.assertGreater(int(m.mesh_polynum.numpy()[1]), 0)
    d.nacon.fill_(-1)
    mjw.collision(m, d)
    self.assertEqual(int(d.nacon.numpy()[0]), 4)

    # Zero polygon count while keeping mesh_polyadr > 0 skips multicontact.
    polynum = m.mesh_polynum.numpy()
    polynum[1] = 0
    m.mesh_polynum.assign(polynum)
    d.nacon.fill_(-1)
    mjw.collision(m, d)
    self.assertEqual(int(d.nacon.numpy()[0]), 1)


# box-box primitive collider parity with MuJoCo's mjc_BoxBox

_BOX_BOX_TOL = 1e-5


def _rot(axis, angle_deg):
  """Returns the rotation matrix for a rotation of angle_deg degrees about axis."""
  quat = np.zeros(4)
  mujoco.mju_axisAngle2Quat(quat, np.array(axis, dtype=float), np.deg2rad(angle_deg))
  mat = np.zeros(9)
  mujoco.mju_quat2Mat(mat, quat)
  return mat.reshape(3, 3)


_I3 = np.eye(3)
_SQRT2 = np.sqrt(2.0)
_SQRT3 = np.sqrt(3.0)

# user-reported regression: resting stack of two equal boxes, MuJoCo gives 4 contacts
_REPRO_MAT1 = np.array([[1.0, 0.0, -5.68e-7], [0.0, 1.0, 0.0], [5.68e-7, 0.0, 1.0]])
_REPRO_MAT2 = np.array([[1.0, 0.0, -3e-9], [0.0, 1.0, 0.0], [3e-9, 0.0, 1.0]])

# name: (size1, size2, pos1, mat1, pos2, mat2, geom margin, pair margin, expected ncon)
_BOX_BOX_CASES = {
  "repro_resting_stack": (
    (0.05, 0.05, 0.05),
    (0.05, 0.05, 0.05),
    (0.5, 0.0, 0.04460844),
    _REPRO_MAT1,
    (0.5, 0.0, 0.141257583),
    _REPRO_MAT2,
    0.001,
    None,
    4,
  ),
  "stack_aligned": (
    (0.1, 0.1, 0.1),
    (0.1, 0.1, 0.1),
    (0, 0, 0.1),
    _I3,
    (0, 0, 0.299),
    _I3,
    0.0,
    None,
    4,
  ),
  "stack_perturbed": (
    (0.1, 0.1, 0.1),
    (0.1, 0.1, 0.1),
    (0, 0, 0.1),
    _I3,
    (0.01, -0.02, 0.2985),
    _rot((0, 0, 1), 0.3) @ _rot((1, 0, 0), 0.2) @ _rot((0, 1, 0), -0.1),
    0.0,
    None,
    None,
  ),
  "stack_rotated_small": (
    (0.1, 0.1, 0.1),
    (0.1, 0.1, 0.1),
    (0, 0, 0.1),
    _rot((1, 1, 0), 0.05),
    (0.0, 0.0, 0.2995),
    _rot((0, 0, 1), 2.0),
    0.0,
    None,
    None,
  ),
  "unequal_small_on_big": (
    (0.3, 0.3, 0.1),
    (0.05, 0.08, 0.03),
    (0, 0, 0),
    _I3,
    (0.05, 0.02, 0.129),
    _rot((0, 0, 1), 20.0),
    0.0,
    None,
    4,
  ),
  "unequal_big_on_small": (
    (0.05, 0.08, 0.03),
    (0.3, 0.3, 0.1),
    (0, 0, 0),
    _I3,
    (0.02, 0.0, 0.129),
    _rot((0, 0, 1), 10.0),
    0.0,
    None,
    4,
  ),
  "unequal_overhang": (
    (0.2, 0.1, 0.05),
    (0.1, 0.2, 0.05),
    (0, 0, 0),
    _I3,
    (0.05, 0.03, 0.099),
    _rot((0, 0, 1), 5.0),
    0.0,
    None,
    None,
  ),
  "octagon": (
    (0.1, 0.1, 0.1),
    (0.1, 0.1, 0.1),
    (0, 0, 0),
    _I3,
    (0, 0, 0.199),
    _rot((0, 0, 1), 45.0),
    0.0,
    None,
    8,
  ),
  "face_vertex": (
    (0.5, 0.5, 0.5),
    (0.2, 0.2, 0.2),
    (0, 0, 0),
    _I3,
    (0.1, -0.05, 0.5 + 0.2 * _SQRT3 - 0.01),
    _rot((1, 0, 0), 45.0) @ _rot((0, 1, 0), np.rad2deg(np.arctan(1.0 / _SQRT2))),
    0.0,
    None,
    1,
  ),
  "tilted_edge_on_face": (
    (0.5, 0.5, 0.5),
    (0.1, 0.1, 0.1),
    (0, 0, 0),
    _I3,
    (
      0.05,
      0.1,
      0.5 + 0.1 * (np.cos(np.deg2rad(10)) + np.sin(np.deg2rad(10))) - 0.005,
    ),
    _rot((1, 0, 0), 10.0),
    0.0,
    None,
    2,
  ),
  "edge_edge": (
    (0.2, 0.2, 0.2),
    (0.2, 0.2, 0.2),
    (0, 0, 0),
    _rot((1, 0, 0), 45.0),
    (0.01, 0.02, 0.4 * _SQRT2 - 0.01),
    _rot((0, 1, 0), 45.0),
    0.0,
    None,
    1,
  ),
  "edge_edge_skew": (
    (0.2, 0.3, 0.2),
    (0.1, 0.2, 0.15),
    (0, 0, 0),
    _rot((1, 0, 0), 45.0),
    (0.03, -0.02, 0.2 * _SQRT2 + 0.15 * _SQRT2 - 0.008),
    _rot((0, 0, 1), 30.0) @ _rot((0, 1, 0), 45.0),
    0.0,
    None,
    1,
  ),
  "edge_near_parallel_1e-3": (
    (0.2, 0.2, 0.2),
    (0.2, 0.2, 0.2),
    (0, 0, 0),
    _rot((1, 0, 0), 45.0),
    (0.05, 0.0, 0.4 * _SQRT2 - 0.01),
    _rot((0, 0, 1), np.rad2deg(1e-3)) @ _rot((1, 0, 0), 45.0),
    0.0,
    None,
    None,
  ),
  "edge_near_parallel_1e-4": (
    (0.2, 0.2, 0.2),
    (0.2, 0.2, 0.2),
    (0, 0, 0),
    _rot((1, 0, 0), 45.0),
    (0.05, 0.0, 0.4 * _SQRT2 - 0.01),
    _rot((0, 0, 1), np.rad2deg(1e-4)) @ _rot((1, 0, 0), 45.0),
    0.0,
    None,
    None,
  ),
  "deep": (
    (0.2, 0.2, 0.2),
    (0.2, 0.2, 0.2),
    (0, 0, 0),
    _I3,
    (0.03, 0.02, 0.25),
    _rot((0, 0, 1), 15.0) @ _rot((1, 0, 0), 5.0),
    0.0,
    None,
    None,
  ),
  "nested": (
    (0.3, 0.3, 0.3),
    (0.25, 0.25, 0.25),
    (0, 0, 0),
    _I3,
    (0.01, 0, 0),
    _rot((0, 0, 1), 10.0),
    0.0,
    None,
    None,
  ),
  "margin_within": (
    (0.1, 0.1, 0.1),
    (0.1, 0.1, 0.1),
    (0, 0, 0),
    _I3,
    (0, 0, 0.2005),
    _I3,
    0.001,
    None,
    4,
  ),
  "margin_beyond": (
    (0.1, 0.1, 0.1),
    (0.1, 0.1, 0.1),
    (0, 0, 0),
    _I3,
    (0, 0, 0.203),
    _I3,
    0.001,
    None,
    0,
  ),
  "margin_within_rotated": (
    (0.1, 0.1, 0.1),
    (0.1, 0.1, 0.1),
    (0, 0, 0),
    _I3,
    (0.02, 0.0, 0.2008),
    _rot((0, 0, 1), 30.0),
    0.001,
    None,
    None,
  ),
  # the explicit pair margin overrides the (zero) geom margins, also in the broadphase
  "pair_margin_penetrating": (
    (0.1, 0.1, 0.1),
    (0.1, 0.1, 0.1),
    (0, 0, 0),
    _I3,
    (0.03, -0.01, 0.199),
    _rot((0, 0, 1), 25.0),
    0.0,
    0.01,
    None,
  ),
  "pair_margin_beyond": ((0.1, 0.1, 0.1), (0.1, 0.1, 0.1), (0, 0, 0), _I3, (0, 0, 0.212), _I3, 0.0, 0.01, 0),
  "edge_margin_within": (
    (0.2, 0.2, 0.2),
    (0.2, 0.2, 0.2),
    (0, 0, 0),
    _rot((1, 0, 0), 45.0),
    (0.01, 0.02, 0.4 * _SQRT2 + 0.0005),
    _rot((0, 1, 0), 45.0),
    0.001,
    None,
    1,
  ),
  "edge_margin_beyond": (
    (0.2, 0.2, 0.2),
    (0.2, 0.2, 0.2),
    (0, 0, 0),
    _rot((1, 0, 0), 45.0),
    (0.01, 0.02, 0.4 * _SQRT2 + 0.003),
    _rot((0, 1, 0), 45.0),
    0.001,
    None,
    0,
  ),
}


def _box_box_xml(size1, size2, margin, pair_margin, swap):
  """Returns a model with two free boxes; swap puts box2 first (geom 0)."""
  contype = 'contype="0" conaffinity="0"' if pair_margin is not None else ""
  bodies = [
    (
      '<body name="box1"><freejoint/><geom name="box1" type="box"'
      f' size="{size1[0]} {size1[1]} {size1[2]}" margin="{margin}"'
      f" {contype}/></body>"
    ),
    (
      '<body name="box2"><freejoint/><geom name="box2" type="box"'
      f' size="{size2[0]} {size2[1]} {size2[2]}" margin="{margin}"'
      f" {contype}/></body>"
    ),
  ]
  if swap:
    bodies = bodies[::-1]
  pair = ""
  if pair_margin is not None:
    pair = f'<contact><pair geom1="box1" geom2="box2" margin="{pair_margin}"/></contact>'
  return f"""
    <mujoco>
      <option>
        <flag nativeccd="disable" multiccd="disable"/>
      </option>
      <worldbody>
        {bodies[0]}
        {bodies[1]}
      </worldbody>
      {pair}
    </mujoco>
  """


def _random_rotation(rng):
  quat = rng.normal(size=4)
  quat /= np.linalg.norm(quat)
  mat = np.zeros(9)
  mujoco.mju_quat2Mat(mat, quat)
  return mat.reshape(3, 3)


def _random_near_aligned_rotation(rng, angle_deg):
  """Returns a random signed axis permutation, perturbed by a small random rotation."""
  perm = np.eye(3)[rng.permutation(3)] * rng.choice([-1.0, 1.0], size=3)[:, None]
  if np.linalg.det(perm) < 0:
    perm[0] = -perm[0]
  axis = rng.normal(size=3)
  return _rot(axis / np.linalg.norm(axis), rng.normal(scale=angle_deg)) @ perm


def _random_box_box_poses(rng, size1, size2, npose):
  """Returns random box poses near contact, half of them nearly face-aligned."""
  size1, size2 = np.array(size1), np.array(size2)
  poses = []
  for k in range(npose):
    smin = min(size1.min(), size2.min())
    offset = np.zeros(3)
    if k % 2:
      # generic poses: mostly vertex-face and edge-edge contacts
      mat1, mat2 = _random_rotation(rng), _random_rotation(rng)
      u = rng.normal(size=3)
      u /= np.linalg.norm(u)
    else:
      # nearly face-aligned poses, shifted along a face: face-face contact patches
      mat1 = _random_near_aligned_rotation(rng, 0.5)
      mat2 = _random_near_aligned_rotation(rng, 0.5)
      u = mat1[:, rng.integers(3)] * rng.choice([-1.0, 1.0])
      offset = rng.uniform(-1.0, 1.0, size=3) * (size1 + size2)
      offset -= np.dot(offset, u) * u
    support = np.sum(size1 * np.abs(mat1.T @ u)) + np.sum(size2 * np.abs(mat2.T @ u))
    delta = rng.uniform(-0.3 * smin, 0.02)
    pos1 = rng.uniform(-0.5, 0.5, size=3)
    poses.append((pos1, mat1, pos1 + (support + delta) * u + offset, mat2))
  return poses


class BoxBoxTest(parameterized.TestCase):
  """Tests the box-box primitive collider against MuJoCo's mjc_BoxBox."""

  def _compare(
    self,
    size1,
    size2,
    poses,
    margin=0.0,
    pair_margin=None,
    swap=False,
    borderline=0.0,
  ):
    """Collides box poses with MuJoCo and MJWarp and compares the contacts.

    Args:
      size1: Half-sizes of box1.
      size2: Half-sizes of box2.
      poses: List of (pos1, mat1, pos2, mat2), one MJWarp world each.
      margin: Geom margin of both boxes.
      pair_margin: If not None, collide the boxes through an explicit pair with
        this margin.
      swap: If True, box2 is geom 0.
      borderline: Contacts with dist within this value of the margin are
        ignored.

    Returns:
      Number of MuJoCo contacts per pose.
    """
    mjm = mujoco.MjModel.from_xml_string(_box_box_xml(size1, size2, margin, pair_margin, swap))
    mjd = mujoco.MjData(mjm)
    geomid = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name) for name in ("box1", "box2")]
    total_margin = pair_margin if pair_margin is not None else 2 * margin

    npose = len(poses)
    geom_xpos = np.zeros((npose, mjm.ngeom, 3))
    geom_xmat = np.zeros((npose, mjm.ngeom, 3, 3))
    expected = []
    for w, (pos1, mat1, pos2, mat2) in enumerate(poses):
      for g, pos, mat in zip(geomid, (pos1, pos2), (mat1, mat2)):
        qposadr = mjm.jnt_qposadr[mjm.body_jntadr[mjm.geom_bodyid[g]]]
        mjd.qpos[qposadr : qposadr + 3] = pos
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.asarray(mat, dtype=float).flatten())
        mjd.qpos[qposadr + 3 : qposadr + 7] = quat
      mujoco.mj_kinematics(mjm, mjd)
      # use the exact poses, not the quaternion round trip
      for g, pos, mat in zip(geomid, (pos1, pos2), (mat1, mat2)):
        mjd.geom_xpos[g] = pos
        mjd.geom_xmat[g] = np.asarray(mat, dtype=float).flatten()
      mujoco.mj_collision(mjm, mjd)
      geom_xpos[w] = mjd.geom_xpos
      geom_xmat[w] = mjd.geom_xmat.reshape(-1, 3, 3)
      expected.append(
        [
          (
            mjd.contact.dist[i],
            mjd.contact.pos[i].copy(),
            mjd.contact.frame[i].copy(),
          )
          for i in range(mjd.ncon)
        ]
      )

    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=npose, nconmax=16)
    d.geom_xpos.assign(geom_xpos.astype(np.float32))
    d.geom_xquat.assign(test_data.mat_to_quat(geom_xmat).astype(np.float32))
    # put_data copies the contacts of the last MuJoCo pose to every world
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)
    d.contact.geom.fill_(-1)
    d.contact.worldid.fill_(-1)
    mjw.collision(m, d)

    nacon = d.nacon.numpy()[0]
    worldid = d.contact.worldid.numpy()[:nacon]
    dist = d.contact.dist.numpy()[:nacon]
    pos = d.contact.pos.numpy()[:nacon]
    frame = d.contact.frame.numpy()[:nacon].reshape(-1, 9)
    geom = d.contact.geom.numpy()[:nacon]

    def keep(con_dist):
      return borderline <= 0.0 or abs(con_dist - total_margin) > borderline

    ncon = []
    for w in range(npose):
      exp = [c for c in expected[w] if keep(c[0])]
      act = [i for i in np.nonzero(worldid == w)[0] if keep(dist[i])]
      ncon.append(len(exp))
      msg = f"pose {w}: {poses[w]}"
      self.assertLen(act, len(exp), f"contact count mismatch, {msg}")
      used = set()
      for exp_dist, exp_pos, exp_frame in exp:
        match = None
        for i in act:
          if i in used:
            continue
          if (
            abs(dist[i] - exp_dist) < _BOX_BOX_TOL
            and np.allclose(pos[i], exp_pos, rtol=0.0, atol=_BOX_BOX_TOL)
            and np.allclose(frame[i], exp_frame, rtol=0.0, atol=_BOX_BOX_TOL)
          ):
            match = i
            break
        self.assertIsNotNone(
          match,
          f"MuJoCo contact (dist={exp_dist}, pos={exp_pos},"
          f" frame={exp_frame}) not found in MJWarp contacts"
          f" dist={dist[act]}, pos={pos[act]}, frame={frame[act]}; {msg}",
        )
        used.add(match)
        np.testing.assert_array_equal(geom[match], [min(geomid), max(geomid)])
    return ncon

  @parameterized.product(case=list(_BOX_BOX_CASES.keys()), swap=(False, True))
  def test_box_box(self, case, swap):
    """Tests box-box contacts match MuJoCo for hand-crafted configurations."""
    size1, size2, pos1, mat1, pos2, mat2, margin, pair_margin, expected_ncon = _BOX_BOX_CASES[case]
    poses = [
      (
        np.array(pos1, dtype=float),
        np.array(mat1),
        np.array(pos2, dtype=float),
        np.array(mat2),
      )
    ]
    ncon = self._compare(size1, size2, poses, margin=margin, pair_margin=pair_margin, swap=swap)
    if expected_ncon is not None:
      self.assertEqual(ncon[0], expected_ncon, "unexpected MuJoCo contact count")

  def test_box_box_random(self):
    """Tests box-box contacts match MuJoCo for 200 random poses near contact."""
    rng = np.random.default_rng(12345)
    ncon = []
    for size1, size2, margin in (
      ((0.1, 0.1, 0.1), (0.1, 0.1, 0.1), 0.0),
      ((0.1, 0.1, 0.1), (0.1, 0.1, 0.1), 0.005),
      ((0.3, 0.2, 0.05), (0.08, 0.12, 0.1), 0.0),
      ((0.05, 0.4, 0.1), (0.25, 0.04, 0.15), 0.005),
    ):
      for swap in (False, True):
        poses = _random_box_box_poses(rng, size1, size2, 25)
        ncon += self._compare(
          size1,
          size2,
          poses,
          margin=margin,
          swap=swap,
          borderline=_BOX_BOX_TOL,
        )
    self.assertLen(ncon, 200)
    # the sweep must exercise multi-point face patches, single contacts, and no contact
    self.assertGreater(sum(n > 1 for n in ncon), 10)
    self.assertGreater(sum(n == 1 for n in ncon), 10)
    self.assertGreater(sum(n == 0 for n in ncon), 10)


if __name__ == "__main__":
  absltest.main()
