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

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

from mujoco_warp import Data
from mujoco_warp import GeomType
from mujoco_warp import Model
from mujoco_warp import kinematics
from mujoco_warp import test_data
from mujoco_warp._src import util_pkg
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_core import epa_horizon_size
from mujoco_warp._src.collision_core import geom_collision_pair
from mujoco_warp._src.collision_core import make_gjk_geom
from mujoco_warp._src.collision_core import mesh_extrema_index
from mujoco_warp._src.collision_gjk import Polytope
from mujoco_warp._src.collision_gjk import _attach_face
from mujoco_warp._src.collision_gjk import _epa
from mujoco_warp._src.collision_gjk import _epa_witness
from mujoco_warp._src.collision_gjk import _polygon_quad
from mujoco_warp._src.collision_gjk import _polytope3
from mujoco_warp._src.collision_gjk import ccd
from mujoco_warp._src.collision_gjk import gjk
from mujoco_warp._src.collision_gjk import multicontact
from mujoco_warp._src.collision_gjk import multicontact_from_features
from mujoco_warp._src.collision_gjk import support
from mujoco_warp._src.math import quat_to_mat
from mujoco_warp._src.types import MJ_MAX_EPAFACES
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.types import mat43
from mujoco_warp._src.types import mat63
from mujoco_warp._src.types import vec12

_SLAB_VERTS = (
  "-0.3 -0.3 -0.02  -0.3 -0.3 0.02  -0.3 0.3 -0.02  -0.3 0.3 0.02  0.3 -0.3 -0.02  0.3 -0.3 0.02  0.3 0.3 -0.02  0.3 0.3 0.02"
)
_PLATE_VERTS = (
  "-0.105 -0.148 -0.002  -0.105 -0.148 0.002  -0.105 0.148 -0.002  -0.105 0.148 0.002  "
  "0.105 -0.148 -0.002  0.105 -0.148 0.002  0.105 0.148 -0.002  0.105 0.148 0.002"
)


@wp.kernel(enable_backward=False)
def _ccd_kernel(
  # Model:
  geom_type: wp.array[int],
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_polynum: wp.array[int],
  mesh_polyadr: wp.array[int],
  mesh_polynormal: wp.array[wp.vec3],
  mesh_polyvertadr: wp.array[int],
  mesh_polyvertnum: wp.array[int],
  mesh_polyvert: wp.array[int],
  mesh_polymapadr: wp.array[int],
  mesh_polymapnum: wp.array[int],
  mesh_polymap: wp.array[int],
  # Data in:
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  # In:
  gid1: int,
  gid2: int,
  use_pos1: bool,
  pos1: wp.vec3,
  use_mat1: bool,
  mat1: wp.mat33,
  use_pos2: bool,
  pos2: wp.vec3,
  use_mat2: bool,
  mat2: wp.mat33,
  margin: float,
  multiccd: bool,
  warn_overflow: bool,
  iterations: int,
  tolerance: wp.array[float],
  vert: wp.array[wp.vec3],
  vert_index: wp.array[int],
  face: wp.array[int],
  face_normal: wp.array[wp.vec3],
  face_dist: wp.array[float],
  horizon: wp.array[int],
  polygon: wp.array[wp.vec3],
  clipped: wp.array[wp.vec3],
  pnormal: wp.array[wp.vec3],
  pdist: wp.array[float],
  idx1: wp.array[int],
  idx2: wp.array[int],
  n1: wp.array[wp.vec3],
  n2: wp.array[wp.vec3],
  edge: wp.array[wp.vec3],
  endvert: wp.array[wp.vec3],
  face1: wp.array[wp.vec3],
  face2: wp.array[wp.vec3],
  # Data out:
  overflow_out: wp.array[int],
  # Out:
  dist_out: wp.array[float],
  ncon_out: wp.array[int],
  pos_out: wp.array[wp.vec3],
  w1_out: wp.array[wp.vec3],
  w2_out: wp.array[wp.vec3],
  dists_out: wp.array[float],
):
  worldid = wp.tid()

  geom1 = Geom()
  geom1.index = -1
  geomtype1 = geom_type[gid1]
  if use_pos1:
    geom1.pos = pos1
  else:
    geom1.pos = geom_xpos_in[worldid, gid1]
  if use_mat1:
    geom1.rot = mat1
  else:
    geom1.rot = quat_to_mat(geom_xquat_in[worldid, gid1])
  geom1.size = geom_size[worldid % geom_size.shape[0], gid1]
  geom1.margin = margin
  geom1.graphadr = -1
  geom1.mesh_polyadr = -1

  dataid1 = geom_dataid[0, gid1]  # kernel_analyzer: off
  if dataid1 >= 0 and geom_type[gid1] == GeomType.MESH:
    geom1.vertadr = mesh_vertadr[dataid1]
    geom1.vertnum = mesh_vertnum[dataid1]
    geom1.mesh_polynum = mesh_polynum[dataid1]
    geom1.mesh_polyadr = mesh_polyadr[dataid1]
    geom1.vert = mesh_vert
    geom1.mesh_polynormal = mesh_polynormal
    geom1.mesh_polyvertadr = mesh_polyvertadr
    geom1.mesh_polyvertnum = mesh_polyvertnum
    geom1.mesh_polyvert = mesh_polyvert
    geom1.mesh_polymapadr = mesh_polymapadr
    geom1.mesh_polymapnum = mesh_polymapnum
    geom1.mesh_polymap = mesh_polymap

  geom2 = Geom()
  geom2.index = -1
  geomtype2 = geom_type[gid2]
  if use_pos2:
    geom2.pos = pos2
  else:
    geom2.pos = geom_xpos_in[worldid, gid2]
  if use_mat2:
    geom2.rot = mat2
  else:
    geom2.rot = quat_to_mat(geom_xquat_in[worldid, gid2])
  geom2.size = geom_size[worldid % geom_size.shape[0], gid2]
  geom2.margin = margin
  geom2.graphadr = -1
  geom2.mesh_polyadr = -1

  dataid2 = geom_dataid[0, gid2]  # kernel_analyzer: off
  if dataid2 >= 0 and geom_type[gid2] == GeomType.MESH:
    geom2.vertadr = mesh_vertadr[dataid2]
    geom2.vertnum = mesh_vertnum[dataid2]
    geom2.mesh_polynum = mesh_polynum[dataid2]
    geom2.mesh_polyadr = mesh_polyadr[dataid2]
    geom2.vert = mesh_vert
    geom2.mesh_polynormal = mesh_polynormal
    geom2.mesh_polyvertadr = mesh_polyvertadr
    geom2.mesh_polyvertnum = mesh_polyvertnum
    geom2.mesh_polyvert = mesh_polyvert
    geom2.mesh_polymapadr = mesh_polymapadr
    geom2.mesh_polymapnum = mesh_polymapnum
    geom2.mesh_polymap = mesh_polymap

  (
    dist,
    ncon,
    x1,
    x2,
    idx,
  ) = ccd(
    tolerance[0],
    1.0e30,
    iterations,
    iterations,
    geom1,
    geom2,
    geomtype1,
    geomtype2,
    geom1.pos,
    geom2.pos,
    vert,
    vert_index,
    face,
    face_normal,
    face_dist,
    horizon,
    warn_overflow,
    worldid,
    overflow_out,
  )

  if multiccd and idx >= 0:
    ncon, witness1, witness2, dists = multicontact(
      polygon,
      clipped,
      pnormal,
      pdist,
      idx1,
      idx2,
      n1,
      n2,
      edge,
      endvert,
      face1,
      face2,
      vert_index,
      face[idx],
      x1,
      x2,
      dist,
      geom1,
      geom2,
      geomtype1,
      geomtype2,
    )
    dist_out[0] = dist
    ncon_out[0] = ncon
    pos_out[0] = witness1[0]
    pos_out[1] = witness2[0]
    for i in range(ncon):
      w1_out[i] = witness1[i]
      w2_out[i] = witness2[i]
      dists_out[i] = dists[i]
  else:
    dist_out[0] = dist
    ncon_out[0] = ncon
    pos_out[0] = x1
    pos_out[1] = x2
    w1_out[0] = x1
    w2_out[0] = x2
    dists_out[0] = dist


def _geom_dist(
  m: Model,
  d: Data,
  gid1: int,
  gid2: int,
  multiccd=False,
  margin=0.0,
  pos1: wp.vec3 | None = None,
  pos2: wp.vec3 | None = None,
  mat1: wp.mat33 | None = None,
  mat2: wp.mat33 | None = None,
  horizon_size: int | None = None,
  warn_overflow: bool = True,
  overflow_out: wp.array | None = None,
  return_all: bool = False,
):
  # we run multiccd on static scenes so these need to be initialized
  has_cylinder = GeomType.CYLINDER in (m.geom_type.numpy()[gid1], m.geom_type.numpy()[gid2])
  npolygonmax = (16 if has_cylinder else 10) if multiccd else 0
  nmeshdegmax = 10 if multiccd else 0
  epa_vert = wp.empty(10 + 2 * m.opt.ccd_iterations, dtype=wp.vec3)
  epa_vert_index = wp.empty(10 + 2 * m.opt.ccd_iterations, dtype=int)
  epa_face = wp.empty(6 + MJ_MAX_EPAFACES * m.opt.ccd_iterations, dtype=int)
  epa_face_normal = wp.empty(6 + MJ_MAX_EPAFACES * m.opt.ccd_iterations, dtype=wp.vec3)
  epa_face_dist = wp.empty(6 + MJ_MAX_EPAFACES * m.opt.ccd_iterations, dtype=float)
  epa_horizon = wp.empty(epa_horizon_size(m.opt.ccd_iterations) if horizon_size is None else horizon_size, dtype=int)
  if overflow_out is None:
    overflow_out = wp.zeros(1, dtype=int)
  multiccd_polygon = wp.empty(2 * npolygonmax, dtype=wp.vec3)
  multiccd_clipped = wp.empty(2 * npolygonmax, dtype=wp.vec3)
  multiccd_pnormal = wp.empty(npolygonmax, dtype=wp.vec3)
  multiccd_pdist = wp.empty(npolygonmax, dtype=float)
  multiccd_idx1 = wp.empty(nmeshdegmax, dtype=int)
  multiccd_idx2 = wp.empty(nmeshdegmax, dtype=int)
  multiccd_n1 = wp.empty(nmeshdegmax, dtype=wp.vec3)
  multiccd_n2 = wp.empty(nmeshdegmax, dtype=wp.vec3)
  multiccd_edge = wp.empty(nmeshdegmax, dtype=wp.vec3)
  multiccd_endvert = wp.empty(nmeshdegmax, dtype=wp.vec3)
  multiccd_face1 = wp.empty(npolygonmax, dtype=wp.vec3)
  multiccd_face2 = wp.empty(npolygonmax, dtype=wp.vec3)

  dist_out = wp.full(1, wp.inf, dtype=float)
  ncon_out = wp.full(1, -1, dtype=int)
  pos_out = wp.full(2, wp.vec3(wp.inf), dtype=wp.vec3)
  w1_out = wp.full(4, wp.vec3(wp.inf), dtype=wp.vec3)
  w2_out = wp.full(4, wp.vec3(wp.inf), dtype=wp.vec3)
  dists_out = wp.full(4, wp.inf, dtype=float)
  wp.launch(
    _ccd_kernel,
    dim=1,
    inputs=[
      m.geom_type,
      m.geom_dataid,
      m.geom_size,
      m.mesh_vertadr,
      m.mesh_vertnum,
      m.mesh_vert,
      m.mesh_polynum,
      m.mesh_polyadr,
      m.mesh_polynormal,
      m.mesh_polyvertadr,
      m.mesh_polyvertnum,
      m.mesh_polyvert,
      m.mesh_polymapadr,
      m.mesh_polymapnum,
      m.mesh_polymap,
      d.geom_xpos,
      d.geom_xquat,
      gid1,
      gid2,
      pos1 is not None,
      wp.vec3(0.0) if pos1 is None else pos1,
      mat1 is not None,
      wp.mat33(0.0) if mat1 is None else mat1,
      pos2 is not None,
      wp.vec3(0.0) if pos2 is None else pos2,
      mat2 is not None,
      wp.mat33(0.0) if mat2 is None else mat2,
      float(margin),
      bool(multiccd),
      bool(warn_overflow),
      m.opt.ccd_iterations,
      m.opt.ccd_tolerance,
      epa_vert,
      epa_vert_index,
      epa_face,
      epa_face_normal,
      epa_face_dist,
      epa_horizon,
      multiccd_polygon,
      multiccd_clipped,
      multiccd_pnormal,
      multiccd_pdist,
      multiccd_idx1,
      multiccd_idx2,
      multiccd_n1,
      multiccd_n2,
      multiccd_edge,
      multiccd_endvert,
      multiccd_face1,
      multiccd_face2,
    ],
    outputs=[
      overflow_out,
      dist_out,
      ncon_out,
      pos_out,
      w1_out,
      w2_out,
      dists_out,
    ],
  )
  if return_all:
    ncon = int(ncon_out.numpy()[0])
    return dist_out.numpy()[0], ncon, w1_out.numpy()[:ncon], w2_out.numpy()[:ncon], dists_out.numpy()[:ncon]
  return dist_out.numpy()[0], ncon_out.numpy()[0], pos_out.numpy()[0], pos_out.numpy()[1]


class GJKTest(parameterized.TestCase):
  """Tests for GJK/EPA."""

  @parameterized.parameters(4.49, 20.0)
  def test_single_mesh_witness_distance(self, tilt):
    """The direct CCD helper preserves clipped and fallback single-witness distances."""
    axis = 5.676
    angle = np.deg2rad(tilt)
    z = 0.010885 + 0.01 * (np.cos(angle) + np.sin(angle) * (abs(np.cos(axis)) + abs(np.sin(axis))))
    _, mjd, m, d = test_data.fixture(
      xml=f"""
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
          <body pos=".00213 .00364 {z}" axisangle="{np.cos(axis)} {np.sin(axis)} 0 {tilt}">
            <freejoint/>
            <geom/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    dist, ncon, w1, w2, dists = _geom_dist(m, d, 0, 1, multiccd=True, margin=0.001, return_all=True)
    self.assertEqual(mjd.ncon, 1)
    self.assertEqual(ncon, 1)
    # As in the driver regression, 1e-5 would hide the single-clipped-point error.
    np.testing.assert_allclose(dists + 0.001, mjd.contact.dist, atol=1e-7, rtol=0)
    np.testing.assert_allclose(0.5 * (w1 + w2), mjd.contact.pos, atol=1e-5, rtol=1e-5)
    if tilt == 4.49:
      self.assertGreater(abs(dists[0] - dist), 2e-6)
    else:
      self.assertEqual(dists[0], dist)

  def test_spheres_distance(self):
    """Test distance between two spheres."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="geom1" type="sphere" pos="-1.5 0 0" size="1"/>
          <geom name="geom2" type="sphere" pos="1.5 0 0" size="1"/>
        </worldbody>
       </mujoco>
       """
    )

    dist, _, x1, x2 = _geom_dist(m, d, 0, 1)
    self.assertEqual(1.0, dist)
    self.assertEqual(-0.5, x1[0])
    self.assertEqual(0.5, x2[0])

  def test_spheres_touching(self):
    """Test two touching spheres have zero distance."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="sphere" pos="-1 0 0" size="1"/>
          <geom type="sphere" pos="1 0 0" size="1"/>
        </worldbody>
       </mujoco>
       """
    )

    dist, _, _, _ = _geom_dist(m, d, 0, 1)
    self.assertEqual(0.0, dist)

  def test_box_mesh_distance(self):
    """Test distance between a mesh and box."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco model="MuJoCo Model">
        <asset>
          <mesh name="smallbox" scale="0.1 0.1 0.1"
                vertex="-1 -1 -1
                         1 -1 -1
                         1  1 -1
                         1  1  1
                         1 -1  1
                        -1  1 -1
                        -1  1  1
                        -1 -1  1"/>
         </asset>
         <worldbody>
           <geom pos="0 0 .90" type="box" size="0.5 0.5 0.1"/>
           <geom pos="0 0 1.2" type="mesh" mesh="smallbox"/>
          </worldbody>
       </mujoco>
       """
    )

    dist, _, _, _ = _geom_dist(m, d, 0, 1)
    self.assertAlmostEqual(0.1, dist)

  def test_sphere_sphere_contact(self):
    """Test penetration depth between two spheres."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="sphere" pos="-1 0 0" size="3"/>
          <geom type="sphere" pos=" 3 0 0" size="3"/>
        </worldbody>
      </mujoco>
      """
    )

    dist, _, _, _ = _geom_dist(m, d, 0, 1, 0)
    self.assertAlmostEqual(-2, dist)

  def test_box_box_contact(self):
    """Test penetration between two boxes."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="box" pos="-1 0 0" size="2.5 2.5 2.5"/>
          <geom type="box" pos="1.5 0 0" size="1 1 1"/>
        </worldbody>
      </mujoco>
      """
    )
    dist, _, x1, x2 = _geom_dist(m, d, 0, 1)
    diff = x1 - x2
    normal = diff / np.linalg.norm(diff)

    self.assertAlmostEqual(-1, dist)
    self.assertAlmostEqual(normal[0], 1)
    self.assertAlmostEqual(normal[1], 0)
    self.assertAlmostEqual(normal[2], 0)

  @parameterized.named_parameters(
    ("box_box", 'type="box" size=".3 .3 .3"', 'type="box" size=".05 .1 .05"', 0.0),
    ("mesh_mesh", 'type="mesh" mesh="cube"', 'type="mesh" mesh="cube"', 0.0),
    ("box_ellipsoid_offset", 'type="box" size=".2 .2 .2"', 'type="ellipsoid" size=".1 .15 .05"', 1e-7),
    ("box_ellipsoid_tiny_offset", 'type="box" size=".2 .2 .2"', 'type="ellipsoid" size=".1 .15 .05"', 1e-13),
  )
  def test_concentric_contact(self, geom1: str, geom2: str, offset: float):
    """Test penetration between two geoms with the same or almost the same center."""
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="cube" vertex="-.1 -.1 -.1  .1 -.1 -.1  -.1 .1 -.1  .1 .1 -.1
                                    -.1 -.1  .1  .1 -.1  .1  -.1 .1  .1  .1 .1  .1"/>
        </asset>
        <worldbody>
          <geom {geom1}/>
          <body pos="{offset} 0 0">
            <joint type="hinge" axis="0 0 1"/>
            <geom {geom2}/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    self.assertGreater(mjd.ncon, 0)
    dist, _, _, _ = _geom_dist(m, d, 0, 1)

    np.testing.assert_allclose(dist, mjd.contact.dist.min(), rtol=1e-5, atol=1e-5)

  def test_mesh_mesh_contact(self):
    """Test penetration between two meshes."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <mesh name="box" scale=".5 .5 .1"
              vertex="-1 -1 -1
                       1 -1 -1
                       1  1 -1
                       1  1  1
                       1 -1  1
                      -1  1 -1
                      -1  1  1
                      -1 -1  1"/>
        <mesh name="smallbox" scale=".1 .1 .1"
              vertex="-1 -1 -1
                       1 -1 -1
                       1  1 -1
                       1  1  1
                       1 -1  1
                      -1  1 -1
                      -1  1  1
                      -1 -1  1"/>
      </asset>

      <worldbody>
        <geom pos="0 0 .09" type="mesh" mesh="smallbox"/>
        <geom pos="0 0 -.1" type="mesh" mesh="box"/>
      </worldbody>
    </mujoco>
    """
    )
    dist, _, _, _ = _geom_dist(m, d, 0, 1)
    self.assertAlmostEqual(-0.01, dist)

  def test_mesh_mesh_contact2(self):
    """Test penetration between two meshes for degenerate geometries."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <mesh name="mesh" vertex="-0.0611590669 -0.13801524  -0.158372656
     0.0620514415  0.135089189 -0.159879193
    -0.105518319  -0.100999095 -0.188289702
    -0.107238553  -0.102976903  0.1569262
    -0.0851279497 -0.122304708  0.156887323
    -0.0590926372 -0.104567274 -0.242715642"/>
      </asset>
      <worldbody>
        <geom name="geom1" type="mesh" mesh="mesh" pos="-0.141666584 0 0"
              quat="0.5425650813 0.0029009761 0.0001424328 0.8400087479"/>
        <geom name="geom2" type="mesh" mesh="mesh" pos="0.141666584 0 0"
              quat="0.5425650813 0.0029009761 0.0001424328 0.8400087479"/>
      </worldbody>
    </mujoco>
    """
    )
    dist, ncon, _, _ = _geom_dist(m, d, 0, 1)
    self.assertEqual(1, ncon)
    self.assertAlmostEqual(-0.0031312597856874586, dist)

  def test_mesh_mesh_initial_guess(self):
    """Test penetration between two meshes whose first support point has the initial guess norm."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <mesh name="octahedron" vertex=".125 0 0  -.125 0 0  0 .25 0  0 -.25 0  0 0 .375  0 0 -.375"/>
      </asset>
      <worldbody>
        <geom type="mesh" mesh="octahedron"/>
        <geom type="mesh" mesh="octahedron" pos=".125 0 0"/>
      </worldbody>
    </mujoco>
    """
    )
    dist, _, _, _ = _geom_dist(m, d, 0, 1)
    self.assertAlmostEqual(-0.10714285714285714, dist, places=6)

  def test_cylinder_cylinder_contact(self):
    """Test penetration between two cylinder."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom pos="0 0 0" type="cylinder" size="1 .5"/>
          <geom pos="1.999 0 0" type="cylinder" size="1 .5"/>
        </worldbody>
      </mujoco>
    """
    )

    dist, _, _, _ = _geom_dist(m, d, 0, 1)
    self.assertAlmostEqual(-0.001, dist)

  def test_box_box_shallow_penetration(self):
    """Test box-box contact for shallow penetration from a settling scene."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <geom type="box" size="0.2 0.2 0.2" pos="0 0 0.19972974"/>
        <geom type="box" size="0.1 0.1 0.1" pos="0 0 0.49947918"/>
      </worldbody>
    </mujoco>
    """
    )
    dist, ncon, _, _ = _geom_dist(m, d, 0, 1, True)
    self.assertEqual(4, ncon)
    self.assertAlmostEqual(-0.00025054812, dist)

  @parameterized.named_parameters(
    # box-box: origin on a polytope3 boundary face, centered, and separated
    (
      "box_box_shallow",
      'type="box" size="0.2 0.2 0.2" pos="0 0 0.19972974"',
      'type="box" size="0.1 0.1 0.1" pos="-6.45435927e-10 -3.42421447e-09 0.499727875"',
      -1.86500572e-06,
    ),
    (
      "box_box_centered",
      'type="box" size="0.2 0.2 0.2" pos="0 0 0.19972974"',
      'type="box" size="0.1 0.1 0.1" pos="0 0 0.499717653"',
      -1.20872023e-05,
    ),
    (
      "box_box_separated",
      'type="box" size="0.2 0.2 0.2" pos="0 0 0.19972974"',
      'type="box" size="0.1 0.1 0.1" pos="0 0 0.49973074"',
      1e-06,
    ),
    # slab-plate: origin on a polytope3 boundary face, polytope4 symmetry face, and separated
    (
      "slab_plate_shallow",
      'type="mesh" mesh="slab" pos="0 0 0.19972974"',
      'type="mesh" mesh="plate" pos="-6.45435927e-10 -3.42421447e-09 0.221727878"',
      -1.86179266e-06,
    ),
    (
      "slab_plate_deep",
      'type="mesh" mesh="slab" pos="0 0 0.19972974"',
      'type="mesh" mesh="plate" pos="-1.28526196e-07 -9.86971926e-08 0.221469492"',
      -0.000260247928,
    ),
    (
      "slab_plate_separated",
      'type="mesh" mesh="slab" pos="0 0 0.19972974"',
      'type="mesh" mesh="plate" pos="0 0 0.22173074"',
      1e-06,
    ),
    # cube-cube: support points coplanar with existing faces produce collinear horizon edges
    (
      "cube_cube_401um",
      'type="mesh" mesh="cube"',
      'type="mesh" mesh="cube" pos="1.6925151e-09 -4.3465320e-09 0.19959889"',
      -4.0111298e-04,
    ),
    (
      "cube_cube_25um",
      'type="mesh" mesh="cube"',
      'type="mesh" mesh="cube" pos="1.6925151e-09 -4.3465320e-09 0.19997546"',
      -2.4542980e-05,
    ),
    (
      "cube_cube_4um",
      'type="mesh" mesh="cube"',
      'type="mesh" mesh="cube" pos="1.6925151e-09 -4.3465320e-09 0.19999649"',
      -3.5129802e-06,
    ),
    # deep overlap with parallel faces: origin lies on a face of the starting polytope
    ("box_mesh_concentric", 'type="box" size="0.05 0.1 0.05"', 'type="mesh" mesh="cube"', -0.15, 1e-6),
    ("mesh_mesh_offset", 'type="mesh" mesh="cube" pos="0.01 0 0"', 'type="mesh" mesh="cube"', -0.19, 1e-6),
    # plate-plate: origin on a polytope3 boundary face and on an interior polytope3 face
    (
      "plate_plate_shallow",
      'type="mesh" mesh="plate" pos="0 0 0.19972974"',
      'type="mesh" mesh="plate" pos="-6.45435927e-10 -3.42421447e-09 0.203727886"',
      -1.85410925e-06,
    ),
    (
      "plate_plate_settling",
      'type="mesh" mesh="plate" pos="-7.09409598e-09 -7.94307109e-09 0.0417047702"'
      ' quat="1 -6.70107241e-08 -5.41484781e-07 4.45444931e-10"',
      'type="mesh" mesh="plate" pos="6.73466957e-07 4.36415291e-07 0.0452997684"'
      ' quat="1 -0.000122971556 0.000191919724 4.92365402e-08"',
      -0.000481798305,
    ),
  )
  def test_aligned_faces(self, geom1: str, geom2: str, dist_mujoco: float, delta: float = 1e-7):
    """Test EPA distance for face-aligned geoms near symmetric poses."""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="slab" vertex="{_SLAB_VERTS}"/>
          <mesh name="plate" vertex="{_PLATE_VERTS}"/>
          <mesh name="cube" vertex="-0.1 -0.1 -0.1  -0.1 -0.1 0.1  -0.1 0.1 -0.1  -0.1 0.1 0.1
                                    0.1 -0.1 -0.1  0.1 -0.1 0.1  0.1 0.1 -0.1  0.1 0.1 0.1"/>
        </asset>
        <worldbody>
          <geom {geom1}/>
          <geom {geom2}/>
        </worldbody>
      </mujoco>
      """
    )
    dist, _, _, _ = _geom_dist(m, d, 0, 1)
    self.assertAlmostEqual(dist_mujoco, dist, delta=delta)

  @parameterized.named_parameters(
    # float32 states from a resting box stack where projection-based EPA hit a zero-area face
    (
      "box_stack_0",
      'type="box" size=".03 .03 .03"',
      'type="box" size=".03 .03 .03"',
      "-2.25831076e-10 -1.02480147e-09 0.2081604 1 4.26945013e-09 -1.72631165e-09 7.01229352e-10",
      "-2.01800451e-10 -1.32858624e-09 0.267952204 1 5.57692825e-09 7.12038872e-10 7.14299496e-13",
      -0.000208196225,
    ),
    (
      "box_stack_1",
      'type="box" size=".03 .03 .03"',
      'type="box" size=".03 .03 .03"',
      "1.57005236e-12 -8.7050249e-11 0.0295714885 1 1.37362999e-09 -3.78144668e-11 -2.04782163e-10",
      "-1.84593269e-12 -1.26631955e-10 0.0890075117 1 4.13070644e-09 1.09400844e-09 4.19990542e-10",
      -0.000563977033,
    ),
    (
      "box_stack_2",
      'type="box" size=".03 .03 .03"',
      'type="box" size=".03 .03 .03"',
      "4.2566302e-12 -7.95343721e-11 0.0295709651 1 1.03990283e-09 -1.39840483e-12 -3.69331288e-10",
      "4.08418542e-11 -1.16461105e-10 0.0890058279 1 1.2569118e-09 5.74169379e-10 6.20747509e-10",
      -0.000565137248,
    ),
    # bottom plate of a settling stack on a slab (step1592 has origin ~60 nm from a polytope4 face)
    (
      "slab_plate_step1591",
      'type="mesh" mesh="slab"',
      'type="mesh" mesh="plate"',
      "0 0 0.02 1 0 0 0",
      "3.88222654e-09 -1.31132314e-08 0.0417055264 1 -3.58717251e-08 4.17190726e-08 9.0391687e-08",
      -0.000294492627,
    ),
    (
      "slab_plate_step1592",
      'type="mesh" mesh="slab"',
      'type="mesh" mesh="plate"',
      "0 0 0.02 1 0 0 0",
      "3.54127727e-09 -1.33709159e-08 0.0417055823 1 -3.71346545e-08 3.55686609e-08 9.07106212e-08",
      -0.000294435809,
    ),
  )
  def test_aligned_faces_settling(self, geom1: str, geom2: str, qpos1: str, qpos2: str, dist_mujoco: float):
    """Test EPA distance for nearly aligned float32 poses from settling stacks."""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="slab" vertex="{_SLAB_VERTS}"/>
          <mesh name="plate" vertex="{_PLATE_VERTS}"/>
        </asset>
        <worldbody>
          <body>
            <freejoint/>
            <geom {geom1}/>
          </body>
          <body>
            <freejoint/>
            <geom {geom2}/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="{qpos1} {qpos2}"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )
    # compute float32 poses via kinematics and shift the origin to geom 0 as convex narrowphase does
    kinematics(m, d)
    xpos = d.geom_xpos.numpy()
    d.geom_xpos.assign(xpos - xpos[:, :1])
    dist, _, _, _ = _geom_dist(m, d, 0, 1)
    self.assertAlmostEqual(dist_mujoco, dist, delta=1e-7)

  @parameterized.parameters((False, 4), (True, 3))
  def test_polytope3_coplanar_support(self, flip_winding: bool, expected_status: int):
    """Reject a _polytope3 pole coplanar with, and outside, the starting triangle."""

    @wp.kernel(module="unique", enable_backward=False)
    def _kernel(
      flip: int,
      vert: wp.array[wp.vec3],
      vert_index: wp.array[int],
      face: wp.array[int],
      face_normal: wp.array[wp.vec3],
      face_dist: wp.array[float],
      status_out: wp.array[int],
    ):
      # touching box (top face z = 0) and sphere (bottom point at origin)
      geom1 = Geom()
      geom1.pos = wp.vec3(0.0, 0.0, -0.1)
      geom1.rot = wp.identity(n=3, dtype=float)
      geom1.size = wp.vec3(0.1, 0.1, 0.1)

      geom2 = Geom()
      geom2.pos = wp.vec3(0.0, 0.0, 0.1)
      geom2.rot = wp.identity(n=3, dtype=float)
      geom2.size = wp.vec3(0.1, 0.0, 0.0)

      # three corners of the z = 0 face; support along +z returns the fourth corner (0.1, 0.1, 0)
      b = wp.vec3(0.1, -0.1, 0.0)
      c = wp.vec3(-0.1, 0.1, 0.0)
      simplex = mat43()
      simplex[0] = wp.vec3(-0.1, -0.1, 0.0)
      simplex[1] = wp.where(flip != 0, c, b)
      simplex[2] = wp.where(flip != 0, b, c)

      pt = Polytope()
      pt.vert = vert
      pt.vert_index = vert_index
      pt.face = face
      pt.face_normal = face_normal
      pt.face_dist = face_dist

      pt = _polytope3(
        pt,
        0.0,
        simplex,
        simplex,
        mat43(),
        wp.vec4i(0, 1, 2, 0),
        wp.vec4i(0, 0, 0, 0),
        geom1,
        geom2,
        GeomType.BOX,
        GeomType.SPHERE,
        False,
      )
      status_out[0] = pt.status

    status_out = wp.full(1, -1, dtype=int)
    wp.launch(
      _kernel,
      dim=1,
      inputs=[
        int(flip_winding),
        wp.empty(10, dtype=wp.vec3),
        wp.empty(10, dtype=int),
        wp.empty(6, dtype=int),
        wp.empty(6, dtype=wp.vec3),
        wp.empty(6, dtype=float),
      ],
      outputs=[status_out],
    )
    self.assertEqual(int(status_out.numpy()[0]), expected_status)

  @parameterized.parameters(1e-6, 0.0, -1e-8)
  def test_epa_witness_coplanar_origin(self, z_off: float):
    """Select a coplanar neighbor containing the origin even when face_dist <= 0."""

    @wp.kernel(module="unique", enable_backward=False)
    def _kernel(
      vert: wp.array[wp.vec3],
      vert_index: wp.array[int],
      face: wp.array[int],
      face_normal: wp.array[wp.vec3],
      face_dist: wp.array[float],
      x1_out: wp.array[wp.vec3],
      x2_out: wp.array[wp.vec3],
      dist_out: wp.array[float],
    ):
      pt = Polytope()
      pt.vert = vert
      pt.vert_index = vert_index
      pt.face = face
      pt.face_normal = face_normal
      pt.face_dist = face_dist
      pt.center = wp.vec3(0.0, 0.0, -0.5)
      # face 0: sliver on z = z_off missing origin; face 1: back-facing; face 2: contains origin
      _attach_face(pt, 0, 0, 1, 2)
      _attach_face(pt, 1, 3, 4, 5)
      _attach_face(pt, 2, 6, 7, 8)
      pt.nface = 3
      x1, x2, dist = _epa_witness(pt, Geom(), Geom(), GeomType.BOX, GeomType.BOX, 0, False)
      x1_out[0] = x1
      x2_out[0] = x2
      dist_out[0] = dist

    verts = np.array(
      [
        [-0.5, 0.5, z_off], [0.5, 0.0, 0.0],
        [0.5, 0.5, z_off], [-0.5, 0.0, 0.0],
        [0.0, 0.0001, z_off], [0.0, -0.5, 0.0],
        [-0.5, -0.5, -1.0], [0.5, 0.5, 0.0],
        [0.5, -0.5, -1.0], [-0.5, 0.5, 0.0],
        [0.0, 0.5, -1.0], [0.0, -0.5, 0.0],
        [-0.5, -0.5, z_off], [0.5, 0.5, 0.0],
        [0.5, -0.5, z_off], [-0.5, 0.5, 0.0],
        [0.0, 0.5, z_off], [0.0, -0.5, 0.0],
      ],
      dtype=np.float32,
    )  # fmt: skip
    x1_out = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    x2_out = wp.full(1, wp.vec3(wp.inf), dtype=wp.vec3)
    dist_out = wp.full(1, wp.inf, dtype=float)
    wp.launch(
      _kernel,
      dim=1,
      inputs=[
        wp.array(verts, dtype=wp.vec3),
        wp.zeros(18, dtype=int),
        wp.empty(3, dtype=int),
        wp.empty(3, dtype=wp.vec3),
        wp.empty(3, dtype=float),
      ],
      outputs=[x1_out, x2_out, dist_out],
    )
    self.assertAlmostEqual(float(dist_out.numpy()[0]), -z_off, delta=1e-7)
    np.testing.assert_allclose(x1_out.numpy()[0], [0.0, 0.0, z_off], atol=1e-6)
    np.testing.assert_allclose(x2_out.numpy()[0], [0.0, 0.0, 0.0], atol=1e-6)

  @parameterized.named_parameters(
    (
      "sphere_ellipsoid_deep",
      'ccd_iterations="100"',
      'type="sphere" size=".25"',
      'type="ellipsoid" size=".24 .26 .25" mass="1"',
      "0 0 0.125 1 0 0 0",
      1e-5,
      0.05,
    ),
    (
      "ellipsoid_ellipsoid_reversed",
      'ccd_iterations="35" ccd_tolerance="1e-6"',
      'type="ellipsoid" size=".01 .008 .003"',
      'type="ellipsoid" size=".007 .009 .003" mass="1"',
      ".003598744 -.0047859713 .005595058 1 0 0 0",
      1e-6,
      0.5,
    ),
    (
      "ellipsoid_ellipsoid_face_capacity",
      'ccd_iterations="128" ccd_tolerance="1e-10"',
      'type="ellipsoid" size="1.1 1.0 1.5"',
      'type="ellipsoid" size="1.0 1.25 0.9" mass="1"',
      "-0.6382174491882324 -0.044527266174554825 0.5151286721229553 "
      "0.7741048336029053 -0.18213529884815216 -0.55321204662323 -0.24808229506015778",
      1e-4,
      0.5,
    ),
  )
  def test_epa_face_local_stopping(
    self,
    option_attrs: str,
    geom1: str,
    geom2: str,
    qpos: str,
    dist_tol: float,
    angle_tol_deg: float,
  ):
    """EPA stops on the closest face's own support bound and falls back to the best valid face."""
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option {option_attrs}/>
        <worldbody>
          <geom {geom1}/>
          <body>
            <freejoint/>
            <geom {geom2}/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="{qpos}"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )
    kinematics(m, d)
    xpos = d.geom_xpos.numpy()
    d.geom_xpos.assign(xpos - xpos[:, :1])
    dist, ncon, x1, x2 = _geom_dist(m, d, 0, 1)
    self.assertEqual(ncon, 1)
    self.assertEqual(mjd.ncon, 1)
    c = mjd.contact[0]
    self.assertAlmostEqual(float(dist), float(c.dist), delta=dist_tol)
    normal = x1 - x2
    normal = normal / np.linalg.norm(normal)
    angle_deg = float(np.degrees(np.arccos(np.clip(np.dot(normal, c.frame[:3]), -1.0, 1.0))))
    self.assertLess(angle_deg, angle_tol_deg)

  def test_epa_near_flush_stacked_boxes(self):
    """Near-flush stacked boxes keep multi-contact and avoid tilted normals."""
    _, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="box" size=".2 .135 .1"/>
          </body>
          <body>
            <freejoint/>
            <geom type="box" size=".2 .135 .1"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0.007658540271222591 -0.017039749771356583 0.8500000238418579
                     0.3393418788909912 3.483554610284045e-05 2.190248414990492e-05 0.9406630992889404
                     0.007631267886608839 -0.01709045097231865 1.049989104270935
                     0.33934634923934937 -3.1749095796840265e-05 4.923829692415893e-06 0.9406614899635315"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )
    kinematics(m, d)
    xpos = d.geom_xpos.numpy()
    d.geom_xpos.assign(xpos - xpos[:, :1])
    dist, ncon, w1, w2, _ = _geom_dist(m, d, 0, 1, multiccd=True, return_all=True)
    self.assertGreater(mjd.ncon, 1)
    self.assertEqual(ncon, mjd.ncon)
    self.assertAlmostEqual(float(dist), float(mjd.contact.dist.min()), delta=1e-6)
    normals = w1 - w2
    normals = normals / np.linalg.norm(normals, axis=-1, keepdims=True)
    ref_normal = mjd.contact[0].frame[:3]
    tilts = np.degrees(np.arccos(np.clip(normals @ ref_normal, -1.0, 1.0)))
    self.assertLess(float(tilts.max()), 0.5)

  @parameterized.named_parameters(
    ("separated_interior", 1e-3, 0.18, -1, 0.0),
    ("separated_boundary", 1e-3, 0.2, -1, 0.0),
    ("grazing_exact", 1e-8, 0.2, 0, 1e-8),
  )
  def test_epa_negative_upper_stops_without_overflow(
    self, sep: float, top_offset: float, expected_idx: int, expected_dist: float
  ):
    """EPA stops immediately when upper < 0 while preserving grazing exact-touch contacts."""

    @wp.kernel(module="unique", enable_backward=False)
    def _kernel(
      sep: float,
      top_offset: float,
      vert: wp.array[wp.vec3],
      vert_index: wp.array[int],
      face: wp.array[int],
      face_normal: wp.array[wp.vec3],
      face_dist: wp.array[float],
      horizon: wp.array[int],
      overflow_out: wp.array[int],
      used_faces_out: wp.array[int],
      idx_out: wp.array[int],
      dist_out: wp.array[float],
    ):
      geom1 = Geom()
      geom1.pos = wp.vec3(0.0, 0.0, -0.1 - sep)
      geom1.rot = wp.identity(n=3, dtype=float)
      geom1.size = wp.vec3(0.1, 0.0, 0.0)

      geom2 = Geom()
      geom2.pos = wp.vec3(0.0, 0.0, 0.1)
      geom2.rot = wp.identity(n=3, dtype=float)
      geom2.size = wp.vec3(0.1, 0.0, 0.0)

      c = wp.vec3(0.0, 0.0, -0.2 - sep)
      v0 = c + wp.vec3(0.0, 0.0, -0.15)
      v1 = c + wp.vec3(0.08, 0.0, top_offset)
      v2 = c + wp.vec3(-0.04, 0.07, top_offset)
      v3 = c + wp.vec3(-0.04, -0.07, top_offset)

      vert[0] = v0
      vert[1] = wp.vec3(0.0)
      vert[2] = v1
      vert[3] = wp.vec3(0.0)
      vert[4] = v2
      vert[5] = wp.vec3(0.0)
      vert[6] = v3
      vert[7] = wp.vec3(0.0)

      pt = Polytope()
      pt.vert = vert
      pt.vert_index = vert_index
      pt.face = face
      pt.face_normal = face_normal
      pt.face_dist = face_dist
      pt.horizon = horizon
      pt.nvert = 4
      pt.nhorizon = 0
      pt.center = (v0 + v1 + v2 + v3) * 0.25

      _attach_face(pt, 0, 1, 2, 3)
      _attach_face(pt, 1, 0, 2, 1)
      _attach_face(pt, 2, 0, 3, 2)
      _attach_face(pt, 3, 0, 1, 3)
      pt.nface = 4

      dist, _x1, _x2, idx = _epa(
        1e-6,
        100,
        pt,
        geom1,
        geom2,
        GeomType.SPHERE,
        GeomType.SPHERE,
        False,
        False,
        False,
        0,
        overflow_out,
      )
      used = int(0)
      for i in range(face.shape[0]):
        if face[i] != 0 or face_dist[i] != 0.0:
          used += 1
      used_faces_out[0] = used
      idx_out[0] = idx
      dist_out[0] = dist

    overflow = wp.zeros(1, dtype=int)
    used_faces = wp.zeros(1, dtype=int)
    idx_out = wp.zeros(1, dtype=int)
    dist_out = wp.zeros(1, dtype=float)
    wp.launch(
      _kernel,
      dim=1,
      inputs=[
        sep,
        top_offset,
        wp.zeros(400, dtype=wp.vec3),
        wp.zeros(400, dtype=int),
        wp.zeros(600, dtype=int),
        wp.zeros(600, dtype=wp.vec3),
        wp.zeros(600, dtype=float),
        wp.zeros(6, dtype=int),
        overflow,
      ],
      outputs=[used_faces, idx_out, dist_out],
    )
    self.assertEqual(int(overflow.numpy()[0]), 0)
    self.assertEqual(int(used_faces.numpy()[0]), 4)
    self.assertEqual(int(idx_out.numpy()[0]), expected_idx)
    if expected_idx >= 0:
      self.assertGreater(float(dist_out.numpy()[0]), 0.0)
      self.assertAlmostEqual(float(dist_out.numpy()[0]), expected_dist, delta=2e-8)
    else:
      self.assertEqual(float(dist_out.numpy()[0]), 0.0)

  @parameterized.named_parameters(
    ("initial_face", 2),
    ("neighbor_faces", 4),
  )
  def test_epa_horizon_overflow_returns_no_contact(self, horizon_size: int):
    """Horizon overflow in either face-edge loop returns no contact instead of best_idx."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option ccd_iterations="100" ccd_tolerance="1e-6"/>
        <worldbody>
          <geom type="sphere" size=".25"/>
          <body>
            <freejoint/>
            <geom type="ellipsoid" size=".24 .26 .25" mass="1"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0 0 0.125 1 0 0 0"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )
    kinematics(m, d)
    xpos = d.geom_xpos.numpy()
    d.geom_xpos.assign(xpos - xpos[:, :1])
    overflow = wp.zeros(1, dtype=int)
    _, ncon, _, _ = _geom_dist(m, d, 0, 1, horizon_size=horizon_size, overflow_out=overflow)
    self.assertTrue(bool(int(overflow.numpy()[0]) & int(OverflowType.EPA_HORIZON)))
    self.assertEqual(ncon, 0)

  def test_box_edge(self):
    """Test box edge."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <geom pos="0 0 2" type="box" name="box2" size="1 1 1"/>
        <geom pos="0 0 4.4" euler="0 90 40" type="box" name="box3" size="1 1 1"/>
      </worldbody>
    </mujoco>"""
    )
    _, ncon, _, _ = _geom_dist(m, d, 0, 1, multiccd=True)
    self.assertEqual(ncon, 2)

  def test_box_box_ccd(self):
    """Test box box."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
           <geom name="geom1" type="box" pos="0 0 1.9" size="1 1 1"/>
           <geom name="geom2" type="box" pos="0 0 0" size="10 10 1"/>
         </worldbody>
       </mujoco>
       """
    )
    _, ncon, _, _ = _geom_dist(m, d, 0, 1, multiccd=True)
    self.assertEqual(ncon, 4)

  @parameterized.named_parameters(
    ("vertical", 1.9, "", 4),
    ("horizontal", 1.4, ' euler="90 0 0"', 2),
  )
  def test_cylinder_box_ccd(self, pos_z: float, euler: str, expected_ncon: int):
    """Test cylinder-box multiccd."""
    _, _, m, d = test_data.fixture(
      xml=f"""
       <mujoco>
         <worldbody>
           <geom name="geom1" type="box" pos="0 0 0" size="10 10 1"/>
           <geom name="geom2" type="cylinder" pos="0 0 {pos_z}"{euler} size="0.5 1"/>
         </worldbody>
       </mujoco>
       """
    )
    _, ncon, _, _ = _geom_dist(m, d, 0, 1, multiccd=True)
    self.assertEqual(ncon, expected_ncon)

  @parameterized.named_parameters(
    ("shallow", 1.4, ' euler="90 0 0"', "0.5 0.5", False, 2, -0.1),
    ("epa_fallback", 0.9, ' euler="90 0 0"', "0.5 0.5", False, 2, -0.6),
    ("reversed", 1.4, ' euler="90 0 0"', "0.5 0.5", True, 2, -0.1),
    ("clipped", 1.4, ' euler="90 0 0"', "0.5 2.0", False, 2, -0.1),
    ("tilted", 1.4, ' euler="70 0 0"', "0.5 0.5", False, 1, None),
  )
  def test_capsule_mesh_ccd(
    self,
    pos_z: float,
    euler: str,
    cap_size: str,
    reverse: bool,
    expected_ncon: int,
    expected_dist: float | None,
  ):
    """Test capsule-mesh multiccd."""
    geom_mesh = '<geom name="mesh" type="mesh" mesh="cube"/>'
    geom_cap = f'<geom name="cap" type="capsule" pos="0 0 {pos_z}"{euler} size="{cap_size}"/>'
    geoms = f"{geom_cap}\n           {geom_mesh}" if reverse else f"{geom_mesh}\n           {geom_cap}"
    _, _, m, d = test_data.fixture(
      xml=f"""
       <mujoco>
         <asset>
           <mesh name="cube"
             vertex="-1 -1 -1  1 -1 -1  1 1 -1  -1 1 -1
                     -1 -1  1  1 -1  1  1 1  1  -1 1  1"/>
         </asset>
         <worldbody>
           {geoms}
         </worldbody>
       </mujoco>
       """
    )
    dist, ncon, _, _ = _geom_dist(m, d, 0, 1, multiccd=True)
    self.assertEqual(ncon, expected_ncon)
    if expected_dist is not None:
      self.assertAlmostEqual(dist, expected_dist, places=5)

  def test_capsule_mesh_ccd_edge(self):
    """Test capsule edge alignment, deep EPA multiccd, ridge selection, and margin."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="boxmesh"
            vertex="-1 -0.1 -0.1  1 -0.1 -0.1  1  0.1 -0.1 -1  0.1 -0.1
                    -1 -0.1  0.1  1 -0.1  0.1  1  0.1  0.1 -1  0.1  0.1"/>
          <mesh name="ridge"
            vertex="-1 -1 -0.1  1 -1 -0.1  1  1 -0.1 -1  1 -0.1
                    -1 -1  0.0  1 -1  0.0  1  1  0.0 -1  1  0.0
                    -1  0  0.035 1  0  0.035"/>
        </asset>
        <worldbody>
          <geom name="floor" type="mesh" mesh="boxmesh"/>
          <geom name="ridge" type="mesh" mesh="ridge"/>
          <geom name="cap_edge" type="capsule" pos="0 0.12 0.145" zaxis="1 0 0" size="0.05 0.2"/>
          <geom name="cap_deep" type="capsule" pos="0 0 0.10" zaxis="1 0 0" size="0.05 0.2"/>
          <geom name="cap_margin" type="capsule" pos="0 0 0.185" zaxis="1 0 0" size="0.05 0.2"/>
          <geom name="cap_ridge_pos" type="capsule" pos="0 0 0.08" zaxis="0 1 -0.02" size="0.05 0.2"/>
          <geom name="cap_ridge_neg" type="capsule" pos="0 0 0.08" zaxis="0 1 0.02" size="0.05 0.2"/>
        </worldbody>
      </mujoco>
      """
    )

    # capsule overhanging box edge at ~24 deg: _aligned_face_edge must reject
    # both top and side faces and keep the true edge contact
    dist, ncon, w1, w2, _ = _geom_dist(m, d, 0, 2, multiccd=True, return_all=True)
    expected_norm = np.sqrt(0.02**2 + 0.045**2)
    self.assertEqual(ncon, 1)
    self.assertAlmostEqual(dist, expected_norm - 0.05, places=4)
    normal = w1[0] - w2[0]
    normal /= np.linalg.norm(normal)
    np.testing.assert_allclose(normal, [0.0, 0.02 / expected_norm, 0.045 / expected_norm], atol=1e-3)

    # capsule centerline penetrating top face (EPA path): _capsule_edge must
    # center both contacts on the capsule axis with zero lateral offset (both geom orders)
    for g1, g2, sign in ((0, 3, 1.0), (3, 0, -1.0)):
      _, ncon, w1, w2, dists = _geom_dist(m, d, g1, g2, multiccd=True, return_all=True)
      self.assertEqual(ncon, 2)
      np.testing.assert_allclose(dists, -0.05, atol=1e-4)
      pos = 0.5 * (w1 + w2)
      np.testing.assert_allclose(pos[:, 0], [-0.2, 0.2], atol=1e-4)
      np.testing.assert_allclose(pos[:, 1], 0.0, atol=1e-4)
      np.testing.assert_allclose(pos[:, 2], 0.075, atol=1e-4)
      normal = w1 - w2
      normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
      np.testing.assert_allclose(normal, [[0.0, 0.0, sign], [0.0, 0.0, sign]], atol=1e-4)

    # capsule margin inflation in multicontact (shallow and deep penetration)
    for gid, expected_dist, expected_z in ((4, -0.015, 0.1175), (3, -0.10, 0.075)):
      _, ncon, w1, w2, dists = _geom_dist(m, d, 0, gid, multiccd=True, margin=0.05, return_all=True)
      self.assertEqual(ncon, 2)
      np.testing.assert_allclose(dists, expected_dist, atol=1e-4)
      pos = 0.5 * (w1 + w2)
      np.testing.assert_allclose(pos[:, 0], [-0.2, 0.2], atol=1e-4)
      np.testing.assert_allclose(pos[:, 1], 0.0, atol=1e-4)
      np.testing.assert_allclose(pos[:, 2], expected_z, atol=1e-4)

    # shallow ridge (~2 deg faces): both faces pass FACE_TOL, so _aligned_face_edge
    # must select the better-aligned face for each offset sign
    ridge_ny = 0.035 / np.sqrt(1.0 + 0.035**2)
    for gid, sign in ((5, 1.0), (6, -1.0)):
      _, ncon, w1, w2, _ = _geom_dist(m, d, 1, gid, multiccd=True, return_all=True)
      self.assertEqual(ncon, 2)
      normal = w1 - w2
      normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
      np.testing.assert_allclose(normal[:, 1], sign * ridge_ny, atol=1e-3)

  def test_capsule_cylinder_ccd(self):
    """Test capsule-cylinder multiccd."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
           <geom name="cyl" type="cylinder" size="2 1"/>
           <geom name="cap" type="capsule" pos="0 0 1.4" euler="90 0 0" size="0.5 0.5"/>
         </worldbody>
       </mujoco>
       """
    )
    dist, ncon, _, _ = _geom_dist(m, d, 0, 1, multiccd=True)
    self.assertEqual(ncon, 2)
    self.assertAlmostEqual(dist, -0.1, places=5)

  def test_mesh_mesh_ccd(self):
    """Test mesh-mesh multiccd."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <asset>
           <mesh name="smallbox"
                 vertex="-1 -1 -1 1 -1 -1 1 1 -1 1 1 1 1 -1 1 -1 1 -1 -1 1 1 -1 -1 1"/>
         </asset>
         <worldbody>
           <geom pos="0 0 2" type="mesh" name="box1" mesh="smallbox"/>
          <geom pos="0 1 3.99" euler="0 0 40" type="mesh" name="box2" mesh="smallbox"/>
         </worldbody>
       </mujoco>
       """
    )

    _, ncon, _, _ = _geom_dist(m, d, 0, 1, multiccd=True)
    self.assertEqual(ncon, 4)

  def test_box_box_ccd2(self):
    """Test box-box multiccd 2."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
           <geom size="1 1 1" pos="0 0 2" type="box"/>
          <geom size="1 1 1" pos="0 1 3.99" euler="0 0 40" type="box"/>
         </worldbody>
       </mujoco>
       """
    )

    _, ncon, _, _ = _geom_dist(m, d, 0, 1, multiccd=True)
    self.assertEqual(ncon, 4)

  def test_box_box_early(self):
    """Test box-box with EPA early termination (first iteration) with upper < lower bound."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
          <geom size=".025 .025 .025" type="box"/>
          <geom size=".025 .025 .025" type="box"/>
         </worldbody>
       </mujoco>
       """
    )

    pos1 = wp.vec3(0.07524700462818145752, -0.13524700701236724854, 0.12491077929735183716)
    rot1 = wp.mat33(
      1.00000000000000000000,
      0.00000000006837434091,
      0.00000000080494955146,
      -0.00000000006837435479,
      1.00000000000000000000,
      0.00000002552030764491,
      -0.00000000080494955146,
      -0.00000002552030764491,
      1.00000000000000000000,
    )

    pos2 = wp.vec3(0.07524700462818145752, -0.13524700701236724854, 0.17094630002975463867)
    rot2 = wp.mat33(
      1.00000000000000000000,
      0.00000000006837435479,
      -0.00000000018000903546,
      -0.00000000006837434091,
      1.00000000000000000000,
      0.00000004174798817758,
      0.00000000018000903546,
      -0.00000004174798817758,
      1.00000000000000000000,
    )

    dist, _, _, _ = _geom_dist(m, d, 0, 1, multiccd=False, pos1=pos1, mat1=rot1, pos2=pos2, mat2=rot2)
    self.assertAlmostEqual(dist, -0.00396448, 6)  # -0.0039644796979132323 actual depth

  def test_box_box_early2(self):
    """Test box-box with EPA early termination (first iteration) with upper < lower bound."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
          <geom size=".025 .025 .025" type="box"/>
          <geom size=".025 .025 .025" type="box"/>
         </worldbody>
       </mujoco>
       """
    )

    pos1 = wp.vec3(0.07122065126895904541, -0.19126638770103454590, 0.29129269719123840332)
    rot1 = wp.mat33(
      0.99999558925628662109,
      0.00258362153545022011,
      0.00148368685040622950,
      -0.00258197076618671417,
      0.99999606609344482422,
      -0.00111339206341654062,
      -0.00148655765224248171,
      0.00110955617856234312,
      0.99999833106994628906,
    )

    pos2 = wp.vec3(0.07183132320642471313, -0.13260576128959655762, 0.30987158417701721191)
    rot2 = wp.mat33(
      0.99827724695205688477,
      0.02493947930634021759,
      0.05311207473278045654,
      0.00605074502527713776,
      0.85659545660018920898,
      -0.51595354080200195312,
      -0.05836316198110580444,
      0.51538598537445068359,
      0.85496860742568969727,
    )

    dist, _, _, _ = _geom_dist(m, d, 0, 1, multiccd=False, pos1=pos1, mat1=rot1, pos2=pos2, mat2=rot2)
    self.assertAlmostEqual(dist, -2.515156e-06)  # -2.515764037690309e-06 actual depth

  def test_sphere_mesh_margin(self):
    """Test sphere-mesh margin."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <asset>
           <mesh name="box" scale=".2 .2 .2"
                 vertex="-1 -1 -1 1 -1 -1 1 1 -1 1 1 1 1 -1 1 -1 1 -1 -1 1 1 -1 -1 1"/>
         </asset>
         <worldbody>
           <geom type="sphere" pos="0 0 .349" size=".1"/>
           <geom type="mesh" mesh="box"/>
         </worldbody>
       </mujoco>
       """
    )

    dist, _, _, _ = _geom_dist(m, d, 0, 1, multiccd=False, margin=0.05)
    self.assertAlmostEqual(dist, -0.001)

  def test_cylinder_box(self):
    """Test cylinder box collision."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
           <geom type="box" size="1 1 0.1"/>
           <geom type="cylinder" size=".1 .2 .3"/>
         </worldbody>
       </mujoco>
       """,
      overrides=["opt.ccd_iterations=50"],
    )

    pos = wp.vec3(0.00015228791744448245, -0.00074981129728257656, 0.29839199781417846680)
    rot = wp.mat33(
      0.99996972084045410156,
      0.00776371126994490623,
      -0.00043433305108919740,
      -0.00776385562494397163,
      0.99996984004974365234,
      -0.00033095158869400620,
      0.00043175052269361913,
      0.00033431366318836808,
      0.99999988079071044922,
    )

    dist, _, _, _ = _geom_dist(m, d, 0, 1, pos2=pos, mat2=rot)
    self.assertAlmostEqual(dist, -0.0016624178339902445)

  def test_cylinder_box_side_witness(self):
    """Test cylinder side resting on a box face: EPA ends on coplanar faces that tie for closest."""
    # cylinder at the origin as in the collision driver, which shifts geom1 there
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
           <geom type="cylinder" size=".05 .12"/>
           <geom type="box" size=".5 .5 .5" pos="-0.5415780544281006 -0.02145402319729328 0.49598589539527893"/>
         </worldbody>
       </mujoco>
       """
    )

    dist, _, x1, x2 = _geom_dist(m, d, 0, 1)
    self.assertLess(dist, 0.0)

    # witnesses must lie where the cylinder side overlaps the box face: z in [-0.004, 0.12]
    for x in (x1, x2):
      self.assertBetween(x[2], 0.49598589539527893 - 0.5 - 1e-4, 0.12 + 1e-4)

  def test_cylinder_capsule(self):
    """Test cylinder and a capsule with CCD fallback."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="cylinder" size="2 4" pos="0 0 0"/>
          <geom type="capsule" size="1 1" pos="0 0 5"/>
        </worldbody>
      </mujoco>
      """
    )
    dist, _, _, _ = _geom_dist(m, d, 0, 1)
    self.assertAlmostEqual(-1.0, dist, places=6)

  def test_box_box_float(self):
    """Test box-box under float32."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
          <geom size=".025 .025 .025" type="box"/>
          <geom size=".025 .025 .025" type="box"/>
         </worldbody>
       </mujoco>
       """
    )

    pos1 = wp.vec3(-0.17624500393867492676, -0.12375499308109283447, 0.12499777972698211670)
    rot1 = wp.mat33(
      1.00000000000000000000,
      -0.00000000184385418045,
      -0.00000025833372774287,
      0.00000000184391857339,
      1.00000000000000000000,
      0.00000024928382913458,
      0.00000025833372774287,
      -0.00000024928382913458,
      1.0000000000000000000,
    )

    pos2 = wp.vec3(-0.17624500393867492676, -0.12375499308109283447, 0.17499557137489318848)
    rot2 = wp.mat33(
      1.00000000000000000000,
      -0.00000000184292525685,
      0.00000012980596864054,
      0.00000000184294413064,
      1.00000000000000000000,
      -0.00000014602545661546,
      -0.00000012980596864054,
      0.00000014602545661546,
      1.00000000000000000000,
    )

    dist, ncon, _, _ = _geom_dist(m, d, 0, 1, multiccd=False, pos1=pos1, mat1=rot1, pos2=pos2, mat2=rot2)
    self.assertEqual(ncon, 1)
    self.assertLess(dist, 0.0001)  # real depth is ~ 2E-6

  def test_box_box_horizon(self):
    """Test box-box with EPA horizon with 13 edges."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
          <geom size=".025 .025 .025" type="box"/>
          <geom size=".025 .025 .025" type="box"/>
         </worldbody>
       </mujoco>
       """
    )

    pos1 = wp.vec3(0.065118454396725, -0.125125020742416, 0.124963559210300)
    rot1 = wp.mat33(
      0.996357858181000,
      0.085266821086407,
      -0.000942531623878,
      -0.085266284644604,
      0.996358215808868,
      0.000591202871874,
      0.000989508931525,
      -0.000508683384396,
      0.999999582767487,
    )

    pos2 = wp.vec3(0.065104484558105, -0.124979749321938, 0.174992129206657)
    rot2 = wp.mat33(
      0.996556758880615,
      -0.082913912832737,
      -0.000453041866422,
      0.082915119826794,
      0.996536433696747,
      0.006357696373016,
      -0.000075668765930,
      -0.006373368669301,
      0.999979794025421,
    )

    dist, _, _, _ = _geom_dist(m, d, 0, 1, multiccd=False, pos1=pos1, mat1=rot1, pos2=pos2, mat2=rot2)
    self.assertAlmostEqual(dist, -0.00011578822, 6)  # dist = -0.00011579410621457821 - MJC 64 bit precision

    # same configuration with an undersized horizon buffer sets the overflow bit
    overflow = wp.zeros(1, dtype=int)
    _geom_dist(
      m,
      d,
      0,
      1,
      multiccd=False,
      pos1=pos1,
      mat1=rot1,
      pos2=pos2,
      mat2=rot2,
      horizon_size=5,
      warn_overflow=False,
      overflow_out=overflow,
    )
    self.assertTrue(overflow.numpy()[0] & OverflowType.EPA_HORIZON)

  def test_box_box_rotation(self):
    """Test box-box with slight rotation which should give 4 contacts."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
          <geom size=".025 .025 .025" type="box"/>
          <geom size=".025 .025 .025" type="box"/>
         </worldbody>
       </mujoco>
       """
    )

    pos1 = wp.vec3(
      0.015344001352787,
      -0.195344015955925,
      0.174637570977211,
    )
    rot1 = wp.mat33(
      1.000000000000000,
      0.000000000029901,
      0.000004057303613,
      -0.000000000062404,
      1.000000000000000,
      0.000008010840247,
      -0.000004057303613,
      -0.000008010840247,
      1.000000000000000,
    )

    pos2 = wp.vec3(
      0.015344001352787,
      -0.195344015955925,
      0.224056228995323,
    )
    rot2 = wp.mat33(
      1.000000000000000,
      0.000000000029692,
      -0.000003355821491,
      -0.000000000057016,
      1.000000000000000,
      -0.000008142159459,
      0.000003355821491,
      0.000008142159459,
      1.000000000000000,
    )

    _, ncon, _, _ = _geom_dist(m, d, 0, 1, multiccd=True, pos1=pos1, mat1=rot1, pos2=pos2, mat2=rot2)
    self.assertEqual(ncon, 4)

  def test_box_box_diagonal(self):
    """Test box-box where multiccd has a diagonal edge as a face."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
          <geom size="0.50 0.50 0.10" type="box"/>
          <geom size=".025 .025 .025" type="box"/>
         </worldbody>
       </mujoco>
       """
    )

    pos2 = wp.vec3(
      0.135535001754761,
      -0.195535004138947,
      0.124984227120876,
    )
    rot2 = wp.mat33(
      1.000000000000000,
      0.000000000048563,
      -0.000000135524601,
      -0.000000000048577,
      1.000000000000000,
      -0.000000103374248,
      0.000000135524601,
      0.000000103374248,
      1.000000000000000,
    )

    dist, ncon, _, _ = _geom_dist(m, d, 0, 1, multiccd=True, pos2=pos2, mat2=rot2)
    self.assertAlmostEqual(dist, -1.5778851595232846e-05)
    self.assertEqual(ncon, 4)

  def test_box_box_max(self):
    """Box-box collision needing 16 iterations of EPA."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
           <geom name="geom1" type="box" size=".018 .018 .01"/>
           <geom name="geom2" type="box" size=".020 .020 .04"/>
         </worldbody>
       </mujoco>
       """
    )

    rot1 = wp.mat33(
      0.8378595710,
      0.3184406757,
      -0.4433811009,
      0.5328434706,
      -0.3006005287,
      0.7910227776,
      0.1186132580,
      -0.8990187645,
      -0.4215400815,
    )

    pos1 = wp.vec3(
      6.0405082703,
      21.4734001160,
      0.036854844,
    )

    rot2 = wp.mat33(
      -0.6420212388,
      -0.0727036372,
      -0.7632319927,
      0.3801730871,
      -0.8946756721,
      -0.2345722020,
      -0.6657907367,
      -0.4407605529,
      0.6020406485,
    )

    pos2 = wp.vec3(
      6.0641078949,
      21.4842395782,
      0.0212156791,
    )

    dist, _, _, _ = _geom_dist(m, d, 0, 1, multiccd=True, pos1=pos1, mat1=rot1, pos2=pos2, mat2=rot2)
    self.assertAlmostEqual(dist, -0.03636224)

  def test_box_box_max2(self):
    """Box-box collision that triggers GJK to converge very slowly."""
    _, _, m, d = test_data.fixture(
      xml="""
       <mujoco>
         <worldbody>
           <geom name="geom1" type="box" size=".5 .5 .1"/>
           <geom name="geom2" type="box" size=".025 .025 .025"/>
         </worldbody>
       </mujoco>
       """
    )

    rot2 = wp.mat33(
      0.9999999404,
      0.0004342802,
      -0.0001755831,
      -0.0004346797,
      0.9999973178,
      -0.0022819033,
      0.0001745916,
      0.0022819792,
      0.9999974370,
    )

    pos2 = wp.vec3(
      0.0885666460,
      0.0911745951,
      0.1250119805,
    )

    dist, _, _, _ = _geom_dist(m, d, 0, 1, multiccd=True, pos2=pos2, mat2=rot2)
    self.assertAlmostEqual(dist, -4.9374998e-05)  # dist = -4.936969499999555e-05 - MJC 64 bit precision

  def test_box_edge_flipped(self):
    """Test flipped box edge contact points."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="geom1" pos="1.10164554 -0.11389316 0.74"
                quat="-0.348312918 0 0 0.937378318" type="box" size="0.65 0.48 0.04"/>
          <geom name="geom2" type="box" size="0.1 1.2 1.4" pos="1.4 0 1.425"/>
        </worldbody>
      </mujoco>
      """
    )
    _, ncon, x1, x2 = _geom_dist(m, d, 0, 1, multiccd=True)
    self.assertEqual(ncon, 2)
    np.testing.assert_allclose(x1, np.array([1.907368, -0.052973, 0.700000]), atol=1e-4)
    np.testing.assert_allclose(x2, np.array([1.300000, -0.052973, 0.700000]), atol=1e-4)

  def test_tilted_box_box_multiccd(self):
    """Test witness points for tilted box-box face contact."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="box" pos="0 0 0.08" euler="5 0 0" size="0.1 0.1 0.1"/>
          <geom type="box" pos="0 0 -0.05" size="1 1 0.05"/>
        </worldbody>
      </mujoco>
      """
    )
    _, ncon, x1, x2 = _geom_dist(m, d, 0, 1, multiccd=True)
    cos5 = np.cos(np.deg2rad(5.0))
    sin5 = np.sin(np.deg2rad(5.0))
    y_upper = 0.1 * cos5 + 0.1 * sin5
    z_upper = 0.08 + 0.1 * sin5 - 0.1 * cos5
    self.assertEqual(ncon, 4)
    np.testing.assert_allclose(x1, np.array([-0.1, y_upper, z_upper]), atol=1e-5)
    np.testing.assert_allclose(x2, np.array([-0.1, y_upper, 0.0]), atol=1e-5)

  @parameterized.parameters(0.0, 0.1)
  def test_hfield_support(self, margin: float):
    """Test support function for height field geoms."""
    eps = 1e-3

    # Bottom triangle (z = 0)
    # Top triangle (z = 1 + margin, following collision_convex.py pattern)
    # fmt: off
    prism = mat63(
      0.0, 0.0, 0.0,           # bottom vertex 0
      1.0, 0.0, 0.0,           # bottom vertex 1
      0.5, 1.0, 0.0,           # bottom vertex 2
      0.0, 0.0, 1.0 + margin,  # top vertex 3
      1.0, 0.0, 1.0 + margin,  # top vertex 4
      0.5, 1.0, 1.0 + margin,  # top vertex 5
    )
    # fmt: on

    @wp.kernel(module="unique", enable_backward=False)
    def _support_kernel(
      hfprism_in: mat63,
      eps_in: float,
      support_point: wp.array[wp.vec3],
    ):
      geom = Geom()
      geom.pos = wp.vec3(0.0, 0.0, 0.0)
      geom.rot = wp.identity(n=3, dtype=float)
      geom.polyvert = hfprism_in
      geom.margin = 0.0  # margin added to prism

      # Test directions with eps offsets for unique support points

      # dir = (eps, eps, 1): selects prism[5] (top, highest z, breaks tie with x,y)
      sp = support(geom, GeomType.HFIELD, wp.vec3(eps_in, eps_in, 1.0))
      support_point[0] = sp.point

      # dir = (-eps, -eps, -1): selects prism[0] (bottom, lowest z)
      sp = support(geom, GeomType.HFIELD, wp.vec3(-eps_in, -eps_in, -1.0))
      support_point[1] = sp.point

      # dir = (1, eps, eps): selects prism[4] (top, x=1, eps breaks ties)
      sp = support(geom, GeomType.HFIELD, wp.vec3(1.0, eps_in, eps_in))
      support_point[2] = sp.point

      # dir = (eps, 1, eps): selects prism[5] (top, y=1, eps breaks ties)
      sp = support(geom, GeomType.HFIELD, wp.vec3(eps_in, 1.0, eps_in))
      support_point[3] = sp.point

    support_point = wp.empty(4, dtype=wp.vec3)

    wp.launch(
      _support_kernel,
      dim=1,
      inputs=[prism, eps],
      outputs=[support_point],
    )

    result = support_point.numpy()

    # dir = (eps, eps, 1): expect prism[5] + margin offset
    np.testing.assert_allclose(result[0], prism[5], rtol=1e-5)

    # dir = (-eps, -eps, -1): expect prism[0] + margin offset
    np.testing.assert_allclose(result[1], prism[0], rtol=1e-5)

    # dir = (1, 0, eps): expect prism[4] + margin offset
    np.testing.assert_allclose(result[2], prism[4], rtol=1e-5)

    # dir = (0, 1, eps): expect prism[5] + margin offset
    np.testing.assert_allclose(result[3], prism[5], rtol=1e-5)

  def test_mesh_support(self):
    """Test support function hill climb for mesh geoms."""
    # capped square antiprism: vertices with 4 and 5 neighbors
    _, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="tetrahedron" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
          <mesh name="antiprism" vertex="0 0 1  .9165 0 .4  0 .9165 .4  -.9165 0 .4  0 -.9165 .4
                                         0 0 -1  .6481 .6481 -.4  -.6481 .6481 -.4  -.6481 -.6481 -.4  .6481 -.6481 -.4"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="tetrahedron"/>
          <geom type="mesh" mesh="antiprism"/>
        </worldbody>
      </mujoco>
      """
    )

    @wp.kernel(module="unique", enable_backward=False)
    def _support_kernel(
      # Model:
      mesh_vertadr: wp.array[int],
      mesh_vertnum: wp.array[int],
      mesh_graphadr: wp.array[int],
      mesh_hullvertadr: wp.array[int],
      mesh_extrema: wp.array2d[int],
      mesh_vert: wp.array[wp.vec3],
      mesh_graph: wp.array[int],
      mesh_hullblk: wp.array[wp.vec2i],
      mesh_hulledge_vert: wp.array[vec12],
      mesh_hulledge_id: wp.array[wp.vec4i],
      mesh_graphvert: wp.array[wp.vec3],
      # Out:
      vertex_index_out: wp.array2d[int],
    ):
      vertid, index = wp.tid()
      geom = Geom()
      geom.pos = wp.vec3(0.0)
      geom.rot = wp.identity(n=3, dtype=float)
      geom.dataid = 1
      geom.vertadr = mesh_vertadr[1]
      geom.vertnum = mesh_vertnum[1]
      geom.extrema = mesh_extrema
      geom.vert = mesh_vert
      geom.graphadr = mesh_graphadr[1]
      geom.hullvertadr = mesh_hullvertadr[1]
      geom.graph = mesh_graph
      geom.hullblk = mesh_hullblk
      geom.hulledge_vert = mesh_hulledge_vert
      geom.hulledge_id = mesh_hulledge_id
      geom.graphvert = mesh_graphvert
      geom.index = index - 1  # -1: no warm start
      sp = support(geom, GeomType.MESH, wp.normalize(mesh_vert[geom.vertadr + vertid]))
      vertex_index_out[vertid, index] = sp.vertex_index

    nvert = m.mesh_vertnum.numpy()[1]
    vertex_index = wp.empty((nvert, nvert + 1), dtype=int)
    wp.launch(
      _support_kernel,
      dim=vertex_index.shape,
      inputs=[
        m.mesh_vertadr,
        m.mesh_vertnum,
        m.mesh_graphadr,
        m.mesh_hullvertadr,
        m.mesh_extrema,
        m.mesh_vert,
        m.mesh_graph,
        m.mesh_hullblk,
        m.mesh_hulledge_vert,
        m.mesh_hulledge_id,
        m.mesh_graphvert,
      ],
      outputs=[vertex_index],
    )
    np.testing.assert_array_equal(vertex_index.numpy(), np.tile(np.arange(nvert)[:, None], (1, nvert + 1)))

  def test_mesh_extrema_index(self):
    """Tests 3x3x3 direction grid quantization at interior and boundary values."""
    vals = np.array([-0.5, -0.4, 0.0, 0.4, 0.5], dtype=np.float32)
    dirs = np.array([(x, y, z) for x in vals for y in vals for z in vals], dtype=np.float32)
    expected = np.array(
      [
        (int(x > 0.4) - int(x < -0.4) + 1) * 9 + (int(y > 0.4) - int(y < -0.4) + 1) * 3 + (int(z > 0.4) - int(z < -0.4) + 1)
        for x, y, z in dirs
      ],
      dtype=np.int32,
    )

    @wp.kernel(module="unique", enable_backward=False)
    def _index_kernel(dirs: wp.array[wp.vec3], idx_out: wp.array[int]):
      i = wp.tid()
      idx_out[i] = mesh_extrema_index(dirs[i])

    out = wp.full(len(dirs), -1, dtype=int)
    wp.launch(_index_kernel, dim=len(dirs), inputs=[wp.array(dirs, dtype=wp.vec3)], outputs=[out])
    actual = out.numpy()
    np.testing.assert_array_equal(actual, expected)
    self.assertEqual(set(actual.tolist()), set(range(27)))

  def test_flex_support_margin_inflation(self):
    """Test support function inflation by margin for flex simplex elements."""
    radius = 0.05
    polyvert = mat63(
      0.0,
      0.0,
      0.0,
      1.0,
      0.0,
      0.0,
      0.0,
      1.0,
      0.0,
      0.0,
      0.0,
      1.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
    )

    @wp.kernel(module="unique", enable_backward=False)
    def _test_kernel(
      polyvert_in: mat63,
      margin_in: float,
      dir_in: wp.vec3,
      out_sp: wp.array[wp.vec3],
    ):
      geom = Geom()
      geom.pos = wp.vec3(0.0, 0.0, 0.0)
      geom.rot = wp.identity(n=3, dtype=float)
      geom.polyvert = polyvert_in
      geom.margin = margin_in

      sp = support(geom, GeomType.FLEX, dir_in)
      out_sp[0] = sp.point

    out_sp = wp.empty(1, dtype=wp.vec3)

    # Test along +z direction: extremal vertex is (0, 0, 1)
    dir_z = wp.vec3(0.0, 0.0, 1.0)
    wp.launch(
      _test_kernel,
      dim=1,
      inputs=[polyvert, 2.0 * radius, dir_z],
      outputs=[out_sp],
    )
    expected_z = np.array([0.0, 0.0, 1.0 + radius])
    np.testing.assert_allclose(out_sp.numpy()[0], expected_z, atol=1e-6)

    # Test without margin: should match uninflated vertex exactly
    wp.launch(
      _test_kernel,
      dim=1,
      inputs=[polyvert, 0.0, dir_z],
      outputs=[out_sp],
    )
    expected_uninflated_z = np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(out_sp.numpy()[0], expected_uninflated_z, atol=1e-6)

  def test_flex_ccd_deep_penetration_margin_preservation(self):
    """Test that flex element margin is preserved during deep penetration EPA in ccd()."""
    sphere_radius = 0.05
    flex_radius = 0.03
    # Sphere centered at (0, 0, 0.05) with radius 0.05 -> bottom at z = 0.0
    # Flex tetrahedron with top vertex at (0, 0, 0.02) with flex_radius 0.03
    # -> top surface at z = 0.05
    # True penetration depth between sphere bottom (z=0.0) and flex top (z=0.05) is 0.05
    polyvert = mat63(
      0.0,
      0.0,
      0.02,
      -0.1,
      -0.1,
      -0.1,
      0.1,
      -0.1,
      -0.1,
      0.0,
      0.1,
      -0.1,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
    )

    @wp.kernel(module="unique", enable_backward=False)
    def _test_kernel(
      polyvert_in: mat63,
      sphere_rad: float,
      flex_rad: float,
      epa_vert: wp.array[wp.vec3],
      epa_vert_index: wp.array[int],
      epa_face: wp.array[int],
      epa_face_normal: wp.array[wp.vec3],
      epa_face_dist: wp.array[float],
      epa_horizon: wp.array[int],
      overflow: wp.array[int],
      out_dist: wp.array[float],
    ):
      geom1 = Geom()
      geom1.pos = wp.vec3(0.0, 0.0, 0.05)
      geom1.rot = wp.identity(n=3, dtype=float)
      geom1.size = wp.vec3(sphere_rad, 0.0, 0.0)
      geom1.margin = 0.0

      geom2 = Geom()
      geom2.pos = wp.vec3(0.0, 0.0, 0.0)
      geom2.rot = wp.identity(n=3, dtype=float)
      geom2.polyvert = polyvert_in
      geom2.margin = 2.0 * flex_rad

      centroid = (polyvert_in[0] + polyvert_in[1] + polyvert_in[2] + polyvert_in[3]) * 0.25

      dist, ncontact, w1, w2, idx = ccd(
        1e-6,
        10.0,
        100,
        100,
        geom1,
        geom2,
        GeomType.SPHERE,
        GeomType.FLEX,
        geom1.pos,
        centroid,
        epa_vert,
        epa_vert_index,
        epa_face,
        epa_face_normal,
        epa_face_dist,
        epa_horizon,
        False,
        0,
        overflow,
      )
      out_dist[0] = dist

    ccd_iterations = 100
    out_dist = wp.empty(1, dtype=float)
    overflow = wp.zeros(1, dtype=int)
    epa_vert = wp.empty(4 + 2 * ccd_iterations, dtype=wp.vec3)
    epa_vert_index = wp.empty(4 + 2 * ccd_iterations, dtype=int)
    epa_face = wp.empty(6 + MJ_MAX_EPAFACES * ccd_iterations, dtype=int)
    epa_face_normal = wp.empty(6 + MJ_MAX_EPAFACES * ccd_iterations, dtype=wp.vec3)
    epa_face_dist = wp.empty(6 + MJ_MAX_EPAFACES * ccd_iterations, dtype=float)
    epa_horizon = wp.empty(epa_horizon_size(ccd_iterations), dtype=int)

    wp.launch(
      _test_kernel,
      dim=1,
      inputs=[
        polyvert,
        sphere_radius,
        flex_radius,
        epa_vert,
        epa_vert_index,
        epa_face,
        epa_face_normal,
        epa_face_dist,
        epa_horizon,
        overflow,
      ],
      outputs=[out_dist],
    )
    # Expected dist is negative penetration depth: -0.05
    np.testing.assert_allclose(out_dist.numpy()[0], -0.05, atol=1e-4)

  def test_box_box_margin_shallow_multiccd(self):
    """Test shallow penetration (within margin) of two boxes with multicontact."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="geom1" type="box" pos="0 0 2.05" size="1 1 1"/>
          <geom name="geom2" type="box" pos="0 0 0" size="10 10 1"/>
        </worldbody>
      </mujoco>
      """
    )
    # Shallow margin band: distance = +0.05, margin = 0.1 -> depth = -0.05
    dist, ncon, w1, w2, dists = _geom_dist(m, d, 0, 1, multiccd=True, margin=0.1, return_all=True)
    self.assertEqual(ncon, 4)
    self.assertAlmostEqual(dist, -0.05, places=5)
    pos = 0.5 * (w1 + w2)
    for i in range(4):
      self.assertAlmostEqual(dists[i], -0.05, places=5)
      direction = (w1[i] - w2[i]) / np.linalg.norm(w1[i] - w2[i])
      np.testing.assert_allclose(direction, [0.0, 0.0, -1.0], atol=1e-5)
    expected_pos = np.array([[-1.0, 1.0, 1.025], [1.0, 1.0, 1.025], [1.0, -1.0, 1.025], [-1.0, -1.0, 1.025]])
    np.testing.assert_allclose(pos, expected_pos, atol=1e-5)

  def test_box_box_margin_touching_multiccd(self):
    """Test touching boxes with margin and multicontact."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="geom1" type="box" pos="0 0 2.0" size="1 1 1"/>
          <geom name="geom2" type="box" pos="0 0 0" size="10 10 1"/>
        </worldbody>
      </mujoco>
      """
    )
    # Touching faces: distance = 0.0, margin = 0.1 -> depth = -0.1
    dist, ncon, w1, w2, dists = _geom_dist(m, d, 0, 1, multiccd=True, margin=0.1, return_all=True)
    self.assertEqual(ncon, 4)
    self.assertAlmostEqual(dist, -0.1, places=5)
    pos = 0.5 * (w1 + w2)
    for i in range(4):
      self.assertAlmostEqual(dists[i], -0.1, places=5)
      direction = (w1[i] - w2[i]) / np.linalg.norm(w1[i] - w2[i])
      np.testing.assert_allclose(direction, [0.0, 0.0, -1.0], atol=1e-5)
    expected_pos = np.array([[-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]])
    np.testing.assert_allclose(pos, expected_pos, atol=1e-5)

  def test_box_box_margin_deep_multiccd(self):
    """Test deep penetration (overlapping geoms) of two boxes with margin and multicontact."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="geom1" type="box" pos="0 0 1.9" size="1 1 1"/>
          <geom name="geom2" type="box" pos="0 0 0" size="10 10 1"/>
        </worldbody>
      </mujoco>
      """
    )
    # Deep penetration: distance = -0.1, margin = 0.1 -> depth = -0.2
    dist, ncon, w1, w2, dists = _geom_dist(m, d, 0, 1, multiccd=True, margin=0.1, return_all=True)
    self.assertEqual(ncon, 4)
    self.assertAlmostEqual(dist, -0.2, places=5)
    pos = 0.5 * (w1 + w2)
    for i in range(4):
      self.assertAlmostEqual(dists[i], -0.2, places=5)
      direction = (w1[i] - w2[i]) / np.linalg.norm(w1[i] - w2[i])
      np.testing.assert_allclose(direction, [0.0, 0.0, -1.0], atol=1e-5)
    expected_pos = np.array([[-1.0, 1.0, 0.95], [1.0, 1.0, 0.95], [1.0, -1.0, 0.95], [-1.0, -1.0, 0.95]])
    np.testing.assert_allclose(pos, expected_pos, atol=1e-5)

  def test_box_edge_margin_multiccd(self):
    """Test box edge against box face with margin and multicontact."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="geom1" pos="1.10164554 -0.11389316 0.74"
                quat="-0.348312918 0 0 0.937378318" type="box" size="0.65 0.48 0.04"/>
          <geom name="geom2" type="box" size="0.1 1.2 1.4" pos="1.45 0 1.425"/>
        </worldbody>
      </mujoco>
      """
    )
    # Same geometry as BoxEdgeFlipped (uninflated x1[0] = 1.907368) with geom2
    # shifted +0.05 in x (uninflated x2[0] = 1.35) and margin = 0.1 (0.05 each).
    _, ncon, x1, x2 = _geom_dist(m, d, 0, 1, multiccd=True, margin=0.1)
    self.assertEqual(ncon, 2)
    np.testing.assert_allclose(x1, np.array([1.907368 + 0.05, -0.052973, 0.700000]), atol=1e-4)
    np.testing.assert_allclose(x2, np.array([1.350000 - 0.05, -0.052973, 0.700000]), atol=1e-4)

  def test_mesh_mesh_margin_multiccd(self):
    """Test mesh-mesh face-face and edge-face collisions with margin and multicontact."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="box" vertex="-1 -1 -1 1 -1 -1 1 1 -1 1 1 1 1 -1 1 -1 1 -1 -1 1 1 -1 -1 1"
                scale="1 1 .01"/>
          <mesh name="pentaprism"
                vertex="1 0 0 0.309 0.951 0 -0.809 0.588 0 -0.809 -0.588 0 0.309 -0.951 0
                        1 0 1 0.309 0.951 1 -0.809 0.588 1 -0.809 -0.588 1 0.309 -0.951 1"
                scale=".2 .2 .1"/>
        </asset>
        <worldbody>
          <geom name="geom1" type="mesh" pos="0 0 -0.01" mesh="box"/>
          <geom name="geom2" type="mesh" pos="0 0 -0.001" mesh="pentaprism"/>
          <geom name="geom3" type="mesh" pos="0 0 0.19" euler="0 90 0" mesh="pentaprism"/>
        </worldbody>
      </mujoco>
      """
    )
    # deep penetration face-face: distance = -0.001, margin = 0.1 -> depth = -0.101
    dist, ncon, w1, w2, dists = _geom_dist(m, d, 0, 1, multiccd=True, margin=0.1, return_all=True)
    self.assertEqual(ncon, 4)
    self.assertAlmostEqual(dist, -0.101, places=5)
    pos = 0.5 * (w1 + w2)
    for i in range(4):
      self.assertAlmostEqual(dists[i], -0.101, places=5)
      direction = (w1[i] - w2[i]) / np.linalg.norm(w1[i] - w2[i])
      np.testing.assert_allclose(direction, [0.0, 0.0, 1.0], atol=1e-5)
      self.assertAlmostEqual(pos[i][2], -0.0005, places=5)

    # deep penetration edge-face: distance = -0.01, margin = 0.1 -> depth = -0.11
    dist, ncon, w1, w2, dists = _geom_dist(m, d, 0, 2, multiccd=True, margin=0.1, return_all=True)
    self.assertEqual(ncon, 2)
    self.assertAlmostEqual(dist, -0.11, places=5)
    pos = 0.5 * (w1 + w2)
    for i in range(2):
      self.assertAlmostEqual(dists[i], -0.11, places=5)
      direction = (w1[i] - w2[i]) / np.linalg.norm(w1[i] - w2[i])
      np.testing.assert_allclose(direction, [0.0, 0.0, 1.0], atol=1e-5)
      self.assertAlmostEqual(pos[i][2], -0.005, places=5)

  def test_gjk_warmstart_and_coinciding_centers(self):
    """Test direct gjk() warm-start, coinciding centers, and smooth sub-tolerance distance."""

    @wp.kernel(enable_backward=False)
    def _gjk_kernel(
      # Model:
      geom_type: wp.array[int],
      geom_dataid: wp.array2d[int],
      geom_size: wp.array2d[wp.vec3],
      mesh_vertadr: wp.array[int],
      mesh_vertnum: wp.array[int],
      mesh_graphadr: wp.array[int],
      mesh_hullvertadr: wp.array[int],
      mesh_extrema: wp.array2d[int],
      mesh_vert: wp.array[wp.vec3],
      mesh_graph: wp.array[int],
      mesh_hullblk: wp.array[wp.vec2i],
      mesh_hulledge_vert: wp.array[vec12],
      mesh_hulledge_id: wp.array[wp.vec4i],
      mesh_polynum: wp.array[int],
      mesh_polyadr: wp.array[int],
      mesh_polyvertadr: wp.array[int],
      mesh_polyvertnum: wp.array[int],
      mesh_polyvert: wp.array[int],
      mesh_polymapadr: wp.array[int],
      mesh_polymapnum: wp.array[int],
      mesh_polymap: wp.array[int],
      mesh_graphvert: wp.array[wp.vec3],
      # Data in:
      geom_xpos_in: wp.array2d[wp.vec3],
      geom_xquat_in: wp.array2d[wp.quat],
      # In:
      gid1: int,
      gid2: int,
      x1_init: wp.vec3,
      x2_init: wp.vec3,
      tolerance: float,
      cutoff: float,
      is_discrete: bool,
      # Out:
      dist_out: wp.array[float],
      dim_out: wp.array[int],
      x1_out: wp.array[wp.vec3],
      x2_out: wp.array[wp.vec3],
    ):
      type1 = geom_type[gid1]
      type2 = geom_type[gid2]
      geom1 = make_gjk_geom(
        geom_dataid,
        geom_size,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_hullvertadr,
        mesh_extrema,
        mesh_vert,
        mesh_graph,
        mesh_hullblk,
        mesh_hulledge_vert,
        mesh_hulledge_id,
        mesh_polynum,
        mesh_polyadr,
        mesh_polyvertadr,
        mesh_polyvertnum,
        mesh_polyvert,
        mesh_polymapadr,
        mesh_polymapnum,
        mesh_polymap,
        mesh_graphvert,
        geom_xpos_in,
        geom_xquat_in,
        type1,
        gid1,
        0,
      )
      geom2 = make_gjk_geom(
        geom_dataid,
        geom_size,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_hullvertadr,
        mesh_extrema,
        mesh_vert,
        mesh_graph,
        mesh_hullblk,
        mesh_hulledge_vert,
        mesh_hulledge_id,
        mesh_polynum,
        mesh_polyadr,
        mesh_polyvertadr,
        mesh_polyvertnum,
        mesh_polyvert,
        mesh_polymapadr,
        mesh_polymapnum,
        mesh_polymap,
        mesh_graphvert,
        geom_xpos_in,
        geom_xquat_in,
        type2,
        gid2,
        0,
      )

      res = gjk(tolerance, 50, geom1, geom2, x1_init, x2_init, type1, type2, cutoff, is_discrete, True)
      dist_out[0] = res.dist
      dim_out[0] = res.dim
      x1_out[0] = res.x1
      x2_out[0] = res.x2

    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="low" vertex="-0.5 -0.5 -1.5  0.5 -0.5 -1.5  0.5 0.5 -1.5  -0.5 0.5 -1.5
                                   -0.5 -0.5 -0.5  0.5 -0.5 -0.5  0.5 0.5 -0.5  -0.5 0.5 -0.5"/>
          <mesh name="high" vertex="-0.5 -0.5 0.5  0.5 -0.5 0.5  0.5 0.5 0.5  -0.5 0.5 0.5
                                    -0.5 -0.5 1.5  0.5 -0.5 1.5  0.5 0.5 1.5  -0.5 0.5 1.5"/>
        </asset>
        <worldbody>
          <geom type="box" size="1 1 1"/>
          <geom type="box" pos="0 0 5" size="1 1 1"/>
          <geom type="mesh" mesh="low"/>
          <geom type="mesh" mesh="high"/>
          <geom type="ellipsoid" size="0.1 0.1 0.1"/>
          <geom type="ellipsoid" size="0.1 0.08 0.06"/>
        </worldbody>
      </mujoco>
      """
    )

    dist_out = wp.empty(1, dtype=float)
    dim_out = wp.empty(1, dtype=int)
    x1_out = wp.empty(1, dtype=wp.vec3)
    x2_out = wp.empty(1, dtype=wp.vec3)

    def _run_gjk(
      gid1: int,
      gid2: int,
      x1_init: wp.vec3,
      x2_init: wp.vec3,
      tolerance: float = 1.0e-6,
      cutoff: float = 10.0,
      is_discrete: bool = True,
    ):
      dist_out.fill_(wp.inf)
      dim_out.fill_(-1)
      x1_out.fill_(wp.vec3(wp.inf))
      x2_out.fill_(wp.vec3(wp.inf))
      wp.launch(
        _gjk_kernel,
        dim=1,
        inputs=[
          m.geom_type,
          m.geom_dataid,
          m.geom_size,
          m.mesh_vertadr,
          m.mesh_vertnum,
          m.mesh_graphadr,
          m.mesh_hullvertadr,
          m.mesh_extrema,
          m.mesh_vert,
          m.mesh_graph,
          m.mesh_hullblk,
          m.mesh_hulledge_vert,
          m.mesh_hulledge_id,
          m.mesh_polynum,
          m.mesh_polyadr,
          m.mesh_polyvertadr,
          m.mesh_polyvertnum,
          m.mesh_polyvert,
          m.mesh_polymapadr,
          m.mesh_polymapnum,
          m.mesh_polymap,
          m.mesh_graphvert,
          d.geom_xpos,
          d.geom_xquat,
          gid1,
          gid2,
          x1_init,
          x2_init,
          tolerance,
          cutoff,
          is_discrete,
        ],
        outputs=[dist_out, dim_out, x1_out, x2_out],
      )
      return float(dist_out.numpy()[0]), int(dim_out.numpy()[0]), x1_out.numpy()[0].copy(), x2_out.numpy()[0].copy()

    # Cold GJK on two separated boxes -> dist = 3.0
    cold_dist, cold_dim, cold_x1, cold_x2 = _run_gjk(0, 1, wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 5.0))
    self.assertAlmostEqual(cold_dist, 3.0, places=5)
    self.assertGreater(cold_dim, 0)
    self.assertAlmostEqual(float(cold_x1[2]), 1.0, places=5)
    self.assertAlmostEqual(float(cold_x2[2]), 4.0, places=5)

    # Exact warm-start seeded with optimal witnesses (k == 0 exit) preserves dist, dim, witnesses
    warm_dist, warm_dim, warm_x1, warm_x2 = _run_gjk(0, 1, wp.vec3(*cold_x1), wp.vec3(*cold_x2))
    self.assertAlmostEqual(warm_dist, 3.0, places=5)
    self.assertGreater(warm_dim, 0)
    np.testing.assert_allclose(warm_x1, cold_x1, atol=1e-5)
    np.testing.assert_allclose(warm_x2, cold_x2, atol=1e-5)

    # Coinciding initial centers (x1_0 == x2_0 == 0) on offset meshes separated by 1.0
    coinc_dist, coinc_dim, coinc_x1, coinc_x2 = _run_gjk(2, 3, wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0))
    self.assertAlmostEqual(coinc_dist, 1.0, places=5)
    self.assertGreater(coinc_dim, 0)
    self.assertAlmostEqual(float(coinc_x1[2]), -0.5, places=5)
    self.assertAlmostEqual(float(coinc_x2[2]), 0.5, places=5)

    # Coinciding smooth ellipsoids with cutoff == 0 build simplex rather than exiting at n == 1
    ov_dist, ov_dim, _, _ = _run_gjk(
      4, 5, wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0), tolerance=1.0e-3, cutoff=0.0, is_discrete=False
    )
    self.assertEqual(ov_dist, 0.0)
    self.assertGreaterEqual(ov_dim, 2)

  def test_plane_multicontact_from_features(self):
    """Test multicontact_from_features with GeomType.PLANE in either slot against convex geoms."""

    @wp.kernel(enable_backward=False)
    def _plane_multicontact_kernel(
      # Model:
      geom_type: wp.array[int],
      geom_dataid: wp.array2d[int],
      geom_size: wp.array2d[wp.vec3],
      mesh_vertadr: wp.array[int],
      mesh_vertnum: wp.array[int],
      mesh_graphadr: wp.array[int],
      mesh_hullvertadr: wp.array[int],
      mesh_extrema: wp.array2d[int],
      mesh_vert: wp.array[wp.vec3],
      mesh_graph: wp.array[int],
      mesh_hullblk: wp.array[wp.vec2i],
      mesh_hulledge_vert: wp.array[vec12],
      mesh_hulledge_id: wp.array[wp.vec4i],
      mesh_polynum: wp.array[int],
      mesh_polyadr: wp.array[int],
      mesh_polynormal: wp.array[wp.vec3],
      mesh_polyvertadr: wp.array[int],
      mesh_polyvertnum: wp.array[int],
      mesh_polyvert: wp.array[int],
      mesh_polymapadr: wp.array[int],
      mesh_polymapnum: wp.array[int],
      mesh_polymap: wp.array[int],
      mesh_graphvert: wp.array[wp.vec3],
      # Data in:
      geom_xpos_in: wp.array2d[wp.vec3],
      geom_xquat_in: wp.array2d[wp.quat],
      # In:
      gid1: int,
      gid2: int,
      polygon: wp.array[wp.vec3],
      clipped: wp.array[wp.vec3],
      pnormal: wp.array[wp.vec3],
      pdist: wp.array[float],
      idx1: wp.array[int],
      idx2: wp.array[int],
      n1: wp.array[wp.vec3],
      n2: wp.array[wp.vec3],
      edge: wp.array[wp.vec3],
      endvert: wp.array[wp.vec3],
      face1: wp.array[wp.vec3],
      face2: wp.array[wp.vec3],
      # Out:
      ncon_out: wp.array[int],
      w1_out: wp.array[wp.vec3],
      w2_out: wp.array[wp.vec3],
      dists_out: wp.array[float],
    ):
      type1 = geom_type[gid1]
      type2 = geom_type[gid2]
      geom1, geom2 = geom_collision_pair(
        geom_type,
        geom_dataid,
        geom_size,
        mesh_vertadr,
        mesh_vertnum,
        mesh_graphadr,
        mesh_hullvertadr,
        mesh_extrema,
        mesh_vert,
        mesh_graph,
        mesh_hullblk,
        mesh_hulledge_vert,
        mesh_hulledge_id,
        mesh_polynum,
        mesh_polyadr,
        mesh_polynormal,
        mesh_polyvertadr,
        mesh_polyvertnum,
        mesh_polyvert,
        mesh_polymapadr,
        mesh_polymapnum,
        mesh_polymap,
        mesh_graphvert,
        geom_xpos_in,
        geom_xquat_in,
        wp.vec2i(gid1, gid2),
        0,
      )

      if type1 == GeomType.PLANE:
        pn = geom1.rot[:, 2]
        sp = support(geom2, type2, -pn)
        x2 = sp.point
        dist = wp.dot(pn, x2 - geom1.pos)
        x1 = x2 - dist * pn
        nface1 = 0
        feat1 = wp.vec3i(-1, -1, -1)
        nface2 = 1
        feat2 = wp.vec3i(sp.vertex_index, -1, -1)
      else:
        pn = geom2.rot[:, 2]
        sp = support(geom1, type1, -pn)
        x1 = sp.point
        dist = wp.dot(pn, x1 - geom2.pos)
        x2 = x1 - dist * pn
        nface1 = 1
        feat1 = wp.vec3i(sp.vertex_index, -1, -1)
        nface2 = 0
        feat2 = wp.vec3i(-1, -1, -1)

      ncon, witness1, witness2, dists = multicontact_from_features(
        polygon,
        clipped,
        pnormal,
        pdist,
        idx1,
        idx2,
        n1,
        n2,
        edge,
        endvert,
        face1,
        face2,
        nface1,
        feat1,
        nface2,
        feat2,
        x1,
        x2,
        dist,
        geom1,
        geom2,
        type1,
        type2,
        False,
      )
      ncon_out[0] = ncon
      for i in range(ncon):
        w1_out[i] = witness1[i]
        w2_out[i] = witness2[i]
        dists_out[i] = dists[i]

    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="cube" vertex="-0.05 -0.05 -0.05  0.05 -0.05 -0.05  0.05 0.05 -0.05  -0.05 0.05 -0.05
                                    -0.05 -0.05  0.05  0.05 -0.05  0.05  0.05 0.05  0.05  -0.05 0.05  0.05"/>
        </asset>
        <worldbody>
          <geom name="ground" type="plane" size="4 4 0.01"/>
          <geom name="box" type="box" pos="0 0 0.04" size="0.05 0.05 0.05"/>
          <geom name="cap" type="capsule" pos="0 0 0.01" size="0.02 0.1" euler="0 90 0"/>
          <geom name="cyl" type="cylinder" pos="0 0 0.04" size="0.05 0.05"/>
          <geom name="msh" type="mesh" pos="0 0 0.04" mesh="cube"/>
        </worldbody>
      </mujoco>
      """
    )

    npoly = 16
    ndeg = 10
    polygon = wp.empty(2 * npoly, dtype=wp.vec3)
    clipped = wp.empty(2 * npoly, dtype=wp.vec3)
    pnormal = wp.empty(npoly, dtype=wp.vec3)
    pdist = wp.empty(npoly, dtype=float)
    idx1 = wp.empty(ndeg, dtype=int)
    idx2 = wp.empty(ndeg, dtype=int)
    n1 = wp.empty(ndeg, dtype=wp.vec3)
    n2 = wp.empty(ndeg, dtype=wp.vec3)
    edge = wp.empty(ndeg, dtype=wp.vec3)
    endvert = wp.empty(ndeg, dtype=wp.vec3)
    face1 = wp.empty(npoly, dtype=wp.vec3)
    face2 = wp.empty(npoly, dtype=wp.vec3)
    ncon_out = wp.empty(1, dtype=int)
    w1_out = wp.empty(4, dtype=wp.vec3)
    w2_out = wp.empty(4, dtype=wp.vec3)
    dists_out = wp.empty(4, dtype=float)

    for other_gid, expected_ncon, expected_dist in ((1, 4, -0.01), (2, 2, -0.01), (3, 4, -0.01), (4, 4, -0.01)):
      for g1, g2 in ((0, other_gid), (other_gid, 0)):
        ncon_out.fill_(-1)
        w1_out.fill_(wp.vec3(wp.inf))
        w2_out.fill_(wp.vec3(wp.inf))
        dists_out.fill_(wp.inf)
        wp.launch(
          _plane_multicontact_kernel,
          dim=1,
          inputs=[
            m.geom_type,
            m.geom_dataid,
            m.geom_size,
            m.mesh_vertadr,
            m.mesh_vertnum,
            m.mesh_graphadr,
            m.mesh_hullvertadr,
            m.mesh_extrema,
            m.mesh_vert,
            m.mesh_graph,
            m.mesh_hullblk,
            m.mesh_hulledge_vert,
            m.mesh_hulledge_id,
            m.mesh_polynum,
            m.mesh_polyadr,
            m.mesh_polynormal,
            m.mesh_polyvertadr,
            m.mesh_polyvertnum,
            m.mesh_polyvert,
            m.mesh_polymapadr,
            m.mesh_polymapnum,
            m.mesh_polymap,
            m.mesh_graphvert,
            d.geom_xpos,
            d.geom_xquat,
            g1,
            g2,
            polygon,
            clipped,
            pnormal,
            pdist,
            idx1,
            idx2,
            n1,
            n2,
            edge,
            endvert,
            face1,
            face2,
          ],
          outputs=[ncon_out, w1_out, w2_out, dists_out],
        )
        ncon = int(ncon_out.numpy()[0])
        self.assertEqual(ncon, expected_ncon, f"pair=({g1}, {g2})")
        np.testing.assert_allclose(dists_out.numpy()[:ncon], expected_dist, atol=1e-5)

  def test_edge_clip(self):
    """Test _edge_clip handles 2-vertex segments without duplicate contacts."""
    from mujoco_warp._src.collision_gjk import _edge_clip  # pylint: disable=g-import-not-at-top

    @wp.kernel(module="unique", enable_backward=False)
    def _clip_edge_kernel(
      # In:
      face1_in: wp.array[wp.vec3],
      nface1_in: int,
      face2_in: wp.array[wp.vec3],
      n_in: wp.vec3,
      dir_in: wp.vec3,
      margin_in: float,
      # Out:
      ncon_out: wp.array[int],
      w1_out: wp.array[wp.vec3],
      dist_out: wp.array[float],
    ):
      ncon, w1, _, d = _edge_clip(face1_in, nface1_in, face2_in, n_in, dir_in, margin_in)
      ncon_out[0] = ncon
      for i in range(ncon):
        w1_out[i] = w1[i]
        dist_out[i] = d[i]

    # Square face in XY plane (z = 0), CW winding for inward edge plane normals.
    face1 = wp.array(
      [
        wp.vec3(-1.0, -1.0, 0.0),
        wp.vec3(-1.0, 1.0, 0.0),
        wp.vec3(1.0, 1.0, 0.0),
        wp.vec3(1.0, -1.0, 0.0),
      ],
      dtype=wp.vec3,
    )
    ncon_arr = wp.empty(1, dtype=int)
    w1_arr = wp.empty(4, dtype=wp.vec3)
    dist_arr = wp.empty(4, dtype=float)
    n = wp.vec3(0.0, 0.0, 1.0)
    wdir = wp.vec3(0.0, 0.0, -1.0)

    def _run(a, b, nface1=4):
      face2 = wp.array([wp.vec3(*a), wp.vec3(*b)], dtype=wp.vec3)
      ncon_arr.fill_(-1)
      w1_arr.fill_(wp.vec3(wp.inf, wp.inf, wp.inf))
      dist_arr.fill_(wp.inf)
      wp.launch(
        _clip_edge_kernel,
        dim=1,
        inputs=[face1, nface1, face2, n, wdir, 0.0],
        outputs=[ncon_arr, w1_arr, dist_arr],
      )
      k = int(ncon_arr.numpy()[0])
      return k, w1_arr.numpy()[:k], dist_arr.numpy()[:k]

    # flat segment clipped across the square -> 2 distinct endpoints in C order
    k, w1, d = _run((-2.0, 0.0, -0.01), (2.0, 0.0, -0.01))
    self.assertEqual(k, 2)
    np.testing.assert_allclose(w1[0], [-1.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(w1[1], [1.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(d, [-0.01, -0.01], atol=1e-5)

    # tilted segment where only p0 <= margin -> 1 contact
    k, w1, d = _run((-2.0, 0.0, -0.03), (0.0, 0.0, 0.01))
    self.assertEqual(k, 1)
    np.testing.assert_allclose(w1[0], [-1.0, 0.0, 0.0], atol=1e-5)
    self.assertAlmostEqual(d[0], -0.01, places=5)

    # tilted segment where only p1 <= margin -> 1 contact
    k, w1, d = _run((0.0, 0.0, 0.01), (2.0, 0.0, -0.03))
    self.assertEqual(k, 1)
    np.testing.assert_allclose(w1[0], [1.0, 0.0, 0.0], atol=1e-5)
    self.assertAlmostEqual(d[0], -0.01, places=5)

    # diagonal segment tangent to a single corner (1, 1) -> collapsed to 1 contact
    k, w1, d = _run((0.0, 2.0, -0.01), (2.0, 0.0, -0.01))
    self.assertEqual(k, 1)
    np.testing.assert_allclose(w1[0], [1.0, 1.0, 0.0], atol=1e-5)
    self.assertAlmostEqual(d[0], -0.01, places=5)

    # segment entirely outside the square -> 0 contacts
    k, _, _ = _run((2.0, -1.0, -0.01), (2.0, 1.0, -0.01))
    self.assertEqual(k, 0)

    # degenerate clipping face (nface1 < 3) -> 0 contacts
    k, _, _ = _run((-2.0, 0.0, -0.01), (2.0, 0.0, -0.01), nface1=2)
    self.assertEqual(k, 0)

  # slab whose top and bottom center vertices (8, 9) are offset by 1e-5, so they are interior to the
  # merged top and bottom polygons; a dummy mesh before it gives non-zero mesh addresses
  _DOMED_SLAB = """
    <mesh name="dummy" vertex="0 0 0  0.01 0 0  0 0.01 0  0 0 0.01"/>
    <mesh name="domed" vertex="-0.1 -0.1 0  0.1 -0.1 0  0.1 0.1 0  -0.1 0.1 0
                               -0.1 -0.1 0.04  0.1 -0.1 0.04  0.1 0.1 0.04  -0.1 0.1 0.04
                               0 0 -0.00001  0 0 0.04001"/>
  """
  _DUMMY_GEOM = '<geom type="mesh" mesh="dummy" pos="0 0 2" contype="0" conaffinity="0"/>'

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  def test_mesh_support_interior_vertex(self):
    """Test mesh support replaces vertices interior to merged polygons with the polygon outline."""
    mjm, _, m, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>{self._DOMED_SLAB}</asset>
        <worldbody>
          <geom type="mesh" mesh="domed"/>
          {self._DUMMY_GEOM}
        </worldbody>
      </mujoco>
      """
    )
    vertadr = mjm.mesh_vertadr[1]
    self.assertGreater(vertadr, 0)
    self.assertGreater(mjm.mesh_graphadr[1], 0)
    self.assertEqual(mjm.mesh_polymapnum[vertadr + 8], 1)
    self.assertEqual(mjm.mesh_polymapnum[vertadr + 9], 1)

    @wp.kernel(module="unique", enable_backward=False)
    def _support_kernel(
      # Model:
      mesh_vertadr: wp.array[int],
      mesh_vertnum: wp.array[int],
      mesh_graphadr: wp.array[int],
      mesh_hullvertadr: wp.array[int],
      mesh_extrema: wp.array2d[int],
      mesh_vert: wp.array[wp.vec3],
      mesh_graph: wp.array[int],
      mesh_hullblk: wp.array[wp.vec2i],
      mesh_hulledge_vert: wp.array[vec12],
      mesh_hulledge_id: wp.array[wp.vec4i],
      mesh_polynum: wp.array[int],
      mesh_polyadr: wp.array[int],
      mesh_polyvertadr: wp.array[int],
      mesh_polyvertnum: wp.array[int],
      mesh_polyvert: wp.array[int],
      mesh_polymapadr: wp.array[int],
      mesh_polymapnum: wp.array[int],
      mesh_polymap: wp.array[int],
      mesh_graphvert: wp.array[wp.vec3],
      # In:
      dirs: wp.array[wp.vec3],
      # Out:
      vertex_index_out: wp.array2d[int],
    ):
      dirid, exhaustive = wp.tid()
      geom = Geom()
      geom.pos = wp.vec3(0.0)
      geom.rot = wp.identity(n=3, dtype=float)
      geom.dataid = 1
      geom.vertadr = mesh_vertadr[1]
      geom.vertnum = mesh_vertnum[1]
      geom.extrema = mesh_extrema
      geom.vert = mesh_vert
      geom.graphadr = wp.where(exhaustive == 1, -1, mesh_graphadr[1])
      geom.graph = mesh_graph
      geom.hullvertadr = mesh_hullvertadr[1]
      geom.hullblk = mesh_hullblk
      geom.hulledge_vert = mesh_hulledge_vert
      geom.hulledge_id = mesh_hulledge_id
      geom.mesh_polynum = mesh_polynum[1]
      geom.mesh_polyadr = mesh_polyadr[1]
      geom.mesh_polyvertadr = mesh_polyvertadr
      geom.mesh_polyvertnum = mesh_polyvertnum
      geom.mesh_polyvert = mesh_polyvert
      geom.mesh_polymapadr = mesh_polymapadr
      geom.mesh_polymapnum = mesh_polymapnum
      geom.mesh_polymap = mesh_polymap
      geom.graphvert = mesh_graphvert
      geom.index = -1
      sp = support(geom, GeomType.MESH, dirs[dirid])
      vertex_index_out[dirid, exhaustive] = sp.vertex_index

    # bottom and top directions in the mesh (inertial) frame
    down = mjm.mesh_vert[vertadr + 8] - mjm.mesh_vert[vertadr + 9]
    down /= np.linalg.norm(down)
    dirs = wp.array([down, -down], dtype=wp.vec3)
    vertex_index = wp.empty((2, 2), dtype=int)
    wp.launch(
      _support_kernel,
      dim=vertex_index.shape,
      inputs=[
        m.mesh_vertadr,
        m.mesh_vertnum,
        m.mesh_graphadr,
        m.mesh_hullvertadr,
        m.mesh_extrema,
        m.mesh_vert,
        m.mesh_graph,
        m.mesh_hullblk,
        m.mesh_hulledge_vert,
        m.mesh_hulledge_id,
        m.mesh_polynum,
        m.mesh_polyadr,
        m.mesh_polyvertadr,
        m.mesh_polyvertnum,
        m.mesh_polyvert,
        m.mesh_polymapadr,
        m.mesh_polymapnum,
        m.mesh_polymap,
        m.mesh_graphvert,
        dirs,
      ],
      outputs=[vertex_index],
    )
    # bottom and top corners, never the interior center vertices
    vertex_index = vertex_index.numpy()
    self.assertTrue(np.isin(vertex_index[0], [0, 1, 2, 3]).all())
    self.assertTrue(np.isin(vertex_index[1], [4, 5, 6, 7]).all())

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters((-0.0001, 4), (0.000005, 0))
  def test_domed_mesh_box_multiccd(self, height: float, expected_ncon: int):
    """Test multiccd for a mesh on a box with merged polygons that have interior vertices."""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>{self._DOMED_SLAB}</asset>
        <worldbody>
          <geom type="box" size="1 1 0.1" pos="0 0 -0.1"/>
          <geom type="mesh" mesh="domed" pos="0 0 {height}"/>
          {self._DUMMY_GEOM}
        </worldbody>
      </mujoco>
      """
    )
    dist, ncon, w1, w2, _ = _geom_dist(m, d, 0, 1, multiccd=True, return_all=True)
    if expected_ncon:
      # the bottom corners penetrate, not the interior center vertex
      self.assertEqual(ncon, expected_ncon)
      self.assertAlmostEqual(dist, height, places=6)
      pos = 0.5 * (w1 + w2)
      np.testing.assert_allclose(np.abs(pos[:, :2]), 0.1, atol=1e-5)
    else:
      # the interior center vertex penetrates while the corners do not: the polygon is flat
      self.assertAlmostEqual(dist, height, places=6)

  def test_polygon_quad_distinct_indices(self):
    """_polygon_quad always returns four distinct indices."""

    @wp.kernel(module="unique", enable_backward=False)
    def _kernel(poly: wp.array[wp.vec3], npoly: int, out: wp.array[wp.vec4i]):
      out[0] = _polygon_quad(poly, npoly)

    rng = np.random.default_rng(2026)
    out = wp.zeros(1, dtype=wp.vec4i)
    for npoly in (5, 6, 7, 8):
      for _ in range(50):
        angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, size=npoly))
        sx, sy = rng.uniform(0.1, 2.0, size=2)
        verts = np.stack([sx * np.cos(angles), sy * np.sin(angles), np.zeros(npoly)], axis=1).astype(np.float32)
        poly_wp = wp.array(verts, dtype=wp.vec3)
        wp.launch(_kernel, dim=1, inputs=[poly_wp, npoly], outputs=[out])
        idx = out.numpy()[0]
        self.assertEqual(len(set(idx.tolist())), 4, f"repeated index {idx} for npoly={npoly}")
        self.assertTrue(np.all((idx >= 0) & (idx < npoly)))


if __name__ == "__main__":
  wp.init()
  absltest.main()
