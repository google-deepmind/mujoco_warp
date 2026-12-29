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
"""Tests for continuous collision detection (CCD) and conservative advancement."""

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

from mujoco_warp import test_data
from mujoco_warp._src import collision_continuous as cc
from mujoco_warp._src import ipc
from mujoco_warp._src.types import GeomType
from mujoco_warp._src.types import OverflowType

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _eval_pt_tri_kernel(
  # In:
  p: wp.vec3,
  a: wp.vec3,
  b: wp.vec3,
  c: wp.vec3,
  # Out:
  d_out: wp.array[float],
  cp_out: wp.array[wp.vec3],
  w_out: wp.array[wp.vec3],
):
  d, cp, w = cc._pt_tri_dist(p, a, b, c)
  d_out[0] = d
  cp_out[0] = cp
  w_out[0] = w


@wp.kernel
def _eval_seg_seg_kernel(
  # In:
  p1: wp.vec3,
  p2: wp.vec3,
  q1: wp.vec3,
  q2: wp.vec3,
  # Out:
  d_out: wp.array[float],
  cp1_out: wp.array[wp.vec3],
  cp2_out: wp.array[wp.vec3],
  st_out: wp.array[wp.vec2],
):
  d, cp1, cp2, s, t = cc._seg_seg_dist(p1, p2, q1, q2)
  d_out[0] = d
  cp1_out[0] = cp1
  cp2_out[0] = cp2
  st_out[0] = wp.vec2(s, t)


@wp.kernel
def _eval_geom_dist_kernel(
  # In:
  gt: int,
  gsz: wp.vec3,
  gp: wp.vec3,
  gR: wp.mat33,
  p: wp.vec3,
  empty_v: wp.array[wp.vec3],
  empty_vn: wp.array[wp.vec3],
  empty_i: wp.array[int],
  # Out:
  gap_out: wp.array[float],
):
  gap, _n, _liv, _lcw, _lniv = cc._pair_gap(
    empty_v,
    empty_vn,
    empty_i,
    empty_i,
    empty_i,
    int(cc.FlexPairType.FLEX_VERT_GEOM),
    wp.vec4i(0, 0, 0, 0),
    gt,
    gsz,
    0.0,
    gp,
    gR,
    wp.vec3(0.0, 0.0, 0.0),
    wp.vec3(0.0, 0.0, 0.0),
    wp.vec3(0.0, 0.0, 0.0),
    p,
    wp.vec3(0.0, 0.0, 0.0),
    wp.vec3(0.0, 0.0, 0.0),
    wp.vec3(0.0, 0.0, 0.0),
    -1,
    -1,
    -1,
  )
  gap_out[0] = gap


@wp.kernel
def _eval_geom_point_dist_kernel(
  # Model:
  mesh_vert: wp.array[wp.vec3],
  mesh_polynormal: wp.array[wp.vec3],
  mesh_polyvertadr: wp.array[int],
  mesh_polyvertnum: wp.array[int],
  mesh_polyvert: wp.array[int],
  # In:
  gt: int,
  gsz: wp.vec3,
  gp: wp.vec3,
  gR: wp.mat33,
  va: int,
  pa: int,
  pn: int,
  distmax: float,
  pos: wp.array[wp.vec3],
  # Out:
  dist_out: wp.array[float],
  normal_out: wp.array[wp.vec3],
):
  i = wp.tid()
  dist, n = cc._geom_point_dist_normal(
    mesh_vert,
    mesh_polynormal,
    mesh_polyvertadr,
    mesh_polyvertnum,
    mesh_polyvert,
    gt,
    gsz,
    gp,
    gR,
    pos[i],
    va,
    pa,
    pn,
    distmax,
  )
  dist_out[i] = dist
  normal_out[i] = n


class ContinuousCollisionTest(parameterized.TestCase):
  def test_point_triangle_distance_kernel(self):
    a = wp.vec3(0.0, 0.0, 0.0)
    b = wp.vec3(1.0, 0.0, 0.0)
    c = wp.vec3(0.0, 1.0, 0.0)
    p = wp.vec3(0.2, 0.2, 0.5)

    out_d = wp.full(1, wp.inf, dtype=float)
    out_cp = wp.full(1, wp.vec3(wp.inf, wp.inf, wp.inf), dtype=wp.vec3)
    out_w = wp.full(1, wp.vec3(wp.inf, wp.inf, wp.inf), dtype=wp.vec3)

    wp.launch(
      _eval_pt_tri_kernel,
      dim=1,
      inputs=[p, a, b, c],
      outputs=[out_d, out_cp, out_w],
    )

    np.testing.assert_allclose(out_d.numpy()[0], 0.5, atol=1e-5)
    np.testing.assert_allclose(out_cp.numpy()[0], [0.2, 0.2, 0.0], atol=1e-5)
    np.testing.assert_allclose(out_w.numpy()[0], [0.6, 0.2, 0.2], atol=1e-5)

  def test_segment_segment_distance_kernel(self):
    p1 = wp.vec3(-1.0, 0.0, 0.0)
    p2 = wp.vec3(1.0, 0.0, 0.0)
    q1 = wp.vec3(0.0, -1.0, 0.3)
    q2 = wp.vec3(0.0, 1.0, 0.3)

    out_d = wp.full(1, wp.inf, dtype=float)
    out_cp1 = wp.full(1, wp.vec3(wp.inf, wp.inf, wp.inf), dtype=wp.vec3)
    out_cp2 = wp.full(1, wp.vec3(wp.inf, wp.inf, wp.inf), dtype=wp.vec3)
    out_st = wp.full(1, wp.vec2(wp.inf, wp.inf), dtype=wp.vec2)

    wp.launch(
      _eval_seg_seg_kernel,
      dim=1,
      inputs=[p1, p2, q1, q2],
      outputs=[out_d, out_cp1, out_cp2, out_st],
    )

    np.testing.assert_allclose(out_d.numpy()[0], 0.3, atol=1e-5)
    np.testing.assert_allclose(out_cp1.numpy()[0], [0.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(out_cp2.numpy()[0], [0.0, 0.0, 0.3], atol=1e-5)
    np.testing.assert_allclose(out_st.numpy()[0], [0.5, 0.5], atol=1e-5)

  def test_geom_dist_mesh(self):
    """Verifies signed mesh distance and normal at face, edge, vertex, and interior points."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="box" vertex="-0.1 -0.1 -0.1  0.1 -0.1 -0.1  0.1 0.1 -0.1  -0.1 0.1 -0.1  -0.1 -0.1 0.1  0.1 -0.1 0.1  0.1 0.1 0.1  -0.1 0.1 0.1"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="box" pos="0.5 0 0"/>
        </worldbody>
      </mujoco>
      """
    )
    gp = wp.vec3(*d.geom_xpos.numpy()[0, 0])
    gR = wp.mat33(*mjd.geom_xmat[0])
    offset = np.array([0.5, 0.0, 0.0])
    query = np.array(
      [
        [0.0, 0.0, 0.3],
        [0.2, 0.0, 0.2],
        [0.2, 0.2, 0.2],
        [0.0, 0.0, 0.05],
      ]
    )
    pos = wp.array(query + offset, dtype=wp.vec3)
    dist = wp.full(4, wp.inf, dtype=float)
    normal = wp.full(4, wp.vec3(wp.inf, wp.inf, wp.inf), dtype=wp.vec3)
    wp.launch(
      _eval_geom_point_dist_kernel,
      dim=4,
      inputs=[
        m.mesh_vert,
        m.mesh_polynormal,
        m.mesh_polyvertadr,
        m.mesh_polyvertnum,
        m.mesh_polyvert,
        int(GeomType.MESH),
        wp.vec3(0.0, 0.0, 0.0),
        gp,
        gR,
        int(mjm.mesh_vertadr[0]),
        int(mjm.mesh_polyadr[0]),
        int(mjm.mesh_polynum[0]),
        1e30,
        pos,
      ],
      outputs=[dist, normal],
    )
    s2 = np.sqrt(0.5)
    s3 = np.sqrt(1.0 / 3.0)
    np.testing.assert_allclose(dist.numpy(), [0.2, np.sqrt(0.02), np.sqrt(0.03), -0.05], atol=1e-5)
    np.testing.assert_allclose(
      normal.numpy(),
      [[0.0, 0.0, 1.0], [s2, 0.0, s2], [s3, s3, s3], [0.0, 0.0, 1.0]],
      atol=1e-5,
    )

  def test_geom_dist_cylinder_and_ellipsoid(self):
    """Verifies signed distance and outward normal for rotated cylinder and ellipsoid geoms."""
    _, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="cylinder" size="0.1 0.05" pos="0.2 -0.1 0.3" euler="15 -20 30"/>
          <geom type="ellipsoid" size="0.12 0.08 0.05" pos="-0.1 0.2 0.15" euler="-10 25 -15"/>
        </worldbody>
      </mujoco>
      """
    )
    xpos_np = d.geom_xpos.numpy()[0]
    xmat_np = mjd.geom_xmat.reshape(-1, 3, 3)
    gsz_np = m.geom_size.numpy()[0]

    # Cylinder queries in local frame: barrel, cap, rim, interior barrel, and interior cap.
    gp_c = xpos_np[0]
    gR_c = xmat_np[0]
    cyl_local = np.array(
      [
        [0.13, 0.0, 0.02],
        [0.03, -0.04, -0.09],
        [0.13, 0.0, 0.09],
        [0.095, 0.0, 0.01],
        [0.03, 0.0, 0.045],
      ]
    )
    cyl_world = wp.array(gp_c + cyl_local @ gR_c.T, dtype=wp.vec3)
    dist_c = wp.full(5, wp.inf, dtype=float)
    norm_c = wp.full(5, wp.vec3(wp.inf, wp.inf, wp.inf), dtype=wp.vec3)
    wp.launch(
      _eval_geom_point_dist_kernel,
      dim=5,
      inputs=[
        m.mesh_vert,
        m.mesh_polynormal,
        m.mesh_polyvertadr,
        m.mesh_polyvertnum,
        m.mesh_polyvert,
        int(GeomType.CYLINDER),
        wp.vec3(*gsz_np[0]),
        wp.vec3(*gp_c),
        wp.mat33(*gR_c.flatten()),
        -1,
        -1,
        -1,
        1e30,
        cyl_world,
      ],
      outputs=[dist_c, norm_c],
    )
    expected_dist_c = [0.03, 0.04, 0.05, -0.005, -0.005]
    expected_norm_c_loc = np.array(
      [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.6, 0.0, 0.8],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
      ]
    )
    np.testing.assert_allclose(dist_c.numpy(), expected_dist_c, atol=1e-5)
    np.testing.assert_allclose(norm_c.numpy(), expected_norm_c_loc @ gR_c.T, atol=1e-5)

    # Ellipsoid queries: exterior along known normal ray, interior penetration, and distmax cutoff.
    gp_e = xpos_np[1]
    gR_e = xmat_np[1]
    a = gsz_np[1]
    u = np.array([0.5, -0.5, np.sqrt(0.5)])
    surf = a * u
    n_surf = (surf / (a * a)) / np.linalg.norm(surf / (a * a))
    ell_local = np.array(
      [
        surf + 0.025 * n_surf,
        [0.06, 0.0, 0.0],
        [0.5, 0.0, 0.0],
      ]
    )
    ell_world = wp.array(gp_e + ell_local @ gR_e.T, dtype=wp.vec3)
    dist_e = wp.full(3, wp.inf, dtype=float)
    norm_e = wp.full(3, wp.vec3(wp.inf, wp.inf, wp.inf), dtype=wp.vec3)
    wp.launch(
      _eval_geom_point_dist_kernel,
      dim=3,
      inputs=[
        m.mesh_vert,
        m.mesh_polynormal,
        m.mesh_polyvertadr,
        m.mesh_polyvertnum,
        m.mesh_polyvert,
        int(GeomType.ELLIPSOID),
        wp.vec3(*a),
        wp.vec3(*gp_e),
        wp.mat33(*gR_e.flatten()),
        -1,
        -1,
        -1,
        0.1,
        ell_world,
      ],
      outputs=[dist_e, norm_e],
    )
    dist_e_np = dist_e.numpy()
    norm_e_np = norm_e.numpy()
    np.testing.assert_allclose(dist_e_np[0], 0.025, atol=1e-5)
    np.testing.assert_allclose(norm_e_np[0], gR_e @ n_surf, atol=1e-5)
    np.testing.assert_allclose(dist_e_np[1], (0.5 - 1.0) * 0.05, atol=1e-5)
    np.testing.assert_allclose(norm_e_np[1], gR_e @ np.array([1.0, 0.0, 0.0]), atol=1e-5)
    self.assertGreater(dist_e_np[2], 1e20)

  @parameterized.parameters(1, 2)
  def test_ipc_advance_toi(self, nworld):
    """Verifies conservative advancement stops an approaching vertex at 20% of its initial gap."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.001" mass="0.05" pos="0 0 0.01">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    xfree = d.flexvert_xpos.numpy()
    x = xfree.copy()
    x[:, :, 2] -= 0.05
    if nworld == 2:
      xfree[1, :, 2] += 1.0
      x[1, :, 2] = xfree[1, :, 2] - 0.01
    ws = ipc._get_ipc_workspace(m, d)
    ws.world_done.zero_()
    ws.xfree.assign(xfree)
    ws.x.assign(x)
    cc.ipc_update_geom_features(m, d, ws)
    cc.ipc_discover_candidates(m, d, ws, ws.xfree, ws.xfree, ws.x, 3.0 * ipc.IPC_GHAT, ipc.IPC_GHAT)
    ws.alpha_min.fill_(wp.inf)
    cc.ipc_advance(m, d, ws)

    ncand = int(ws.ncand.numpy()[0])
    self.assertGreater(ncand, 0)
    g0 = float(np.min(ws.cand_ld0.numpy()[0, :ncand]))
    alpha = float(ws.alpha_min.numpy()[0])
    np.testing.assert_allclose(alpha, 0.8 * g0 / 0.05, rtol=1e-2)
    if nworld == 2:
      self.assertEqual(int(ws.ncand.numpy()[1]), 0)
      self.assertEqual(float(ws.alpha_min.numpy()[1]), 1.0)

  @parameterized.parameters(1, 2)
  def test_flex_edge_edge_candidates(self, nworld):
    """Verifies FLEX_EDGE_EDGE candidates between crossing edges of two flexes."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <flexcomp name="a" type="grid" count="2 2 1" spacing="0.1 0.1 1" radius="0.001" mass="0.05">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="b" type="grid" count="2 2 1" spacing="0.1 0.1 1" radius="0.001" mass="0.05" pos="0 0 0.002" euler="0 0 45">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      fv = d.flexvert_xpos.numpy()
      fv[1, 4:, 2] += 1.0
      d.flexvert_xpos.assign(fv)
    ws = ipc._get_ipc_workspace(m, d)
    ws.world_done.zero_()
    ws.ncand.fill_(-1)
    cc.ipc_update_geom_features(m, d, ws)
    cc.ipc_discover_candidates(m, d, ws, d.flexvert_xpos, d.flexvert_xpos, d.flexvert_xpos, 3.0 * ipc.IPC_GHAT, ipc.IPC_GHAT)

    ncand = int(ws.ncand.numpy()[0])
    types = ws.cand_type.numpy()[0, :ncand]
    idxs = ws.cand_idx.numpy()[0, :ncand]
    ee = idxs[types == int(cc.FlexPairType.FLEX_EDGE_EDGE)]
    self.assertGreater(len(ee), 0)
    vflex = m.flex_vertflexid.numpy()
    for a1, b1, a2, b2 in ee:
      self.assertNotEqual(vflex[a1], vflex[a2])
      self.assertEqual(vflex[a1], vflex[b1])
      self.assertEqual(vflex[a2], vflex[b2])
    self.assertEqual(len({tuple(sorted(((a1, b1), (a2, b2)))) for a1, b1, a2, b2 in ee}), len(ee))
    if nworld == 2:
      self.assertEqual(int(ws.ncand.numpy()[1]), 0)

  @parameterized.parameters(1, 2)
  def test_ipc_topology_and_candidates(self, nworld):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.004"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      fv = d.flexvert_xpos.numpy()
      fv[1, :, 2] += 1.0
      d.flexvert_xpos.assign(fv)
    ws = ipc._get_ipc_workspace(m, d)
    ws.fidx.fill_(-1)
    ws.aset_type.fill_(-1)
    ipc._ipc_init_topology(m, d, ws)
    cc.ipc_update_geom_features(m, d, ws)
    cc.ipc_discover_candidates(m, d, ws, d.flexvert_xpos, d.flexvert_xpos, d.flexvert_xpos, 1e30, 1e30)
    ipc._ipc_seed_active_set(m, d, ws)

    self.assertTrue(m.has_2d_flex)
    self.assertEqual(m.nflexvert, 9)
    self.assertEqual(int((ws.fidx.numpy() >= 0).sum()), 9)
    self.assertGreater(int(ws.naset.numpy()[0]), 0)
    if nworld == 2:
      self.assertEqual(int(ws.naset.numpy()[1]), 0)

  @parameterized.parameters(1, 2)
  def test_advance_wfree_kernel(self, nworld):
    nv = 6
    own = wp.array([True] * nv, dtype=bool)
    is_throttled = wp.array([True] * nv, dtype=bool)
    alpha_vals = [0.5 if w == 0 else 0.25 for w in range(nworld)]
    alpha_min = wp.array(alpha_vals, dtype=float)
    last_ls_alpha = wp.array([1.0] * nworld, dtype=float)
    newton_converged = wp.array([0] * nworld, dtype=int)

    w_np = np.array([[1.0 + w, 2.0 + w, 3.0 + w, 4.0 + w, 5.0 + w, 6.0 + w] for w in range(nworld)], dtype=np.float32)
    w = wp.array(w_np, dtype=float)
    wfree = wp.zeros((nworld, nv), dtype=float)
    beta = wp.zeros(nworld, dtype=float)
    world_done = wp.zeros(nworld, dtype=int)
    stall = wp.full(nworld, -1, dtype=int)

    wp.launch(
      ipc._ipc_advance_wfree_kernel,
      dim=(nworld, nv),
      inputs=[own, is_throttled, alpha_min, w, world_done],
      outputs=[wfree],
    )
    wp.launch(
      ipc._ipc_advance_world_state_kernel,
      dim=nworld,
      inputs=[alpha_min, last_ls_alpha, newton_converged],
      outputs=[beta, world_done, stall],
    )

    wfree_np = wfree.numpy()
    beta_np = beta.numpy()
    world_done_np = world_done.numpy()
    stall_np = stall.numpy()
    for w_idx in range(nworld):
      np.testing.assert_allclose(wfree_np[w_idx], alpha_vals[w_idx] * w_np[w_idx], atol=1e-5)
      np.testing.assert_allclose(beta_np[w_idx], alpha_vals[w_idx], atol=1e-5)
      self.assertEqual(world_done_np[w_idx], 0)
      self.assertEqual(stall_np[w_idx], 0)

  def test_geom_distance_kernel(self):
    empty_v = wp.zeros(0, dtype=wp.vec3)
    empty_vn = wp.zeros(0, dtype=wp.vec3)
    empty_i = wp.zeros(0, dtype=int)
    out_gap = wp.full(1, wp.inf, dtype=float)

    def eval_gap(gt, gsz, gp, gR, p):
      out_gap.fill_(wp.inf)
      wp.launch(
        _eval_geom_dist_kernel,
        dim=1,
        inputs=[gt, gsz, gp, gR, p, empty_v, empty_vn, empty_i],
        outputs=[out_gap],
      )
      return float(out_gap.numpy()[0])

    gR_id = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    # Box half-extents 0.1 in x, y, z
    gap_box = eval_gap(
      int(GeomType.BOX),
      wp.vec3(0.1, 0.1, 0.1),
      wp.vec3(0.0, 0.0, 0.0),
      gR_id,
      wp.vec3(0.5, 0.0, 0.0),
    )
    self.assertAlmostEqual(gap_box, 0.4, places=5)

    # Box interior point
    gap_box_int = eval_gap(
      int(GeomType.BOX),
      wp.vec3(0.1, 0.1, 0.1),
      wp.vec3(0.0, 0.0, 0.0),
      gR_id,
      wp.vec3(0.0, 0.0, 0.0),
    )
    self.assertAlmostEqual(gap_box_int, -0.1, places=5)

    # Sphere radius 0.1 at (1, 0, 0)
    gap_sph = eval_gap(
      int(GeomType.SPHERE),
      wp.vec3(0.1, 0.0, 0.0),
      wp.vec3(1.0, 0.0, 0.0),
      gR_id,
      wp.vec3(1.3, 0.0, 0.0),
    )
    self.assertAlmostEqual(gap_sph, 0.2, places=5)

    # Plane at z = -1.0 with normal +z
    gap_pl = eval_gap(
      int(GeomType.PLANE),
      wp.vec3(0.0, 0.0, 0.0),
      wp.vec3(0.0, 0.0, -1.0),
      gR_id,
      wp.vec3(0.3, -0.2, 0.0),
    )
    self.assertAlmostEqual(gap_pl, 1.0, places=5)

    # Capsule radius 0.05, half-height 0.2 along z at origin
    gap_cap = eval_gap(
      int(GeomType.CAPSULE),
      wp.vec3(0.05, 0.2, 0.0),
      wp.vec3(0.0, 0.0, 0.0),
      gR_id,
      wp.vec3(0.15, 0.0, 0.0),
    )
    self.assertAlmostEqual(gap_cap, 0.10, places=5)

  @parameterized.parameters(1, 2)
  def test_ipc_reach_filtering(self, nworld):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <flexcomp name="cloth1" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="cloth2" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 1.0">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    ws = ipc._get_ipc_workspace(m, d)
    cc.ipc_update_geom_features(m, d, ws)

    # Zero displacement prunes cloths 1.0m apart
    ws.aset_type.fill_(-1)
    cc.ipc_discover_candidates(m, d, ws, d.flexvert_xpos, d.flexvert_xpos, d.flexvert_xpos, 0.08, 0.08)
    ipc._ipc_seed_active_set(m, d, ws)
    naset_np = ws.naset.numpy()
    for w in range(nworld):
      self.assertEqual(int(naset_np[w]), 0)

    # Large displacement sweeping cloth2 toward cloth1 in world 0 admits inter-flex candidate pairs
    dto_np = d.flexvert_xpos.numpy().copy()
    dto_np[0, 4:, 2] = 0.0
    dto = wp.array(dto_np, dtype=wp.vec3, device=d.flexvert_xpos.device)
    ws.aset_type.fill_(-1)
    cc.ipc_discover_candidates(m, d, ws, d.flexvert_xpos, d.flexvert_xpos, dto, 1e30, 1e30)
    ipc._ipc_seed_active_set(m, d, ws)
    self.assertGreater(int(ws.naset.numpy()[0]), 0)
    if nworld == 2:
      self.assertEqual(int(ws.naset.numpy()[1]), 0)

  @parameterized.parameters(1, 2)
  def test_ipc_static_geom_ignores_body_filters(self, nworld):
    """Verifies flex vs static geom candidates ignore body exclude rules, matching MuJoCo C."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <body name="obstacle">
            <geom type="box" size="0.1 0.1 0.1"/>
          </body>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.102">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
        <contact>
          <exclude body1="obstacle" body2="cloth_0"/>
          <exclude body1="obstacle" body2="cloth_1"/>
          <exclude body1="obstacle" body2="cloth_2"/>
          <exclude body1="obstacle" body2="cloth_3"/>
        </contact>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      fv = d.flexvert_xpos.numpy()
      fv[1, :, 2] += 1.0
      d.flexvert_xpos.assign(fv)
    ws = ipc._get_ipc_workspace(m, d)
    ws.naset.fill_(-1)
    cc.ipc_update_geom_features(m, d, ws)
    cc.ipc_discover_candidates(m, d, ws, d.flexvert_xpos, d.flexvert_xpos, d.flexvert_xpos, 3.0 * ipc.IPC_GHAT, ipc.IPC_GHAT)
    ipc._ipc_seed_active_set(m, d, ws)
    self.assertGreater(int(ws.naset.numpy()[0]), 0)
    if nworld == 2:
      self.assertEqual(int(ws.naset.numpy()[1]), 0)

  @parameterized.parameters(1, 2)
  def test_ipc_static_geom_retained(self, nworld):
    """Verifies that static geoms are discovered in candidate pairs when approached."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="sphere" size="0.3" pos="0 0 0.3"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.88">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    ws = ipc._get_ipc_workspace(m, d)
    ws.aset_type.fill_(-1)
    cc.ipc_update_geom_features(m, d, ws)
    dto_np = d.flexvert_xpos.numpy().copy()
    dto_np[0, :, 2] -= 0.30
    dto = wp.array(dto_np, dtype=wp.vec3, device=d.flexvert_xpos.device)
    cc.ipc_discover_candidates(m, d, ws, d.flexvert_xpos, d.flexvert_xpos, dto, 0.08, 0.08)
    ipc._ipc_seed_active_set(m, d, ws)
    naset = int(ws.naset.numpy()[0])
    pair_type = ws.aset_type.numpy()[0, :naset]
    # 4 vertices vs 1 static sphere = 4 FLEX_VERT_GEOM pairs plus 2 GEOM_CORNER_TRI pairs
    self.assertEqual((pair_type == int(cc.FlexPairType.FLEX_VERT_GEOM)).sum(), 4)
    self.assertEqual(naset, 6)
    if nworld == 2:
      self.assertEqual(int(ws.naset.numpy()[1]), 0)

  @parameterized.parameters(1, 2)
  def test_flex_flex_midsurface_contact_admitted(self, nworld):
    """Verifies flex-flex pairs use midsurface offset for admission and r_min for standoff."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <flexcomp name="c1" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.001" mass="0.05">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="c2" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.002" mass="0.05" pos="0 0 0.0031">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      fv = d.flexvert_xpos.numpy()
      fv[1, :, 2] += 0.001
      d.flexvert_xpos.assign(fv)
    ws = ipc._get_ipc_workspace(m, d)
    ws.aset_type.fill_(-1)
    ws.aset_standoff.fill_(wp.inf)
    cc.ipc_update_geom_features(m, d, ws)
    cc.ipc_discover_candidates(m, d, ws, d.flexvert_xpos, d.flexvert_xpos, d.flexvert_xpos, -1e30, -1e30)
    ipc._ipc_seed_active_set(m, d, ws)

    naset_np = ws.naset.numpy()
    types_np = ws.aset_type.numpy()
    standoffs_np = ws.aset_standoff.numpy()
    for w in range(nworld):
      naset_w = int(naset_np[w])
      self.assertGreater(naset_w, 0)
      types = types_np[w, :naset_w]
      standoffs = standoffs_np[w, :naset_w]
      flex_flex_idx = np.where(types == int(cc.FlexPairType.FLEX_VERT_TRI))[0]
      self.assertGreater(len(flex_flex_idx), 0)
      for idx in flex_flex_idx:
        self.assertAlmostEqual(float(standoffs[idx]), 0.001, places=6)

  @parameterized.parameters(1, 2)
  def test_dynamic_geom_corners_and_edges(self, nworld):
    """Verifies box corners and edges are dynamically transformed per world."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="box" type="box" size="0.1 0.2 0.3"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.35">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      gxpos = d.geom_xpos.numpy()
      gxpos[1, 0] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
      d.geom_xpos.assign(gxpos)

    ws = ipc._get_ipc_workspace(m, d)
    ws.ngv.fill_(-1)
    ws.nge.fill_(-1)
    ws.geom_corners.fill_(wp.vec3(wp.inf, wp.inf, wp.inf))
    ws.geom_edges.fill_(wp.vec3(wp.inf, wp.inf, wp.inf))
    ipc._ipc_init_topology(m, d, ws)
    cc.ipc_update_geom_features(m, d, ws)

    ngv_np = ws.ngv.numpy()
    nge_np = ws.nge.numpy()
    for w in range(nworld):
      self.assertEqual(int(ngv_np[w]), 8)
      self.assertEqual(int(nge_np[w]), 12)

    corners_np = ws.geom_corners.numpy()[:, :8]
    edges_np = ws.geom_edges.numpy()[:, :12]
    np.testing.assert_allclose(np.abs(corners_np[0]), np.broadcast_to([0.1, 0.2, 0.3], (8, 3)), atol=1e-6)
    for e in range(12):
      edge_len = float(np.linalg.norm(edges_np[0, e, 1] - edges_np[0, e, 0]))
      self.assertTrue(any(abs(edge_len - want) < 1e-5 for want in (0.2, 0.4, 0.6)))
    if nworld == 2:
      np.testing.assert_allclose(corners_np[1] - corners_np[0], np.broadcast_to([1.0, 2.0, 3.0], (8, 3)), atol=1e-5)

  @parameterized.parameters(1, 2)
  def test_ipc_candidates_midstep_discovery(self, nworld):
    """Verifies ipc_discover_candidates discovers new candidates mid-step when fsweep expands."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.05">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    ws = ipc._get_ipc_workspace(m, d)
    ipc._ipc_init_topology(m, d, ws)
    cc.ipc_update_geom_features(m, d, ws)

    x = d.flexvert_xpos
    # At z = 0.05 with zero fsweep, cloth is outside band -> 0 admitted
    ws.ncand.fill_(-1)
    ws.naset.fill_(-1)
    cc.ipc_discover_candidates(m, d, ws, x, x, x, -1e30, -1e30)
    ipc._ipc_seed_active_set(m, d, ws)
    self.assertEqual(int(ws.naset.numpy().sum()), 0)

    # With dto moving vertices by -0.046m in world 0, dl/fsweep expands bound in world 0
    dto_np = x.numpy().copy()
    dto_np[0, :, 2] -= 0.046
    if nworld == 2:
      dto_np[1, :, 2] -= 0.01
    dto = wp.array(dto_np, dtype=wp.vec3, device=x.device)
    ws.ncand.fill_(-1)
    cc.ipc_discover_candidates(m, d, ws, x, x, dto, 0.0, 0.002)
    self.assertEqual(int(ws.ncand.numpy()[0]), 4)
    if nworld == 2:
      self.assertEqual(int(ws.ncand.numpy()[1]), 0)

  def test_pinned_carrier_must_translate(self):
    """Verifies put_model rejects non-slide carriers and free vertices on jointed bodies in IPC."""
    with self.assertRaisesRegex(ValueError, "not a slide"):
      test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" solver="CG">
            <flag ipc="enable"/>
          </option>
          <worldbody>
            <body name="carrier" pos="0 0 0.5">
              <joint axis="0 1 0"/>
              <geom size="0.02" mass="0.1"/>
              <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05">
                <pin id="0"/>
              </flexcomp>
            </body>
          </worldbody>
        </mujoco>
        """
      )

    with self.assertRaisesRegex(ValueError, "free vertices under a jointed body"):
      test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" solver="CG">
            <flag ipc="enable"/>
          </option>
          <worldbody>
            <body name="carrier" pos="0 0 0.5">
              <joint type="slide" axis="1 0 0"/>
              <geom size="0.02" mass="0.1"/>
              <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05">
                <pin id="0"/>
              </flexcomp>
            </body>
          </worldbody>
        </mujoco>
        """
      )

  @parameterized.parameters(1, 2)
  def test_ipc_candidate_overflow(self, nworld):
    """Verifies candidate discovery sets OverflowType.BROADPHASE when nccdmax is exceeded."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.004">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=2,
    )
    if nworld == 2:
      fv = d.flexvert_xpos.numpy()
      fv[1, :, 2] += 1.0
      d.flexvert_xpos.assign(fv)
    ws = ipc._get_ipc_workspace(m, d)
    self.assertEqual(ws.max_aset, 2)
    self.assertEqual(ws.max_cand, 2)
    d.overflow.zero_()
    ws.ncand.fill_(-1)
    cc.ipc_update_geom_features(m, d, ws)
    cc.ipc_discover_candidates(m, d, ws, d.flexvert_xpos, d.flexvert_xpos, d.flexvert_xpos, 1e30, 1e30)
    self.assertGreater(int(ws.ncand.numpy()[0]), ws.max_cand)
    self.assertTrue(bool(int(d.overflow.numpy()[0]) & int(OverflowType.BROADPHASE)))
    if nworld == 2:
      self.assertEqual(int(ws.ncand.numpy()[1]), 0)
      self.assertEqual(int(d.overflow.numpy()[1]), 0)

  @parameterized.parameters(1, 2)
  def test_multi_instance_mesh_features_and_overflow(self, nworld):
    """Verifies per-geom-instance mesh feature capacity and overflow reporting."""
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    verts = []
    for z in (-0.02, 0.02):
      for a in angles:
        verts.append(f"{0.1 * np.cos(a):.6f} {0.1 * np.sin(a):.6f} {z:.6f}")
    vert_str = "  ".join(verts)

    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <asset>
          <mesh name="prism" vertex="{vert_str}"/>
        </asset>
        <worldbody>
          <geom name="p0" type="mesh" mesh="prism" pos="-0.3 0 0"/>
          <geom name="p1" type="mesh" mesh="prism"/>
          <geom name="p2" type="mesh" mesh="prism" pos="0.3 0 0"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.05">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    ws = ipc._get_ipc_workspace(m, d)
    d.overflow.zero_()
    ws.geom_corners.fill_(wp.vec3(wp.inf))
    ws.geom_edges.fill_(wp.vec3(wp.inf))
    cc.ipc_update_geom_features(m, d, ws)

    ngv_np = ws.ngv.numpy()
    nge_np = ws.nge.numpy()
    overflow_np = d.overflow.numpy()
    corner_geom_np = ws.corner_geom.numpy()
    edge_geom_np = ws.edge_geom.numpy()
    for w in range(nworld):
      self.assertEqual(int(ngv_np[w]), 96)
      self.assertEqual(int(nge_np[w]), 144)
      self.assertEqual(int(overflow_np[w]), 0)
      corner_geoms = corner_geom_np[w, :96]
      edge_geoms = edge_geom_np[w, :144]
      self.assertEqual([int((corner_geoms == gi).sum()) for gi in range(3)], [32, 32, 32])
      self.assertEqual([int((edge_geoms == gi).sum()) for gi in range(3)], [48, 48, 48])

    # Undersized feature buffers report OverflowType.BROADPHASE and preserve unclamped counts
    ws.max_ngv = 56
    ws.max_nge = 132
    ws.geom_corner_loc = wp.empty((nworld, 56), dtype=wp.vec3, device=d.qpos.device)
    ws.geom_corners = wp.empty((nworld, 56), dtype=wp.vec3, device=d.qpos.device)
    ws.corner_geom = wp.empty((nworld, 56), dtype=int, device=d.qpos.device)
    ws.geom_edge_loc = wp.empty((nworld, 132, 2), dtype=wp.vec3, device=d.qpos.device)
    ws.geom_edges = wp.empty((nworld, 132, 2), dtype=wp.vec3, device=d.qpos.device)
    ws.edge_geom = wp.empty((nworld, 132), dtype=int, device=d.qpos.device)

    d.overflow.zero_()
    ipc._ipc_init_topology(m, d, ws)
    cc.ipc_update_geom_features(m, d, ws)
    ngv_np = ws.ngv.numpy()
    nge_np = ws.nge.numpy()
    overflow_np = d.overflow.numpy()
    for w in range(nworld):
      self.assertEqual(int(ngv_np[w]), 96)
      self.assertEqual(int(nge_np[w]), 144)
      self.assertTrue(bool(int(overflow_np[w]) & int(OverflowType.BROADPHASE)))

  @parameterized.parameters(1, 2)
  def test_ipc_discover_candidates_same_body(self, nworld):
    """Verifies cross-flex candidates sharing a rigid body (sameBody) are filtered out."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <flexcomp name="c1" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.001" mass="0.05">
            <contact selfcollide="none"/>
            <pin id="0"/>
          </flexcomp>
          <flexcomp name="c2" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.002" mass="0.05" pos="0 0 0.0031">
            <contact selfcollide="none"/>
            <pin id="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      fv = d.flexvert_xpos.numpy()
      fv[1, 4:, 2] += 1.0
      d.flexvert_xpos.assign(fv)
    ws = ipc._get_ipc_workspace(m, d)
    ws.ncand.fill_(-1)
    cc.ipc_update_geom_features(m, d, ws)
    cc.ipc_discover_candidates(m, d, ws, d.flexvert_xpos, d.flexvert_xpos, d.flexvert_xpos, -1e30, -1e30)

    ncand0 = int(ws.ncand.numpy()[0])
    self.assertGreater(ncand0, 0)
    cand_types = ws.cand_type.numpy()[0, :ncand0]
    cand_idxs = ws.cand_idx.numpy()[0, :ncand0]
    vbody = m.flex_vertbodyid.numpy()
    for t, idx in zip(cand_types, cand_idxs):
      if t == int(cc.FlexPairType.FLEX_VERT_TRI):
        v, v0, v1, v2 = idx
        if vbody[v] >= 0:
          self.assertNotIn(vbody[v], (vbody[v0], vbody[v1], vbody[v2]))
      elif t == int(cc.FlexPairType.FLEX_EDGE_EDGE):
        a1, b1, a2, b2 = idx
        for va in (a1, b1):
          if vbody[va] >= 0:
            self.assertNotIn(vbody[va], (vbody[a2], vbody[b2]))
    if nworld == 2:
      self.assertEqual(int(ws.ncand.numpy()[1]), 0)

  @parameterized.parameters(1, 2)
  def test_flex_bvh_matches_all_pairs(self, nworld):
    """Verifies flex BVH broadphase matches all-pairs for intra/inter-flex and mixed-dim models."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="7 7 1" spacing="0.01 0.01 1" radius="0.001" mass="0.05"/>
          <flexcomp name="patch" type="grid" count="4 4 1" spacing="0.01 0.01 1" radius="0.001" mass="0.02" pos="0.005 0.005 0.003"/>
          <flexcomp name="rod" type="grid" dim="1" count="3 1 1" spacing="0.02 1 1" radius="0.001" mass="0.01" pos="0.5 0 0"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    # Fold cloth right half over left (intra-flex) and shift patch in world 1 (inter-flex)
    fv = d.flexvert_xpos.numpy()
    va_cloth, vn_cloth = int(mjm.flex_vertadr[0]), int(mjm.flex_vertnum[0])
    va_patch, vn_patch = int(mjm.flex_vertadr[1]), int(mjm.flex_vertnum[1])
    for w in range(nworld):
      cloth_v = fv[w, va_cloth : va_cloth + vn_cloth]
      right = cloth_v[:, 0] > 1e-6
      cloth_v[right, 0] *= -1.0
      cloth_v[right, 2] += 0.002 * (w + 1)
      fv[w, va_patch : va_patch + vn_patch, 2] += 0.002 * w
    d.flexvert_xpos.assign(fv)
    flexflex = (int(cc.FlexPairType.FLEX_VERT_TRI), int(cc.FlexPairType.FLEX_EDGE_EDGE))

    ws = ipc._get_ipc_workspace(m, d)
    ws.world_done.zero_()
    cc.ipc_update_geom_features(m, d, ws)
    bvh = self._collect_flex_candidates(m, d, ws, d.flexvert_xpos, nworld, use_bvh=True)
    all_pairs = self._collect_flex_candidates(m, d, ws, d.flexvert_xpos, nworld, use_bvh=False)

    # Non-2D flex BVH leaf slots must remain finite after refit
    self.assertTrue(np.all(np.isfinite(ws.bvh_lower.numpy())))
    self.assertTrue(np.all(np.isfinite(ws.bvh_upper.numpy())))

    for w in range(nworld):
      self.assertGreater(len(bvh[w]), 0)
      self.assertEqual(bvh[w], all_pairs[w])
    for t in flexflex:
      self.assertTrue(any(c[0] == t for c in bvh[0]))
    # Verify both intra-flex (cloth-cloth) and inter-flex (cloth-patch) candidates are discovered
    v_flex = np.full(mjm.nflexvert, -1, dtype=int)
    for f in range(mjm.nflex):
      v_flex[mjm.flex_vertadr[f] : mjm.flex_vertadr[f] + mjm.flex_vertnum[f]] = f
    for t in flexflex:
      self.assertTrue(any(c[0] == t and v_flex[c[1][0]] == v_flex[c[1][2]] for c in bvh[0]))
      self.assertTrue(any(c[0] == t and v_flex[c[1][0]] != v_flex[c[1][2]] for c in bvh[0]))
    if nworld == 2:
      self.assertNotEqual(len(bvh[0]), len(bvh[1]))

  @staticmethod
  def _collect_flex_candidates(m, d, ws, dto, nworld: int, use_bvh: bool):
    """Runs IPC broadphase and returns sorted flex-flex candidate tuples per world."""
    flexflex = (int(cc.FlexPairType.FLEX_VERT_TRI), int(cc.FlexPairType.FLEX_EDGE_EDGE))
    d.overflow.zero_()
    ws.ncand.fill_(-1)
    cc.ipc_discover_candidates(
      m,
      d,
      ws,
      d.flexvert_xpos,
      d.flexvert_xpos,
      dto,
      3.0 * ipc.IPC_GHAT,
      ipc.IPC_GHAT,
      use_bvh=use_bvh,
    )
    ncand = ws.ncand.numpy()
    ctypes = ws.cand_type.numpy()
    cidxs = ws.cand_idx.numpy()
    cld0 = ws.cand_ld0.numpy()
    return [
      sorted((int(ctypes[w, c]), tuple(cidxs[w, c]), float(cld0[w, c])) for c in range(ncand[w]) if ctypes[w, c] in flexflex)
      for w in range(nworld)
    ]

  def test_flex_bvh_matches_all_pairs_swept_and_world_done(self):
    """Verifies BVH traversal matches brute-force with swept motion, rigid flex, and world_done."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="6 6 1" spacing="0.01 0.01 1" radius="0.001" mass="0.05"/>
          <flexcomp name="patch" type="grid" count="4 4 1" spacing="0.01 0.01 1" radius="0.001" mass="0.02" pos="0.005 0.005 0.005"/>
          <body name="rigid_shell" pos="0 0 -0.004">
            <flexcomp name="tray" type="grid" count="4 4 1" spacing="0.015 0.015 1" radius="0.001" rigid="true"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
    )
    # Give distinct swept displacements (dfrom != dto) across worlds
    x_np = d.flexvert_xpos.numpy().copy()
    dto_np = x_np.copy()
    va_cloth, vn_cloth = int(mjm.flex_vertadr[0]), int(mjm.flex_vertnum[0])
    va_patch, vn_patch = int(mjm.flex_vertadr[1]), int(mjm.flex_vertnum[1])
    dto_np[0, va_cloth : va_cloth + vn_cloth, 2] -= 0.005
    dto_np[0, va_patch : va_patch + vn_patch, 2] -= 0.007
    dto_np[1, va_cloth : va_cloth + vn_cloth, 2] -= 0.003
    dto_np[1, va_patch : va_patch + vn_patch, 0] += 0.006
    dto = wp.array(dto_np, dtype=wp.vec3, device=d.flexvert_xpos.device)
    flexflex = (int(cc.FlexPairType.FLEX_VERT_TRI), int(cc.FlexPairType.FLEX_EDGE_EDGE))

    ws = ipc._get_ipc_workspace(m, d)
    ws.world_done.zero_()
    cc.ipc_update_geom_features(m, d, ws)
    bvh = self._collect_flex_candidates(m, d, ws, dto, 2, use_bvh=True)
    self.assertEqual(int(np.bitwise_or.reduce(d.overflow.numpy())), 0)
    brute = self._collect_flex_candidates(m, d, ws, dto, 2, use_bvh=False)
    for w in range(2):
      self.assertGreater(len(bvh[w]), 0)
      self.assertEqual(bvh[w], brute[w])
    self.assertNotEqual(bvh[0], bvh[1])
    for t in flexflex:
      self.assertTrue(any(c[0] == t for c in bvh[0]))

    # Marking world 0 done skips BVH candidate discovery for world 0 while world 1 still matches
    ws.world_done.assign(np.array([True, False], dtype=bool))
    bvh_skip = self._collect_flex_candidates(m, d, ws, dto, 2, use_bvh=True)
    self.assertEqual(len(bvh_skip[0]), 0)
    self.assertEqual(bvh_skip[1], brute[1])

  @parameterized.parameters(1, 2)
  def test_capsule_box_feature_partial_overflow(self, nworld):
    """Verifies capsule/box feature extraction initializes slots up to capacity."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="capsule" size="0.05 0.2"/>
          <geom type="box" size="0.1 0.1 0.1" pos="0.3 0 0"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.5">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    ws = ipc._get_ipc_workspace(m, d)
    # 1 capsule (2 corners, 1 edge) + 1 box (8 corners, 12 edges) = 10 corners, 13 edges
    for max_c, max_e in [(1, 1), (5, 6)]:
      ws.max_ngv = max_c
      ws.max_nge = max_e
      ws.geom_corner_loc = wp.full((nworld, max_c), wp.vec3(wp.inf), dtype=wp.vec3, device=d.qpos.device)
      ws.geom_corners = wp.full((nworld, max_c), wp.vec3(wp.inf), dtype=wp.vec3, device=d.qpos.device)
      ws.corner_geom = wp.full((nworld, max_c), -1, dtype=int, device=d.qpos.device)
      ws.geom_edge_loc = wp.full((nworld, max_e, 2), wp.vec3(wp.inf), dtype=wp.vec3, device=d.qpos.device)
      ws.geom_edges = wp.full((nworld, max_e, 2), wp.vec3(wp.inf), dtype=wp.vec3, device=d.qpos.device)
      ws.edge_geom = wp.full((nworld, max_e), -1, dtype=int, device=d.qpos.device)

      d.overflow.zero_()
      ipc._ipc_init_topology(m, d, ws)
      cc.ipc_update_geom_features(m, d, ws)
      ngv_np = ws.ngv.numpy()
      nge_np = ws.nge.numpy()
      overflow_np = d.overflow.numpy()
      geom_corners_np = ws.geom_corners.numpy()
      corner_geom_np = ws.corner_geom.numpy()
      geom_edges_np = ws.geom_edges.numpy()
      edge_geom_np = ws.edge_geom.numpy()
      for w in range(nworld):
        self.assertEqual(int(ngv_np[w]), 10)
        self.assertEqual(int(nge_np[w]), 13)
        self.assertTrue(bool(int(overflow_np[w]) & int(OverflowType.BROADPHASE)))
        self.assertTrue(np.all(np.isfinite(geom_corners_np[w])))
        self.assertTrue(np.all(corner_geom_np[w] >= 0))
        self.assertTrue(np.all(np.isfinite(geom_edges_np[w])))
        self.assertTrue(np.all(edge_geom_np[w] >= 0))

  @parameterized.parameters(1, 2)
  def test_unhulled_mesh_and_elementless_flex_features(self, nworld):
    """Verifies unhulled static meshes emit vertices only and elementless flexes skip edge-edge."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <asset>
          <mesh name="box" vertex="-0.03 -0.03 -0.02  0.03 -0.03 -0.02  0.03 0.03 -0.02  -0.03 0.03 -0.02  -0.03 -0.03 0.02  0.03 -0.03 0.02  0.03 0.03 0.02  -0.03 0.03 0.02"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="box"/>
          <flexcomp name="a" type="grid" count="2 2 1" spacing="0.1 0.1 1" radius="0.004" mass="0.05" pos="0 0 0.023">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="b" type="grid" count="2 2 1" spacing="0.1 0.1 1" radius="0.004" mass="0.05" pos="0 0 0.025" euler="0 0 45">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      fv = d.flexvert_xpos.numpy()
      fv[1, :, 2] += 1.0
      d.flexvert_xpos.assign(fv)

    # Simulate an unhulled mesh (mesh_polynum == 0) and elementless flex (flex_elemnum[1] == 0)
    m.mesh_polynum.zero_()
    elemnum = m.flex_elemnum.numpy()
    elemnum[1] = 0
    m.flex_elemnum.assign(elemnum)

    ws = ipc._get_ipc_workspace(m, d)
    ws.ngv.fill_(-1)
    ws.nge.fill_(-1)
    ws.ncand.fill_(-1)
    ipc._ipc_init_topology(m, d, ws)
    cc.ipc_update_geom_features(m, d, ws)
    cc.ipc_discover_candidates(m, d, ws, d.flexvert_xpos, d.flexvert_xpos, d.flexvert_xpos, 3.0 * ipc.IPC_GHAT, ipc.IPC_GHAT)

    ngv_np = ws.ngv.numpy()
    nge_np = ws.nge.numpy()
    ncand_np = ws.ncand.numpy()
    for w in range(nworld):
      self.assertEqual(int(ngv_np[w]), 8)
      self.assertEqual(int(nge_np[w]), 0)
    ncand0 = int(ncand_np[0])
    types0 = ws.cand_type.numpy()[0, :ncand0]
    self.assertGreater(int((types0 == int(cc.FlexPairType.GEOM_CORNER_TRI)).sum()), 0)
    self.assertEqual(int((types0 == int(cc.FlexPairType.FLEX_VERT_GEOM)).sum()), 0)
    self.assertEqual(int((types0 == int(cc.FlexPairType.FLEX_EDGE_EDGE)).sum()), 0)
    if nworld == 2:
      self.assertEqual(int(ncand_np[1]), 0)

  @parameterized.parameters(1, 2)
  def test_swept_aabb_culls_perpendicular_static_geoms(self, nworld):
    """Verifies directional swept-AABB pre-cull drops side geoms while keeping path obstacles."""
    side_boxes = []
    for i in range(6):
      angle = i * np.pi / 3.0
      x = 0.25 * np.cos(angle)
      y = 0.25 * np.sin(angle)
      side_boxes.append(f'<geom name="side_{i}" type="box" pos="{x:.4f} {y:.4f} 0.05" size="0.03 0.03 0.03"/>')
    xml = (
      """
      <mujoco>
        <option integrator="discrete" solver="CG" gravity="0 0 0">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <flexcomp name="sheet" type="grid" count="3 3 1" spacing="0.02 0.02 1"
                    pos="0 0 0.05" radius="0.001" mass="0.02">
            <contact selfcollide="none"/>
          </flexcomp>
          <geom name="overhead" type="box" pos="0 0 0.50" size="0.05 0.05 0.02"/>
      """
      + "\n".join(side_boxes)
      + """
        </worldbody>
      </mujoco>
      """
    )
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)
    xfree = d.flexvert_xpos.numpy()
    x = xfree.copy()
    x[0, :, 2] += 0.5  # +Z sweep hits overhead (z=0.48), misses side boxes (r=0.25 in XY)
    if nworld == 2:
      x[1, :, 2] -= 0.5  # -Z sweep misses overhead and all side boxes

    ws = ipc._get_ipc_workspace(m, d)
    ws.world_done.zero_()
    ws.xfree.assign(xfree)
    ws.x.assign(x)
    ipc._ipc_init_topology(m, d, ws)
    cc.ipc_update_geom_features(m, d, ws)
    cc.ipc_discover_candidates(m, d, ws, ws.xfree, ws.xfree, ws.x, 3.0 * ipc.IPC_GHAT, ipc.IPC_GHAT)

    ncand0 = int(ws.ncand.numpy()[0])
    self.assertGreater(ncand0, 0)
    geoms0 = ws.cand_geom.numpy()[0, :ncand0]
    self.assertTrue(np.all(geoms0 == 0), f"expected only overhead geom 0, got {np.unique(geoms0)}")
    if nworld == 2:
      self.assertEqual(int(ws.ncand.numpy()[1]), 0)

  def test_directed_conservative_advancement(self):
    """Verifies directed CA skips parallel/separating pairs and throttles oblique impact."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <option integrator="discrete" solver="CG" gravity="0 0 0">
        <flag ipc="enable"/>
      </option>
      <worldbody>
        <geom name="box" type="box" size="0.01 0.01 0.005" pos="0 0 -0.005045"/>
        <geom name="cyl" type="cylinder" size="0.01 0.005" pos="0.1 0 -0.005045"/>
        <geom name="plane" type="plane" size="1 1 0.01" pos="0 0 -0.000045"/>
        <geom name="sphere" type="sphere" size="0.005" pos="0.2 0 -0.005045"/>
        <geom name="capsule" type="capsule" size="0.005 0.01" pos="0.3 0 -0.005045"
              quat="0.7071068 0 0.7071068 0"/>
        <geom name="thinbox" type="box" size="0.01 0.01 0.00001" pos="0.4 0 0"/>
        <flexcomp name="a" type="grid" count="2 2 1" spacing="0.01 0.01 1"
                  radius="0.000018" mass="0.01">
          <contact selfcollide="none"/>
        </flexcomp>
        <flexcomp name="b" type="grid" count="2 2 1" spacing="0.01 0.01 1"
                  radius="0.000018" mass="0.01" pos="0 0 0.000045">
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """,
      nworld=13,
    )
    ws = ipc._get_ipc_workspace(m, d)
    ws.world_done.zero_()
    cc.ipc_update_geom_features(m, d, ws)
    xfree = d.flexvert_xpos.numpy().copy()
    # World 6: vertex 0 sits over cylinder at x=0.1 (stays isotropic to match C)
    xfree[6, 0] = [0.1, 0.0, 0.0]
    # Worlds 7, 8: plane (g=2), sphere (g=3), capsule (g=4) closed-form geoms
    for w in (7, 8):
      xfree[w, 0] = [0.0, 0.0, 0.0]
      xfree[w, 1] = [0.2, 0.0, 0.0]
      xfree[w, 2] = [0.3, 0.0, 0.0]
    # World 9: far-from-origin float32 PtTri crossing (x ~= 0.504, g0 = 1e-5, interior)
    xfree[9, :, 0] += 0.5
    xfree[9, 4] = [0.498, -0.002, 1e-5]
    # World 10: short orthogonal bevel edge pair (93.2 um vs 5 mm, matching usbc_tongue)
    xfree[10, 0] = [0.0, -0.0025, 0.0]
    xfree[10, 2] = [0.0, +0.0025, 0.0]
    xfree[10, 4] = [-0.0000466, 0.0, 0.000045]
    xfree[10, 6] = [+0.0000466, 0.0, 0.000045]
    # World 11: thin box -Z face with 0 < dd < 1e-12 (must fall back to isotropic, not separate)
    xfree[11, 0] = [0.4, 0.0, -0.00001 - 1e-12]
    # World 12: fast-translating same-flex cancellation guard (1 m coherent + -40 um closing)
    x = xfree.copy()
    # World 0: parallel sliding (+5 mm in X) -> no throttling
    x[0, 4:8, 0] += 0.005
    # World 1: separating (+5 mm in Z) -> no throttling
    x[1, 4:8, 2] += 0.005
    # World 2: coherent inter-flex translation (+5 mm in X and Z) -> no throttling
    x[2, 0:8, 0] += 0.005
    x[2, 0:8, 2] += 0.005
    # World 3: oblique approach (+5 mm in X, -40 um in Z into 45 um gap) -> throttle near 0.90
    x[3, 4:8, 0] += 0.005
    x[3, 4:8, 2] -= 0.000040
    # World 4: static-geom parallel sliding (+5 mm in X) -> no throttling
    x[4, 0:4, 0] += 0.005
    # World 5: static-geom oblique approach (+5 mm in X, -40 um in Z) -> throttle near 0.90
    x[5, 0:4, 0] += 0.005
    x[5, 0:4, 2] -= 0.000040
    # World 6: cylinder parallel sliding (+5 mm in X) -> stays isotropic to match C and throttles
    x[6, 0, 0] += 0.005
    # World 7: plane/sphere/capsule tangential slide -> no throttling
    x[7, 0:3, 0] += 0.005
    # World 8: plane/sphere/capsule oblique approach -> all 3 throttle
    x[8, 0, 0] += 0.005
    x[8, 1, 0] += 0.0002
    x[8, 2, 0] += 0.005
    x[8, 0, 2] -= 0.000040
    x[8, 1, 2] -= 0.000050
    x[8, 2, 2] -= 0.000040
    # World 9: far-from-origin float32 PtTri crossing (+3 mm X, -15 um Z) -> throttles
    x[9, 4, 0] += 0.003
    x[9, 4, 2] -= 0.000015
    # World 10: short orthogonal bevel crossing (+1 mm Y along edge 0-2, -60 um Z) -> throttles
    x[10, 4, 1] += 0.001
    x[10, 6, 1] += 0.001
    x[10, 4, 2] -= 0.000060
    x[10, 6, 2] -= 0.000060
    # World 11: inward +Z motion into -Z face of thin box -> must throttle
    x[11, 0, 2] += 1e-5
    # World 12: 1 m coherent translation + -40 um closing -> must throttle and keep 20% floor
    x[12, 0:8, 0] += 1.0
    x[12, 0:8, 2] += 1.0
    x[12, 4:8, 2] -= 0.000040

    ws.xfree.assign(xfree)
    ws.x.assign(x)
    # Place geom corner 0 and X-aligned edge 0 inside the +5 mm +X swept overlap under flex 0
    gc = ws.geom_corners.numpy()
    ge = ws.geom_edges.numpy()
    for w in (4, 5):
      gc[w, 0] = [0.001, -0.004, -0.000045]
      ge[w, 0, 0] = [0.001, -0.005, -0.000045]
      ge[w, 0, 1] = [0.004, -0.005, -0.000045]
    ws.geom_corners.assign(gc)
    ws.geom_edges.assign(ge)

    ncand = np.array([2, 2, 2, 2, 3, 3, 1, 3, 3, 1, 1, 1, 2], dtype=np.int32)
    ws.ncand.assign(ncand)
    ct = np.zeros((13, ws.cand_type.shape[1]), dtype=np.int32)
    ci = np.zeros((13, ws.cand_idx.shape[1], 4), dtype=np.int32)
    cg = np.full((13, ws.cand_geom.shape[1]), -1, dtype=np.int32)
    cld0 = np.zeros((13, ws.cand_ld0.shape[1]), dtype=np.float32)
    for w in (0, 1, 2, 3, 12):
      ct[w, 0] = int(cc.FlexPairType.FLEX_VERT_TRI)
      ci[w, 0] = [4, 0, 1, 2]
      ct[w, 1] = int(cc.FlexPairType.FLEX_EDGE_EDGE)
      ci[w, 1] = [4, 6, 0, 2]
      cld0[w, :2] = 0.000045
    for w in (4, 5):
      ct[w, 0] = int(cc.FlexPairType.FLEX_VERT_GEOM)
      ci[w, 0] = [0, -1, -1, -1]
      cg[w, 0] = 0
      ct[w, 1] = int(cc.FlexPairType.GEOM_CORNER_TRI)
      ci[w, 1] = [0, 0, 1, 2]
      cg[w, 1] = 0
      ct[w, 2] = int(cc.FlexPairType.GEOM_EDGE_EDGE)
      ci[w, 2] = [0, 0, 2, -1]
      cg[w, 2] = 0
      cld0[w, :3] = 0.000045
    ct[6, 0] = int(cc.FlexPairType.FLEX_VERT_GEOM)
    ci[6, 0] = [0, -1, -1, -1]
    cg[6, 0] = 1
    cld0[6, 0] = 0.000045
    for w in (7, 8):
      for c, gi in enumerate((2, 3, 4)):
        ct[w, c] = int(cc.FlexPairType.FLEX_VERT_GEOM)
        ci[w, c] = [c, -1, -1, -1]
        cg[w, c] = gi
        cld0[w, c] = 0.000045
    ct[9, 0] = int(cc.FlexPairType.FLEX_VERT_TRI)
    ci[9, 0] = [4, 0, 1, 2]
    cld0[9, 0] = 1e-5
    ct[10, 0] = int(cc.FlexPairType.FLEX_EDGE_EDGE)
    ci[10, 0] = [4, 6, 0, 2]
    cld0[10, 0] = 0.000045
    ct[11, 0] = int(cc.FlexPairType.FLEX_VERT_GEOM)
    ci[11, 0] = [0, -1, -1, -1]
    cg[11, 0] = 5
    cld0[11, 0] = 1e-12

    ws.cand_type.assign(ct)
    ws.cand_idx.assign(ci)
    ws.cand_geom.assign(cg)
    ws.cand_ld0.assign(cld0)
    ws.cand_toi.fill_(wp.inf)

    cc.ipc_advance(m, d, ws)
    alpha = ws.alpha_min.numpy()
    toi = ws.cand_toi.numpy()
    for w in (0, 1, 2):
      self.assertAlmostEqual(float(alpha[w]), 1.0, places=6)
      self.assertLess(float(toi[w, 0]), 0.0)
      self.assertLess(float(toi[w, 1]), 0.0)
    for c in range(2):
      self.assertGreater(float(toi[3, c]), 0.85)
      self.assertLess(float(toi[3, c]), 0.95)
    self.assertGreaterEqual(0.000045 - float(alpha[3]) * 0.000040, 0.2 * 0.000045 - 1e-7)
    self.assertAlmostEqual(float(alpha[4]), 1.0, places=6)
    for c in range(3):
      self.assertLess(float(toi[4, c]), 0.0)
    for c in range(3):
      self.assertGreater(float(toi[5, c]), 0.85)
      self.assertLess(float(toi[5, c]), 0.95)
    self.assertLess(float(alpha[6]), 1.0)
    self.assertAlmostEqual(float(alpha[7]), 1.0, places=6)
    for c in range(3):
      self.assertLess(float(toi[7, c]), 0.0)
      self.assertGreaterEqual(float(toi[8, c]), 0.0)
      self.assertLess(float(toi[8, c]), 1.0)
    self.assertGreater(float(toi[8, 0]), 0.85)
    self.assertLess(float(toi[8, 0]), 0.95)
    self.assertGreater(float(toi[8, 2]), 0.85)
    self.assertLess(float(toi[8, 2]), 0.95)
    # World 9: far-from-origin PtTri must throttle and preserve 20% floor
    self.assertGreaterEqual(float(toi[9, 0]), 0.0)
    self.assertLess(float(alpha[9]), 1.0)
    self.assertGreaterEqual(1e-5 - float(alpha[9]) * 1.5e-5, 0.2 * 1e-5 - 5e-7)
    # World 10: short orthogonal bevel edge crossing must throttle near 0.60
    self.assertGreater(float(toi[10, 0]), 0.55)
    self.assertLess(float(toi[10, 0]), 0.65)
    # World 11: thin box -Z face must throttle (no inward normal sign flip)
    self.assertGreaterEqual(float(toi[11, 0]), 0.0)
    self.assertLess(float(alpha[11]), 1.0)
    # World 12: fast-translating coherent + closing must throttle and keep 20% floor
    for c in range(2):
      self.assertGreaterEqual(float(toi[12, c]), 0.0)
      self.assertLess(float(toi[12, c]), 1.0)
    self.assertGreaterEqual(0.000045 - float(alpha[12]) * 0.000040, 0.2 * 0.000045 - 1e-7)

  def test_swept_aabb_culls_perpendicular_flex_flex(self):
    """Verifies relative-frame swept-AABB pre-cull and swept BVH drop side/coherent flexes."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <option integrator="discrete" solver="CG" gravity="0 0 0">
        <flag ipc="enable"/>
      </option>
      <worldbody>
        <flexcomp name="mover" type="grid" count="2 2 1" spacing="0.001 0.001 1"
                  radius="0.000018" mass="0.01">
          <contact selfcollide="none"/>
        </flexcomp>
        <flexcomp name="side" type="grid" count="2 2 1" spacing="0.001 0.001 1"
                  radius="0.000018" mass="0.01" pos="0 0.003 0">
          <contact selfcollide="none"/>
        </flexcomp>
        <flexcomp name="ahead" type="grid" dim="3" dof="trilinear" count="2 2 2"
                  spacing="0.001 0.001 0.001" radius="0.000018" mass="0.01" pos="0.003 0 0">
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """,
      nworld=5,
    )
    x_np = d.flexvert_xpos.numpy().copy()
    dto_np = x_np.copy()
    v_flex = m.flex_vertflexid.numpy()
    ahead_verts = np.where(v_flex == 2)[0]
    # World 0: mover slides +5 mm in X (hits 3D tet shell ahead at x=3 mm, misses side at y=3 mm)
    dto_np[0, 0:4, 0] += 0.005
    # World 1: all 3 flexes translate coherently +5 mm in X -> 0 candidates
    dto_np[1, :, 0] += 0.005
    # World 2: 3D ahead flex sweeps -5 mm in X toward static mover (misses side)
    dto_np[2, ahead_verts, 0] -= 0.005
    # World 3: non-finite dto on mover vertex 0 exercises non-finite fallback paths
    dto_np[3, 0, 0] = np.nan
    dto_np[3, 1:4, 0] += 0.005
    # World 4: stretching/rotating edge (dv0 != dv1) keeps BVH and brute-force identical
    dto_np[4, 0, 0] += 0.005
    dto_np[4, 2, 1] += 0.002
    dto = wp.array(dto_np, dtype=wp.vec3, device=d.flexvert_xpos.device)

    ws = ipc._get_ipc_workspace(m, d)
    ws.world_done.zero_()
    cc.ipc_update_geom_features(m, d, ws)
    d.overflow.zero_()
    bvh = self._collect_flex_candidates(m, d, ws, dto, 5, use_bvh=True)
    self.assertTrue(np.all(d.overflow.numpy() == 0))
    d.overflow.zero_()
    brute = self._collect_flex_candidates(m, d, ws, dto, 5, use_bvh=False)
    self.assertTrue(np.all(d.overflow.numpy() == 0))
    for w in range(5):
      self.assertEqual(bvh[w], brute[w], f"BVH vs brute mismatch in world {w}")

    self.assertNotEmpty(bvh[0])
    self.assertEmpty(bvh[1])
    self.assertNotEmpty(bvh[2])
    for w in (0, 2):
      for pt, idx, _ in bvh[w]:
        f0 = int(v_flex[idx[0]])
        f1 = int(v_flex[idx[1] if pt == int(cc.FlexPairType.FLEX_VERT_TRI) else idx[2]])
        self.assertNotIn(1, (f0, f1), f"side flex 1 should be culled in world {w}, got {(pt, idx)}")
        self.assertIn(2, (f0, f1))


if __name__ == "__main__":
  absltest.main()
