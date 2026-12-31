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

"""Tests for flex features."""

import functools
import textwrap
from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import ConeType
from mujoco_warp import DisableBit
from mujoco_warp import test_data
from mujoco_warp._src import bvh
from mujoco_warp._src import collision_core
from mujoco_warp._src import collision_flex
from mujoco_warp._src import derivative
from mujoco_warp._src import io
from mujoco_warp._src import passive
from mujoco_warp._src import sph
from mujoco_warp._src import types
from mujoco_warp._src import util_pkg


def _reset_flex_contacts(d: mjw.Data):
  """Poisons output contact buffers so stale fixture or zero values cannot satisfy assertions."""
  d.nacon.fill_(-1)
  d.contact.worldid.fill_(-1)
  d.contact.geom.fill_(-1)
  d.contact.elem.fill_(-1)
  d.contact.vert.fill_(-1)
  d.contact.dist.fill_(wp.inf)
  d.contact.pos.fill_(wp.inf)
  d.contact.frame.fill_(wp.inf)


def _run_c_flex_collision(mjm: mujoco.MjModel, mjd: mujoco.MjData, qpos: np.ndarray | None = None):
  """Runs MuJoCo C kinematics, flex update, and collision for an optional qpos configuration."""
  if qpos is not None:
    mjd.qpos[:] = qpos
  mujoco.mj_kinematics(mjm, mjd)
  mujoco.mj_flex(mjm, mjd)
  mujoco.mj_collision(mjm, mjd)


# TODO(team): remove once mujoco >= 4.2.0 is required.
@functools.cache
def _has_c_flex_dedup() -> bool:
  """Returns True when the linked MuJoCo C library deduplicates shared-feature flex contacts."""
  mjm = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <geom size="0.03" pos="0 0 -0.025"/>
        <flexcomp name="f" type="direct" dim="1"
                  point="-0.1 0 0  0 0 0  0.1 0 0" element="0 1  1 2">
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
  """)
  mjd = mujoco.MjData(mjm)
  _run_c_flex_collision(mjm, mjd)
  if util_pkg.check_version("mujoco>=4.2.0"):
    assert mjd.ncon == 1, f"Expected MuJoCo >= 4.2.0 to deduplicate shared-vertex flex contacts, got {mjd.ncon}"
  return mjd.ncon == 1


# TODO(team): remove once mujoco >= 4.2.0 is required.
@functools.cache
def _has_c_1d_elem_analytic() -> bool:
  """Returns True when the linked MuJoCo C library runs analytic 1D:2D/3D flex narrowphase."""
  mjm = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <flexcomp name="r" type="grid" dim="1" count="3 1 1" spacing="0.08 0.08 0.08" pos="0 0 0.014" mass="0.1">
          <contact selfcollide="none" margin="0.002"/>
          <elasticity young="1e6" damping="0.01" section="box" sectionsize="0.006 0.012"/>
        </flexcomp>
        <flexcomp name="c" type="grid" dim="2" count="2 2 1" spacing="0.1 0.1 0.1" radius="0.005" mass="1">
          <contact selfcollide="none" margin="0.002"/>
        </flexcomp>
      </worldbody>
    </mujoco>
  """)
  mjd = mujoco.MjData(mjm)
  _run_c_flex_collision(mjm, mjd)
  # Box half-thickness 0.012 vs. cloth radius 0.005 at z=0.014 gives dist = -0.003;
  # pre-CL minor-radius capsule (r=0.006) gives dist = +0.003 (> margin 0.002) or 0 contacts.
  has_analytic = mjd.ncon > 0 and min(float(mjd.contact[i].dist) for i in range(mjd.ncon)) < 0.0
  if util_pkg.check_version("mujoco>=4.2.0"):
    assert has_analytic, "Expected MuJoCo >= 4.2.0 to run analytic box-section 1D:2D narrowphase"
  return has_analytic


# TODO(team): remove once mujoco >= 4.2.0 is required.
@functools.cache
def _has_c_tri_tri() -> bool:
  """Returns True when linked MuJoCo C uses analytic 2D triangle-triangle narrowphase."""
  # Parallel edge over face: analytic returns the clipped midpoint y=0.025, whereas GJK/EPA
  # returns an arbitrary endpoint or vertex on [0, 0.05].
  mjm = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <flexcomp name="a" type="direct" dim="2" radius="0.004" mass="1"
                  point="0 0 0  0.1 0 0  0.05 0.1 0" element="0 1 2">
          <contact selfcollide="none"/>
        </flexcomp>
        <flexcomp name="b" type="direct" dim="2" radius="0.004" mass="1"
                  point="0.05 -0.05 0.003  0.05 0.05 0.003  0.05 0 0.08" element="0 1 2">
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
  """)
  mjd = mujoco.MjData(mjm)
  _run_c_flex_collision(mjm, mjd)
  has_analytic = mjd.ncon == 1 and abs(float(mjd.contact[0].pos[1]) - 0.025) < 1e-4
  if util_pkg.check_version("mujoco>=4.2.0"):
    assert has_analytic, "Expected MuJoCo >= 4.2.0 to use analytic 2D triangle-triangle narrowphase"
  return has_analytic


def _free_bodies_xml(bodies: tuple[tuple[str, str], ...]) -> str:
  """Formats properly indented free-joint inertial bodies for flex-attachment tests."""
  return "\n".join(
    f'          <body name="{name}">\n'
    "            <freejoint/>\n"
    f'            <inertial pos="{pos}" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>\n'
    "          </body>"
    for name, pos in bodies
  )


_TOLERANCE = 5e-4


def _sparse2dense(rownnz, rowadr, colind, sparse_val, shape):
  dense = np.zeros(shape, dtype=float)
  if len(sparse_val) > 0:
    mujoco.mju_sparse2dense(dense, sparse_val.ravel(), rownnz, rowadr, colind)
  return dense


@wp.kernel(enable_backward=False)
def _eval_sat(
  # In:
  p0: wp.array[wp.vec3],
  p1: wp.array[wp.vec3],
  p2: wp.array[wp.vec3],
  q0: wp.array[wp.vec3],
  q1: wp.array[wp.vec3],
  q2: wp.array[wp.vec3],
  cutoff_sq: wp.array[float],
  # Out:
  result_out: wp.array[bool],
):
  tid = wp.tid()
  result_out[tid] = collision_flex._triangle_sat_separated(
    p0[tid],
    p1[tid],
    p2[tid],
    q0[tid],
    q1[tid],
    q2[tid],
    cutoff_sq[tid],
  )


def _assert_efc_eq(mjm, m, d, mjd, nefc, name, nv, nworld, tol=_TOLERANCE):
  """Assert equality of efc fields after sorting both sides."""
  # Get the ordering indices based on efc fields for MuJoCo (single world)
  mjd_efc_type = mjd.efc_type[:nefc]
  mjd_efc_id = mjd.efc_id[:nefc]
  mjd_efc_pos = mjd.efc_pos[:nefc]
  mjd_efc_vel = mjd.efc_vel[:nefc]
  mjd_efc_aref = mjd.efc_aref[:nefc]
  mjd_efc_d = mjd.efc_D[:nefc]

  # Snap sub-1e-10 numerical zeros in sort keys so float64 noise does not shuffle tied rows
  def _snap(a):
    return np.where(np.abs(a) < 1e-10, 0.0, a)

  mjd_sort_indices = np.lexsort(
    (_snap(mjd_efc_pos), _snap(mjd_efc_vel), _snap(mjd_efc_aref), mjd_efc_d, mjd_efc_id, mjd_efc_type)
  )

  if mujoco.mj_isSparse(mjm):
    mj_efc_J = np.zeros((mjd.nefc, mjm.nv))
    mujoco.mju_sparse2dense(mj_efc_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
  else:
    mj_efc_J = mjd.efc_J.reshape((mjd.nefc, mjm.nv))

  if nv > 0:
    mjd_sorted_J = mj_efc_J[mjd_sort_indices].reshape(-1)
  else:
    mjd_sorted_J = mj_efc_J

  mjd_sorted_D = mjd.efc_D[mjd_sort_indices]
  mjd_sorted_vel = mjd.efc_vel[mjd_sort_indices]
  mjd_sorted_aref = mjd.efc_aref[mjd_sort_indices]
  mjd_sorted_pos = mjd.efc_pos[mjd_sort_indices]
  mjd_sorted_margin = mjd.efc_margin[mjd_sort_indices]
  mjd_sorted_type = mjd.efc_type[mjd_sort_indices]

  for w in range(nworld):
    # Get the ordering indices based on efc fields for MJWarp for this world
    efc_type = d.efc.type.numpy()[w, :nefc]
    efc_id = d.efc.id.numpy()[w, :nefc]
    efc_pos = d.efc.pos.numpy()[w, :nefc]
    efc_vel = d.efc.vel.numpy()[w, :nefc]
    efc_aref = d.efc.aref.numpy()[w, :nefc]
    efc_d = d.efc.D.numpy()[w, :nefc]

    d_sort_indices = np.lexsort((_snap(efc_pos), _snap(efc_vel), _snap(efc_aref), efc_d, efc_id, efc_type))

    # convert sparse to dense if necessary
    if m.is_sparse:
      efc_J = np.zeros((nefc, nv))
      mujoco.mju_sparse2dense(
        efc_J,
        d.efc.J.numpy()[w, 0],
        d.efc.J_rownnz.numpy()[w, :nefc],
        d.efc.J_rowadr.numpy()[w, :nefc],
        d.efc.J_colind.numpy()[w, 0],
      )
    else:
      efc_J = d.efc.J.numpy()[w, :nefc, :nv]

    # Sort MJWarp efc fields
    d_sorted_J = efc_J[d_sort_indices, :nv].reshape(-1)

    # Compare sorted data
    np.testing.assert_allclose(d_sorted_J, mjd_sorted_J, atol=tol, rtol=tol, err_msg=f"mismatch: {name}_J (world {w})")

    d_sorted = d.efc.D.numpy()[w, d_sort_indices]
    np.testing.assert_allclose(d_sorted, mjd_sorted_D, atol=tol, rtol=tol, err_msg=f"mismatch: {name}_D (world {w})")

    d_sorted = d.efc.vel.numpy()[w, d_sort_indices]
    np.testing.assert_allclose(d_sorted, mjd_sorted_vel, atol=tol, rtol=tol, err_msg=f"mismatch: {name}_vel (world {w})")

    d_sorted = d.efc.aref.numpy()[w, d_sort_indices]
    np.testing.assert_allclose(
      d_sorted, mjd_sorted_aref, atol=tol * 2, rtol=tol * 2, err_msg=f"mismatch: {name}_aref (world {w})"
    )

    d_sorted = d.efc.pos.numpy()[w, d_sort_indices]
    np.testing.assert_allclose(d_sorted, mjd_sorted_pos, atol=tol, rtol=tol, err_msg=f"mismatch: {name}_pos (world {w})")

    d_sorted = d.efc.margin.numpy()[w, d_sort_indices]
    np.testing.assert_allclose(d_sorted, mjd_sorted_margin, atol=tol, rtol=tol, err_msg=f"mismatch: {name}_margin (world {w})")

    d_sorted = d.efc.type.numpy()[w, d_sort_indices]
    np.testing.assert_allclose(d_sorted, mjd_sorted_type, err_msg=f"mismatch: {name}_type (world {w})")


class FlexKinematicsTest(parameterized.TestCase):
  """Tests for flex kinematics parity with MuJoCo."""

  @parameterized.product(
    xml_and_atol=[
      # dim=1 rope
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="rope" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" dim="1" mass="1">
              <edge damping="0.1"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        1e-5,
      ),
      # dim=2 cloth
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1">
              <edge damping="0.1"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        1e-5,
      ),
      # dim=2 cloth (dof=2d)
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1" dof="2d">
              <edge damping="0.1"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        1e-5,
      ),
      # dim=3 softbody (full)
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="softbody" type="grid" count="3 3 3" spacing="0.1 0.1 0.1" dim="3" mass="1" dof="full">
              <elasticity young="1e4" damping="0.1"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        1e-5,
      ),
      # dim=3 softbody (box type, dof=full)
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="softbody" type="box" count="3 3 3" spacing="0.1 0.1 0.1" dim="3" mass="1" dof="full">
              <elasticity young="1e4" damping="0.1"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        1e-5,
      ),
      # dim=3 softbody (trilinear)
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="softbody" type="grid" count="3 3 3" spacing="0.1 0.1 0.1" dim="3" mass="1" dof="trilinear">
              <contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        1e-5,
      ),
    ],
    nworld=[1, 2],
  )
  def test_kinematics_parity(self, xml_and_atol, nworld):
    xml, atol = xml_and_atol
    mjm, mjd, m, d = test_data.fixture(xml=xml, qpos_noise=0.1, qvel_noise=0.1, nworld=nworld)
    d.flexvert_xpos.fill_(wp.inf)
    if mjm.nflexedge > 0:
      d.flexedge_length.fill_(wp.inf)
      d.flexedge_velocity.fill_(wp.inf)
      d.flexedge_J.fill_(wp.inf)
    if mjm.nflexnode > 0:
      d.flexnode_xpos.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.flex(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_comPos(mjm, mjd)
    mujoco.mj_fwdVelocity(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)

    nflexvert = mjm.nflexvert
    if nflexvert > 0:
      for w in range(nworld):
        np.testing.assert_allclose(
          d.flexvert_xpos.numpy()[w, :nflexvert],
          mjd.flexvert_xpos[:nflexvert],
          atol=atol,
          err_msg=f"flexvert_xpos mismatch for world {w}",
        )

    nflexedge = mjm.nflexedge
    if nflexedge > 0 and mjm.nflexnode == 0:
      for w in range(nworld):
        np.testing.assert_allclose(
          d.flexedge_length.numpy()[w, :nflexedge],
          mjd.flexedge_length[:nflexedge],
          atol=atol,
          err_msg=f"flexedge_length mismatch for world {w}",
        )
        np.testing.assert_allclose(
          d.flexedge_velocity.numpy()[w, :nflexedge],
          mjd.flexedge_velocity[:nflexedge],
          atol=atol,
          err_msg=f"flexedge_velocity mismatch for world {w}",
        )

        # Compare Jacobians
        mj_flexedge_J = _sparse2dense(
          mjm.flexedge_J_rownnz,
          mjm.flexedge_J_rowadr,
          mjm.flexedge_J_colind,
          mjd.flexedge_J,
          (mjm.nflexedge, mjm.nv),
        )
        flexedge_J = _sparse2dense(
          m.flexedge_J_rownnz.numpy(),
          m.flexedge_J_rowadr.numpy(),
          m.flexedge_J_colind.numpy(),
          d.flexedge_J.numpy()[w],
          (mjm.nflexedge, mjm.nv),
        )
        np.testing.assert_allclose(
          flexedge_J,
          mj_flexedge_J,
          atol=atol,
          err_msg=f"flexedge_J mismatch for world {w}",
        )

    # Test flexnode_xpos for interpolated flex
    nflexnode = mjm.nflexnode
    if nflexnode > 0:
      for w in range(nworld):
        warp_xpos = d.flexnode_xpos.numpy()[w, :nflexnode]
        nodeadr = mjm.flex_nodeadr[0]
        nodenum = mjm.flex_nodenum[0]
        for n in range(nodenum):
          bodyid = mjm.flex_nodebodyid[nodeadr + n]
          body_xpos = mjd.xpos[bodyid]
          body_xmat = mjd.xmat[bodyid].reshape(3, 3)
          node_local = mjm.flex_node[nodeadr + n]
          expected = body_xpos + body_xmat @ node_local
          np.testing.assert_allclose(
            warp_xpos[n],
            expected,
            atol=atol,
            err_msg=f"flexnode_xpos mismatch for node {n} world {w}",
          )

  @parameterized.parameters(1, 2)
  def test_flex_floppy_kinematics(self, nworld):
    """Test flex kinematics for floppy.xml."""
    mjm, mjd, m, d = test_data.fixture("flex/floppy.xml", nworld=nworld)
    self.assertTrue(m.is_sparse)

    d.flexvert_xpos.fill_(wp.inf)
    d.flexedge_length.fill_(wp.inf)
    d.flexedge_velocity.fill_(wp.inf)
    d.flexedge_J.fill_(wp.inf)

    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.flex(m, d)
    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_comPos(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)

    rownnz = mjm.flexedge_J_rownnz
    rowadr = mjm.flexedge_J_rowadr
    colind = mjm.flexedge_J_colind.reshape(-1)

    mj_flexedge_J = np.zeros((mjm.nflexedge, mjm.nv), dtype=float)
    mujoco.mju_sparse2dense(mj_flexedge_J, mjd.flexedge_J.ravel(), rownnz, rowadr, colind)

    for w in range(nworld):
      np.testing.assert_allclose(
        d.flexvert_xpos.numpy()[w], mjd.flexvert_xpos, atol=_TOLERANCE, err_msg=f"flexvert_xpos mismatch (world {w})"
      )
      np.testing.assert_allclose(
        d.flexedge_length.numpy()[w], mjd.flexedge_length, atol=_TOLERANCE, err_msg=f"flexedge_length mismatch (world {w})"
      )
      np.testing.assert_allclose(
        d.flexedge_velocity.numpy()[w],
        mjd.flexedge_velocity,
        atol=_TOLERANCE,
        err_msg=f"flexedge_velocity mismatch (world {w})",
      )

      flexedge_J = np.zeros((mjm.nflexedge, mjm.nv))
      mujoco.mju_sparse2dense(
        flexedge_J,
        d.flexedge_J.numpy()[w].reshape(-1),
        m.flexedge_J_rownnz.numpy(),
        m.flexedge_J_rowadr.numpy(),
        m.flexedge_J_colind.numpy(),
      )
      np.testing.assert_allclose(flexedge_J, mj_flexedge_J, atol=_TOLERANCE, err_msg=f"flexedge_J mismatch (world {w})")

  @parameterized.parameters(1, 2)
  def test_flex_1d_pinned(self, nworld):
    """Tests that 1D flex with pinned vertex computes correct Jacobian and velocity."""
    xml = """
    <mujoco>
      <option gravity="0 0 -10"/>
      <worldbody>
        <body name="rope" pos="0.5 0.5 1.0">
          <geom type="sphere" size="0.02" mass="0.01"/>
          <flexcomp name="line" type="grid" count="5 1 1" spacing="0.1 0.1 0.1"
                    radius="0.01" dim="1" mass="1">
            <contact contype="0" conaffinity="0"/>
            <edge equality="true" damping="0.01"/>
            <pin id="0"/>
          </flexcomp>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    self.assertEqual(m.nflex, 1)
    self.assertEqual(m.nflexvert, 5)

    d.flexvert_xpos.fill_(wp.inf)
    d.flexedge_length.fill_(wp.inf)
    d.flexedge_velocity.fill_(wp.inf)
    d.flexedge_J.fill_(wp.inf)

    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.flex(m, d)
    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_comPos(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)

    # Compare dense Jacobians
    rownnz = mjm.flexedge_J_rownnz
    rowadr = mjm.flexedge_J_rowadr
    colind = mjm.flexedge_J_colind.reshape(-1)

    mj_flexedge_J = np.zeros((mjm.nflexedge, mjm.nv), dtype=float)
    mujoco.mju_sparse2dense(mj_flexedge_J, mjd.flexedge_J.ravel(), rownnz, rowadr, colind)

    for w in range(nworld):
      np.testing.assert_allclose(
        d.flexvert_xpos.numpy()[w], mjd.flexvert_xpos, atol=_TOLERANCE, err_msg=f"flexvert_xpos mismatch (world {w})"
      )
      np.testing.assert_allclose(
        d.flexedge_length.numpy()[w], mjd.flexedge_length, atol=_TOLERANCE, err_msg=f"flexedge_length mismatch (world {w})"
      )
      np.testing.assert_allclose(
        d.flexedge_velocity.numpy()[w],
        mjd.flexedge_velocity,
        atol=_TOLERANCE,
        err_msg=f"flexedge_velocity mismatch (world {w})",
      )

      flexedge_J = np.zeros((mjm.nflexedge, mjm.nv))
      mujoco.mju_sparse2dense(
        flexedge_J,
        d.flexedge_J.numpy()[w].reshape(-1),
        m.flexedge_J_rownnz.numpy(),
        m.flexedge_J_rowadr.numpy(),
        m.flexedge_J_colind.numpy(),
      )
      np.testing.assert_allclose(flexedge_J, mj_flexedge_J, atol=_TOLERANCE, err_msg=f"flexedge_J mismatch (world {w})")

  @parameterized.parameters(1, 2)
  def test_flex_trilinear_pruned_cell_extrapolation(self, nworld):
    """Tests trilinear flex vertices in pruned/empty cells extrapolate from nearest active cell."""
    xml = """
    <mujoco>
      <worldbody>
        <flexcomp name="ellipsoid" type="ellipsoid" count="6 6 6" spacing="0.06 0.06 0.06"
                  dim="3" dof="trilinear" cellcount="4 4 4" mass="1">
          <elasticity young="1e4" poisson="0.3"/>
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, qpos_noise=0.05, qvel_noise=0.05, nworld=nworld)

    d.flexvert_xpos.fill_(wp.inf)
    d.flexnode_xpos.fill_(wp.inf)

    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.flex(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_comPos(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)

    for w in range(nworld):
      np.testing.assert_allclose(
        d.flexvert_xpos.numpy()[w, : mjm.nflexvert],
        mjd.flexvert_xpos[: mjm.nflexvert],
        rtol=1e-5,
        atol=1e-5,
        err_msg=f"flexvert_xpos mismatch (world {w})",
      )


class FlexConstraintTest(parameterized.TestCase):
  """Tests for flex constraints parity with MuJoCo."""

  @parameterized.product(
    xml_and_atol=[
      # 1D Rope with edge equality
      (
        """
        <mujoco>
          <option>
            <flag contact="disable"/>
          </option>
          <worldbody>
            <flexcomp name="rope" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" dim="1" mass="1">
              <edge equality="true"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        _TOLERANCE,
      ),
      # 2D Cloth with edge equality
      (
        """
        <mujoco>
          <option>
            <flag contact="disable"/>
          </option>
          <worldbody>
            <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1">
              <edge equality="true"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        _TOLERANCE,
      ),
      # 3D Trilinear with strain equality
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="softbody" type="grid" count="3 3 3" spacing="0.1 0.1 0.1" dim="3" mass="1" dof="trilinear">
              <contact selfcollide="none"/>
              <edge equality="strain"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        _TOLERANCE,
      ),
    ],
    nworld=[1, 2],
  )
  def test_constraint_parity(self, xml_and_atol, nworld):
    xml, atol = xml_and_atol
    mjm, mjd, m, d = test_data.fixture(xml=xml, qpos_noise=0.05, nworld=nworld)
    d.nefc.fill_(-1)
    d.efc.pos.fill_(wp.inf)
    d.efc.J.fill_(wp.inf)
    mjw.fwd_position(m, d)
    mjw.make_constraint(m, d)

    mujoco.mj_forward(mjm, mjd)

    nefc = mjd.nefc
    for w in range(nworld):
      self.assertEqual(d.nefc.numpy()[w], nefc, f"nefc mismatch for world {w}")

    if nefc == 0:
      return

    # Compare residuals
    for w in range(nworld):
      np.testing.assert_allclose(
        d.efc.pos.numpy()[w, :nefc],
        mjd.efc_pos[:nefc],
        atol=atol,
        err_msg=f"efc_pos mismatch for world {w}",
      )

    # Compare Jacobians
    nv = mjm.nv
    if mujoco.mj_isSparse(mjm):
      mj_efc_J = np.zeros((nefc, nv))
      mujoco.mju_sparse2dense(
        mj_efc_J,
        mjd.efc_J,
        mjd.efc_J_rownnz,
        mjd.efc_J_rowadr,
        mjd.efc_J_colind,
      )
    else:
      mj_efc_J = mjd.efc_J.reshape((nefc, nv))

    for w in range(nworld):
      if m.is_sparse:
        warp_efc_J = np.zeros((nefc, nv))
        mujoco.mju_sparse2dense(
          warp_efc_J,
          d.efc.J.numpy()[w, 0],
          d.efc.J_rownnz.numpy()[w, :nefc],
          d.efc.J_rowadr.numpy()[w, :nefc],
          d.efc.J_colind.numpy()[w, 0],
        )
      else:
        warp_efc_J = d.efc.J.numpy()[w, :nefc, :nv]

      np.testing.assert_allclose(
        warp_efc_J,
        mj_efc_J,
        atol=0.01,
        err_msg=f"efc_J mismatch for world {w}",
      )

  @parameterized.parameters(1, 2)
  def test_flexstrain_rotational_invariance(self, nworld):
    """Test that FLEXSTRAIN residuals are invariant under rigid translation."""
    xml = """
    <mujoco>
      <worldbody>
        <flexcomp type="grid" count="3 3 3" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="cube" dim="3" mass="1" radius="0.005"
                  dof="trilinear">
          <contact selfcollide="none"/>
          <edge equality="strain"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)

    # Get reference residuals
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)
    mjw.fwd_position(m, d)
    mjw.make_constraint(m, d)

    # Apply uniform translation to all nodes (rigid motion)
    mjd2 = mujoco.MjData(mjm)
    for i in range(0, mjm.nq, 3):
      mjd2.qpos[i] += 0.1  # shift x
    mujoco.mj_forward(mjm, mjd2)

    d2 = mjw.put_data(mjm, mjd2, nworld=nworld)
    mjw.fwd_position(m, d2)
    mjw.make_constraint(m, d2)

    for w in range(nworld):
      nefc = d.nefc.numpy()[w]
      efc_pos_rest = d.efc.pos.numpy()[w, :nefc].copy()
      nefc2 = d2.nefc.numpy()[w]
      efc_pos_shifted = d2.efc.pos.numpy()[w, :nefc2]

      np.testing.assert_allclose(
        efc_pos_shifted,
        efc_pos_rest,
        atol=1e-4,
        err_msg=f"FLEXSTRAIN residuals should be invariant under rigid translation (world {w})",
      )

  @parameterized.parameters(1, 2)
  def test_flexstrain_constraint_rotated(self, nworld):
    """Test FLEXSTRAIN residuals and Jacobians match MuJoCo under large rotation perturbation."""
    xml = """
    <mujoco>
      <worldbody>
        <flexcomp type="grid" count="3 3 3" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="cube" dim="3" mass="1" radius="0.005"
                  dof="trilinear">
          <edge equality="strain"/>
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)

    # Apply a rotation perturbation: rotate all node positions around Y axis by 30 degrees
    # (0.5235 radians)
    theta = 0.5235
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    for i in range(0, mjm.nq, 3):
      x = mjd.qpos[i]
      z = mjd.qpos[i + 2]
      mjd.qpos[i] = x * cos_t - z * sin_t
      mjd.qpos[i + 2] = x * sin_t + z * cos_t

    mujoco.mj_forward(mjm, mjd)

    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    mjw.fwd_position(m, d)
    mjw.make_constraint(m, d)

    nefc = mjd.nefc
    nv = mjm.nv
    for w in range(nworld):
      self.assertEqual(d.nefc.numpy()[w], nefc)

    # residuals
    for w in range(nworld):
      efc_pos_warp = d.efc.pos.numpy()[w, :nefc]
      efc_pos_mj = mjd.efc_pos[:nefc]
      np.testing.assert_allclose(
        efc_pos_warp,
        efc_pos_mj,
        atol=_TOLERANCE,
        err_msg=f"FLEXSTRAIN residuals don't match MuJoCo under rotation (world {w})",
      )

    # Jacobians
    if mujoco.mj_isSparse(mjm):
      mj_efc_J = np.zeros((nefc, nv))
      mujoco.mju_sparse2dense(mj_efc_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
    else:
      mj_efc_J = mjd.efc_J.reshape((nefc, nv))

    for w in range(nworld):
      if m.is_sparse:
        warp_efc_J = np.zeros((nefc, nv))
        mujoco.mju_sparse2dense(
          warp_efc_J,
          d.efc.J.numpy()[w, 0],
          d.efc.J_rownnz.numpy()[w, :nefc],
          d.efc.J_rowadr.numpy()[w, :nefc],
          d.efc.J_colind.numpy()[w, 0],
        )
      else:
        warp_efc_J = d.efc.J.numpy()[w, :nefc, :nv]

      np.testing.assert_allclose(
        warp_efc_J,
        mj_efc_J,
        atol=0.01,
        err_msg=f"FLEXSTRAIN Jacobians don't match MuJoCo under rotation (world {w})",
      )

  @parameterized.parameters(1, 2)
  def test_trilinear_contact_qfrc_constraint(self, nworld):
    """Test qfrc_constraint parity for trilinear flex with ground contacts."""
    xml = """
    <mujoco>
      <option gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="plane" size="1 1 0.1"/>
        <flexcomp type="grid" count="3 3 3" spacing="0.1 0.1 0.1"
                  pos="0 0 0.05" name="cube" dim="3" mass="1" radius="0.02"
                  dof="trilinear">
          <edge equality="strain"/>
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)
    mjw.forward(m, d)

    # Verify contacts are generated
    nacon = d.nacon.numpy()[0]
    self.assertEqual(nacon, mjd.ncon * nworld, "Total contacts mismatch")

    contacts_worldid = d.contact.worldid.numpy()[:nacon]
    for w in range(nworld):
      n_world_contacts = np.sum(contacts_worldid == w)
      self.assertEqual(n_world_contacts, mjd.ncon, f"ncon mismatch for world {w}")

    # Verify qfrc_constraint parity
    qfrc_mj = mjd.qfrc_constraint
    for w in range(nworld):
      qfrc_warp = d.qfrc_constraint.numpy()[w]
      np.testing.assert_allclose(
        qfrc_warp,
        qfrc_mj,
        atol=1e-4,
        err_msg=f"qfrc_constraint mismatch for trilinear flex contacts (world {w})",
      )

  @parameterized.parameters(1, 2)
  def test_flexstrain_jtdaj_blocks(self, nworld):
    """Each flex strain row is in exactly one JTDAJ block whose rows share the head columns."""
    _, _, m, d = test_data.fixture(
      "flex/moving_base_strain.xml",
      overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE, "opt.solver": mujoco.mjtSolver.mjSOL_NEWTON},
      nworld=nworld,
    )
    d.efc.jtdaj_adr.fill_(-1)
    d.efc.jtdaj_nrow.fill_(-1)

    mjw.fwd_position(m, d)

    nefc = d.nefc.numpy()
    nblock = d.efc.jtdaj_nblock.numpy()
    jtdaj_adr = d.efc.jtdaj_adr.numpy()
    jtdaj_nrow = d.efc.jtdaj_nrow.numpy()
    rowadr = d.efc.J_rowadr.numpy()
    rownnz = d.efc.J_rownnz.numpy()
    colind = d.efc.J_colind.numpy()
    for w in range(nworld):
      self.assertGreater(nefc[w], 1)
      count = np.zeros(nefc[w], dtype=int)
      for head, nrow in zip(jtdaj_adr[w, : nblock[w]], jtdaj_nrow[w, : nblock[w]]):
        self.assertLessEqual(head + nrow, nefc[w])
        head_cols = colind[w, 0, rowadr[w, head] : rowadr[w, head] + rownnz[w, head]]
        for row in range(head, head + nrow):
          count[row] += 1
          np.testing.assert_array_equal(colind[w, 0, rowadr[w, row] : rowadr[w, row] + rownnz[w, row]], head_cols)
      np.testing.assert_array_equal(count, 1)

  @parameterized.parameters(1, 2)
  def test_trilinear_element_contact_qfrc_constraint(self, nworld):
    """Test qfrc_constraint parity for trilinear flex element contacts with a dense Jacobian."""
    # the sphere touches the interior of a bottom triangle of the flex, where the trilinear
    # basis restricted to the face is bilinear in the reference coordinates of the contact
    xml = """
    <mujoco>
      <option gravity="0 0 -9.81" jacobian="dense"/>
      <worldbody>
        <geom type="sphere" size="0.05"/>
        <flexcomp type="grid" count="3 3 3" spacing="0.1 0.1 0.1" pos="0.045 0.025 0.15"
                  name="cube" dim="3" mass="1" radius="0.001" cellcount="1 1 1" dof="trilinear">
          <elasticity young="1e4" poisson="0.3" damping="1e-3"/>
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)
    d.qfrc_constraint.fill_(wp.inf)
    mjw.forward(m, d)

    # the contacts are element contacts
    self.assertGreater(mjd.ncon, 0)
    self.assertTrue((mjd.contact.elem[:, 1] >= 0).all())

    nacon = d.nacon.numpy()[0]
    self.assertEqual(nacon, mjd.ncon * nworld, "Total contacts mismatch")

    for w in range(nworld):
      np.testing.assert_allclose(
        d.qfrc_constraint.numpy()[w],
        mjd.qfrc_constraint,
        atol=1e-4,
        err_msg=f"qfrc_constraint mismatch for trilinear flex element contacts (world {w})",
      )

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    nworld=(1, 2),
  )
  def test_flex_constraints_parity(self, jacobian, nworld):
    """Test strain equality constraint parity for moving_base_strain.xml."""
    # moving_base_strain.xml has no keyframes or contacts (ncon=0, nefc=18).
    mjm, mjd, m, d = test_data.fixture(
      "flex/moving_base_strain.xml",
      overrides={"opt.jacobian": jacobian},
      nworld=nworld,
    )
    self.assertGreater(mjd.nefc, 0)

    for arr in (d.efc.J, d.efc.D, d.efc.aref, d.efc.pos, d.efc.margin):
      arr.fill_(wp.nan)

    mjw.fwd_position(m, d)

    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc", m.nv, nworld)

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    njmax_and_nnz=((64, None), (4, None), (64, 10)),
    nworld=(1, 2),
  )
  def test_flex_edge_equality_rows(self, jacobian, njmax_and_nnz, nworld):
    """Edge equality rows follow edge order, skip rigid edges, and keep the rows that fit."""
    njmax, njmax_nnz = njmax_and_nnz
    sparse = jacobian == mujoco.mjtJacobian.mjJAC_SPARSE
    if njmax_nnz is not None and not sparse:
      self.skipTest("njmax_nnz only applies to sparse Jacobians")

    # equality disabled during setup so the initial state fits in njmax
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="rope" type="grid" count="8 1 1" spacing="0.1 0.1 0.1" dim="1" mass="1">
            <pin id="0 1"/>
            <edge equality="true"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.05,
      overrides={"opt.jacobian": jacobian, "opt.disableflags": DisableBit.EQUALITY | DisableBit.CONTACT},
      nworld=nworld,
      njmax=njmax,
      njmax_nnz=njmax_nnz,
    )
    self.assertTrue(m.flexedge_rigid.numpy()[0])
    nrow = mjm.nflexedge - 1

    m.opt.disableflags = int(DisableBit.CONTACT)
    mjm.opt.disableflags = int(DisableBit.CONTACT)
    mujoco.mj_forward(mjm, mjd)
    self.assertEqual(mjd.nefc, nrow)
    mj_J = np.zeros((mjd.nefc, mjm.nv))
    if mujoco.mj_isSparse(mjm):
      mujoco.mju_sparse2dense(mj_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
    else:
      mj_J = mjd.efc_J.reshape(mjd.nefc, mjm.nv)

    for arr in (d.ne, d.nefc, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind):
      arr.fill_(-1)
    for arr in (d.efc.J, d.efc.D, d.efc.pos):
      arr.fill_(wp.inf)
    d.overflow.zero_()

    mjw.make_constraint(m, d)

    nnz_overflow = d.overflow.numpy() & int(mjw.OverflowType.NJMAX_NNZ)
    for w in range(nworld):
      if njmax_nnz is not None:
        # the rows of a flex are dropped together
        self.assertEqual(d.nefc.numpy()[w], 0)
        self.assertTrue(nnz_overflow[w])
        continue

      self.assertEqual(d.nefc.numpy()[w], nrow)
      self.assertEqual(d.ne.numpy()[w], nrow)
      self.assertFalse(nnz_overflow[w])
      n = min(nrow, njmax)
      if sparse:
        J = np.zeros((n, mjm.nv))
        mujoco.mju_sparse2dense(
          J,
          d.efc.J.numpy()[w, 0].astype(np.float64),
          d.efc.J_rownnz.numpy()[w, :n],
          d.efc.J_rowadr.numpy()[w, :n],
          d.efc.J_colind.numpy()[w, 0],
        )
        rowadr, rownnz = d.efc.J_rowadr.numpy()[w, :n], d.efc.J_rownnz.numpy()[w, :n]
        np.testing.assert_array_less(rowadr + rownnz, d.njmax_nnz + 1)
      else:
        J = d.efc.J.numpy()[w, :n, : mjm.nv]
      np.testing.assert_allclose(J, mj_J[:n], atol=_TOLERANCE, err_msg="J")
      np.testing.assert_allclose(d.efc.pos.numpy()[w, :n], mjd.efc_pos[:n], atol=_TOLERANCE, err_msg="pos")
      np.testing.assert_allclose(d.efc.D.numpy()[w, :n], mjd.efc_D[:n], rtol=_TOLERANCE, err_msg="D")


class FlexPassiveForcesTest(parameterized.TestCase):
  """Tests for flex passive forces parity with MuJoCo."""

  @parameterized.product(
    xml_and_atol=[
      # 3D SVK Elasticity (dof=full)
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="softbody" type="grid" count="3 3 3" spacing="0.1 0.1 0.1" dim="3" mass="1" dof="full">
              <elasticity young="1e4" poisson="0.3"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        _TOLERANCE,
      ),
      # 2D Cloth with bending/stretching (elastic2d=both)
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1">
              <elasticity young="3e3" poisson="0.3" thickness="1e-2" damping="1e-3" elastic2d="both"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        _TOLERANCE,
      ),
      # 2D Cloth with orthotropic shear modulus (elastic2d=both, shear < G_iso)
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1">
              <elasticity young="3e3" poisson="0.3" shear="2e2" thickness="1e-2" damping="1e-3" elastic2d="both"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        _TOLERANCE,
      ),
      # Interpolated trilinear shell with orthotropic shear modulus
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="shell" type="grid" count="3 3 3" cellcount="1 1 1" spacing="0.1 0.1 0.1"
                      dim="3" mass="1" dof="trilinear">
              <elasticity young="3e3" poisson="0.3" shear="2e2" thickness="1e-2" damping="1e-3" elastic2d="both"/>
              <contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        _TOLERANCE,
      ),
      # 2D Cloth with dof=2d (elastic2d=stretch only)
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1" dof="2d">
              <elasticity young="3e3" poisson="0.3" thickness="1e-2" damping="1e-3" elastic2d="stretch"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        _TOLERANCE,
      ),
      # 2D Cloth with stretch only (dof=full)
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1">
              <elasticity young="3e3" poisson="0.3" thickness="1e-2" damping="1e-3" elastic2d="stretch"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        _TOLERANCE,
      ),
      # 2D Cloth with bend only (dof=full)
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1">
              <elasticity young="3e3" poisson="0.3" thickness="1e-2" damping="1e-3" elastic2d="bend"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        _TOLERANCE,
      ),
      # 3D Trilinear Elasticity (dof=trilinear)
      (
        """
        <mujoco>
          <worldbody>
            <flexcomp name="softbody" type="grid" count="3 3 3" spacing="0.1 0.1 0.1" dim="3" mass="1" dof="trilinear">
              <elasticity young="1e4" poisson="0.3" damping="1e-3"/>
              <contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        _TOLERANCE,
      ),
    ],
    nworld=[1, 2],
  )
  def test_passive_forces_parity(self, xml_and_atol, nworld):
    xml, atol = xml_and_atol
    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if 'dof="trilinear"' in xml and "elastic2d=" in xml:
      if not util_pkg.check_version("mujoco>=4.1.1"):
        self.skipTest("Requires MuJoCo >= 4.1.1")
    elif 'dim="2"' in xml and ('elastic2d="both"' in xml or 'elastic2d="bend"' in xml):
      if not util_pkg.check_version("mujoco>=4.1.1"):
        self.skipTest("Requires MuJoCo >= 4.1.1")
    mjm, mjd, m, d = test_data.fixture(xml=xml, qpos_noise=0.05, qvel_noise=0.05, nworld=nworld)
    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.passive(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)
    mujoco.mj_passive(mjm, mjd)

    for w in range(nworld):
      np.testing.assert_allclose(
        d.qfrc_spring.numpy()[w],
        mjd.qfrc_spring,
        atol=atol,
        err_msg=f"qfrc_spring mismatch for world {w}",
      )
      np.testing.assert_allclose(
        d.qfrc_damper.numpy()[w],
        mjd.qfrc_damper,
        atol=atol,
        err_msg=f"qfrc_damper mismatch for world {w}",
      )
      np.testing.assert_allclose(
        d.qfrc_passive.numpy()[w],
        mjd.qfrc_passive,
        atol=atol,
        err_msg=f"qfrc_passive mismatch for world {w}",
      )

  @parameterized.parameters(1, 2)
  def test_flex_3d_snh_passive(self, nworld):
    """Tests 3D Stable Neo-Hookean spring forces and PSD-projected Rayleigh damping."""
    spec = mujoco.MjSpec.from_string(
      """
      <mujoco>
        <option integrator="discrete" timestep="0.01" gravity="0 0 0"/>
        <worldbody>
          <body name="v0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="1 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v2" pos="0 1 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v3" pos="0 0 1">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="tet" dim="3" body="v0 v1 v2 v3"
                vertex="0 0 0  0 0 0  0 0 0  0 0 0" element="0 1 2 3">
            <elasticity young="1200" poisson="0.3" damping="0.1"/>
            <contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    # Inverted and collapsed configurations where unprojected SNH Hessian is indefinite
    qpos = np.zeros((nworld, mjm.nq), dtype=np.float32)
    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qpos[0, 11] = -1.7
    qvel[0] = np.array([0.3, -0.4, 0.2, -0.5, 0.2, -0.1, 0.4, -0.3, 0.5, -0.2, 0.6, -0.8], dtype=np.float32)
    mjds = [mjd]
    if nworld == 2:
      qpos[1] = np.array([0.05, -0.02, 0.03, 0.12, 0.04, -0.05, -0.03, 0.08, 0.02, 0.04, -0.06, -1.0], dtype=np.float32)
      qvel[1] = np.array([-0.2, 0.5, -0.3, 0.4, -0.1, 0.3, -0.5, 0.2, -0.4, 0.3, -0.7, 0.9], dtype=np.float32)
      mjds.append(mujoco.MjData(mjm))

    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)

    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.flex(m, d)
    mjw.com_vel(m, d)
    mjw.passive(m, d)

    for w in range(nworld):
      mjds[w].qpos[:] = qpos[w]
      mjds[w].qvel[:] = qvel[w]
      mujoco.mj_kinematics(mjm, mjds[w])
      mujoco.mj_comPos(mjm, mjds[w])
      mujoco.mj_flex(mjm, mjds[w])
      mujoco.mj_fwdVelocity(mjm, mjds[w])
      mujoco.mj_passive(mjm, mjds[w])

      np.testing.assert_allclose(
        d.qfrc_spring.numpy()[w],
        mjds[w].qfrc_spring,
        atol=_TOLERANCE,
        err_msg=f"SNH qfrc_spring mismatch for world {w}",
      )
      # Under pure reflection (world 0), SNH produces a restoring force in +z on v3
      if w == 0:
        self.assertGreater(float(d.qfrc_spring.numpy()[w, 11]), 0.0)

      # PSD-projected SNH Rayleigh damping must be strictly dissipative (v^T f_damper <= 0)
      power = float(np.dot(qvel[w], d.qfrc_damper.numpy()[w]))
      self.assertLess(power, 0.0)
      np.testing.assert_allclose(
        d.qfrc_passive.numpy()[w],
        d.qfrc_spring.numpy()[w] + d.qfrc_damper.numpy()[w],
        atol=1e-5,
      )

    if nworld == 2:
      self.assertFalse(np.allclose(d.qfrc_spring.numpy()[0], d.qfrc_spring.numpy()[1]))
      self.assertFalse(np.allclose(d.qfrc_damper.numpy()[0], d.qfrc_damper.numpy()[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_flex_welded_child_vertex_passive(self, nworld):
    """Tests 2D flex passive forces when a vertex sits on a welded 0-DOF child body."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" gravity="0 0 0"/>
        <worldbody>
          <body name="turned" pos="0.1 -0.2 0.3" euler="35 -50 70">
            <body name="v0" pos="0 0 0">
              <joint name="v0x" type="slide" axis="1 0 0"/>
              <joint name="v0y" type="slide" axis="0 1 0"/>
              <joint name="v0z" type="slide" axis="0 0 1"/>
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            </body>
            <body name="v1" pos="1 0 0">
              <joint name="v1x" type="slide" axis="1 0 0"/>
              <joint name="v1y" type="slide" axis="0 1 0"/>
              <joint name="v1z" type="slide" axis="0 0 1"/>
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            </body>
            <body name="v2" pos="0.5 0.8 0.1">
              <joint name="v2x" type="slide" axis="1 0 0"/>
              <joint name="v2y" type="slide" axis="0 1 0"/>
              <joint name="v2z" type="slide" axis="0 0 1"/>
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            </body>
            <body name="carrier" pos="0.45 -0.78 0.07" euler="20 -35 45">
              <joint name="v3x" type="slide" axis="1 0 0"/>
              <joint name="v3y" type="slide" axis="0 1 0"/>
              <joint name="v3z" type="slide" axis="0 0 1"/>
              <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
              <body name="v3_welded" pos="0.05 -0.02 0.03">
                <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
              </body>
            </body>
          </body>
        </worldbody>
        <deformable>
          <flex name="flap" dim="2" body="v0 v1 v2 v3_welded"
                vertex="0 0 0  0 0 0  0 0 0  0 0 0"
                element="0 1 2  1 0 3">
            <elasticity young="2000" poisson="0.25" thickness="0.01" damping="0.3" elastic2d="both"/>
            <edge damping="2.0"/>
            <contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """,
      qpos_noise=0.02,
      qvel_noise=0.5,
      nworld=nworld,
    )

    qpos_noisy = d.qpos.numpy().copy()
    qvel_noisy = d.qvel.numpy().copy()

    # 1. Uniform rigid world-space translation velocity should produce zero damping force.
    d.qpos.zero_()
    mjw.kinematics(m, d)
    xmat = test_data.quat_to_mat(d.xquat.numpy())
    qvel_uniform = np.zeros_like(qvel_noisy)
    v_worlds = [np.array([0.7, -0.4, 1.2]), np.array([-0.5, 0.9, -0.3])]
    for w in range(nworld):
      for bname in ("v0", "v1", "v2", "carrier"):
        bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, bname)
        dofadr = mjm.body_dofadr[bid]
        rot = xmat[w, bid].reshape(3, 3)
        qvel_uniform[w, dofadr : dofadr + 3] = rot.T @ v_worlds[w]
    d.qvel.assign(qvel_uniform)

    for arr in (d.flexedge_velocity, d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.flex(m, d)
    mjw.com_vel(m, d)
    mjw.passive(m, d)
    for w in range(nworld):
      np.testing.assert_allclose(
        d.flexedge_velocity.numpy()[w],
        0.0,
        atol=1e-5,
        err_msg=f"uniform world velocity should produce zero edge velocity (world {w})",
      )
      np.testing.assert_allclose(
        d.qfrc_damper.numpy()[w],
        0.0,
        atol=1e-5,
        err_msg=f"uniform world velocity should produce zero damping (world {w})",
      )

    # 2. Non-uniform deformed state and velocity parity with MuJoCo C across distinct worlds.
    qpos0 = np.array([0.02, -0.01, 0.03, -0.01, 0.02, -0.02, 0.01, -0.03, 0.02, -0.02, 0.01, 0.04], dtype=np.float32)
    qvel0 = np.array([0.3, -0.2, 0.1, -0.4, 0.2, 0.3, 0.1, 0.5, -0.2, -0.3, 0.4, -0.1], dtype=np.float32)
    qpos_noisy[0] = qpos0
    qvel_noisy[0] = qvel0
    mjd.qpos[:] = qpos0
    mjd.qvel[:] = qvel0
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos_noisy[1] = qpos0 + 0.015
      qvel_noisy[1] = qvel0 - 0.35
      mjd1.qpos[:] = qpos_noisy[1]
      mjd1.qvel[:] = qvel_noisy[1]
      mjds.append(mjd1)

    d.qpos.assign(qpos_noisy)
    d.qvel.assign(qvel_noisy)
    for arr in (d.flexedge_length, d.flexedge_velocity, d.flexedge_J, d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.flex(m, d)
    mjw.com_vel(m, d)
    mjw.passive(m, d)

    for w in range(nworld):
      mujoco.mj_kinematics(mjm, mjds[w])
      mujoco.mj_comPos(mjm, mjds[w])
      mujoco.mj_flex(mjm, mjds[w])
      mujoco.mj_fwdVelocity(mjm, mjds[w])

      np.testing.assert_allclose(
        d.flexedge_length.numpy()[w],
        mjds[w].flexedge_length,
        atol=_TOLERANCE,
        err_msg=f"flexedge_length mismatch for world {w}",
      )
      np.testing.assert_allclose(
        d.flexedge_velocity.numpy()[w],
        mjds[w].flexedge_velocity,
        atol=_TOLERANCE,
        err_msg=f"flexedge_velocity mismatch for world {w}",
      )
      np.testing.assert_allclose(
        d.flexedge_J.numpy()[w],
        mjds[w].flexedge_J,
        atol=_TOLERANCE,
        err_msg=f"flexedge_J mismatch for world {w}",
      )
      np.testing.assert_allclose(
        d.qfrc_spring.numpy()[w],
        mjds[w].qfrc_spring,
        atol=_TOLERANCE,
        err_msg=f"qfrc_spring mismatch for world {w}",
      )
      np.testing.assert_allclose(
        d.qfrc_damper.numpy()[w],
        mjds[w].qfrc_damper,
        atol=_TOLERANCE,
        err_msg=f"qfrc_damper mismatch for world {w}",
      )
      np.testing.assert_allclose(
        d.qfrc_passive.numpy()[w],
        mjds[w].qfrc_passive,
        atol=_TOLERANCE,
        err_msg=f"qfrc_passive mismatch for world {w}",
      )

    if nworld == 2:
      self.assertFalse(np.allclose(d.qfrc_passive.numpy()[0], d.qfrc_passive.numpy()[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.1.1"),
    "Requires MuJoCo >= 4.1.1",
  )
  @parameterized.product(
    elastic2d_and_atol=[
      ("bend", 5e-3),
      ("stretch", 1e-4),
      ("both", 5e-3),
    ],
    nworld=[1, 2],
  )
  def test_flex_elastic2d_interp(self, elastic2d_and_atol, nworld):
    """Tests 2D interpolated flex passive forces (bending and stretching)."""
    elastic2d, atol = elastic2d_and_atol
    dof = "trilinear"
    xml = f"""
    <mujoco>
      <option gravity="0 0 -9.81">
        <flag contact="disable"/>
      </option>
      <worldbody>
        <flexcomp type="grid" count="4 2 4" spacing=".025 .05 .025" pos="0 0 1"
                  dim="3" cellcount="2 1 2" radius=".001"
                  mass="5" name="softbody" dof="{dof}">
          <elasticity young="1e4" poisson="0.3" damping="1e-3"
                      elastic2d="{elastic2d}" thickness="0.03"/>
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(
      xml=xml,
      qpos_noise=0.01,
      nworld=nworld,
    )
    for arr in (d.qfrc_spring, d.qfrc_passive):
      arr.zero_()

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.passive(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)
    mujoco.mj_passive(mjm, mjd)

    for w in range(nworld):
      np.testing.assert_allclose(
        d.qfrc_spring.numpy()[w],
        mjd.qfrc_spring,
        atol=atol,
        err_msg=f"qfrc_spring mismatch for interpolated elastic2d={elastic2d} dof={dof} (world {w})",
      )

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.1.1"),
    "Requires MuJoCo >= 4.1.1",
  )
  @parameterized.product(
    elastic2d=["bend", "stretch", "both"],
    nworld=[1, 2],
  )
  def test_flex_elastic2d_interp_discrete(self, elastic2d, nworld):
    """Tests 2D interpolated flex passive forces and discrete integrator metric."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp type="grid" count="4 4 4" spacing=".025 .05 .025" pos="0 0 1"
                    dim="3" cellcount="1 2 2" radius=".001"
                    mass="5" name="softbody" dof="trilinear">
            <elasticity young="1e4" poisson="0.3" damping="1e-3"
                        elastic2d="{elastic2d}" thickness="0.03"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.01,
      qvel_noise=0.01,
      nworld=nworld,
    )
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1] += 0.005
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = d.qvel.numpy()[1]
      mjds.append(mjd1)

    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive, d.qacc):
      arr.fill_(wp.inf)

    mjw.forward(m, d)
    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])

    self.assertEqual(m.nflexintcell, 0)
    self.assertEqual(m.nflexcageelem, 4 * (2 * 2 + 1 * 2 + 1 * 2))

    qfrc_spring = d.qfrc_spring.numpy()
    qfrc_damper = d.qfrc_damper.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(
        qfrc_spring[w],
        mjds[w].qfrc_spring,
        atol=5e-3,
        err_msg=f"qfrc_spring mismatch for discrete interpolated elastic2d={elastic2d} (world {w})",
      )
      np.testing.assert_allclose(
        qfrc_damper[w],
        mjds[w].qfrc_damper,
        atol=5e-3,
        err_msg=f"qfrc_damper mismatch for discrete interpolated elastic2d={elastic2d} (world {w})",
      )
      np.testing.assert_allclose(
        qacc[w],
        mjds[w].qacc,
        atol=5e-2,
        rtol=5e-3,
        err_msg=f"qacc mismatch for discrete interpolated elastic2d={elastic2d} (world {w})",
      )
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_spring[0], qfrc_spring[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.1.1"),
    "Requires MuJoCo >= 4.1.1",
  )
  def test_flex_cage_curved_shrinkwrap(self):
    """Tests curved shrink-wrapped shell cage with nonzero 4th barycentric weight and contact."""
    xml = """
    <mujoco>
      <option timestep="0.002" integrator="discrete" solver="Newton"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <flexcomp name="shell" type="ellipsoid" count="6 6 6" spacing="0.02 0.02 0.02"
                  pos="0 0 0.045" cellcount="2 2 2" dim="2" radius="0.002"
                  mass="0.2" dof="trilinear">
          <elasticity young="5e4" poisson="0.3" thickness="0.005" damping="0.01" elastic2d="both"/>
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, qpos_noise=0.003, qvel_noise=0.01)
    # Curved mesh vertices off the coarse cage triangles must exercise the 4th barycentric weight.
    self.assertTrue(np.any(np.abs(mjm.flex_vertweight[:, 3]) > 1e-3))

    for arr in (d.flexvert_xpos, d.qfrc_spring, d.qfrc_damper, d.qacc):
      arr.fill_(wp.inf)

    mjw.forward(m, d)
    mujoco.mj_forward(mjm, mjd)

    self.assertGreater(mjd.ncon, 0)
    np.testing.assert_allclose(d.flexvert_xpos.numpy()[0], mjd.flexvert_xpos, atol=1e-5)
    np.testing.assert_allclose(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, atol=5e-3)
    np.testing.assert_allclose(d.qfrc_damper.numpy()[0], mjd.qfrc_damper, atol=5e-3)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, atol=5e-2, rtol=5e-3)

  @parameterized.product(
    case=[
      ("hinge", "<joint type='hinge' axis='0 1 0'/>", False, False),
      ("ball", "<joint type='ball'/>", False, False),
      ("free", "<freejoint/>", False, False),
      ("moving_ancestor", "<joint type='hinge' axis='0 1 0'/>", True, False),
      ("shared_body", "<freejoint/>", False, True),
    ],
    elastic2d=["stretch", "bend", "both"],
    nworld=[1, 2],
  )
  def test_flex_attachment_jacobian_passive(self, case, elastic2d, nworld):
    """Tests 2D flex stretching and bending passive forces for articulated attachments."""
    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if elastic2d != "stretch" and not util_pkg.check_version("mujoco>=4.1.1"):
      self.skipTest("Requires MuJoCo >= 4.1.1")
    name, joints, sliding_child, shared_body = case
    inertia = '<inertial pos="0 0 0" mass="0.1" diaginertia=".01 .02 .03"/>'
    slides = '<joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>'
    positions = ("0 0 0", ".1 0 0", "0 .1 0", ".1 .1 0")

    count = 2 if shared_body else 3
    v_bodies = "".join(f'<body name="v{v}" pos="{positions[v]}">{inertia}{slides}</body>' for v in range(count))
    v2_xml = '<body name="v2" pos="-.08 .02 .02"/>' if shared_body else ""
    v3_inner = f"{inertia}{slides}" if sliding_child else ""
    carrier_xml = f'<body name="carrier" pos=".08 .08 -.02">{inertia}{joints}{v2_xml}<body name="v3" pos=".02 .02 .02">{v3_inner}</body></body>'

    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          {v_bodies}
          {carrier_xml}
        </worldbody>
        <deformable>
          <flex name="patch" dim="2" body="v0 v1 v2 v3" element="0 1 2 1 3 2">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="100" poisson=".3" thickness=".02" damping=".02" elastic2d="{elastic2d}"/>
          </flex>
        </deformable>
      </mujoco>
      """,
      qpos_noise=0.05,
      qvel_noise=0.5,
      nworld=nworld,
    )

    ref_v_bodies = "".join(f'<body name="v{v}" pos="{positions[v]}">{inertia}{slides}</body>' for v in range(4))
    ref_mjm, ref_mjd, _, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          {ref_v_bodies}
        </worldbody>
        <deformable>
          <flex name="patch" dim="2" body="v0 v1 v2 v3" element="0 1 2 1 3 2">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="100" poisson=".3" thickness=".02" damping=".02" elastic2d="{elastic2d}"/>
          </flex>
        </deformable>
      </mujoco>
      """,
    )

    qpos_np = d.qpos.numpy().copy()
    qvel_np = d.qvel.numpy().copy()
    if nworld == 2:
      qpos1 = qpos_np[1].astype(np.float64)
      mujoco.mj_integratePos(mjm, qpos1, -0.8 * qvel_np[0].astype(np.float64), 0.04)
      qpos_np[1] = qpos1.astype(np.float32)
      qvel_np[1] = -0.7 * qvel_np[0]
      d.qpos.assign(qpos_np)
      d.qvel.assign(qvel_np)

    for arr in (d.flexvert_xpos, d.cvel, d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)

    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.flex(m, d)
    mjw.com_vel(m, d)
    mjw.passive(m, d)

    jacp = np.zeros((3, mjm.nv))
    zero_torque = np.zeros(3)
    for w in range(nworld):
      mjd.qpos[:] = qpos_np[w]
      mjd.qvel[:] = qvel_np[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_comPos(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_comVel(mjm, mjd)

      for v in range(4):
        gv = mjm.flex_vertadr[0] + v
        vpos = mjd.flexvert_xpos[gv]
        bid = mjm.flex_vertbodyid[gv]
        mujoco.mj_jac(mjm, mjd, jacp, None, vpos, bid)
        ref_bid = ref_mjm.flex_vertbodyid[v]
        ref_mjd.qpos[3 * v : 3 * (v + 1)] = vpos - ref_mjm.body_pos[ref_bid]
        ref_mjd.qvel[3 * v : 3 * (v + 1)] = jacp @ mjd.qvel

      mujoco.mj_forward(ref_mjm, ref_mjd)

      expected_spring = np.zeros(mjm.nv)
      expected_damper = np.zeros(mjm.nv)
      for v in range(4):
        gv = mjm.flex_vertadr[0] + v
        vpos = mjd.flexvert_xpos[gv]
        bid = mjm.flex_vertbodyid[gv]
        mujoco.mj_applyFT(mjm, mjd, ref_mjd.qfrc_spring[3 * v : 3 * (v + 1)], zero_torque, vpos, bid, expected_spring)
        mujoco.mj_applyFT(mjm, mjd, ref_mjd.qfrc_damper[3 * v : 3 * (v + 1)], zero_torque, vpos, bid, expected_damper)
      expected_passive = expected_spring + expected_damper

      self.assertGreater(np.linalg.norm(expected_spring), 1e-6)
      self.assertGreater(np.linalg.norm(expected_damper), 1e-6)
      np.testing.assert_allclose(
        d.qfrc_spring.numpy()[w],
        expected_spring,
        atol=1e-4,
        rtol=1e-4,
        err_msg=f"qfrc_spring mismatch for case={name} elastic2d={elastic2d} world={w}",
      )
      np.testing.assert_allclose(
        d.qfrc_damper.numpy()[w],
        expected_damper,
        atol=1e-4,
        rtol=1e-4,
        err_msg=f"qfrc_damper mismatch for case={name} elastic2d={elastic2d} world={w}",
      )
      np.testing.assert_allclose(
        d.qfrc_passive.numpy()[w],
        expected_passive,
        atol=1e-4,
        rtol=1e-4,
        err_msg=f"qfrc_passive mismatch for case={name} elastic2d={elastic2d} world={w}",
      )

    if nworld == 2:
      self.assertFalse(np.allclose(d.qfrc_passive.numpy()[0], d.qfrc_passive.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_flex_elasticity_dynamic_stiffness_stride(self, nworld):
    """Tests dynamic stiffness_size resolution across 24-stride 3D flex and multi-flex models."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="tet" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" dim="3" mass="1">
            <elasticity young="1e4" poisson="0.3" damping="1e-2"/>
          </flexcomp>
          <flexcomp name="rope" type="grid" count="3 1 1" spacing="0.1 0.1 0.1" pos="0 0.5 0" dim="1" mass="1">
            <edge stiffness="50" damping="1e-2"/>
          </flexcomp>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.1 0.1 0.1" pos="0 1.0 0" dim="2" mass="1">
            <elasticity young="3e3" poisson="0.3" thickness="1e-2" damping="1e-2" elastic2d="stretch"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.05,
      qvel_noise=0.05,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      # perturb world 1 non-rigidly: adding the same offset to every slider is a rigid translation,
      # which leaves the passive forces unchanged
      qpos[1] += 0.02 * np.linspace(0, 1, mjm.nq)
      qvel[1] += 0.05 * np.linspace(0, 1, mjm.nv)
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = qvel[1]
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)

    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)

    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.flex(m, d)
    mjw.passive(m, d)

    for w in range(nworld):
      np.testing.assert_allclose(
        d.qfrc_spring.numpy()[w],
        mjds[w].qfrc_spring,
        atol=_TOLERANCE,
        err_msg=f"qfrc_spring mismatch for world {w}",
      )
      np.testing.assert_allclose(
        d.qfrc_damper.numpy()[w],
        mjds[w].qfrc_damper,
        atol=_TOLERANCE,
        err_msg=f"qfrc_damper mismatch for world {w}",
      )
      np.testing.assert_allclose(
        d.qfrc_passive.numpy()[w],
        mjds[w].qfrc_passive,
        atol=_TOLERANCE,
        err_msg=f"qfrc_passive mismatch for world {w}",
      )

    if nworld == 2:
      self.assertFalse(np.allclose(d.qfrc_passive.numpy()[0], d.qfrc_passive.numpy()[1]))

  @parameterized.product(
    winding=[
      ("positive", "0 1 2 3"),
      ("negative", "0 2 1 3"),
    ],
    nworld=[1, 2],
  )
  def test_flex_3d_snh_force_through_inversion(self, winding, nworld):
    """Tests 3D SNH spring force against analytic energy FD and MuJoCo across collapse/inversion."""
    winding_name, elem_str = winding
    young, poisson = 1200.0, 0.3
    mu = young / (2.0 * (1.0 + poisson))
    la = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    alpha = 1.0 + mu / (la + mu)

    spec = mujoco.MjSpec.from_string(
      f"""
      <mujoco>
        <option integrator="discrete" timestep="0.001" gravity="0 0 0"/>
        <worldbody>
          <body name="v0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="1.2 0.1 -0.1">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v2" pos="-0.2 0.9 0.2">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v3" pos="0.3 0.2 1.1">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="tet" dim="3" body="v0 v1 v2 v3"
                vertex="0 0 0  0 0 0  0 0 0  0 0 0" element="{elem_str}">
            <elasticity young="{young}" poisson="{poisson}"/>
            <contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    with wp.ScopedCapture() as capture:
      mjw.kinematics(m, d)
      mjw.com_pos(m, d)
      mjw.flex(m, d)
      mjw.com_vel(m, d)
      mjw.passive(m, d)

    # Rest state has zero spring force
    d.qfrc_spring.fill_(wp.inf)
    wp.capture_launch(capture.graph)
    for w in range(nworld):
      np.testing.assert_allclose(d.qfrc_spring.numpy()[w], 0.0, atol=_TOLERANCE)

    x0 = np.array([mjm.body_pos[mjm.flex_vertbodyid[v]].copy() for v in range(4)], dtype=np.float64)
    D_m = np.column_stack([x0[1] - x0[0], x0[2] - x0[0], x0[3] - x0[0]])
    D_m_inv = np.linalg.inv(D_m)
    vol0 = abs(np.linalg.det(D_m)) / 6.0

    def snh_energy(q):
      pos = x0 + q.reshape(4, 3)
      D_s = np.column_stack([pos[1] - pos[0], pos[2] - pos[0], pos[3] - pos[0]])
      F = D_s @ D_m_inv
      I2 = float(np.sum(F * F))
      J = float(np.linalg.det(F))
      return vol0 * (0.5 * mu * (I2 - 3.0) + 0.5 * (la + mu) * (J - alpha) ** 2)

    def rot_x(a):
      c, s = np.cos(a), np.sin(a)
      return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    def rot_y(a):
      c, s = np.cos(a), np.sin(a)
      return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    def rot_z(a):
      c, s = np.cos(a), np.sin(a)
      return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    U = rot_z(0.5) @ rot_y(-0.3) @ rot_x(0.4)
    V = rot_x(-0.6) @ rot_z(0.2) @ rot_y(0.5)
    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]

    for rank in (1, 2, 3):
      for scale in (1.0, 0.1, 0.0, -0.1, -1.0):
        sv0 = np.array([1.3, 0.85, 1.15], dtype=np.float64)
        for i in range(3 - rank, 3):
          sv0[i] *= scale
        F0 = U @ np.diag(sv0) @ V.T
        q0 = np.zeros(12, dtype=np.float64)
        for v in range(1, 4):
          q0[3 * v : 3 * v + 3] = (F0 - np.eye(3)) @ (x0[v] - x0[0])

        qpos_batch = np.zeros((nworld, 12), dtype=np.float32)
        qpos_batch[0] = q0.astype(np.float32)
        if nworld == 2:
          sv1 = sv0.copy()
          sv1[0] *= 0.92
          F1 = U @ np.diag(sv1) @ V.T
          q1 = np.zeros(12, dtype=np.float64)
          for v in range(1, 4):
            q1[3 * v : 3 * v + 3] = (F1 - np.eye(3)) @ (x0[v] - x0[0])
          qpos_batch[1] = q1.astype(np.float32)

        d.qpos.assign(qpos_batch)
        d.qvel.zero_()
        d.qfrc_spring.fill_(wp.inf)
        wp.capture_launch(capture.graph)

        for w in range(nworld):
          mjds[w].qpos[:] = qpos_batch[w]
          mjds[w].qvel[:] = 0.0
          mujoco.mj_kinematics(mjm, mjds[w])
          mujoco.mj_comPos(mjm, mjds[w])
          mujoco.mj_flex(mjm, mjds[w])
          mujoco.mj_fwdVelocity(mjm, mjds[w])
          mujoco.mj_passive(mjm, mjds[w])

          np.testing.assert_allclose(
            d.qfrc_spring.numpy()[w],
            mjds[w].qfrc_spring,
            atol=1e-2,
            rtol=1e-4,
            err_msg=f"SNH qfrc_spring mismatch vs C ({winding_name}, rank={rank}, scale={scale}, world={w})",
          )

          # Verify against central finite differences of analytic SNH energy
          q_w = qpos_batch[w].astype(np.float64)
          eps = 1e-6
          fd_force = np.zeros(12, dtype=np.float64)
          for i in range(12):
            qp, qm = q_w.copy(), q_w.copy()
            qp[i] += eps
            qm[i] -= eps
            fd_force[i] = -(snh_energy(qp) - snh_energy(qm)) / (2.0 * eps)
          np.testing.assert_allclose(
            d.qfrc_spring.numpy()[w],
            fd_force,
            atol=1e-2,
            rtol=1e-4,
            err_msg=f"SNH qfrc_spring mismatch vs FD ({winding_name}, rank={rank}, scale={scale}, world={w})",
          )

        if nworld == 2 and rank < 3:
          self.assertFalse(np.allclose(d.qfrc_spring.numpy()[0], d.qfrc_spring.numpy()[1]))

  @parameterized.product(
    case=[
      (2, False),
      (3, False),
      (3, True),
    ],
    nworld=[1, 2],
  )
  def test_flex_stretch_damping_and_disable_flags(self, case, nworld):
    """Tests stretch damping at zero/nonzero velocity and DisableBit.SPRING/DAMPER decoupling."""
    dim, snh = case

    elem_str = "0 1 2" if dim == 2 else "0 1 2 3"
    body_str = "v0 v1 v2" if dim == 2 else "v0 v1 v2 v3"
    vert_str = "0 0 0  0 0 0  0 0 0" if dim == 2 else "0 0 0  0 0 0  0 0 0  0 0 0"
    elast_attr = 'thickness="0.05" elastic2d="stretch"' if dim == 2 else ""
    spec = mujoco.MjSpec.from_string(
      f"""
      <mujoco>
        <option integrator="discrete" timestep="0.005" gravity="0 0 0"/>
        <worldbody>
          <body name="v0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="1 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v2" pos="0 1 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v3" pos="0 0 1">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="f" dim="{dim}" body="{body_str}"
                vertex="{vert_str}" element="{elem_str}">
            <elasticity young="1000" poisson="0.3" damping="0.2" {elast_attr}/>
            <contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    if snh:
      spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    qpos = np.zeros((nworld, mjm.nq), dtype=np.float32)
    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qpos[0, 3] = 0.08
    qpos[0, 7] = 0.06
    qvel[0, 3] = 0.4
    qvel[0, 7] = -0.3
    if nworld == 2:
      qpos[1, 3] = 0.12
      qpos[1, 7] = 0.04
      qvel[1, 3] = -0.5
      qvel[1, 7] = 0.6

    # Zero velocity: spring force active, damper force zero
    d.qpos.assign(qpos)
    d.qvel.zero_()
    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.com_vel(m, d)
    mjw.flex(m, d)
    mjw.passive(m, d)
    for w in range(nworld):
      self.assertGreater(np.linalg.norm(d.qfrc_spring.numpy()[w]), 1e-3)
      np.testing.assert_allclose(d.qfrc_damper.numpy()[w], 0.0, atol=1e-6)
      np.testing.assert_allclose(d.qfrc_passive.numpy()[w], d.qfrc_spring.numpy()[w], atol=1e-6)

    # Nonzero velocity with default flags: both spring and damper active and match C
    d.qvel.assign(qvel)
    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)
    mjw.com_vel(m, d)
    mjw.flex(m, d)
    mjw.passive(m, d)
    spring_ref = d.qfrc_spring.numpy().copy()
    damper_ref = d.qfrc_damper.numpy().copy()
    if snh:
      self.assertTrue(bool(d.flex_hessian_valid.numpy()[0]))

    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    for w in range(nworld):
      mjds[w].qpos[:] = qpos[w]
      mjds[w].qvel[:] = qvel[w]
      mujoco.mj_kinematics(mjm, mjds[w])
      mujoco.mj_comPos(mjm, mjds[w])
      mujoco.mj_flex(mjm, mjds[w])
      mujoco.mj_fwdVelocity(mjm, mjds[w])
      mujoco.mj_passive(mjm, mjds[w])
      self.assertGreater(np.linalg.norm(spring_ref[w]), 1e-3)
      self.assertGreater(np.linalg.norm(damper_ref[w]), 1e-3)
      np.testing.assert_allclose(spring_ref[w], mjds[w].qfrc_spring, atol=_TOLERANCE)
      np.testing.assert_allclose(damper_ref[w], mjds[w].qfrc_damper, atol=_TOLERANCE)
      np.testing.assert_allclose(d.qfrc_passive.numpy()[w], mjds[w].qfrc_passive, atol=_TOLERANCE)

    if nworld == 2:
      self.assertFalse(np.allclose(spring_ref[0], spring_ref[1]))
      self.assertFalse(np.allclose(damper_ref[0], damper_ref[1]))

    # DisableBit.SPRING: spring is zero, damper is unchanged, SNH Hessian still built for damping
    m.opt.disableflags = int(mjw.DisableBit.SPRING)
    d.flex_hessian_valid.zero_()
    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)
    mjw.passive(m, d)
    if snh:
      self.assertTrue(bool(d.flex_hessian_valid.numpy()[0]))
    for w in range(nworld):
      np.testing.assert_allclose(d.qfrc_spring.numpy()[w], 0.0, atol=1e-6)
      np.testing.assert_allclose(d.qfrc_damper.numpy()[w], damper_ref[w], atol=1e-5)
      np.testing.assert_allclose(d.qfrc_passive.numpy()[w], damper_ref[w], atol=1e-5)

    # DisableBit.DAMPER: damper is zero, spring is unchanged, SNH Hessian not built by passive
    m.opt.disableflags = int(mjw.DisableBit.DAMPER)
    d.flex_hessian_valid.zero_()
    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)
    mjw.passive(m, d)
    if snh:
      self.assertFalse(bool(d.flex_hessian_valid.numpy()[0]))
    for w in range(nworld):
      np.testing.assert_allclose(d.qfrc_spring.numpy()[w], spring_ref[w], atol=1e-5)
      np.testing.assert_allclose(d.qfrc_damper.numpy()[w], 0.0, atol=1e-6)
      np.testing.assert_allclose(d.qfrc_passive.numpy()[w], spring_ref[w], atol=1e-5)

    # DisableBit.SPRING | DisableBit.DAMPER: both zero
    m.opt.disableflags = int(mjw.DisableBit.SPRING | mjw.DisableBit.DAMPER)
    d.flex_hessian_valid.zero_()
    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)
    mjw.passive(m, d)
    if snh:
      self.assertFalse(bool(d.flex_hessian_valid.numpy()[0]))
    for w in range(nworld):
      np.testing.assert_allclose(d.qfrc_spring.numpy()[w], 0.0, atol=1e-6)
      np.testing.assert_allclose(d.qfrc_damper.numpy()[w], 0.0, atol=1e-6)
      np.testing.assert_allclose(d.qfrc_passive.numpy()[w], 0.0, atol=1e-6)

  @parameterized.parameters(1, 2)
  def test_flex_3d_stvk_vs_snh_reflection(self, nworld):
    """Tests that reflection produces zero force in 3D StVK but restoring force in 3D SNH."""
    spec = mujoco.MjSpec.from_string(
      """
      <mujoco>
        <option integrator="discrete" gravity="0 0 0"/>
        <worldbody>
          <body name="a0"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="a1" pos="1 0 0"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="a2" pos="0 1 0"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="a3" pos="0 0 1"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="b0"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="b1" pos="1 0 0"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="b2" pos="0 1 0"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
          <body name="b3" pos="0 0 1"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="old_stvk" dim="3" body="a0 a1 a2 a3"
                vertex="0 0 0  0 0 0  0 0 0  0 0 0" element="0 1 2 3">
            <elasticity young="100" poisson="0.3"/>
            <contact selfcollide="none"/>
          </flex>
          <flex name="new_snh" dim="3" body="b0 b1 b2 b3"
                vertex="0 0 0  0 0 0  0 0 0  0 0 0" element="0 1 2 3">
            <elasticity young="100" poisson="0.3"/>
            <contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    spec.flexes[1].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    qpos = np.zeros((nworld, mjm.nq), dtype=np.float32)
    # World 0: reflect apex z from +1 to -1
    qpos[0, 11] = -2.0
    qpos[0, 23] = -2.0
    if nworld == 2:
      # World 1: reflect x-vertex from +1 to -1
      qpos[1, 3] = -2.0
      qpos[1, 15] = -2.0

    d.qpos.assign(qpos)
    d.qvel.zero_()
    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.flex(m, d)
    mjw.com_vel(m, d)
    mjw.passive(m, d)

    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    for w in range(nworld):
      mjds[w].qpos[:] = qpos[w]
      mujoco.mj_forward(mjm, mjds[w])
      spring_w = d.qfrc_spring.numpy()[w]
      np.testing.assert_allclose(spring_w, mjds[w].qfrc_spring, atol=_TOLERANCE)
      # StVK is blind to pure reflection (F^T F = I)
      np.testing.assert_allclose(spring_w[:12], 0.0, atol=1e-6)
      # SNH resists inversion (J = -1) with positive restoring force along the reflected axis
      if w == 0:
        self.assertGreater(float(spring_w[23]), 0.0)
      else:
        self.assertGreater(float(spring_w[15]), 0.0)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qfrc_spring.numpy()[0], d.qfrc_spring.numpy()[1]))


class FlexCollisionTest(parameterized.TestCase):
  """Tests for flex collisions."""

  @parameterized.parameters(1, 2)
  def test_plane_cloth_collision(self, nworld):
    xml = """
    <mujoco>
      <worldbody>
        <geom type="plane" size="1 1 0.1"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.004" dim="2" mass="1">
          <contact condim="3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)
    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    self.assertGreater(d.nacon.numpy()[0], 0, "Expected contacts in Warp")
    self.assertGreater(mjd.ncon, 0, "Expected contacts in MuJoCo")

    contacts_worldid = d.contact.worldid.numpy()[: d.nacon.numpy()[0]]
    for w in range(nworld):
      self.assertTrue(
        np.any(contacts_worldid == w),
        f"Expected contacts in world {w}",
      )

  @parameterized.parameters(1, 2)
  def test_sphere_cloth_collision(self, nworld):
    xml = """
    <mujoco>
      <worldbody>
        <geom type="sphere" size="0.1" pos="0 0 0.15"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.05" dim="2" mass="1">
          <contact condim="3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)
    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.collision(m, d)
    self.assertGreater(d.nacon.numpy()[0], 0)

    contacts_worldid = d.contact.worldid.numpy()[: d.nacon.numpy()[0]]
    for w in range(nworld):
      self.assertTrue(
        np.any(contacts_worldid == w),
        f"Expected contacts in world {w}",
      )

  @parameterized.parameters(1, 2)
  def test_self_collision_brute_force(self, nworld):
    # Small cloth, should trigger brute force
    xml = """
    <mujoco>
      <worldbody>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1">
          <contact selfcollide="auto"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)
    xpos = d.flexvert_xpos.numpy()
    for w in range(nworld):
      xpos[w, 2] = xpos[w, 6] + np.array([0.0, 0.0, 0.005])
    d.flexvert_xpos.assign(xpos)

    d.nacon.fill_(-1)
    mjw.collision(m, d)
    self.assertGreater(d.nacon.numpy()[0], 0)

    contacts_worldid = d.contact.worldid.numpy()[: d.nacon.numpy()[0]]
    for w in range(nworld):
      self.assertTrue(
        np.any(contacts_worldid == w),
        f"Expected contacts in world {w}",
      )

  @parameterized.parameters(1, 2)
  def test_self_collision_sap(self, nworld):
    # Larger cloth to trigger SAP (>32 elements)
    xml = """
    <mujoco>
      <worldbody>
        <flexcomp name="cloth" type="grid" count="6 6 1" spacing="0.05 0.05 0.05" dim="2" mass="1">
          <contact selfcollide="auto"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)
    xpos = d.flexvert_xpos.numpy()
    for w in range(nworld):
      xpos[w, 35] = xpos[w, 0] + np.array([0.0, 0.0, 0.01])
    d.flexvert_xpos.assign(xpos)

    d.nacon.fill_(-1)
    mjw.collision(m, d)
    self.assertGreater(d.nacon.numpy()[0], 0)

    contacts_worldid = d.contact.worldid.numpy()[: d.nacon.numpy()[0]]
    for w in range(nworld):
      self.assertTrue(
        np.any(contacts_worldid == w),
        f"Expected contacts in world {w}",
      )

  @parameterized.parameters(1, 2)
  def test_cylinder_cloth_collision(self, nworld):
    xml = """
    <mujoco>
      <worldbody>
        <geom type="cylinder" size="0.01 0.03" pos="-0.066 -0.033 0.058" euler="90 0 0"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.05" dim="2" mass="1">
          <contact condim="3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)
    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    self.assertGreater(d.nacon.numpy()[0], 0, "Expected contacts in Warp")
    self.assertGreater(mjd.ncon, 0, "Expected contacts in MuJoCo")

    contacts_worldid = d.contact.worldid.numpy()[: d.nacon.numpy()[0]]
    for w in range(nworld):
      self.assertTrue(
        np.any(contacts_worldid == w),
        f"Expected contacts in world {w}",
      )

  @parameterized.parameters(1, 2)
  def test_mesh_cloth_collision(self, nworld):
    xml = """
    <mujoco>
      <asset>
        <mesh name="tet" vertex="0 0 0  0.05 0 0  0 0.05 0  0 0 0.05"/>
      </asset>
      <worldbody>
        <geom type="mesh" mesh="tet" pos="-0.08 -0.05 0.04"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.05" dim="2" mass="1">
          <contact condim="3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)
    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    self.assertGreater(d.nacon.numpy()[0], 0, "Expected contacts in Warp")
    self.assertGreater(mjd.ncon, 0, "Expected contacts in MuJoCo")

    contacts_worldid = d.contact.worldid.numpy()[: d.nacon.numpy()[0]]
    for w in range(nworld):
      self.assertTrue(
        np.any(contacts_worldid == w),
        f"Expected contacts in world {w}",
      )

  @parameterized.parameters(1, 2)
  def test_sphere_rope_collision(self, nworld):
    """Test contacts for 1D rope colliding with a sphere (capsule-element collision)."""
    xml = """
    <mujoco>
      <worldbody>
        <geom type="sphere" size="0.05" pos="0.1 0 0.05"/>
        <flexcomp name="rope" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" pos="0 0 0.08" dim="1" mass="1">
          <contact condim="3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    # Warp and MuJoCo >= 4.2.0 deduplicate coincident contacts on elements 2 and 3 at vertex 3
    self.assertEqual(d.nacon.numpy()[0], nworld * 1)
    # TODO(team): remove version check once mujoco >= 4.2.0 is required.
    self.assertEqual(mjd.ncon, 1 if _has_c_flex_dedup() else 2)

    for w in range(nworld):
      contacts_worldid = d.contact.worldid.numpy()[: d.nacon.numpy()[0]]
      w_indices = np.where(contacts_worldid == w)[0]
      self.assertEqual(len(w_indices), 1)
      idx = w_indices[0]
      # Verify it is an element contact (elem 2, vert -1)
      self.assertEqual(int(d.contact.geom.numpy()[idx, 0]), 0)
      self.assertEqual(int(d.contact.geom.numpy()[idx, 1]), -1)
      self.assertEqual(int(d.contact.flex.numpy()[idx, 0]), -1)
      self.assertEqual(int(d.contact.flex.numpy()[idx, 1]), 0)
      self.assertEqual(int(d.contact.elem.numpy()[idx, 1]), 2)
      self.assertEqual(int(d.contact.vert.numpy()[idx, 1]), -1)

  @parameterized.parameters(1, 2)
  def test_mesh_rope_collision(self, nworld):
    """Test contacts for 1D rope colliding with a mesh geom via CCD."""
    xml = """
    <mujoco>
      <asset>
        <mesh name="box_mesh" vertex="-0.05 -0.05 -0.05  0.05 -0.05 -0.05  0.05 0.05 -0.05  -0.05 0.05 -0.05
                                      -0.05 -0.05 0.05   0.05 -0.05 0.05   0.05 0.05 0.05   -0.05 0.05 0.05"/>
      </asset>
      <worldbody>
        <geom type="mesh" mesh="box_mesh" pos="0.1 0 0.05"/>
        <flexcomp name="rope" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" pos="0 0 0.08" dim="1" mass="1">
          <contact condim="3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)
    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertGreater(d.nacon.numpy()[0], 0, "Expected contacts in Warp for 1D rope vs mesh")

  @parameterized.parameters(1, 2)
  def test_ellipsoid_rope_collision(self, nworld):
    """Test contacts for 1D rope colliding with an ellipsoid geom via CCD."""
    xml = """
    <mujoco>
      <worldbody>
        <geom type="ellipsoid" size="0.05 0.05 0.05" pos="0.1 0 0.05"/>
        <flexcomp name="rope" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" pos="0 0 0.08" dim="1" mass="1">
          <contact condim="3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)
    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertGreater(d.nacon.numpy()[0], 0, "Expected contacts in Warp for 1D rope vs ellipsoid")

  @parameterized.parameters(1, 2)
  def test_sphere_cloth_contact_generated(self, nworld):
    """Test that contacts are generated between sphere and cloth."""
    xml = """
    <mujoco>
      <option solver="CG" tolerance="1e-6" timestep=".001"/>
      <size memory="10M"/>

      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>

        <!-- Ground plane -->
        <geom type="plane" size="5 5 .1" pos="0 0 0"/>

        <!-- Sphere positioned just above the cloth -->
        <body pos="0 0 0.12">
          <freejoint/>
          <geom type="sphere" size=".1" mass="1"/>
        </body>

        <!-- Cloth (dim=2 flex) -->
        <flexcomp type="grid" count="4 4 1" spacing=".2 .2 .1" pos="-.3 -.3 0"
                  radius=".02" name="cloth" dim="2" mass=".5">
          <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001"
                   selfcollide="none" conaffinity="1" contype="1"/>
          <edge damping="0.01"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    self.assertEqual(mjm.nflex, 1)
    self.assertEqual(mjm.flex_dim[0], 2)

    self.assertEqual(m.nflex, 1)
    self.assertGreater(m.flex_elemnum.numpy()[0], 0)

    mjw.kinematics(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])

    self.assertGreater(nacon, 0, "Expected contacts between sphere and cloth")
    contacts_worldid = d.contact.worldid.numpy()[:nacon]
    for w in range(nworld):
      self.assertTrue(np.any(contacts_worldid == w), f"Expected contacts in world {w}")

  @parameterized.parameters(1, 2)
  def test_sphere_cloth_no_duplicates(self, nworld):
    """Test that duplicate/redundant contacts are filtered out."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" tolerance="1e-6" timestep=".001"/>
        <worldbody>
          <!-- Sphere positioned exactly above a vertex shared by multiple elements -->
          <body pos="0 0 0.1">
            <freejoint/>
            <geom type="sphere" size=".1" mass="1"/>
          </body>
          <!-- Cloth (dim=2 flex) -->
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="-.2 -.2 0"
                    radius=".02" dim="2" mass=".5">
            <contact condim="3" selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    d.nacon.zero_()
    mjw.kinematics(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0)

    pos = d.contact.pos.numpy()[:nacon]
    worldids = d.contact.worldid.numpy()[:nacon]
    for w in range(nworld):
      w_indices = np.where(worldids == w)[0]
      self.assertGreater(len(w_indices), 0, f"Expected contacts in world {w}")
      for idx, i in enumerate(w_indices):
        for j in w_indices[idx + 1 :]:
          dist = np.linalg.norm(pos[i] - pos[j])
          self.assertGreater(dist, 1e-3, f"Duplicate contacts found at positions: {pos[i]} and {pos[j]} in world {w}")

  @parameterized.parameters(1, 2)
  def test_flex_self_collision_1d(self, nworld):
    """Test active element self-collisions for 1D ropes (Capsule-Capsule)."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="rope" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 0"
                    radius=".02" dim="1" mass=".5">
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    m.flex_selfcollide.assign(np.array([4], dtype=np.int32))

    v0_global_idx = int(m.flex_vertadr.numpy()[0])
    v_global_idx = int(m.flex_vertadr.numpy()[0]) + 3
    xpos = d.flexvert_xpos.numpy()
    for w in range(nworld):
      xpos[w, v_global_idx] = xpos[w, v0_global_idx] + np.array([0.0, 0.0, 0.01 * (w + 1)])
    d.flexvert_xpos.assign(xpos)

    ws = collision_flex._allocate_flex_workspace(m, d)
    ctx = collision_core.create_collision_context(d.naconmax)
    reference_pairs = None
    reference_bounds = None
    for margin, gap in ((0.0, 0.0), (0.1, 0.0), (0.0, -0.03)):
      m.flex_margin.fill_(margin)
      m.flex_gap.fill_(gap)
      collision_flex.flex_broadphase_aabb(m, d)
      bounds = collision_flex._flex_bvh_update(m, d)
      d.ncollision.zero_()
      ctx.collision_pair.fill_(-1)
      ctx.collision_worldid.fill_(-1)
      collision_flex._flex_bvh_collision(m, d, ctx, ws, is_self=True, bvh_bounds=bounds, enable_sat=True)
      npair = int(d.ncollision.numpy()[0])
      self.assertGreater(npair, 0)
      self.assertLessEqual(npair, d.naconmax)
      pairs = ctx.collision_pair.numpy()[:npair]
      worldids = ctx.collision_worldid.numpy()[:npair]
      pair_set = {(int(w), int(p[0]), int(p[1])) for w, p in zip(worldids, pairs)}
      self.assertLen(pair_set, npair)
      if reference_pairs is None:
        reference_pairs = pair_set
        reference_bounds = [arr.numpy() for arr in bounds]
      else:
        self.assertEqual(pair_set, reference_pairs)
        for actual, expected in zip(bounds, reference_bounds):
          np.testing.assert_array_equal(actual.numpy(), expected)

    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0, "Expected at least one contact from 1D self-collision")

    contacts_worldid = d.contact.worldid.numpy()[:nacon]
    for w in range(nworld):
      found = False
      for idx in range(nacon):
        if contacts_worldid[idx] != w:
          continue
        g0 = int(d.contact.geom.numpy()[idx, 0])
        g1 = int(d.contact.geom.numpy()[idx, 1])
        f0 = int(d.contact.flex.numpy()[idx, 0])
        f1 = int(d.contact.flex.numpy()[idx, 1])
        e0 = int(d.contact.elem.numpy()[idx, 0])
        e1 = int(d.contact.elem.numpy()[idx, 1])

        if g0 == -1 and g1 == -1 and f0 == 0 and f1 == 0:
          if (e0 == 0 and e1 == 2) or (e0 == 2 and e1 == 0):
            found = True
            self.assertGreaterEqual(int(d.contact.dim.numpy()[idx]), 3)
            break

      self.assertTrue(found, f"Expected active element self-collision contact between element 0 and 2 not found in world {w}")

  @parameterized.parameters(1, 2)
  def test_flex_self_collision_2d(self, nworld):
    """Test active element self-collisions for 2D meshes (Triangle-Triangle via GJK/EPA)."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0"
                    radius=".02" dim="2" mass=".5">
            <contact selfcollide="auto"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    elem_num = m.flex_elemnum.numpy()[0]
    dim = int(m.flex_dim.numpy()[0])
    elem_data_idx = int(m.flex_elemdataadr.numpy()[0])
    elem_verts = m.flex_elem.numpy()[elem_data_idx : elem_data_idx + elem_num * (dim + 1)].reshape(elem_num, dim + 1)

    e1 = -1
    e2 = -1
    for i in range(elem_num):
      for j in range(i + 1, elem_num):
        if len(set(elem_verts[i]) & set(elem_verts[j])) == 0:
          e1 = i
          e2 = j
          break
      if e1 >= 0:
        break

    self.assertGreaterEqual(e1, 0)
    self.assertGreaterEqual(e2, 0)

    vert_adr = int(m.flex_vertadr.numpy()[0])
    xpos = d.flexvert_xpos.numpy()

    for w in range(nworld):
      p_center1 = np.zeros(3)
      for v_idx in elem_verts[e1]:
        p_center1 += xpos[w, vert_adr + v_idx]
      p_center1 /= dim + 1

      p_center2 = np.zeros(3)
      for v_idx in elem_verts[e2]:
        p_center2 += xpos[w, vert_adr + v_idx]
      p_center2 /= dim + 1

      shift = p_center1 - p_center2 + np.array([0.0, 0.0, 0.005])
      for v_idx in elem_verts[e2]:
        xpos[w, vert_adr + v_idx] += shift

    d.flexvert_xpos.assign(xpos)

    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0, "Expected at least one contact from 2D self-collision")

    contacts_worldid = d.contact.worldid.numpy()[:nacon]
    for w in range(nworld):
      found = False
      for idx in range(nacon):
        if contacts_worldid[idx] != w:
          continue
        g0 = int(d.contact.geom.numpy()[idx, 0])
        g1 = int(d.contact.geom.numpy()[idx, 1])
        f0 = int(d.contact.flex.numpy()[idx, 0])
        f1 = int(d.contact.flex.numpy()[idx, 1])
        elem0 = int(d.contact.elem.numpy()[idx, 0])
        elem1 = int(d.contact.elem.numpy()[idx, 1])

        if g0 == -1 and g1 == -1 and f0 == 0 and f1 == 0:
          if (elem0 == e1 and elem1 == e2) or (elem0 == e2 and elem1 == e1):
            found = True
            self.assertGreaterEqual(int(d.contact.dim.numpy()[idx]), 3)
            break

      self.assertTrue(
        found, f"Expected active element self-collision contact between element {e1} and {e2} not found in world {w}"
      )

  @parameterized.parameters(1, 2)
  def test_flex_self_collision_weld_exclusion(self, nworld):
    """Test self-collision exclusions when vertices are welded to the same body."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="rope" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 0"
                    radius=".02" dim="1" mass=".5">
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    m.flex_selfcollide.assign(np.array([4], dtype=np.int32))

    v0_global_idx = int(m.flex_vertadr.numpy()[0])
    v_global_idx = int(m.flex_vertadr.numpy()[0]) + 3
    xpos = d.flexvert_xpos.numpy()
    for w in range(nworld):
      xpos[w, v_global_idx] = xpos[w, v0_global_idx] + np.array([0.0, 0.0, 0.01])
    d.flexvert_xpos.assign(xpos)

    vertbody = m.flex_vertbodyid.numpy()
    vertbody[v0_global_idx] = 1
    vertbody[v_global_idx] = 1
    m.flex_vertbodyid.assign(vertbody)

    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 0, "Expected 0 contacts due to weld same-body exclusion")

  @parameterized.parameters(1, 2)
  def test_flex_self_collision_bitmask_filtering(self, nworld):
    """Test that flex self-collision requires (flex_contype & flex_conaffinity) != 0."""
    # Disjoint bitmasks: contype="1" conaffinity="2" (1 & 2 == 0)
    _, _, m_disjoint, d_disjoint = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="rope" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 0"
                    radius=".02" dim="1" mass=".5">
            <contact selfcollide="auto" contype="1" conaffinity="2"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertFalse(m_disjoint.has_flex_selfcollide)

    # Overlapping bitmasks: contype="3" conaffinity="1" (3 & 1 == 1 != 0)
    _, _, m_overlap, d_overlap = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="rope" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 0"
                    radius=".02" dim="1" mass=".5">
            <contact selfcollide="auto" contype="3" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertTrue(m_overlap.has_flex_selfcollide)

    v0_idx = int(m_overlap.flex_vertadr.numpy()[0])
    v3_idx = v0_idx + 3
    xpos = d_overlap.flexvert_xpos.numpy()
    for w in range(nworld):
      xpos[w, v3_idx] = xpos[w, v0_idx] + np.array([0.0, 0.0, 0.01])
    d_overlap.flexvert_xpos.assign(xpos)

    mjw.collision(m_overlap, d_overlap)
    nacon = int(d_overlap.nacon.numpy()[0])
    self.assertGreater(nacon, 0, "Expected self-collision contacts when contype & conaffinity != 0")

  @parameterized.named_parameters(
    (
      "no_geom",
      """
      <flexcomp name="f0" count="2 2 1">
        <contact selfcollide="none"/>
      </flexcomp>
      """,
      (False, False, False),
    ),
    (
      "disjoint_geom",
      """
      <geom size="0.1"/>
      <flexcomp name="f0" count="2 2 1">
        <contact selfcollide="none" contype="2" conaffinity="2"/>
      </flexcomp>
      """,
      (False, False, False),
    ),
    (
      "plane_only",
      """
      <geom type="plane" size="1 1 0.1" contype="3" conaffinity="3"/>
      <geom size="0.1"/>
      <flexcomp name="f0" count="2 2 1">
        <contact selfcollide="none" contype="2" conaffinity="2"/>
      </flexcomp>
      """,
      (True, False, False),
    ),
    (
      "sphere_compatible",
      """
      <geom size="0.1" contype="2" conaffinity="0"/>
      <flexcomp name="f0" count="2 2 1">
        <contact selfcollide="none" contype="0" conaffinity="2"/>
      </flexcomp>
      """,
      (True, True, False),
    ),
    (
      "two_flex_disjoint",
      """
      <flexcomp name="f0" count="2 2 1">
        <contact selfcollide="none"/>
      </flexcomp>
      <flexcomp name="f1" count="2 2 1" pos="0 0 0.5">
        <contact selfcollide="none" contype="2" conaffinity="2"/>
      </flexcomp>
      """,
      (False, False, False),
    ),
    (
      "two_flex_compatible",
      """
      <flexcomp name="f0" count="2 2 1">
        <contact selfcollide="none"/>
      </flexcomp>
      <flexcomp name="f1" count="2 2 1" pos="0 0 0.5">
        <contact selfcollide="none"/>
      </flexcomp>
      """,
      (False, False, True),
    ),
  )
  def test_flex_contact_flags(self, body_xml, expected):
    """Test static flex contact dispatch flags reflect geom types and bitmasks."""
    mjm = mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <worldbody>
          {body_xml}
        </worldbody>
      </mujoco>
    """)
    m = mjw.put_model(mjm)
    self.assertEqual((m.has_flex_geom_contact, m.has_flex_elem_geom_contact, m.has_flex_flex_contact), expected)

  @parameterized.parameters(1, 2)
  def test_flex_self_collision_no_adjacent_contacts(self, nworld):
    """Test that a flat cloth does not generate any self-collision contacts."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco model="Poncho">
        <option solver="CG" tolerance="1e-6" jacobian="sparse"/>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="10 10 1" spacing="0.05 0.05 0.05"
                    radius="0.01" dim="2" rgba="1 0.5 0.5 1" pos="0 0 2" mass=".1">
            <contact selfcollide="auto"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjw.kinematics(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 0, f"Expected 0 self-collision contacts on a flat cloth, but got {nacon}")

  @parameterized.parameters(1, 2)
  def test_flex_mesh(self, nworld):
    """Test that contacts are generated between mesh and cloth."""
    xml = """
    <mujoco>
      <option solver="CG" tolerance="1e-6" timestep=".001"/>
      <size memory="10M"/>

      <asset>
        <mesh name="box" scale="0.1 0.1 0.1"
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
        <light pos="0 0 3" dir="0 0 -1"/>

        <!-- Ground plane -->
        <geom type="plane" size="5 5 .1" pos="0 0 0"/>

        <!-- Mesh positioned just above the cloth -->
        <body pos="0 0 0.12">
          <freejoint/>
          <geom type="mesh" mesh="box" mass="1"/>
        </body>

        <!-- Cloth (dim=2 flex) -->
        <flexcomp type="grid" count="4 4 1" spacing=".2 .2 .1" pos="-.3 -.3 0"
                  radius=".02" name="cloth" dim="2" mass=".5">
          <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001"
                   selfcollide="none" conaffinity="1" contype="1"/>
          <edge damping="0.01"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    self.assertEqual(mjm.nflex, 1)
    self.assertEqual(mjm.flex_dim[0], 2)

    self.assertEqual(m.nflex, 1)
    self.assertGreater(m.flex_elemnum.numpy()[0], 0)

    mjw.kinematics(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])

    self.assertGreater(nacon, 0, "Expected contacts between mesh and cloth")
    contacts_worldid = d.contact.worldid.numpy()[:nacon]
    for w in range(nworld):
      self.assertTrue(np.any(contacts_worldid == w), f"Expected contacts in world {w}")

  @parameterized.parameters(1, 2)
  def test_flex_lookup_maps(self, nworld):
    """Test that precomputed flex lookup maps are correctly populated."""
    xml = """
    <mujoco>
      <worldbody>
        <!-- Two distinct grid flex comps to test multi-flex models -->
        <flexcomp name="cloth1" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0"
                  radius=".02" dim="2" mass=".5">
          <contact selfcollide="none"/>
        </flexcomp>
        <flexcomp name="cloth2" type="grid" count="4 4 1" spacing=".2 .2 .1" pos="1 1 0"
                  radius=".02" dim="2" mass=".5">
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, _ = test_data.fixture(xml=xml, nworld=nworld)

    self.assertEqual(m.nflex, 2)

    flex_elemflexid = m.flex_elemflexid.numpy()
    flex_shellflexid = m.flex_shellflexid.numpy()
    flex_vertflexid = m.flex_vertflexid.numpy()

    self.assertEqual(len(flex_elemflexid), m.nflexelem)
    self.assertEqual(len(flex_shellflexid), m.nflexshelldata)
    self.assertEqual(len(flex_vertflexid), m.nflexvert)

    shell_offset = 0
    for i in range(m.nflex):
      elem_start = m.flex_elemadr.numpy()[i]
      elem_num = m.flex_elemnum.numpy()[i]
      np.testing.assert_array_equal(
        flex_elemflexid[elem_start : elem_start + elem_num],
        i,
        err_msg=f"Element mapping mismatch for flex {i}",
      )

      self.assertEqual(m.flex_shelladr.numpy()[i], shell_offset)

      shell_num = m.flex_shellnum.numpy()[i]
      np.testing.assert_array_equal(
        flex_shellflexid[shell_offset : shell_offset + shell_num],
        i,
        err_msg=f"Shell mapping mismatch for flex {i}",
      )
      shell_offset += shell_num

      vert_start = m.flex_vertadr.numpy()[i]
      vert_num = m.flex_vertnum.numpy()[i]
      np.testing.assert_array_equal(
        flex_vertflexid[vert_start : vert_start + vert_num],
        i,
        err_msg=f"Vertex mapping mismatch for flex {i}",
      )

  @parameterized.parameters(1, 2)
  def test_sphere_cloth_pruned_by_broadphase(self, nworld):
    """Test that far-away geoms are successfully pruned by broadphase (yielding 0 contacts)."""
    xml = """
    <mujoco>
      <option solver="CG" tolerance="1e-6" timestep=".001"/>
      <size memory="10M"/>

      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>

        <!-- Sphere positioned very far away from the cloth -->
        <body pos="10.0 10.0 10.0">
          <freejoint/>
          <geom type="sphere" size=".1" mass="1"/>
        </body>

        <!-- Cloth (dim=2 flex) -->
        <flexcomp type="grid" count="4 4 1" spacing=".2 .2 .1" pos="-.3 -.3 0"
                  radius=".02" name="cloth" dim="2" mass=".5">
          <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001"
                   selfcollide="none" conaffinity="1" contype="1"/>
          <edge damping="0.01"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    d.nacon.zero_()
    mjw.kinematics(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], 0, "Expected 0 contacts because the sphere is very far away")

  @parameterized.parameters(1, 2)
  def test_sphere_cloth_exact_bounds(self, nworld):
    """Test that the dynamic flex AABB calculation computes the exact expected bounding box."""
    xml = """
    <mujoco>
      <worldbody>
        <!-- Cloth (dim=2 flex) -->
        <flexcomp type="grid" count="4 4 1" spacing=".2 .2 .1" pos="-.3 -.3 0"
                  radius=".02" name="cloth" dim="2" mass=".5">
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    mjw.kinematics(m, d)
    mjw.collision(m, d)

    radius = m.flex_radius.numpy()[0]
    margin = m.flex_margin.numpy()[0] + m.flex_gap.numpy()[0]
    inflate = radius + margin

    vert_adr = m.flex_vertadr.numpy()[0]
    vert_num = m.flex_vertnum.numpy()[0]

    for w in range(nworld):
      aabb_min = d.flex_aabb_min.numpy()[w, 0]
      aabb_max = d.flex_aabb_max.numpy()[w, 0]
      verts = d.flexvert_xpos.numpy()[w, vert_adr : vert_adr + vert_num]
      v_min = np.min(verts, axis=0)
      v_max = np.max(verts, axis=0)
      expected_min = v_min - inflate
      expected_max = v_max + inflate
      np.testing.assert_allclose(aabb_min, expected_min, atol=1e-5)
      np.testing.assert_allclose(aabb_max, expected_max, atol=1e-5)

  @parameterized.parameters(1, 2)
  def test_plane_cloth_contact_generated(self, nworld):
    """Test that contacts are generated between plane and cloth vertices."""
    xml = """
    <mujoco>
      <option solver="CG" tolerance="1e-6" timestep=".001"/>
      <size memory="10M"/>

      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>

        <!-- Ground plane -->
        <geom type="plane" size="5 5 .1" pos="0 0 0"/>

        <!-- Cloth (dim=2 flex) placed just above the plane -->
        <flexcomp type="grid" count="4 4 1" spacing=".2 .2 .1" pos="-.3 -.3 0.01"
                  radius=".02" name="cloth" dim="2" mass=".5">
          <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001"
                   selfcollide="none" conaffinity="1" contype="1"/>
          <edge damping="0.01"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    mjw.kinematics(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0, "Expected contacts between plane and cloth vertices")

    contact_geom = d.contact.geom.numpy()[:nacon]
    contacts_worldid = d.contact.worldid.numpy()[:nacon]
    for w in range(nworld):
      w_indices = np.where(contacts_worldid == w)[0]
      self.assertGreater(len(w_indices), 0, f"Expected contacts in world {w}")
      plane_contacts = np.sum(contact_geom[w_indices, 0] == 0)
      self.assertGreater(plane_contacts, 0, f"Expected at least one contact with the plane in world {w}")

  @parameterized.parameters(1, 2)
  def test_plane_cloth_no_fps_limit(self, nworld):
    """Test that flex-geom contacts are not limited to MJ_MAXCONPAIR (50)."""
    xml = """
    <mujoco>
      <option solver="CG" tolerance="1e-6" timestep=".001"/>
      <size memory="10M"/>

      <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>
        <geom type="plane" size="5 5 .1" pos="0 0 0"/>
        <flexcomp type="grid" count="10 10 1" spacing=".1 .1 .1" pos="-.5 -.5 0.01"
                  radius=".02" name="cloth" dim="2" mass=".5">
          <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001"
                   selfcollide="none" conaffinity="1" contype="1"/>
          <edge damping="0.01"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    mjw.kinematics(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    expected_contacts = 100 * nworld
    self.assertEqual(nacon, expected_contacts, f"Expected {expected_contacts} contacts, got {nacon}")

  @parameterized.named_parameters(
    ("both_rigid_nw1", "rigid", "rigid", 1),
    ("both_rigid_nw2", "rigid", "rigid", 2),
    ("both_trilinear_nw1", "trilinear", "trilinear", 1),
    ("mixed_rigid_deformable_nw1", "rigid", "deformable", 1),
    ("mixed_deformable_rigid_nw1", "deformable", "rigid", 1),
    ("both_deformable_nw1", "deformable", "deformable", 1),
    ("both_deformable_nw2", "deformable", "deformable", 2),
  )
  def test_flex_fps_capping(self, mode1, mode2, nworld):
    """Test flex-flex FPS capping matches C flexReducible (cap iff both flexes are reducible)."""

    def _flex_xml(name, mode, z):
      if mode == "trilinear":
        return f"""
          <flexcomp name="{name}" type="grid" count="5 5 2" spacing=".05 .05 .05" pos="0 0 {z}"
                    radius=".01" dim="3" mass=".5" dof="trilinear">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
            <elasticity young="1e4"/>
          </flexcomp>"""
      r_attr = ' rigid="true"' if mode == "rigid" else ""
      body = f"""
        <flexcomp name="{name}" type="grid" count="8 8 1" spacing=".05 .05 .05" pos="0 0 {z}"
                  radius=".02" dim="2" mass=".5"{r_attr}>
          <contact selfcollide="none" contype="1" conaffinity="1"/>
        </flexcomp>"""
      if mode == "rigid":
        return f'<body name="b_{name}"><freejoint/><inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>{body}</body>'
      return body

    z2 = 0.055 if mode1 == "trilinear" else 0.01
    xml = (
      '<mujoco><option integrator="discrete"/><worldbody>'
      f"{_flex_xml('f1', mode1, 0)}{_flex_xml('f2', mode2, z2)}"
      "</worldbody></mujoco>"
    )
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld, nconmax=4000)
    if nworld == 2:
      qpos = d.qpos.numpy()
      vadr = mjm.flex_vertadr[1]
      vnum = mjm.flex_vertnum[1]
      for b in np.unique(mjm.flex_vertbodyid[vadr : vadr + vnum]):
        qpos[1, mjm.jnt_qposadr[mjm.body_jntadr[b]] + 2] += 0.002
      wp.copy(d.qpos, wp.array(qpos, dtype=float))
    _reset_flex_contacts(d)
    d.contact.worldid.fill_(-1)
    d.overflow.zero_()
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)
    _run_c_flex_collision(mjm, mjd)
    self.assertTrue(np.all(d.overflow.numpy() == 0))
    nacon = int(d.nacon.numpy()[0])
    c_world = d.contact.worldid.numpy()[:nacon]
    both_reducible = mode1 != "deformable" and mode2 != "deformable"
    self.assertEqual(m.has_reducible_flex_pair, both_reducible)
    if both_reducible:
      self.assertEqual(mjd.ncon, types.MJ_MAXCONPAIR)
      self.assertEqual(nacon, types.MJ_MAXCONPAIR * nworld)
      for w in range(nworld):
        self.assertEqual(int(np.sum(c_world == w)), types.MJ_MAXCONPAIR)
    else:
      self.assertGreater(mjd.ncon, types.MJ_MAXCONPAIR)
      for w in range(nworld):
        self.assertGreater(int(np.sum(c_world == w)), types.MJ_MAXCONPAIR)
    if nworld == 2:
      c_dist = d.contact.dist.numpy()[:nacon]
      d0 = np.sort(c_dist[c_world == 0])
      d1 = np.sort(c_dist[c_world == 1])
      self.assertFalse(d0.shape == d1.shape and np.allclose(d0, d1))

  @parameterized.named_parameters(
    ("trilinear_shell_nw1", "trilinear_shell", 1),
    ("trilinear_shell_nw2", "trilinear_shell", 2),
    ("deformable_nw1", "deformable", 1),
    ("deformable_nw2", "deformable", 2),
  )
  def test_flex_selfcollide_fps_capping(self, mode, nworld):
    """Test self-collision FPS capping matches C flexReducible."""
    if mode == "trilinear_shell":
      # TODO(team): remove once mujoco >= 4.1.1 is required.
      if not util_pkg.check_version("mujoco>=4.1.1"):
        self.skipTest("Requires MuJoCo >= 4.1.1")
      xml = """
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <flexcomp name="shell" type="ellipsoid" count="8 8 4" cellcount="2 2 3" spacing=".05 .05 .05"
                    radius=".02" dim="2" mass="1" dof="trilinear">
            <elasticity young="3e3" poisson="0.3" shear="2e2" thickness="1e-2" damping="1e-3" elastic2d="both"/>
            <contact selfcollide="auto" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    else:
      xml = """
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <flexcomp name="cloth" type="box" count="8 8 2" spacing=".05 .05 .05"
                    radius=".01" dim="2" mass="1">
            <contact selfcollide="auto" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld, nconmax=4000)
    # Flatten along z to 5 mm (w=0) / 7 mm (w=1) (< 2*radius=20 mm) so >MJ_MAXCONPAIR
    # self-contacts form.
    qpos = d.qpos.numpy()
    body_ids = np.unique(mjm.flex_nodebodyid if mode == "trilinear_shell" else mjm.flex_vertbodyid)
    body_ids = body_ids[(body_ids >= 0) & (mjm.body_jntnum[body_ids] > 0)]
    z_all = mjm.body_pos[body_ids, 2]
    zmin, zmax = float(z_all.min()), float(z_all.max())
    for b in body_ids:
      qpos_adr = mjm.jnt_qposadr[mjm.body_jntadr[b]]
      frac = (mjm.body_pos[b, 2] - zmin) / (zmax - zmin)
      for w in range(nworld):
        z_target = zmin + (0.005 + 0.002 * w) * frac
        qpos[w, qpos_adr + 2] = z_target - mjm.body_pos[b, 2]
    wp.copy(d.qpos, wp.array(qpos, dtype=float))
    mjd.qpos[:] = qpos[0]
    _reset_flex_contacts(d)
    d.contact.worldid.fill_(-1)
    d.overflow.zero_()
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)
    _run_c_flex_collision(mjm, mjd)
    self.assertTrue(np.all(d.overflow.numpy() == 0))
    nacon = int(d.nacon.numpy()[0])
    c_world = d.contact.worldid.numpy()[:nacon]
    reducible = mode == "trilinear_shell"
    self.assertEqual(m.has_reducible_flex_pair, reducible)
    if reducible:
      self.assertEqual(mjd.ncon, types.MJ_MAXCONPAIR)
      self.assertEqual(nacon, types.MJ_MAXCONPAIR * nworld)
      for w in range(nworld):
        self.assertEqual(int(np.sum(c_world == w)), types.MJ_MAXCONPAIR)
    else:
      self.assertGreater(mjd.ncon, types.MJ_MAXCONPAIR)
      for w in range(nworld):
        self.assertGreater(int(np.sum(c_world == w)), types.MJ_MAXCONPAIR)
    if nworld == 2:
      c_dist = d.contact.dist.numpy()[:nacon]
      d0 = np.sort(c_dist[c_world == 0])
      d1 = np.sort(c_dist[c_world == 1])
      self.assertFalse(d0.shape == d1.shape and np.allclose(d0, d1))

  @parameterized.parameters(1, 2)
  def test_flex_3d_geom_fps_capping(self, nworld):
    """Test reducible 3D flex-geom contacts are capped at MJ_MAXCONPAIR per geom-flex pair."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <geom type="box" size=".5 .5 .02" pos="0 0 .075"/>
          <flexcomp name="solid" count="8 8 2" spacing=".05 .05 .05" pos="0 0 .025" radius=".02" dim="3" mass=".5"
                    dof="trilinear">
            <contact selfcollide="none"/>
            <elasticity young="1e4"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=1500,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2::3] -= 0.002
      d.qpos.assign(qpos)

    _reset_flex_contacts(d)
    d.contact.geom.fill_(-1)
    d.contact.worldid.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)
    _run_c_flex_collision(mjm, mjd)

    self.assertEqual(mjd.ncon, 2 * types.MJ_MAXCONPAIR)
    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 2 * types.MJ_MAXCONPAIR * nworld)
    c_geom = d.contact.geom.numpy()[:nacon, 0]
    c_world = d.contact.worldid.numpy()[:nacon]
    c_dist = d.contact.dist.numpy()[:nacon]
    for w in range(nworld):
      self.assertEqual(int(np.sum((c_world == w) & (c_geom == 0))), types.MJ_MAXCONPAIR)
      self.assertEqual(int(np.sum((c_world == w) & (c_geom == 1))), types.MJ_MAXCONPAIR)
    if nworld == 2:
      self.assertFalse(np.allclose(sorted(c_dist[c_world == 0]), sorted(c_dist[c_world == 1])))

  @parameterized.parameters(1, 2)
  def test_flex_geom_fps_mixed_dims(self, nworld):
    """Test non-reducible flex-geom stay uncapped while reducible flexes cap at MJ_MAXCONPAIR."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <flexcomp name="rope" count="60 1 1" spacing=".05 .05 .05" pos="-3 0 .01" radius=".02" dim="1" mass=".5">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="cloth" count="8 8 1" spacing=".05 .05 .05" pos="0 0 .01" radius=".02" mass=".5">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="solid" count="8 8 2" spacing=".05 .05 .05" pos="2 0 .025" radius=".02" dim="3" mass=".5">
            <contact selfcollide="none"/>
            <elasticity young="1e4"/>
          </flexcomp>
          <body name="rigid_body" pos="0 2 .01">
            <freejoint/>
            <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
            <flexcomp name="rigid_cloth" count="8 8 1" spacing=".05 .05 .05" radius=".02" dim="2" mass=".5" rigid="true">
              <contact selfcollide="none"/>
            </flexcomp>
          </body>
          <flexcomp name="trilin_solid" count="8 8 2" spacing=".05 .05 .05" pos="2 2 .025" radius=".02" dim="3" mass=".5"
                    dof="trilinear">
            <contact selfcollide="none"/>
            <elasticity young="1e4"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=2000,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      for j in range(mjm.njnt):
        qadr = int(mjm.jnt_qposadr[j])
        if mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
          qpos[1, qadr + 2] -= 0.002
        elif mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE and mjm.jnt_axis[j, 2] == 1.0:
          qpos[1, qadr] -= 0.002
      d.qpos.assign(qpos)

    _reset_flex_contacts(d)
    d.contact.flex.fill_(-1)
    d.contact.worldid.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)
    _run_c_flex_collision(mjm, mjd)

    expected_per_world = 60 + 64 + 64 + types.MJ_MAXCONPAIR + types.MJ_MAXCONPAIR
    self.assertEqual(mjd.ncon, expected_per_world)
    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, expected_per_world * nworld)
    c_flex = d.contact.flex.numpy()[:nacon, 1]
    c_world = d.contact.worldid.numpy()[:nacon]
    c_dist = d.contact.dist.numpy()[:nacon]
    for w in range(nworld):
      self.assertEqual(int(np.sum((c_world == w) & (c_flex == 0))), 60)
      self.assertEqual(int(np.sum((c_world == w) & (c_flex == 1))), 64)
      self.assertEqual(int(np.sum((c_world == w) & (c_flex == 2))), 64)
      self.assertEqual(int(np.sum((c_world == w) & (c_flex == 3))), types.MJ_MAXCONPAIR)
      self.assertEqual(int(np.sum((c_world == w) & (c_flex == 4))), types.MJ_MAXCONPAIR)
    if nworld == 2:
      self.assertFalse(np.allclose(sorted(c_dist[c_world == 0]), sorted(c_dist[c_world == 1])))

  @parameterized.parameters(1, 2)
  def test_flex_1d_flex_flex_fps_capping(self, nworld):
    """Test non-reducible 1D flex-flex contacts are not capped at MJ_MAXCONPAIR."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="c1" type="direct" dim="1" radius="0.01" mass="0.5"
                    point="-0.02 0 0  0.30 0 0  -0.02 0.04 0  0.30 0.04 0  -0.02 0.08 0  0.30 0.08 0  -0.02 0.12 0  0.30 0.12 0
                           -0.02 0.16 0  0.30 0.16 0  -0.02 0.20 0  0.30 0.20 0  -0.02 0.24 0  0.30 0.24 0  -0.02 0.28 0  0.30 0.28 0"
                    element="0 1  2 3  4 5  6 7  8 9  10 11  12 13  14 15">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="c2" type="direct" dim="1" radius="0.01" mass="0.5"
                    point="0 -0.02 0.01  0 0.30 0.01  0.04 -0.02 0.01  0.04 0.30 0.01  0.08 -0.02 0.01  0.08 0.30 0.01  0.12 -0.02 0.01  0.12 0.30 0.01
                           0.16 -0.02 0.01  0.16 0.30 0.01  0.20 -0.02 0.01  0.20 0.30 0.01  0.24 -0.02 0.01  0.24 0.30 0.01  0.28 -0.02 0.01  0.28 0.30 0.01"
                    element="0 1  2 3  4 5  6 7  8 9  10 11  12 13  14 15">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=1500,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, m.nq // 2 + 2 :: 3] -= 0.002
      d.qpos.assign(qpos)

    _reset_flex_contacts(d)
    d.contact.worldid.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)
    _run_c_flex_collision(mjm, mjd)

    self.assertEqual(mjd.ncon, 64)
    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 64 * nworld)
    if nworld == 2:
      c_world = d.contact.worldid.numpy()[:nacon]
      c_dist = d.contact.dist.numpy()[:nacon]
      self.assertFalse(np.allclose(sorted(c_dist[c_world == 0]), sorted(c_dist[c_world == 1])))

  def test_flex_sat_prefilter_conservative(self):
    """Test that broadphase SAT prefilter is conservative and yields identical contacts."""
    xml = """
    <mujoco>
      <worldbody>
        <flexcomp name="cloth" type="grid" count="4 4 1" spacing=".05 .05 .05" pos="0 0 0"
                  radius=".02" dim="2" mass=".5">
          <contact selfcollide="auto" contype="1" conaffinity="1"/>
          <edge damping="0.01"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d_sat = test_data.fixture(xml=xml, nworld=1, nconmax=500)
    _, _, _, d_nosat = test_data.fixture(xml=xml, nworld=1, nconmax=500)

    # Deform vertices slightly to create self-collisions
    qpos = d_sat.qpos.numpy()
    qpos[0, 0] += 0.05
    qpos[0, 1] += 0.05
    d_sat.qpos.assign(qpos)
    d_nosat.qpos.assign(qpos)

    d_sat.nacon.fill_(-1)
    d_sat.contact.dist.fill_(wp.inf)
    d_nosat.nacon.fill_(-1)
    d_nosat.contact.dist.fill_(wp.inf)

    orig_sat = collision_flex.ENABLE_SAT_PREFILTER
    try:
      collision_flex.ENABLE_SAT_PREFILTER = True
      mjw.kinematics(m, d_sat)
      mjw.collision(m, d_sat)

      collision_flex.ENABLE_SAT_PREFILTER = False
      mjw.kinematics(m, d_nosat)
      mjw.collision(m, d_nosat)
    finally:
      collision_flex.ENABLE_SAT_PREFILTER = orig_sat

    nacon_sat = int(d_sat.nacon.numpy()[0])
    nacon_nosat = int(d_nosat.nacon.numpy()[0])
    ncoll_sat = int(d_sat.ncollision.numpy()[0])
    ncoll_nosat = int(d_nosat.ncollision.numpy()[0])

    # Verify SAT actively prunes candidate pairs while preserving all contacts
    self.assertGreater(nacon_sat, 0)
    self.assertLess(ncoll_sat, ncoll_nosat)
    self.assertEqual(nacon_sat, nacon_nosat)

    pos_sat = d_sat.contact.pos.numpy()[:nacon_sat]
    pos_nosat = d_nosat.contact.pos.numpy()[:nacon_nosat]
    dist_sat = d_sat.contact.dist.numpy()[:nacon_sat]
    dist_nosat = d_nosat.contact.dist.numpy()[:nacon_nosat]

    def _sort_key(pos, dist):
      return np.lexsort((dist, pos[:, 2], pos[:, 1], pos[:, 0]))

    idx_sat = _sort_key(np.round(pos_sat, 5), np.round(dist_sat, 5))
    idx_nosat = _sort_key(np.round(pos_nosat, 5), np.round(dist_nosat, 5))

    np.testing.assert_allclose(pos_sat[idx_sat], pos_nosat[idx_nosat], atol=1e-5)
    np.testing.assert_allclose(dist_sat[idx_sat], dist_nosat[idx_nosat], atol=1e-5)

  @parameterized.parameters(32, 256)
  def test_parallel_fps_numpy_parity(self, block_dim):
    """Test that parallel FPS selects candidates matching a serial NumPy reference."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <body name="b1">
            <freejoint/>
            <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
            <flexcomp name="cloth1" type="grid" count="8 8 1" spacing=".05 .05 .05" pos="0 0 0"
                      radius=".02" dim="2" mass=".5" rigid="true">
              <contact selfcollide="none" contype="1" conaffinity="1"/>
            </flexcomp>
          </body>
          <body name="b2">
            <freejoint/>
            <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
            <flexcomp name="cloth2" type="grid" count="8 8 1" spacing=".05 .05 .05" pos="0 0 0.01"
                      radius=".02" dim="2" mass=".5" rigid="true">
              <contact selfcollide="none" contype="1" conaffinity="1"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.005,
      nworld=1,
      nconmax=1500,
    )
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)

    m.block_dim.flex_fps = block_dim
    mjw.kinematics(m, d)

    ws = collision_flex._allocate_flex_workspace(m, d)
    ws.flex_fps_min_dist.fill_(wp.inf)
    bvh_bounds = collision_flex._flex_bvh_update(m, d)
    ctx = collision_core.create_collision_context(d.naconmax)
    collision_flex._flex_bvh_collision(m, d, ctx, ws, is_self=False, bvh_bounds=bvh_bounds, enable_sat=True)

    ncand = int(ws.ncand.numpy()[0])
    cand_active = ws.cand_active.numpy()[:ncand]
    sort_val = ws.filter_val.numpy()[:ncand]
    cand_active_sorted = ws.cand_active_sorted.numpy()[:ncand]
    cand_pos = ws.pos.numpy()[:ncand]
    cand_dist = ws.dist.numpy()[:ncand]
    cand_elem = ws.elem.numpy()[:ncand]
    cand_vert = ws.vert.numpy()[:ncand]
    num_groups = int(ws.flex_num_groups.numpy()[0])
    group_bounds = ws.flex_group_bounds.numpy()[:num_groups]

    def _tie_break(curr, sel):
      if sel < 0:
        return True
      e1_c, e2_c = cand_elem[curr]
      e1_s, e2_s = cand_elem[sel]
      if e1_c != e1_s:
        return e1_c < e1_s
      if e2_c != e2_s:
        return e2_c < e2_s
      v1_c, v2_c = cand_vert[curr]
      v1_s, v2_s = cand_vert[sel]
      if v1_c != v1_s:
        return v1_c < v1_s
      if v2_c != v2_s:
        return v2_c < v2_s
      return curr < sel

    self.assertGreater(num_groups, 0)
    checked_fps = False
    for g in range(num_groups):
      g_start, g_end = int(group_bounds[g, 0]), int(group_bounds[g, 1])
      group_cands = [sort_val[si] for si in range(g_start, g_end) if cand_active_sorted[si] == 1]
      if len(group_cands) <= types.MJ_MAXCONPAIR:
        continue
      checked_fps = True

      best_seed = -1
      min_d = 1e10
      for c_idx in group_cands:
        d_val = cand_dist[c_idx]
        if d_val < min_d:
          min_d = d_val
          best_seed = c_idx
        elif d_val == min_d and _tie_break(c_idx, best_seed):
          min_d = d_val
          best_seed = c_idx

      selected = [best_seed]
      seed_pos = cand_pos[best_seed]
      min_dist = {c_idx: np.float32(np.linalg.norm(cand_pos[c_idx] - seed_pos)) for c_idx in group_cands}

      for _ in range(1, types.MJ_MAXCONPAIR):
        max_d = np.float32(-1e10)
        best_cand = -1
        for c_idx in group_cands:
          if c_idx in selected:
            continue
          md = min_dist[c_idx]
          if md > max_d:
            max_d = md
            best_cand = c_idx
          elif md == max_d and _tie_break(c_idx, best_cand):
            max_d = md
            best_cand = c_idx

        if best_cand < 0 or max_d <= 0.0:
          break

        selected.append(best_cand)
        new_pos = cand_pos[best_cand]
        for c_idx in group_cands:
          d_new = np.float32(np.linalg.norm(cand_pos[c_idx] - new_pos))
          if d_new < min_dist[c_idx]:
            min_dist[c_idx] = d_new

      warp_selected = sorted([c_idx for c_idx in group_cands if cand_active[c_idx] == 1])
      np_selected = sorted(selected)
      self.assertEqual(warp_selected, np_selected)
    self.assertTrue(checked_fps)

  def _run_dedup_fixture(
    self,
    xml: str,
    nworld: int,
    *,
    nconmax: int = 100,
    perturb: tuple[slice | int | None, float] | None = None,
    pose_offsets: tuple[tuple[int, float], ...] = (),
    check_distinct: bool = True,
  ):
    """Builds a fixture, perturbs world 1 when nworld == 2, and runs flex collision."""
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld, nconmax=nconmax)
    qpos = d.qpos.numpy().copy()
    modified = False
    for idx, delta in pose_offsets:
      qpos[:, idx] += delta
      modified = True
    if nworld == 2 and perturb is not None:
      idx, delta = perturb
      if idx is None:
        # Perturb only the target (last) flex so penetration changes across worlds
        idx = slice(3 * int(mjm.flex_vertadr[mjm.nflex - 1]) + 2, None, 3)
      qpos[1, idx] += delta
      modified = True
    if modified:
      d.qpos.assign(qpos)

    _reset_flex_contacts(d)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)
    nacon = int(d.nacon.numpy()[0])
    c_world = d.contact.worldid.numpy()[:nacon]
    c_dist = d.contact.dist.numpy()[:nacon]
    if nworld == 2 and check_distinct:
      self.assertFalse(np.allclose(sorted(c_dist[c_world == 0]), sorted(c_dist[c_world == 1])))
    return mjm, mjd, m, d, qpos, nacon, c_world, c_dist

  def _assert_c_dist_parity(
    self,
    mjm: mujoco.MjModel,
    mjd: mujoco.MjData,
    qpos_w: np.ndarray,
    warp_dists: np.ndarray,
    *,
    atol: float = 1e-4,
    check_dists: bool = True,
  ):
    """Checks Warp contact count and sorted distances against MuJoCo C when C dedup is available."""
    if not _has_c_flex_dedup():
      return
    _run_c_flex_collision(mjm, mjd, qpos_w)
    self.assertEqual(mjd.ncon, len(warp_dists))
    if check_dists:
      np.testing.assert_allclose(sorted(warp_dists), sorted(mjd.contact.dist[: mjd.ncon]), atol=atol)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_aloha_cloth_contact_budget(self, nworld):
    """Test Aloha 30x30 cloth stays within benchmark nconmax=2400 via vertex-claim dedup."""
    # Use make_data instead of test_data.fixture: fixture runs mj_forward + put_data, which
    # overflows nconmax=2400 on pre-dedup MuJoCo C releases emitting 5046 raw box-triangle hits.
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <option integrator="discrete" solver="CG" iterations="200" tolerance="1e-3" jacobian="sparse"/>
        <worldbody>
          <geom name="surface" type="box" size="0.61 0.37 0.1" pos="0 0 -0.1009"/>
          <flexcomp name="towel" count="30 30 1" spacing="0.014 0.014 0.014" radius="0.003" mass=".1">
            <edge equality="true"/>
            <elasticity young="3e3" thickness="5e-3" damping="5e-2" elastic2d="bend"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """)
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=nworld, nconmax=2400, nccdmax=2400, njmax=7000)
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2::3] -= 0.0005
      d.qpos.assign(qpos)

    _reset_flex_contacts(d)
    d.nefc.fill_(-1)
    d.overflow.zero_()

    # Only position-stage collision, constraint count, and overflow are asserted; skip CG solve.
    mjw.fwd_position(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 900 * nworld)
    self.assertTrue(np.all(d.nefc.numpy() <= d.njmax))
    self.assertTrue(np.all(d.overflow.numpy() == 0))
    if nworld == 2:
      c_world = d.contact.worldid.numpy()[:nacon]
      c_dist = d.contact.dist.numpy()[:nacon]
      self.assertFalse(np.allclose(sorted(c_dist[c_world == 0]), sorted(c_dist[c_world == 1])))

  def _assert_single_contact_dedup(
    self,
    collider: str,
    collider_xml: str,
    flex_xml: str,
    nworld: int,
    max_dist: float | None = None,
    perturb_z: float = -0.0005,
    xml: str | None = None,
    qpos_slice: slice | int | None = None,
  ):
    """Runs a shared-feature dedup scene and asserts one contact per world."""
    if xml is None:
      base_colliders = {
        "sphere": '<geom size="0.01" pos="0 0 -0.012"/>',
        "cylinder": '<geom type="cylinder" size="0.01 0.01" pos="0 0 -0.016" euler="45 0 0"/>',
        "ellipsoid": '<geom type="ellipsoid" size="0.01 0.01 0.01" pos="0 0 -0.012"/>',
        "mesh": '<geom type="mesh" mesh="tip" pos="0 0 -0.002"/>',
      }
      collider_xml = textwrap.dedent(collider_xml or base_colliders[collider]).strip()
      flex_xml = textwrap.dedent(flex_xml).strip()
      asset_block = (
        '  <asset>\n    <mesh name="tip" vertex="0 0 0  -0.02 -0.02 -0.03  0.02 -0.02 -0.03  0 0.02 -0.03"/>\n  </asset>\n'
        if collider == "mesh"
        else ""
      )
      worldbody = textwrap.indent(f"{collider_xml}\n{flex_xml}", "    ")
      xml = f"<mujoco>\n{asset_block}  <worldbody>\n{worldbody}\n  </worldbody>\n</mujoco>\n"

    mjm, mjd, _, d, qpos, nacon, c_world, c_dist = self._run_dedup_fixture(xml, nworld, perturb=(qpos_slice, perturb_z))
    c_pos = d.contact.pos.numpy()[:nacon]
    c_nrm = d.contact.frame.numpy()[:nacon, 0]
    check_c = _has_c_flex_dedup()
    for w in range(nworld):
      mask = c_world == w
      self.assertEqual(int(np.sum(mask)), 1)
      if max_dist is not None:
        self.assertLess(float(c_dist[mask][0]), max_dist)
      if check_c:
        _run_c_flex_collision(mjm, mjd, qpos[w])
        self.assertEqual(mjd.ncon, 1)
        np.testing.assert_allclose(c_dist[mask][0], mjd.contact.dist[0], atol=1e-4)
        np.testing.assert_allclose(c_pos[mask][0], mjd.contact.pos[0], atol=1e-4)
        # GJK/EPA normals vary tangentially by O(sqrt(ccd_tolerance)) between float32 and float64
        analytic = int(mjm.flex_dim[mjm.nflex - 1]) <= 2 and collider in ("sphere", "capsule", "box")
        np.testing.assert_allclose(c_nrm[mask][0], mjd.contact.frame[0, :3], atol=1e-3 if analytic else 3e-2)

  @parameterized.product(
    collider=["sphere", "capsule", "cylinder", "ellipsoid", "mesh", "flex"],
    dim=[1, 2, 3],
    nworld=[1, 2],
  )
  def test_flex_dedup_shared_vertex(self, collider, dim, nworld):
    """Test post-narrowphase dedup emits one contact at a shared vertex across colliders."""
    collider_xml = {
      "capsule": '<geom type="capsule" size="0.01 0.01" pos="0 0 -0.022"/>',
      "flex": (
        """
        <flexcomp name="probe" type="direct" dim="1" mass="0.1"
                  point="-0.03 0 -0.04  0 0 -0.007  0.03 0 -0.04" element="0 1  1 2">
          <contact selfcollide="none"/>
        </flexcomp>
        """
        if dim == 1
        else """
        <flexcomp name="probe" type="direct" mass="0.1"
                  point="0 0 -0.007  -0.02 -0.02 -0.04  0.02 -0.02 -0.04  0 0.02 -0.04"
                  element="0 1 2  0 2 3">
          <contact selfcollide="none"/>
        </flexcomp>
        """
      ),
    }.get(collider, "")
    flex_xml = {
      1: """
        <flexcomp name="rope" count="3 1 1" spacing="0.1 0.1 0.1" dim="1" mass="0.1">
          <contact selfcollide="none"/>
        </flexcomp>
        """,
      2: """
        <flexcomp name="cloth" count="3 3 1" spacing="0.1 0.1 0.1" mass="0.1">
          <contact selfcollide="none"/>
        </flexcomp>
        """,
      3: """
        <flexcomp name="soft" count="3 3 2" spacing="0.1 0.1 0.1" pos="0 0 0.05" dim="3" mass="0.1">
          <contact selfcollide="none"/>
        </flexcomp>
        """,
    }[dim]
    self._assert_single_contact_dedup(collider, collider_xml, flex_xml, nworld)

  @parameterized.product(
    collider=["sphere", "capsule", "box", "cylinder", "ellipsoid", "mesh", "flex"],
    dim=[2, 3],
    nworld=[1, 2],
  )
  def test_flex_dedup_shared_edge(self, collider, dim, nworld):
    """Test post-narrowphase dedup emits one contact at a shared interior edge across colliders."""
    collider_xml = {
      "capsule": '<geom type="capsule" size="0.005 0.02" pos="0 0 -0.007" euler="0 90 0"/>',
      "box": '<geom type="box" size="0.01 0.01 0.01" pos="0 0 -0.019" euler="45 35.264 0"/>',
      "flex": """
        <flexcomp name="probe" type="direct" mass="0.1"
                  point="-0.02 0 -0.007  0.02 0 -0.007  0 -0.02 -0.04  0 0.02 -0.04"
                  element="0 1 2  0 3 1">
          <contact selfcollide="none"/>
        </flexcomp>
        """,
    }.get(collider, "")
    # Sloped ridge along (-0.05, -0.05, 0) -> (0.05, 0.05, 0) shared by 2 elements at (0, 0, 0)
    flex_xml = (
      """
      <flexcomp name="cloth" type="direct" mass="0.1"
                point="-0.05 -0.05 0  0.05 0.05 0  -0.05 0.05 0.03  0.05 -0.05 0.03"
                element="0 1 2  0 3 1">
        <contact selfcollide="none"/>
      </flexcomp>
      """
      if dim == 2
      else """
      <flexcomp name="soft" type="direct" dim="3" mass="0.1"
                point="-0.05 -0.05 0  0.05 0.05 0  -0.05 0.05 0.03  0.05 -0.05 0.03  0 0 0.08"
                element="0 1 2 4  0 3 1 4">
        <contact selfcollide="none"/>
      </flexcomp>
      """
    )
    self._assert_single_contact_dedup(collider, collider_xml, flex_xml, nworld)

  @parameterized.product(case=("single_body", "multibody"), nworld=(1, 2))
  def test_flex_dedup_pinned_body(self, case, nworld):
    """Test post-narrowphase deduplication preserves shared-vertex contacts against pinned geoms."""
    # single_body: v0 pinned to world (box0); Tri 0 is excluded, leaving Tri 1's contacts.
    # multibody: v0 pinned to world (box0), v3 to top (box1); each unexcluded tri keeps v1/v2.
    xml = (
      """
      <mujoco>
        <worldbody>
          <geom type="box" size="0.5 0.5 0.05" pos="0 0 -0.052"/>
          <flexcomp name="quad" type="direct" mass="0.1"
                    point="0 0 0  0.1 0 0  0 0.1 0  0.1 0.1 0"
                    element="0 1 2  1 2 3">
            <pin id="0"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
      if case == "single_body"
      else """
      <mujoco>
        <worldbody>
          <geom name="box0" type="box" size="0.5 0.5 0.05" pos="0 0 -0.052"/>
          <body name="top">
            <geom name="box1" type="box" size="0.5 0.5 0.05" pos="0 0 0.052"/>
          </body>
          <body name="b1">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0.1 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="b2">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <inertial pos="0 0.1 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="quad" body="world b1 b2 top"
                vertex="0 0 0  0.1 0 0  0 0.1 0  0.1 0.1 0"
                element="0 1 2  1 2 3">
            <contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    mjm, mjd, _, d, qpos, nacon, c_world, c_dist = self._run_dedup_fixture(xml, nworld, perturb=(slice(2, None, 3), -0.0005))
    c_geom = d.contact.geom.numpy()[:nacon, 0]
    nboxes = 1 if case == "single_body" else 2
    for w in range(nworld):
      mask = c_world == w
      for g in range(nboxes):
        self.assertEqual(int(np.sum(mask & (c_geom == g))), 3)
      if case == "single_body":
        self._assert_c_dist_parity(mjm, mjd, qpos[w], c_dist[mask], atol=1e-5)

  @parameterized.product(
    case=("1d_sphere", "1d_capsule", "1d_box", "3d_sphere", "3d_capsule"),
    nworld=(1, 2),
  )
  def test_flex_dedup_deep_penetration(self, case, nworld):
    """Test shared-vertex dedup stays exact under deep penetration (dist < -2 * elem_radius)."""
    dim_tag, gtype = case.split("_")
    geom_xml = {
      "sphere": '<geom size="0.05" pos="0 0 -0.03"/>',
      "capsule": '<geom type="capsule" size="0.05 0.02" pos="0 0 -0.03" euler="0 90 0"/>',
      "box": '<geom type="box" size="0.5 0.5 0.05" pos="0 0 -0.03"/>',
    }[gtype]
    flex_xml = (
      """
      <flexcomp name="rod" type="direct" dim="1" mass="0.1"
                point="-0.1 0 0.04  0 0 0  0.1 0 0.04" element="0 1  1 2">
        <contact selfcollide="none"/>
      </flexcomp>
      """
      if dim_tag == "1d"
      else """
      <flexcomp name="solid" type="direct" dim="3" mass="0.1"
                point="0 0 0  -0.1 0 0.05  0 0.1 0.05  0 -0.1 0.05  0.1 0 0.05"
                element="0 1 2 3  0 2 4 3">
        <contact selfcollide="none" activelayers="2"/>
      </flexcomp>
      """
    )
    self._assert_single_contact_dedup(gtype, geom_xml, flex_xml, nworld, max_dist=-0.01, perturb_z=-0.001)

  @parameterized.product(
    case=("1d_hairpin", "2d_shared_vertex"),
    nworld=(1, 2),
  )
  def test_flex_dedup_self_collision(self, case, nworld):
    """Test self-collision keeps contacts when an adjacent shared-vertex element is excluded."""
    # 1d_hairpin: E0=(0,1) hits v2 of E2=(2,3); (E0, E1) excluded via v1, leaving (E0, E2).
    # 2d_shared_vertex: T2=(1,5,6) hits v2 of T1=(2,3,4); (T0,T2) excluded via v1, leaving (T1,T2).
    xml = (
      """
      <mujoco>
        <worldbody>
          <flexcomp name="rope" type="direct" dim="1" radius="0.01" mass="0.1"
                    point="0 0 0  0.1 0 0  0.05 0.008 0  0.05 0.1 0"
                    element="0 1  1 2  2 3">
            <contact selfcollide="narrow"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
      if case == "1d_hairpin"
      else """
      <mujoco>
        <worldbody>
          <flexcomp name="sheet" type="direct" radius="0.01" mass="0.1"
                    point="0 0 0  0.1 0 0  0.05 0.08 0  0.05 0.18 0  0.15 0.13 0  0.05 0.08 0.005  0.15 0.08 0.05"
                    element="0 1 2  2 3 4  1 5 6">
            <contact selfcollide="narrow"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )
    _, _, _, _, _, _, c_world, _ = self._run_dedup_fixture(xml, nworld, perturb=(7, -0.001))
    for w in range(nworld):
      self.assertGreaterEqual(int(np.sum(c_world == w)), 1)

  @parameterized.product(pose=("flat", "bent"), gtype=("sphere", "box"), nworld=(1, 2))
  def test_flex_dedup_box_rod(self, pose, gtype, nworld):
    """Test 1D box-section rod merges coincident flat corners while keeping bent corners."""
    geom_xml = (
      '<geom size="0.02" pos="0 0 -0.028"/>' if gtype == "sphere" else '<geom type="box" size="0.5 0.5 0.02" pos="0 0 -0.028"/>'
    )
    xml = f"""
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          {geom_xml}
          <flexcomp name="box_rod" count="3 1 1" spacing="0.1 0.1 0.1" dim="1" mass="0.1">
            <contact selfcollide="none"/>
            <elasticity young="1e6" damping="0.01" section="box" sectionsize="0.01 0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    pose_offsets = ((2, 0.04), (8, 0.04)) if pose == "bent" else ()
    mjm, mjd, _, d, qpos, nacon, c_world, c_dist = self._run_dedup_fixture(
      xml, nworld, perturb=(slice(2, None, 3), -0.001), pose_offsets=pose_offsets
    )
    c_elem = d.contact.elem.numpy()[:nacon, 1]
    expected_ncon = 1 if (pose == "flat" and gtype == "sphere") else (6 if pose == "flat" else (2 if gtype == "sphere" else 4))
    for w in range(nworld):
      mask = c_world == w
      self.assertEqual(int(np.sum(mask)), expected_ncon)
      if pose == "bent":
        self.assertEqual(set(c_elem[mask].tolist()), {0, 1})
      self._assert_c_dist_parity(mjm, mjd, qpos[w], c_dist[mask])

  @parameterized.parameters(1, 2)
  def test_flex_dedup_3d_shared_face(self, nworld):
    """Test two active 3D tetrahedra retain symmetric opposite-normal contacts on a shared face."""
    xml = """
      <mujoco>
        <worldbody>
          <geom size="0.01" pos="0.03 0.03 0.0"/>
          <flexcomp name="tets" type="direct" dim="3" mass="0.1"
                    point="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1  0 0 -0.1" element="0 1 2 3  0 2 1 4">
            <contact selfcollide="none" activelayers="2"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    mjm, mjd, _, d, qpos, nacon, c_world, c_dist = self._run_dedup_fixture(xml, nworld, perturb=(slice(2, None, 3), 0.001))
    c_nrm = d.contact.frame.numpy()[:nacon, 0]
    for w in range(nworld):
      mask = c_world == w
      self.assertEqual(int(np.sum(mask)), 2)
      self.assertLess(float(np.dot(c_nrm[mask][0], c_nrm[mask][1])), -0.99)
      self._assert_c_dist_parity(mjm, mjd, qpos[w], c_dist[mask], check_dists=False)

  @parameterized.product(
    gtype=("sphere", "capsule", "box"),
    nworld=(1, 2),
  )
  def test_flex_dedup_2d_vertex_claim_order_invariance(self, gtype, nworld):
    """Test 2D analytic vertex claims emit bit-identical geometry across element permutations."""
    geom_xml = {
      "sphere": '<geom size="0.03" pos="0.001 -0.002 -0.025"/>',
      "capsule": '<geom type="capsule" size="0.02 0.03" pos="0.001 -0.002 -0.022" euler="15 80 0"/>',
      "box": '<geom type="box" size="0.2 0.2 0.05" pos="0.001 -0.002 -0.048"/>',
    }[gtype]
    outputs = []
    # permute triangle order and shared vertex 0 slot (offset from origin for float32 shift)
    for elems in ("0 1 2  0 2 3  0 3 1", "2 3 0  3 1 0  1 2 0"):
      xml = f"""
        <mujoco>
          <worldbody>
            {geom_xml}
            <flexcomp name="fan" type="direct" mass="0.1"
                      point="0 0 0  0.07 0.01 0.04  -0.03 0.08 0.05  -0.06 -0.05 0.03"
                      element="{elems}">
              <contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """
      _, _, m, d, _, nacon, c_world, c_dist = self._run_dedup_fixture(xml, nworld, perturb=(slice(2, None, 3), -0.001))
      c_pos = d.contact.pos.numpy()[:nacon]
      c_nrm = d.contact.frame.numpy()[:nacon, 0]
      c_elem = d.contact.elem.numpy()[:nacon, 1]
      flex_elem = m.flex_elem.numpy().reshape(-1, 3)
      per_world = []
      for w in range(nworld):
        mask = c_world == w
        self.assertEqual(int(np.sum(mask)), 1)
        win_verts = tuple(sorted(flex_elem[int(c_elem[mask][0])].tolist()))
        per_world.append((c_dist[mask][0], c_pos[mask][0], c_nrm[mask][0], win_verts))
      outputs.append(per_world)
    for w in range(nworld):
      np.testing.assert_array_equal(outputs[0][w][0], outputs[1][w][0])
      np.testing.assert_array_equal(outputs[0][w][1], outputs[1][w][1])
      np.testing.assert_array_equal(outputs[0][w][2], outputs[1][w][2])
      self.assertEqual(outputs[0][w][3], outputs[1][w][3])

  @parameterized.parameters(1, 2)
  def test_flex_dedup_folded_cloth_and_order_invariance(self, nworld):
    """Test 90-degree folded cloth keeps shared-edge contact identically in both element orders."""
    results = []
    for elems in ("0 1 2  0 3 1", "0 3 1  0 1 2"):
      xml = f"""
        <mujoco>
          <worldbody>
            <geom type="capsule" fromto="0 0.9 2 0 1 -1" size="1.0"/>
            <flexcomp name="fold" type="direct" radius="0.01"
                      point="-1 0 0  1 0 0  0 -1 0  0 0 1" element="{elems}">
              <contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """
      mjm, mjd, _, _, qpos, _, c_world, c_dist = self._run_dedup_fixture(
        xml, nworld, perturb=(slice(1, None, 3), 0.005), check_distinct=False
      )
      per_world = []
      for w in range(nworld):
        vals = sorted(c_dist[c_world == w].tolist())
        self.assertGreaterEqual(len(vals), 1)
        self._assert_c_dist_parity(mjm, mjd, qpos[w], c_dist[c_world == w])
        per_world.append(vals)
      results.append(per_world)
    for w in range(nworld):
      np.testing.assert_allclose(results[0][w], results[1][w], atol=1e-5)

  @parameterized.product(anchor=("handle", "world"), nworld=(1, 2))
  def test_flex_dedup_cross_flex_shared_bodies(self, anchor, nworld):
    """Test separate flexes sharing a handle or world body retain shared-vertex contacts."""
    bodies = _free_bodies_xml(
      (
        ("a1", "0.1 0 0"),
        ("a2", "0.05 0.1 0"),
        ("a3", "0.2 0.05 0"),
        ("b1", "0.1 0 0.005"),
        ("b2", "0.15 -0.1 0.005"),
      )
    )
    xml = f"""
      <mujoco>
        <worldbody>
          <body name="handle">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
          </body>
{bodies}
        </worldbody>
        <deformable>
          <flex name="fa" radius="0.01" body="{anchor} a1 a2 a3"
                vertex="0 0 0  0.1 0 0  0.05 0.1 0  0.2 0.05 0" element="0 1 2  1 3 2"/>
          <flex name="fb" radius="0.01" body="{anchor} b1 b2"
                vertex="0 0 0.05  0.1 0 0.005  0.15 -0.1 0.005" element="0 1 2"/>
        </deformable>
      </mujoco>
      """
    self._assert_single_contact_dedup("flex", "", "", nworld, perturb_z=0.001, xml=xml, qpos_slice=23)

  @parameterized.parameters(1, 2)
  def test_flex_dedup_3d_shared_face_excluded_owner(self, nworld):
    """Test 3D shared face contact survives when the adjacent tet shares a body with the geom."""
    bodies = _free_bodies_xml(
      (
        ("v0", "0 0 0"),
        ("v1", "0.1 0 0"),
        ("v2", "0 0.1 0"),
        ("v4", "0.033 0.033 -0.1"),
      )
    )
    xml = f"""
      <mujoco>
        <worldbody>
          <body name="probe">
            <geom size="0.01" pos="0.033 0.033 0.005"/>
          </body>
{bodies}
        </worldbody>
        <deformable>
          <flex name="tets" dim="3" radius="0.001" body="v0 v1 v2 probe v4"
                vertex="0 0 0  0.1 0 0  0 0.1 0  0.033 0.033 0.1  0.033 0.033 -0.1"
                element="0 1 2 3  0 2 1 4">
            <contact selfcollide="none" activelayers="2"/>
          </flex>
        </deformable>
      </mujoco>
      """
    self._assert_single_contact_dedup("sphere", "", "", nworld, xml=xml, qpos_slice=slice(2, None, 7))

  @parameterized.parameters(1, 2)
  def test_flex_3d_plane_fps_deterministic_tie_break(self, nworld):
    """Test that reducible 3D plane-flex FPS breaks equal-distance ties by cand_vert."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <flexcomp name="solid" count="8 8 2" spacing=".05 .05 .05" pos="0 0 .025" radius=".02" dim="3" mass=".5"
                    dof="trilinear">
            <contact selfcollide="none"/>
            <elasticity young="1e4"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=1500,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2::3] -= 0.002
      d.qpos.assign(qpos)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    collision_flex.flex_broadphase_aabb(m, d)

    ws = collision_flex._allocate_flex_workspace(m, d)
    ws.ncand.zero_()
    ws.flex_num_groups.zero_()
    collision_flex._detect_plane_flex_candidates(m, d, ws)
    ncand = int(ws.ncand.numpy()[0])
    self.assertEqual(ncand, 64 * nworld)
    self.assertTrue(np.all(ws.elem.numpy()[:ncand] == -1))

    # Run FPS on original candidate slot order
    d.nacon.zero_()
    d.contact.dist.fill_(wp.inf)
    d.contact.vert.fill_(-1)
    d.contact.worldid.fill_(-1)
    collision_flex._filter_and_write_contacts(m, d, ws, enable_fps=True)
    nacon_fwd = int(d.nacon.numpy()[0])
    self.assertEqual(nacon_fwd, types.MJ_MAXCONPAIR * nworld)
    world_fwd = d.contact.worldid.numpy()[:nacon_fwd].copy()
    vert_fwd = d.contact.vert.numpy()[:nacon_fwd, 1].copy()
    dist_fwd = d.contact.dist.numpy()[:nacon_fwd].copy()

    # Reverse candidate slot indices to simulate arbitrary atomic_add scheduling
    for arr in (ws.dist, ws.pos, ws.nrm, ws.geom, ws.flex, ws.elem, ws.vert, ws.worldid):
      buf = arr.numpy().copy()
      buf[:ncand] = buf[:ncand][::-1]
      arr.assign(buf)

    ws.flex_num_groups.zero_()
    d.nacon.zero_()
    d.contact.dist.fill_(wp.inf)
    d.contact.vert.fill_(-1)
    d.contact.worldid.fill_(-1)
    collision_flex._filter_and_write_contacts(m, d, ws, enable_fps=True)
    nacon_rev = int(d.nacon.numpy()[0])
    self.assertEqual(nacon_rev, types.MJ_MAXCONPAIR * nworld)
    world_rev = d.contact.worldid.numpy()[:nacon_rev]
    vert_rev = d.contact.vert.numpy()[:nacon_rev, 1]

    for w in range(nworld):
      self.assertEqual(sorted(vert_fwd[world_fwd == w]), sorted(vert_rev[world_rev == w]))
    if nworld == 2:
      self.assertFalse(np.allclose(sorted(dist_fwd[world_fwd == 0]), sorted(dist_fwd[world_fwd == 1])))

  @parameterized.parameters(1, 2)
  def test_mixed_flex_broadphase_and_narrowphase(self, nworld):
    """Test that broadphase and narrowphase run correctly with mixed 2D and 3D flexes."""
    xml = """
    <mujoco>
      <worldbody>
        <!-- 2D Cloth -->
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0"
                  radius=".02" dim="2" mass=".5">
          <contact selfcollide="none"/>
        </flexcomp>
        <!-- 3D Softbody -->
        <flexcomp name="softbody" type="grid" count="3 3 3" spacing=".2 .2 .2" pos="1 1 0"
                  radius=".02" dim="3" mass="1.0">
          <contact selfcollide="none"/>
        </flexcomp>
        <!-- A sphere positioned near the cloth to generate contact -->
        <body pos="0 0 0.05">
          <joint type="free"/>
          <geom type="sphere" size="0.05"/>
        </body>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    self.assertEqual(m.nflex, 2)
    self.assertEqual(m.flex_dim.numpy()[0], 2)
    self.assertEqual(m.flex_dim.numpy()[1], 3)

    mjw.kinematics(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0, "Expected contacts to be generated")
    contacts_worldid = d.contact.worldid.numpy()[:nacon]
    for w in range(nworld):
      self.assertTrue(np.any(contacts_worldid == w), f"Expected contacts in world {w}")

  @parameterized.parameters(1, 2)
  def test_ellipsoid_cloth_contact_generated(self, nworld):
    """Test that contacts are generated between ellipsoid and cloth."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" tolerance="1e-6" timestep=".001"/>
        <size memory="10M"/>

        <worldbody>
          <light pos="0 0 3" dir="0 0 -1"/>

          <!-- Ground plane -->
          <geom type="plane" size="5 5 .1" pos="0 0 0"/>

          <!-- Ellipsoid positioned just above the cloth -->
          <body pos="0 0 0.12">
            <freejoint/>
            <geom type="ellipsoid" size=".1 .15 .08" mass="1"/>
          </body>

          <!-- Cloth (dim=2 flex) -->
          <flexcomp type="grid" count="4 4 1" spacing=".2 .2 .1" pos="-.3 -.3 0"
                    radius=".02" name="cloth" dim="2" mass=".5">
            <contact condim="3" solref="0.01 1" solimp=".95 .99 .0001"
                     selfcollide="none" conaffinity="1" contype="1"/>
            <edge damping="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    self.assertEqual(mjm.nflex, 1)
    self.assertEqual(mjm.flex_dim[0], 2)

    self.assertEqual(m.nflex, 1)
    self.assertGreater(m.flex_elemnum.numpy()[0], 0)

    mjw.kinematics(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])

    self.assertGreater(nacon, 0, "Expected contacts between ellipsoid and cloth")
    contacts_worldid = d.contact.worldid.numpy()[:nacon]
    for w in range(nworld):
      self.assertTrue(np.any(contacts_worldid == w), f"Expected contacts in world {w}")

  @parameterized.named_parameters(
    (
      "hfield",
      """
      <mujoco>
        <asset>
          <hfield name="terrain" nrow="2" ncol="2" size="1 1 0.1 0.1" elevation="0 0 0 0"/>
        </asset>
        <worldbody>
          <geom type="hfield" hfield="terrain"/>
          <flexcomp type="grid" count="2 2 1" spacing=".2 .2 .1" pos="0 0 0.1" name="cloth" dim="2"/>
        </worldbody>
      </mujoco>
      """,
    ),
    (
      "sdf",
      """
      <mujoco>
        <asset>
          <mesh name="cube"
           vertex="1 1 1  1 1 -1  1 -1 1  1 -1 -1  -1 1 1  -1 1 -1  -1 -1 1  -1 -1 -1"/>
        </asset>
        <worldbody>
          <body pos="0 0 1">
            <freejoint/>
            <geom type="sdf" mesh="cube"/>
          </body>
          <flexcomp type="grid" count="2 2 1" spacing=".2 .2 .1" pos="0 0 0.1" name="cloth" dim="2"/>
        </worldbody>
      </mujoco>
      """,
    ),
  )
  def test_unsupported_flex_collision_error(self, xml):
    """Test that loading a model with unsupported geoms and Flex raises NotImplementedError."""
    with self.assertRaises(NotImplementedError):
      test_data.fixture(xml=xml)

  def test_triangle_sat_separated(self):
    """Tests 2D separating axis test on coplanar, parallel, and intersecting triangles."""
    p0_list = [
      wp.vec3(0.0, 0.0, 0.0),
      wp.vec3(0.0, 0.0, 0.0),
      wp.vec3(0.0, 0.0, 0.0),
      wp.vec3(0.0, -1.0, 0.0),
    ]
    p1_list = [
      wp.vec3(1.0, 0.0, 0.0),
      wp.vec3(1.0, 0.0, 0.0),
      wp.vec3(1.0, 0.0, 0.0),
      wp.vec3(0.0, 1.0, 0.0),
    ]
    p2_list = [
      wp.vec3(0.0, 1.0, 0.0),
      wp.vec3(0.0, 1.0, 0.0),
      wp.vec3(0.0, 1.0, 0.0),
      wp.vec3(0.0, 0.0, 1.0),
    ]

    q0_list = [
      wp.vec3(3.0, 0.0, 0.0),
      wp.vec3(0.0, 0.0, 0.5),
      wp.vec3(0.0, 0.0, 0.1),
      wp.vec3(-0.5, 0.0, 0.5),
    ]
    q1_list = [
      wp.vec3(4.0, 0.0, 0.0),
      wp.vec3(1.0, 0.0, 0.5),
      wp.vec3(1.0, 0.0, 0.1),
      wp.vec3(0.5, 0.0, 0.5),
    ]
    q2_list = [
      wp.vec3(3.0, 1.0, 0.0),
      wp.vec3(0.0, 1.0, 0.5),
      wp.vec3(0.0, 1.0, 0.1),
      wp.vec3(0.0, 0.5, 0.5),
    ]
    cutoff_sq_list = [
      0.01,
      0.04,
      0.04,
      0.0,
    ]
    expected = [True, True, False, False]

    n = len(expected)
    res = wp.zeros(n, dtype=bool)
    wp.launch(
      _eval_sat,
      dim=n,
      inputs=[
        wp.array(p0_list, dtype=wp.vec3),
        wp.array(p1_list, dtype=wp.vec3),
        wp.array(p2_list, dtype=wp.vec3),
        wp.array(q0_list, dtype=wp.vec3),
        wp.array(q1_list, dtype=wp.vec3),
        wp.array(q2_list, dtype=wp.vec3),
        wp.array(cutoff_sq_list, dtype=float),
      ],
      outputs=[res],
    )
    np.testing.assert_array_equal(res.numpy(), expected)

  @parameterized.parameters(1, 2)
  def test_sleeping_flex_contact_does_not_block_sleep(self, nworld):
    """Sleeping flexes emit no contacts/rows and do not block other trees from sleeping."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option sleep_tolerance="0.05">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="5 5 0.1"/>
          <body name="static_obs" pos="0.075 0 0.055">
            <geom name="static_geom" size="0.025"/>
          </body>
          <body name="mocap_obs" mocap="true" pos="-0.075 0 0.055">
            <geom name="mocap_geom" size="0.025"/>
          </body>
          <flexcomp name="cube" dim="3" count="2 2 2" spacing="0.1 0.1 0.1"
                    pos="0 0 0.055" radius="0.01" dof="trilinear">
            <contact selfcollide="none"/>
            <edge equality="strain"/>
          </flexcomp>
          <body name="slider" pos="2 0 1">
            <joint name="slider_jnt" type="slide" axis="1 0 0" damping="10"/>
            <geom size="0.05"/>
          </body>
          <body name="box" pos="2 2 0.1">
            <freejoint name="box_jnt"/>
            <geom name="box_geom" type="box" size="0.1 0.1 0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    floor_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    static_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "static_geom")
    mocap_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "mocap_geom")
    cube_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "cube")
    cube_node0 = int(mjm.flex_nodebodyid[mjm.flex_nodeadr[cube_id]])
    cube_dof = int(mjm.body_dofadr[cube_node0])
    slider_jnt = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "slider_jnt")
    slider_dof = int(mjm.jnt_dofadr[slider_jnt])
    slider_tree = int(mjm.dof_treeid[slider_dof])
    box_jnt = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "box_jnt")
    box_dof = int(mjm.jnt_dofadr[box_jnt])
    box_tree = int(mjm.dof_treeid[box_dof])

    # Settle all trees to sleep in MuJoCo C.
    for _ in range(1000):
      mujoco.mj_step(mjm, mjd)
      if mjd.ntree_awake == 0:
        break
    self.assertEqual(mjd.ntree_awake, 0)

    # Confirm the settled flex touches the plane, static sphere, and mocap sphere when awake.
    mjd_check = mujoco.MjData(mjm)
    mujoco.mj_copyData(mjd_check, mjm, mjd)
    mjd_check.qvel[cube_dof] = 0.2
    mujoco.mj_forward(mjm, mjd_check)
    awake_geoms = set(mjd_check.contact.geom[: mjd_check.ncon, 0].tolist())
    self.assertContainsSubset({floor_id, static_id, mocap_id}, awake_geoms)

    mujoco.mj_forward(mjm, mjd)
    self.assertEqual(mjd.ncon, 0)
    self.assertEqual(mjd.nefc, 0)

    d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=128, njmax=512)
    mjds = [mujoco.MjData(mjm) for _ in range(nworld)]
    for mjd_w in mjds:
      mujoco.mj_copyData(mjd_w, mjm, mjd)

    # Wake only the unconstrained slider in world 0; also wake the flex in world 1.
    qvel = d.qvel.numpy().copy()
    qvel[0, slider_dof] = 1e-3
    mjds[0].qvel[slider_dof] = 1e-3
    if nworld == 2:
      qvel[1, cube_dof] = 0.2
      mjds[1].qvel[cube_dof] = 0.2
    d.qvel.assign(qvel)

    _reset_flex_contacts(d)
    d.nefc.fill_(-1)
    d.nisland.fill_(-1)
    mjw.forward(m, d)
    for mjd_w in mjds:
      mujoco.mj_forward(mjm, mjd_w)

    nacon = int(d.nacon.numpy()[0])
    worldids = d.contact.worldid.numpy()[:nacon]
    nefc = d.nefc.numpy()
    nisland = d.nisland.numpy()
    tree_awake = d.tree_awake.numpy()
    self.assertEqual(int(np.sum(worldids == 0)), 0)
    self.assertEqual(int(nefc[0]), 0)
    self.assertEqual(int(nisland[0]), 0)
    self.assertEqual(int(tree_awake[0, slider_tree]), 1)
    np.testing.assert_array_equal(tree_awake[0], mjds[0].tree_awake)
    if nworld == 2:
      self.assertGreater(int(np.sum(worldids == 1)), 0)
      self.assertEqual(int(np.sum(worldids == 1)), int(mjds[1].ncon))
      self.assertEqual(int(nefc[1]), int(mjds[1].nefc))
      np.testing.assert_array_equal(tree_awake[1], mjds[1].tree_awake)

    # Unconstrained slider must transition to sleep despite the sleeping flex touching geoms.
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(1 + types.MJ_MINAWAKE):
      wp.capture_launch(capture.graph)
      for mjd_w in mjds:
        mujoco.mj_step(mjm, mjd_w)
    self.assertEqual(int(mjds[0].ntree_awake), 0)
    self.assertEqual(int(d.ntree_awake.numpy()[0]), 0)

    # Wake the separate resting rigid box in world 0: only box-floor contacts should be emitted.
    qvel = d.qvel.numpy().copy()
    qvel[0, box_dof] = 1e-3
    d.qvel.assign(qvel)
    mjds[0].qvel[box_dof] = 1e-3
    _reset_flex_contacts(d)
    d.nefc.fill_(-1)
    mjw.forward(m, d)
    mujoco.mj_forward(mjm, mjds[0])

    nacon = int(d.nacon.numpy()[0])
    w0_mask = d.contact.worldid.numpy()[:nacon] == 0
    self.assertGreater(int(mjds[0].ncon), 0)
    self.assertEqual(int(np.sum(w0_mask)), int(mjds[0].ncon))
    self.assertTrue(np.all(d.contact.flex.numpy()[:nacon][w0_mask] == -1))
    self.assertEqual(int(d.nefc.numpy()[0]), int(mjds[0].nefc))
    self.assertEqual(int(d.tree_awake.numpy()[0, box_tree]), 1)

    for _ in range(1 + types.MJ_MINAWAKE):
      wp.capture_launch(capture.graph)
      mujoco.mj_step(mjm, mjds[0])
    self.assertEqual(int(mjds[0].ntree_awake), 0)
    self.assertEqual(int(d.ntree_awake.numpy()[0]), 0)

  @parameterized.product(nworld=(1, 2), graph_conditional=(False, True))
  def test_sleeping_flex_wake_incremental_collision(self, nworld, graph_conditional):
    """Waking a sleeping flex stack appends floor and flex-flex contacts without duplicates."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option sleep_tolerance="0.05">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="5 5 0.1"/>
          <flexcomp name="f1" dim="3" count="2 2 2" spacing="0.1 0.1 0.1"
                    pos="0 0 0.055" radius="0.01" dof="trilinear">
            <contact selfcollide="none"/>
            <edge equality="strain"/>
          </flexcomp>
          <flexcomp name="f2" dim="3" count="2 2 2" spacing="0.1 0.1 0.1"
                    pos="0 0 0.17" radius="0.01" dof="trilinear">
            <contact selfcollide="none"/>
            <edge equality="strain"/>
          </flexcomp>
          <body name="striker" pos="3 0 0.05">
            <freejoint name="striker_jnt"/>
            <geom name="striker_geom" size="0.05"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.graph_conditional": graph_conditional},
    )
    floor_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    striker_geom = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "striker_geom")
    striker_jnt = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "striker_jnt")
    striker_qadr = int(mjm.jnt_qposadr[striker_jnt])
    striker_dadr = int(mjm.jnt_dofadr[striker_jnt])
    f1_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "f1")
    f2_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "f2")

    for _ in range(1500):
      mujoco.mj_step(mjm, mjd)
      if mjd.ntree_awake == 0:
        break
    self.assertEqual(mjd.ntree_awake, 0)

    f2_vadr = int(mjm.flex_vertadr[f2_id])
    f2_vnum = int(mjm.flex_vertnum[f2_id])
    f2_verts = mjd.flexvert_xpos[f2_vadr : f2_vadr + f2_vnum]
    hit_pos = np.array([f2_verts[:, 0].mean(), f2_verts[:, 1].mean(), f2_verts[:, 2].max() + 0.04])

    d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=256, njmax=1024)
    sleep_fields = (
      "qpos",
      "qvel",
      "tree_asleep",
      "tree_awake",
      "ntree_awake",
      "body_awake",
      "body_awake_ind",
      "nbody_awake",
      "dof_awake_ind",
      "nv_awake",
    )
    d_vars = vars(d)
    settled = {name: d_vars[name].numpy().copy() for name in sleep_fields}

    # World 0 striker hits sleeping f2; world 1 striker is awake and far away.
    mjd0 = mujoco.MjData(mjm)
    mujoco.mj_copyData(mjd0, mjm, mjd)
    mjd0.qpos[striker_qadr : striker_qadr + 3] = hit_pos
    mjd0.qvel[striker_dadr + 2] = -0.1
    mujoco.mj_forward(mjm, mjd0)

    qpos = settled["qpos"].copy()
    qvel = settled["qvel"].copy()
    qpos[0, striker_qadr : striker_qadr + 3] = hit_pos
    qvel[0, striker_dadr + 2] = -0.1
    if nworld == 2:
      qpos[1, striker_qadr : striker_qadr + 3] = [3.0, 0.0, 1.0]
      qvel[1, striker_dadr] = 0.1
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    _reset_flex_contacts(d)
    d.nefc.fill_(-1)
    with wp.ScopedCapture() as capture:
      mjw.forward(m, d)
    wp.capture_launch(capture.graph)

    def _pair_counts(data, world):
      n = int(data.nacon.numpy()[0])
      w = data.contact.worldid.numpy()[:n]
      g = data.contact.geom.numpy()[:n]
      f = data.contact.flex.numpy()[:n]
      counts = {}
      for i in np.flatnonzero(w == world):
        key = (int(g[i, 0]), int(g[i, 1]), int(f[i, 0]), int(f[i, 1]))
        counts[key] = counts.get(key, 0) + 1
      return counts

    tree_awake = d.tree_awake.numpy()
    np.testing.assert_array_equal(tree_awake[0], mjd0.tree_awake)
    self.assertEqual(int(d.ntree_awake.numpy()[0]), mjm.ntree)

    inc_counts = _pair_counts(d, 0)
    inc_nefc0 = int(d.nefc.numpy()[0])
    self.assertGreater(inc_counts.get((floor_id, -1, -1, f1_id), 0), 0)
    self.assertGreater(inc_counts.get((striker_geom, -1, -1, f2_id), 0), 0)
    self.assertGreater(inc_counts.get((-1, -1, f1_id, f2_id), 0), 0)

    if nworld == 2:
      self.assertEqual(_pair_counts(d, 1), {})
      self.assertEqual(int(d.nefc.numpy()[1]), 0)
      self.assertEqual(int(d.ntree_awake.numpy()[1]), 1)

    # Re-running forward with f1 and f2 already awake must match pair counts (no duplicates).
    _reset_flex_contacts(d)
    d.nefc.fill_(-1)
    mjw.forward(m, d)
    self.assertEqual(_pair_counts(d, 0), inc_counts)
    self.assertEqual(int(d.nefc.numpy()[0]), inc_nefc0)

    # Replay the captured graph with all trees asleep (woke == 0) to verify zero contacts.
    for name in sleep_fields:
      d_vars[name].assign(settled[name])
    _reset_flex_contacts(d)
    d.nefc.fill_(-1)
    wp.capture_launch(capture.graph)
    self.assertEqual(int(d.nacon.numpy()[0]), 0)
    np.testing.assert_array_equal(d.nefc.numpy(), np.zeros(nworld, dtype=np.int32))
    np.testing.assert_array_equal(d.ntree_awake.numpy(), np.zeros(nworld, dtype=np.int32))

  @parameterized.parameters(False, True)
  def test_sleeping_flex_self_collision_and_wake(self, graph_conditional):
    """Sleeping 2D vertex-based flex skips self-collision and restores it on wake under capture."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <geom name="floor" type="plane" size="5 5 0.1"/>
          <flexcomp name="cloth" type="direct" radius="0.015"
                    point="0 0 0.01  0 0.1 0.01  0.1 0 0.01  0.1 0.1 0.025  0 0 0.025  0 0.1 0.025"
                    element="0 1 2  1 3 2  2 3 4  3 4 5">
            <contact selfcollide="bvh"/>
            <edge equality="true"/>
          </flexcomp>
          <body name="striker" pos="3 0 1">
            <freejoint name="striker_jnt"/>
            <geom name="striker_geom" size="0.04"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
      overrides={"opt.graph_conditional": graph_conditional},
    )
    # Enable sleep after put_model (as in test_rod_sleep_and_island_parity) for vertex-based flex.
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    m.opt.enableflags |= types.EnableBit.SLEEP
    mujoco.mj_resetData(mjm, mjd)
    mujoco.mj_forward(mjm, mjd)

    floor_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    striker_geom = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "striker_geom")
    striker_jnt = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "striker_jnt")
    striker_qadr = int(mjm.jnt_qposadr[striker_jnt])
    cloth_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "cloth")
    vadr = int(mjm.flex_vertadr[cloth_id])
    vnum = int(mjm.flex_vertnum[cloth_id])
    cloth_trees = sorted({int(mjm.body_treeid[mjm.flex_vertbodyid[vadr + i]]) for i in range(vnum)})

    # Link all cloth vertex trees into a single sleeping island cycle; keep striker awake.
    for idx, tree in enumerate(cloth_trees):
      mjd.tree_asleep[tree] = cloth_trees[(idx + 1) % len(cloth_trees)]
    d = mjw.put_data(mjm, mjd, nworld=2, nconmax=128, njmax=512)

    # Move world 0 striker into contact with the top of the folded cloth; keep world 1 clear.
    qpos = d.qpos.numpy().copy()
    qpos[0, striker_qadr : striker_qadr + 3] = [0.0, 0.0, 0.06]
    d.qpos.assign(qpos)

    _reset_flex_contacts(d)
    d.nefc.fill_(-1)
    with wp.ScopedCapture() as capture:
      mjw.forward(m, d)
    wp.capture_launch(capture.graph)

    nacon = int(d.nacon.numpy()[0])
    worldids = d.contact.worldid.numpy()[:nacon]
    geoms = d.contact.geom.numpy()[:nacon]
    flexes = d.contact.flex.numpy()[:nacon]
    tree_awake = d.tree_awake.numpy()

    self.assertTrue(np.all(tree_awake[0, cloth_trees] == 1))
    self.assertTrue(np.all(tree_awake[1, cloth_trees] == 0))
    self.assertEqual(int(np.sum(worldids == 1)), 0)
    self.assertEqual(int(d.nefc.numpy()[1]), 0)

    w0 = worldids == 0
    inc_floor = int(np.sum(w0 & (geoms[:, 0] == floor_id) & (flexes[:, 1] == cloth_id)))
    inc_striker = int(np.sum(w0 & (geoms[:, 0] == striker_geom) & (flexes[:, 1] == cloth_id)))
    inc_self = int(np.sum(w0 & (flexes[:, 0] == cloth_id) & (flexes[:, 1] == cloth_id)))
    self.assertGreater(inc_floor, 0)
    self.assertGreater(inc_striker, 0)
    self.assertGreater(inc_self, 0)

    # Confirm incremental pass matches a full awake pass with no duplicate contacts.
    _reset_flex_contacts(d)
    mjw.forward(m, d)
    nacon_ref = int(d.nacon.numpy()[0])
    w0_ref = d.contact.worldid.numpy()[:nacon_ref] == 0
    geoms_ref = d.contact.geom.numpy()[:nacon_ref]
    flexes_ref = d.contact.flex.numpy()[:nacon_ref]
    self.assertEqual(int(np.sum(w0_ref & (geoms_ref[:, 0] == floor_id) & (flexes_ref[:, 1] == cloth_id))), inc_floor)
    self.assertEqual(int(np.sum(w0_ref & (geoms_ref[:, 0] == striker_geom) & (flexes_ref[:, 1] == cloth_id))), inc_striker)
    self.assertEqual(int(np.sum(w0_ref & (flexes_ref[:, 0] == cloth_id) & (flexes_ref[:, 1] == cloth_id))), inc_self)

  def test_sleeping_rod_twist_collision(self):
    """Colliding rod with twist skips contacts when asleep and detects them when only a twist tree is awake."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <geom name="floor" type="plane" size="5 5 0.1"/>
          <flexcomp name="rod" count="4 1 1" spacing="0.08 0.08 0.08" pos="0 0 0.005"
                    radius="0.01" dim="1" mass="0.08">
            <pin id="0 1"/>
            <edge equality="true"/>
            <contact selfcollide="none"/>
            <elasticity young="5e5" damping="0.05"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )
    # Enable sleep after put_model (as in test_rod_sleep_and_island_parity) for vertex-based flex.
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    m.opt.enableflags |= types.EnableBit.SLEEP
    mujoco.mj_resetData(mjm, mjd)
    mujoco.mj_forward(mjm, mjd)

    rod_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "rod")
    self.assertTrue(bool(m.flex_rod_has_twist.numpy()[rod_id]))
    awake_ncon = int(mjd.ncon)
    self.assertGreater(awake_ncon, 0)

    vadr = int(mjm.flex_vertadr[rod_id])
    vnum = int(mjm.flex_vertnum[rod_id])
    vert_bodies = [int(mjm.flex_vertbodyid[vadr + i]) for i in range(vnum)]
    vert_trees = sorted({int(mjm.body_treeid[b]) for b in vert_bodies if mjm.body_treeid[b] >= 0})
    eadr = int(m.flex_rod_edgeadr.numpy()[rod_id])
    enum = int(m.flex_rod_edgenum.numpy()[rod_id])
    edge_jnts = m.flex_rodedge_jnt.numpy()[eadr : eadr + enum]
    twist_trees = sorted({int(mjm.body_treeid[mjm.jnt_bodyid[j]]) for j in edge_jnts if j >= 0})
    self.assertNotEmpty(vert_trees)
    self.assertNotEmpty(twist_trees)
    all_trees = sorted(set(vert_trees) | set(twist_trees))

    # All vertex and twist trees asleep: rod-floor contacts must be skipped.
    for idx, tree in enumerate(all_trees):
      mjd.tree_asleep[tree] = all_trees[(idx + 1) % len(all_trees)]
    d = mjw.put_data(mjm, mjd, nworld=1, nconmax=64, njmax=256)
    _reset_flex_contacts(d)
    mjw.forward(m, d)
    self.assertEqual(int(d.nacon.numpy()[0]), 0)

    # Only twist trees awake (all vertex trees still asleep): flex_rod_has_twist branch must emit contacts.
    mjd.tree_asleep[:] = -1
    for idx, tree in enumerate(vert_trees):
      mjd.tree_asleep[tree] = vert_trees[(idx + 1) % len(vert_trees)]
    d = mjw.put_data(mjm, mjd, nworld=1, nconmax=64, njmax=256)
    body_awake = d.body_awake.numpy()[0]
    for i in range(vnum):
      b = int(mjm.flex_vertbodyid[vadr + i])
      if mjm.body_treeid[b] >= 0:
        self.assertEqual(int(body_awake[b]), int(types.SleepState.ASLEEP))
    for j in edge_jnts:
      if j >= 0:
        self.assertEqual(int(body_awake[int(mjm.jnt_bodyid[j])]), int(types.SleepState.AWAKE))
    _reset_flex_contacts(d)
    mjw.collision(m, d)
    self.assertEqual(int(d.nacon.numpy()[0]), awake_ncon)


class FlexDynamicsTest(parameterized.TestCase):
  """Short integration tests (<= 10 steps) comparing trajectories with MuJoCo."""

  @parameterized.product(
    xml_and_atol=[
      # Swinging Rope (gravity + edge equality)
      (
        """
        <mujoco>
          <option gravity="0 0 -9.81">
            <flag contact="disable"/>
          </option>
          <worldbody>
            <flexcomp name="rope" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" dim="1" mass="1">
              <edge equality="true"/>
              <pin id="0"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        1e-3,
      ),
      # Flapping Cloth (gravity + elasticity + bending)
      (
        """
        <mujoco>
          <option gravity="0 0 -9.81">
            <flag contact="disable"/>
          </option>
          <worldbody>
            <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1">
              <elasticity young="1e3" poisson="0.3" damping="1e-3"/>
              <pin id="0 2"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        1e-3,
      ),
      # Trilinear Softbody falling under gravity (strain equality)
      (
        """
        <mujoco>
          <option gravity="0 0 -9.81">
            <flag contact="disable"/>
          </option>
          <worldbody>
            <flexcomp type="grid" count="3 3 3" spacing="0.1 0.1 0.1"
                      pos="0 0 0.5" name="cube" dim="3" mass="1" radius="0.005"
                      dof="trilinear">
              <contact selfcollide="none"/>
              <edge equality="strain"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        0.01,
      ),
    ],
    nworld=[1, 2],
  )
  def test_dynamics_parity(self, xml_and_atol, nworld):
    xml, atol = xml_and_atol
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    # Run 10 steps
    for _ in range(10):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    for w in range(nworld):
      np.testing.assert_allclose(
        d.qpos.numpy()[w],
        mjd.qpos,
        atol=atol,
        err_msg=f"qpos mismatch after 10 steps (world {w})",
      )
      np.testing.assert_allclose(
        d.qvel.numpy()[w],
        mjd.qvel,
        atol=atol,
        err_msg=f"qvel mismatch after 10 steps (world {w})",
      )

  @parameterized.parameters(1, 2)
  def test_trilinear_contact_dynamics(self, nworld):
    """Test trilinear flex contact dynamics over 10 steps."""
    xml = """
    <mujoco>
      <option gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="plane" size="1 1 0.1"/>
        <flexcomp type="grid" count="3 3 3" spacing="0.1 0.1 0.1"
                  pos="0 0 0.05" name="cube" dim="3" mass="1" radius="0.02"
                  dof="trilinear">
          <edge equality="strain"/>
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    # Run 10 steps
    for _ in range(10):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    for w in range(nworld):
      np.testing.assert_allclose(
        d.qpos.numpy()[w],
        mjd.qpos,
        atol=1e-2,  # Larger tolerance for contact dynamics
        err_msg=f"qpos mismatch after 10 steps with contact (world {w})",
      )

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_drape_dynamics(self, nworld):
    """Test cloth draping over a sphere (bending + collision + dynamics)."""
    xml = """
    <mujoco>
      <option gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="sphere" size="0.05" pos="0 0 0.02"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.08" dim="2" mass="1">
          <elasticity young="1e3" poisson="0.3" thickness="1e-3" damping="1e-3" elastic2d="both"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    # Run 50 steps
    for _ in range(50):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    for w in range(nworld):
      np.testing.assert_allclose(
        d.qpos.numpy()[w],
        mjd.qpos,
        atol=1e-3,  # Tight tolerance for dynamics
        err_msg=f"qpos mismatch after 50 steps drape (world {w})",
      )
      np.testing.assert_allclose(
        d.qvel.numpy()[w],
        mjd.qvel,
        atol=5e-3,  # Slightly larger tolerance for velocities
        err_msg=f"qvel mismatch after 50 steps drape (world {w})",
      )

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_drape_discrete(self, nworld):
    """Tests 20 steps of cloth drape with discrete integrator."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete"/>
        <worldbody>
          <geom size="0.2"/>
          <flexcomp name="cloth" count="5 5 1" spacing="0.08 0.08 0.08" pos="0 0 0.202" mass="0.1">
            <elasticity young="1e3" poisson="0.3" thickness="1e-3" damping="1e-3" elastic2d="both"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1, 2] += 0.002
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mjds.append(mjd1)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(20):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
      d.qacc.fill_(wp.inf)
      wp.capture_launch(capture.graph)

    # Verify contacts engaged
    self.assertGreater(int(d.nacon.numpy()[0]), 0, "Expected active contacts")

    # Verify qpos and qvel match MuJoCo C
    qpos_out = d.qpos.numpy()
    qvel_out = d.qvel.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(
        qpos_out[w],
        mjds[w].qpos,
        atol=1e-2,
        err_msg=f"qpos mismatch after 20 steps discrete drape for world {w}",
      )
      np.testing.assert_allclose(
        qvel_out[w],
        mjds[w].qvel,
        atol=0.5,
        err_msg=f"qvel mismatch after 20 steps discrete drape for world {w}",
      )

    if nworld == 2:
      self.assertFalse(np.allclose(qpos_out[0], qpos_out[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_discrete_flex_drape_multistep_parity(self, nworld):
    """Tests 20-step rollout of 2D cloth draping over a capsule and a cylinder."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete"/>
        <worldbody>
          <geom type="capsule" size="0.025 0.06" pos="-0.04 0 0" euler="90 0 0"/>
          <geom type="cylinder" size="0.055 0.025" pos="0.035 0 0"/>
          <flexcomp name="cloth" count="3 3 1" spacing="0.04 0.04 0.04" pos="0 0 0.031" radius="0.005" mass="0.2">
            <contact selfcollide="none"/>
            <elasticity young="500" thickness="0.002" damping="0.05" elastic2d="both"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1, 0::3] += 0.001
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mjds.append(mjd1)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
      wp.capture_launch(capture.graph)

    self.assertGreater(int(d.nacon.numpy()[0]), 0)
    qpos_out = d.qpos.numpy()
    qvel_out = d.qvel.numpy()
    qacc_out = d.qacc.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(qpos_out[w], mjds[w].qpos, atol=1e-3, rtol=1e-2)
      np.testing.assert_allclose(qvel_out[w], mjds[w].qvel, atol=1e-1, rtol=5e-2)
      np.testing.assert_allclose(qacc_out[w], mjds[w].qacc, atol=50.0, rtol=1e-1)

    if nworld == 2:
      self.assertFalse(np.allclose(qpos_out[0], qpos_out[1]))

  @parameterized.parameters(1, 2)
  def test_multiflex(self, nworld):
    """Tests multiflex model with different flex dimensions."""
    mjm, mjd, m, d = test_data.fixture("flex/multiflex.xml", qpos_noise=0.02, nworld=nworld)

    mjw.forward(m, d)
    mujoco.mj_forward(mjm, mjd)

    for w in range(nworld):
      np.testing.assert_allclose(d.qacc.numpy()[w], mjd.qacc, atol=5e-2, rtol=0, err_msg=f"qacc mismatch (world {w})")


class FlexContactParityTest(parameterized.TestCase):
  """Tests for flex contact details parity with MuJoCo."""

  def _get_sorted_contacts(self, d, ncon, world_idx=0, is_warp=True):
    contacts = []
    if is_warp:
      total_nacon = d.nacon.numpy()[0]
      worldids = d.contact.worldid.numpy()[:total_nacon]
      for i in range(total_nacon):
        if worldids[i] == world_idx:
          contacts.append(
            {
              "dist": d.contact.dist.numpy()[i],
              "includemargin": d.contact.includemargin.numpy()[i],
              "pos": d.contact.pos.numpy()[i],
              "frame": d.contact.frame.numpy()[i],
              "geom": d.contact.geom.numpy()[i],
              "flex": d.contact.flex.numpy()[i],
              "elem": d.contact.elem.numpy()[i],
              "vert": d.contact.vert.numpy()[i],
            }
          )
    else:
      for i in range(ncon):
        c = d.contact[i]
        contacts.append(
          {
            "dist": c.dist,
            "includemargin": c.includemargin,
            "pos": c.pos,
            "frame": c.frame.reshape(3, 3),
            "geom": c.geom,
            "flex": c.flex,
            "elem": c.elem,
            "vert": c.vert,
          }
        )
    # Sort by (flex, elem, vert, pos) to ensure matching order
    contacts.sort(key=self._contact_sort_key)
    return contacts

  @staticmethod
  def _contact_sort_key(c):
    return tuple(c["flex"]), tuple(c["elem"]), tuple(c["vert"]), tuple(np.round(c["pos"], 4))

  def _get_sorted_contacts_per_world(self, d, nworld):
    """Returns the sorted Warp contacts of every world, copied to the host once."""
    nacon = d.nacon.numpy()[0]
    worldid = d.contact.worldid.numpy()[:nacon]
    fields = {
      name: getattr(d.contact, name).numpy()[:nacon]
      for name in ("dist", "includemargin", "pos", "frame", "geom", "flex", "elem", "vert")
    }
    contacts = [[] for _ in range(nworld)]
    for i in range(nacon):
      contacts[worldid[i]].append({name: field[i] for name, field in fields.items()})
    for world_contacts in contacts:
      world_contacts.sort(key=self._contact_sort_key)
    return contacts

  def _assert_contact_parity(self, w_contacts, m_contacts, atol=1e-5, *, frame_atol=None):
    """Assert contact geometry and IDs match MuJoCo C.

    Args:
      w_contacts: Sorted MuJoCo Warp contacts.
      m_contacts: Sorted MuJoCo C contacts.
      atol: Absolute tolerance for contact distances, includemargins, and positions.
      frame_atol: Element-wise absolute tolerance for contact-frame matrices. Uses
        atol when None.
    """
    self.assertEqual(len(w_contacts), len(m_contacts))
    for i, (wc, mc) in enumerate(zip(w_contacts, m_contacts)):
      np.testing.assert_allclose(
        wc["dist"],
        mc["dist"],
        atol=atol,
        err_msg=f"Contact {i} dist mismatch",
      )
      np.testing.assert_allclose(
        wc["includemargin"],
        mc["includemargin"],
        atol=atol,
        err_msg=f"Contact {i} includemargin mismatch",
      )
      np.testing.assert_allclose(wc["pos"], mc["pos"], atol=atol, err_msg=f"Contact {i} pos mismatch")
      np.testing.assert_allclose(
        wc["frame"],
        mc["frame"],
        atol=atol if frame_atol is None else frame_atol,
        err_msg=f"Contact {i} frame mismatch",
      )
      np.testing.assert_equal(wc["geom"], mc["geom"], err_msg=f"Contact {i} geom mismatch")
      np.testing.assert_equal(wc["flex"], mc["flex"], err_msg=f"Contact {i} flex mismatch")
      np.testing.assert_equal(wc["elem"], mc["elem"], err_msg=f"Contact {i} elem mismatch")
      np.testing.assert_equal(wc["vert"], mc["vert"], err_msg=f"Contact {i} vert mismatch")

  @parameterized.parameters(1, 2)
  def test_contact_plane_single_vertex(self, nworld):
    xml = """
    <mujoco>
      <worldbody>
        <geom type="plane" size="1 1 0.1"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.02" dim="2" mass="1">
          <contact condim="3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    # Displace vertex 0 Z downward to penetrate plane
    mjd.qpos[2] = -0.025
    d.qpos.assign(np.tile(mjd.qpos, (nworld, 1)).astype(np.float32))

    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    self.assertEqual(d.nacon.numpy()[0], nworld * 1)
    self.assertEqual(mjd.ncon, 1)

    for w in range(nworld):
      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts)

  @parameterized.parameters(1, 2)
  def test_contact_plane_multi_vertex(self, nworld):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <geom type="plane" size="1 1 0.1" margin="0.002" gap="0.006"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.02" dim="2" mass="1">
          <contact margin="0.003" gap="0.007"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """,
      nworld=nworld,
    )

    # Displace 4 corner vertices (0, 2, 6, 8) Z downward
    mjd.qpos[2] = -0.025
    mjd.qpos[8] = -0.025
    mjd.qpos[20] = -0.025
    mjd.qpos[26] = -0.025
    qpos = np.tile(mjd.qpos, (nworld, 1)).astype(np.float32)

    if nworld == 2:
      qpos[1, 2::3] += 0.001
    d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.contact.dist, d.contact.includemargin, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * 9)

    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts)

  @parameterized.parameters(1, 2)
  def test_contact_sphere_localized(self, nworld):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <geom type="sphere" size="0.02" pos="-0.066 -0.033 0.06" margin="0.002" gap="0.003"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.05" dim="2" mass="1">
          <contact margin="0.003" gap="0.004"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy()

    if nworld == 2:
      qpos[1, 2::3] += 0.001
    d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.contact.dist, d.contact.includemargin, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * 3)

    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts)

  @parameterized.parameters(1, 2)
  def test_contact_box_localized(self, nworld):
    xml = """
    <mujoco>
      <worldbody>
        <geom type="box" size="0.01 0.01 0.01" pos="-0.033 -0.066 0.063" euler="30 45 15"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.05" dim="2" mass="1">
          <contact condim="3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    self.assertEqual(d.nacon.numpy()[0], nworld * 1)
    self.assertEqual(mjd.ncon, 1)

    for w in range(nworld):
      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      # TODO(team): remove version check once mujoco >= 4.1.1 is required.
      if util_pkg.check_version("mujoco>=4.1.1"):
        self._assert_contact_parity(w_contacts, m_contacts)
      np.testing.assert_allclose(w_contacts[0]["frame"][0], [0.0, 0.0, -1.0], atol=1e-5)

  @parameterized.parameters(1, 2)
  def test_contact_capsule_localized(self, nworld):
    xml = """
    <mujoco>
      <worldbody>
        <geom type="capsule" size="0.01 0.03" pos="-0.066 -0.033 0.058" euler="90 0 0"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.05" dim="2" mass="1">
          <contact condim="3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    self.assertEqual(d.nacon.numpy()[0], nworld * 4)
    self.assertEqual(mjd.ncon, 4)

    for w in range(nworld):
      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts)

  @parameterized.parameters(1, 2)
  def test_contact_box_all_corners_within_margin(self, nworld):
    # all 4 bottom corners of the tilted box are within margin of the same triangle
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="box" size="0.01 0.01 0.01" pos="-0.033 -0.066 0.0612" euler="1 -2 15" margin="0.002"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.05" dim="2" mass="1">
            <contact condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, 2::3] += 1e-4
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * 4)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, 4)

      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      # the normals span a gap of about 1 mm, where float32 rounding tilts them by about 1e-5
      self._assert_contact_parity(w_contacts, m_contacts, frame_atol=1e-4)
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))

  @parameterized.parameters(1, 2)
  def test_contact_capsule_side_triangle_vertex(self, nworld):
    # triangle vertex touches the capsule side, capsule end caps are beyond margin
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="capsule" size="0.01 0.03" pos="-0.1 0.1 0.1" zaxis="1 1 0"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.05" dim="2" mass="1">
            <contact condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Displace vertex 2 (only in element 3) Z upward to penetrate the capsule side
    qpos = d.qpos.numpy().copy()
    qpos[:, 8] = 0.042
    if nworld == 2:
      qpos[1, 8] = 0.044
    d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * 1)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, 1)

      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts)
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose(w_contacts_all[0][0]["dist"], w_contacts_all[1][0]["dist"]))

  @parameterized.product(
    # name, capsule pose, capsule size, flex points, flex elements, (qpos address, offset) of the
    # second world, contacts per world, their distance, their normal, what differs between worlds
    case=[
      # capsule shaft pressing against a triangle edge, both end caps far outside
      ("shaft_edge", 'pos="0.5 -0.03 0"', "0.05 0.5", "0 0 0  1 0 0  0 1 0", "0 1 2", (1, -0.005), 1, None, None, "dist"),
      # capsule shaft piercing a two-triangle cloth near a shared interior edge:
      # exits along -z with no opposing lateral contact from the neighbour triangle
      (
        "piercing_interior_edge",
        'pos="-0.2 0.5 0.08"',
        "0.05 0.1",
        "0 0 0  0 1 0  -1 0.5 0  1 0.5 0",
        "0 1 2  1 0 3",
        (2, 0.005),
        1,
        None,
        [0.0, 0.0, -1.0],
        "dist",
      ),
      # capsule lying in the cloth plane with both end caps outside the cloth: its axis crosses
      # two interior edges of the center triangle, and each crossed triangle emits one contact
      (
        "coplanar_interior_triangle",
        'pos="-0.3 0 0.5"',
        "0.05 1",
        "0 0 0  0 0 1  -1 0 0.5  1 0 0.5  -1 0 1.5  -1 0 -0.5",
        "0 1 2  1 0 3  2 1 4  0 2 5",
        (0, -0.1),
        3,
        -0.05,
        [0.0, 1.0, 0.0],
        "pos",
      ),
      # horizontal capsule lying in the triangle plane emits two -z contacts
      (
        "coplanar_shaft",
        'pos="0.25 0.25 0" euler="0 90 0"',
        "0.05 0.1",
        "0 0 0  1 0 0  0 1 0",
        "0 1 2",
        (2, 0.003),
        2,
        None,
        None,
        "dist",
      ),
    ],
    nworld=[1, 2],
  )
  def test_contact_capsule_2d_flex(self, case, nworld):
    _, cap_pose, cap_size, points, elems, (qidx, dq), expected_ncon, expected_dist, expected_nrm, diff_key = case
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body name="cap" {cap_pose}>
            <freejoint/>
            <geom type="capsule" size="{cap_size}"/>
          </body>
          <flexcomp name="cloth" type="direct" dim="2" radius="0"
                    point="{points}" element="{elems}">
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, qidx] += dq
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * expected_ncon)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, expected_ncon)

      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts)
      for c in w_contacts:
        if expected_dist is not None:
          np.testing.assert_allclose(c["dist"], expected_dist, atol=1e-5)
        if expected_nrm is not None:
          np.testing.assert_allclose(c["frame"][0], expected_nrm, atol=1e-5)
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c[diff_key] for c in w_contacts_all[0]], [c[diff_key] for c in w_contacts_all[1]]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_contact_capsule_2d_flex_unique_edge(self, nworld):
    """Interior edges of a 2D flex emit once against a capsule shaft without twins."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <flexcomp name="cloth" type="grid" dim="2" count="3 3 1" spacing="0.1 0.1 0.1"
                    radius="0.005" mass="0.2">
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
          <body name="cap" pos="0 0.03 0.0249" euler="0 90 0">
            <freejoint/>
            <geom type="capsule" size="0.02 0.12"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    cap_q = mjm.jnt_qposadr[mjm.body_jntadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "cap")]]
    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, cap_q + 2] -= 0.001
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.includemargin, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert, d.contact.worldid):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * 5)
    w_contacts_all = self._get_sorted_contacts_per_world(d, nworld)
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, 5)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts_all[w], m_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(
    x_pos=[-0.02, 0.02],
    nworld=[1, 2],
  )
  def test_contact_capsule_2d_flex_piercing_both_sides(self, x_pos, nworld):
    """Piercing either triangle near an interior edge emits only a -z exit, no lateral snag."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body name="cap" pos="{x_pos} 0.5 0.4">
            <freejoint/>
            <geom type="capsule" size="0.05 0.5"/>
          </body>
          <flexcomp name="cloth" type="direct" dim="2" radius="0"
                    point="0 0 0  0 1 0  -1 0.5 0  1 0.5 0"
                    element="0 1 2  1 0 3">
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, 2] += 0.005
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.includemargin, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert, d.contact.worldid):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld)
    w_contacts_all = self._get_sorted_contacts_per_world(d, nworld)
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, 1)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts_all[w], m_contacts)
      np.testing.assert_allclose(w_contacts_all[w][0]["frame"][0], [0.0, 0.0, -1.0], atol=1e-5)

    if nworld == 2:
      self.assertFalse(np.allclose(w_contacts_all[0][0]["dist"], w_contacts_all[1][0]["dist"]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_contact_capsule_2d_flex_pinned_owner(self, nworld):
    """Interior edge whose owner triangle is skipped by same-body filter is emitted by neighbor."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="cap" type="capsule" size="0.05 0.5" pos="0 0.5 0.03" euler="0 90 0"/>
          <flexcomp name="offset" type="direct" dim="2" radius="0"
                    point="10 10 10  11 10 10  10 11 10"
                    element="0 1 2">
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
          <flexcomp name="cloth" type="direct" dim="2" radius="0"
                    point="0 0 0  0 1 0  -1 0.5 -0.5  1 0.5 -0.5"
                    element="0 1 2  1 0 3">
            <pin id="2"/>
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    cloth_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "cloth")
    vadr = mjm.flex_vertadr[cloth_id]
    self.assertGreater(vadr, 0)
    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      # shift cloth vertices 0 and 1 down slightly in world 1
      for v in (0, 1):
        b = mjm.flex_vertbodyid[vadr + v]
        qpos[1, mjm.jnt_qposadr[mjm.body_jntadr[b]] + 2] -= 0.005
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.includemargin, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert, d.contact.worldid):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld)
    w_contacts_all = self._get_sorted_contacts_per_world(d, nworld)
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, 1)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts_all[w], m_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose(w_contacts_all[0][0]["dist"], w_contacts_all[1][0]["dist"]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(
    case=["concave_fold", "folded_pierce", "pinned_non_owner"],
    nworld=[1, 2],
  )
  def test_contact_capsule_2d_flex_seg_touches_tri(self, case, nworld):
    """Covers concave-fold retention, folded-cloth piercing, and pinned non-owner parity."""
    if case == "concave_fold":
      xml = """
      <mujoco>
        <worldbody>
          <body name="cap" pos="0 0.25 0.03" euler="0 90 0">
            <freejoint/>
            <geom type="capsule" size="0.05 1.5"/>
          </body>
          <flexcomp name="cloth" type="direct" dim="2" radius="0"
                    point="0 0 0  0 1 0  -1 0.5 0.03  1 0.5 0.03"
                    element="0 1 2  1 0 3">
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
      expected_ncon = 3
    elif case == "folded_pierce":
      xml = """
      <mujoco>
        <worldbody>
          <body name="cap" pos="0.02 0.5 0.4">
            <freejoint/>
            <geom type="capsule" size="0.05 0.5"/>
          </body>
          <flexcomp name="cloth" type="direct" dim="2" radius="0"
                    point="0 0 0  0 1 0  -0.1 0.5 1  1 0.5 0"
                    element="0 1 2  1 0 3">
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
      expected_ncon = 1
    else:
      xml = """
      <mujoco>
        <worldbody>
          <geom name="cap" type="capsule" size="0.05 0.5" pos="0.02 0.5 0.4"/>
          <flexcomp name="cloth" type="direct" dim="2" radius="0"
                    point="0 0 0  0 1 0  -1 0.5 0  1 0.5 0"
                    element="0 1 2  1 0 3">
            <pin id="3"/>
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
      expected_ncon = 1

    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      if case == "pinned_non_owner":
        # shift interior edge (verts 0 and 1) slightly in +x in world 1
        qpos[1, 0] += 0.005
        qpos[1, 3] += 0.005
      else:
        qpos[1, 2] += 0.005
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.includemargin, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert, d.contact.worldid):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * expected_ncon)
    w_contacts_all = self._get_sorted_contacts_per_world(d, nworld)
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, expected_ncon)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts_all[w], m_contacts)
      if case == "folded_pierce":
        np.testing.assert_allclose(w_contacts_all[w][0]["frame"][0], [0.0, 0.0, -1.0], atol=1e-5)
      elif case == "pinned_non_owner":
        np.testing.assert_allclose(w_contacts_all[w][0]["frame"][0], [-1.0, 0.0, 0.0], atol=1e-5)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))

  def _check_box_contact_parity(self, xml, nworld, qpos_adr, qpos_delta, ncon, normal=None):
    """Checks box vs. 2D flex contacts against MuJoCo, the second world is offset along a qpos."""
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, qpos_adr] += qpos_delta
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.includemargin, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * ncon)

    w_contacts_all = self._get_sorted_contacts_per_world(d, nworld)
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, ncon)

      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts_all[w], m_contacts)
      if normal is not None:
        for c in w_contacts_all[w]:
          np.testing.assert_allclose(c["frame"][0], normal, atol=1e-5)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_contact_box_edge_crossing(self, nworld):
    # rotated box vertical edge crossing a triangle edge with all vertices and corners far away
    xml = """
      <mujoco>
        <worldbody>
          <body name="box" pos="0.5 -0.1614213562 0" euler="0 0 45">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.5"/>
          </body>
          <flexcomp name="tri" type="direct" dim="2" radius="0.03"
                    point="0 0 0  1 0 0  0 1 0" element="0 1 2">
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    self._check_box_contact_parity(xml, nworld, 1, -0.005, 1)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_contact_box_piercing_interior_edge(self, nworld):
    # box piercing a two-triangle cloth near a shared interior edge exits along -z only
    xml = """
      <mujoco>
        <worldbody>
          <body name="box" pos="-0.2 0.5 0.08">
            <freejoint/>
            <geom type="box" size="0.05 0.05 0.1"/>
          </body>
          <flexcomp name="cloth" type="direct" dim="2" radius="0.005"
                    point="0 0 0  0 1 0  -1 0.5 0  1 0.5 0"
                    element="0 1 2  1 0 3">
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    self._check_box_contact_parity(xml, nworld, 2, 0.005, 4, normal=[0.0, 0.0, -1.0])

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_contact_box_thin_piercing(self, nworld):
    # thin box pushed into a triangle deeper than its thickness exits along -z with its four
    # bottom corners, not sideways through its thin faces
    xml = """
      <mujoco>
        <worldbody>
          <body name="box" pos="0 0 0.08">
            <freejoint/>
            <geom type="box" size="0.005 0.1 0.1"/>
          </body>
          <flexcomp name="tri" type="direct" dim="2" radius="0.005"
                    point="-3 -3 0  3 -3 0  0 3 0" element="0 1 2">
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    self._check_box_contact_parity(xml, nworld, 2, 0.005, 4, normal=[0.0, 0.0, -1.0])

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_contact_box_normal_exit_less_aligned_face(self, nworld):
    # box corner piercing a flat sheet next to an interior edge: the triangle that the corner is
    # under exits through the +x face with two points, the other one along the normal with the
    # deepest box point under it, on the box edge between the two faces that the normal is less
    # aligned with
    xml = """
      <mujoco>
        <worldbody>
          <body name="box">
            <freejoint/>
            <geom type="box" size="1 1 1"/>
          </body>
          <flexcomp name="sheet" type="direct" dim="2" radius="0.001"
                    point="0.88 0.6 1.2  0.88 1.2 0.6  0.25 1.25 1.25  1.6 0.5 0.5"
                    element="0 1 2  1 0 3">
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    self._check_box_contact_parity(xml, nworld, 0, -0.003, 3)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_contact_box_refined_face_preference(self, nworld):
    # boundary edge crossing the +x face at a shallow angle: the +x face refined to its lateral
    # prism is within 5% of the edge axis and is preferred, yielding a two-point patch
    xml = """
      <mujoco>
        <worldbody>
          <body name="box">
            <freejoint/>
            <geom type="box" size="1 1 1"/>
          </body>
          <flexcomp name="tri" type="direct" dim="2" radius="0.001"
                    point="0.5 -3 0  0.9 3 0  3 0 0" element="0 1 2">
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    self._check_box_contact_parity(xml, nworld, 0, 0.005, 2, normal=[1.0, 0.0, 0.0])

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(
    case=[
      # the boundary edge axis (0, -0.6, -0.8) wins over the triangle normal, which is within 8
      # degrees of the opposite direction and is not substituted for it
      ("1.75 -0.25 0  -1 1.75 -1.25  0.25 -1.25 1", 1, 0.005, 1, [0.0, -0.6, -0.8]),
      # triangle perpendicular to the +z face: its two vertices above each other are one contact
      ("0 0 0.45  0 0 0  0.5 0 0.2", 2, 0.005, 2, [0.0, 0.0, 1.0]),
      # the refined +x face is preferred to the edge axis within 8 degrees of it, and is not
      # replaced by the refined +y face, which is shallower than +x but not than the edge axis
      ("2 0.95 0  0.9063 0.8982 0  0.898 1 0", 0, -0.005, 2, [1.0, 0.0, 0.0]),
    ],
    nworld=[1, 2],
  )
  def test_contact_box_exit_selection(self, case, nworld):
    points, qpos_adr, qpos_delta, ncon, normal = case
    xml = f"""
      <mujoco>
        <worldbody>
          <body name="box">
            <freejoint/>
            <geom type="box" size="1 1 0.5"/>
          </body>
          <flexcomp name="tri" type="direct" dim="2" radius="0.001"
                    point="{points}" element="0 1 2">
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    self._check_box_contact_parity(xml, nworld, qpos_adr, qpos_delta, ncon, normal=normal)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  def test_contact_box_random_triangles(self):
    # one random triangle per world around a thin box: piercing, touching and within margin
    nworld = 96
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="box">
            <freejoint/>
            <geom type="box" size="0.02 0.1 0.2" margin="0.03"/>
          </body>
          <flexcomp name="tri" type="direct" dim="2" radius="0.005"
                    point="0 0 0  1 0 0  0 1 0" element="0 1 2">
            <edge equality="true"/>
            <contact selfcollide="none" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=32,
    )

    rng = np.random.default_rng(0)
    quat = rng.normal(size=(nworld, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    # triangle around a point near the box, in a random plane
    frame, _ = np.linalg.qr(rng.normal(size=(nworld, 3, 3)))
    angle = 2 * np.pi * np.arange(3) / 3 + rng.uniform(-0.8, 0.8, size=(nworld, 3))
    radius = 0.05 + 1.45 * rng.uniform(size=(nworld, 3)) ** 2
    vert = rng.uniform(-0.2, 0.2, size=(nworld, 1, 3)) + radius[..., None] * (
      np.cos(angle)[..., None] * frame[:, None, :, 0] + np.sin(angle)[..., None] * frame[:, None, :, 1]
    )
    qpos = np.zeros((nworld, mjm.nq), dtype=np.float32)
    qpos[:, 3:7] = quat
    qpos[:, 7:] = (vert - np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])).reshape(nworld, 9)
    d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.includemargin, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    nacon = d.nacon.numpy()[0]
    w_contacts_all = self._get_sorted_contacts_per_world(d, nworld)
    ncon = 0
    nworld_hit = 0
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      ncon += mjd.ncon
      nworld_hit += mjd.ncon > 0

      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      with self.subTest(world=w):
        self._assert_contact_parity(w_contacts_all[w], m_contacts)

    self.assertEqual(nacon, ncon)
    self.assertGreater(nworld_hit, nworld // 2)

  @parameterized.parameters(1, 2)
  def test_contact_flex_flex_rope_margin(self, nworld):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <flexcomp name="rope1" type="grid" count="2 1 1" spacing="0.2 0.2 0.1" pos="0 0 0" radius="0.02" dim="1" mass="0.5">
          <contact selfcollide="none" contype="1" conaffinity="1" margin="0.002" gap="0.008"/>
        </flexcomp>
        <flexcomp name="rope2" type="grid" count="2 1 1" spacing="0.2 0.2 0.1" pos="0 0 0.045" euler="0 0 90" radius="0.02" dim="1" mass="0.5">
          <contact selfcollide="none" contype="1" conaffinity="1" margin="0.002" gap="0.008"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy()

    if nworld == 2:
      qpos[1, [2, 5]] += 0.001
    d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.contact.dist, d.contact.includemargin, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * 1)

    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts)

  @parameterized.parameters(1, 2)
  def test_contact_flex_flex_cloth(self, nworld):
    xml = """
    <mujoco>
      <worldbody>
        <flexcomp name="tri1" type="direct" dim="2" radius="0.01" mass="0.5"
                  point="0 0 0  0.1 0 0  0 0.1 0"
                  element="0 1 2">
          <contact selfcollide="none" contype="1" conaffinity="1"/>
        </flexcomp>
        <flexcomp name="tri2" type="direct" dim="2" radius="0.01" mass="0.5"
                  point="0 0 0.015  0.1 0 0.015  0 0.1 0.015"
                  element="0 1 2">
          <contact selfcollide="none" contype="1" conaffinity="1"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    self.assertEqual(d.nacon.numpy()[0], nworld * 1)
    self.assertEqual(mjd.ncon, 1)

    for w in range(nworld):
      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts)

  @parameterized.parameters(1, 2)
  def test_contact_flex_flex_tet(self, nworld):
    xml = """
    <mujoco>
      <worldbody>
        <flexcomp name="tet1" type="direct" dim="3" radius="0.01" mass="0.5"
                  point="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1"
                  element="0 1 2 3">
          <contact selfcollide="none" contype="1" conaffinity="1"/>
        </flexcomp>
        <flexcomp name="tet2" type="direct" dim="3" radius="0.01" mass="0.5"
                  point="0 0 0.015  0.1 0 0.015  0 0.1 0.015  0 0 0.115"
                  element="0 1 2 3">
          <contact selfcollide="none" contype="1" conaffinity="1"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    self.assertEqual(d.nacon.numpy()[0], nworld * 1)
    self.assertEqual(mjd.ncon, 1)

    for w in range(nworld):
      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts, atol=1e-4)

  @absltest.skipIf(not wp.get_device().is_cuda, "the CPU keeps a scratch row per candidate")
  def test_contact_flex_thread_scratch(self):
    """Fewer EPA scratch rows than candidates: a thread strides over candidates on its own row."""
    nworld = 8
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="ellipsoid" size=".03 .03 .03" pos=".03 .03 .02"/>
          <flexcomp name="tet1" type="direct" dim="3" radius="0.01" mass="0.5"
                    point="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1"
                    element="0 1 2 3">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="tet2" type="direct" dim="3" radius="0.01" mass="0.5"
                    point="0.02 0.02 0.03  0.12 0.02 0.03  0.02 0.12 0.03  0.02 0.02 -0.07"
                    element="0 1 2 3">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=16,
    )
    qpos = d.qpos.numpy() + np.random.default_rng(0).uniform(-0.01, 0.01, (nworld, mjm.nq)).astype(np.float32)
    out = []
    for thread_rows in (False, True):
      d.qpos.assign(qpos)
      with mock.patch.object(collision_flex, "_flex_threads", lambda d: 3 if thread_rows else d.naccdmax):
        # (a block of 3 threads, a row each, striding over the flex pairs and elements)
        if thread_rows:
          self.assertLess(collision_flex._allocate_flex_workspace(m, d).epa_vert.shape[0], d.naccdmax)
        mjw.kinematics(m, d)
        mjw.flex(m, d)
        d.contact.geom.fill_(-1)
        d.contact.dist.fill_(wp.inf)
        d.contact.worldid.fill_(-1)
        mjw.collision(m, d)
      n = d.nacon.numpy()[0]
      geom, dist, w = d.contact.geom.numpy()[:n], d.contact.dist.numpy()[:n], d.contact.worldid.numpy()[:n]
      self.assertTrue(np.all(dist < 0.0))  # (penetrating: EPA)
      out.append(sorted(zip(w.tolist(), geom[:, 0].tolist(), np.round(dist, 5).tolist())))
    self.assertEqual({g for _, g, _ in out[0]}, {-1, 0})  # (flex-flex and ellipsoid-element contacts)
    self.assertEqual(out[1], out[0])

  @absltest.skip("TODO(taylorhowell): Restore after the flex collision refactor.")
  @parameterized.parameters(1, 2)
  def test_flex_flex_trilinear_collision_trajectory(self, nworld):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco model="flex_flex">
        <option solver="CG" tolerance="1e-6" timestep="0.001" integrator="Euler"/>
        <size nconmax="16000" njmax="16000"/>

        <worldbody>
          <geom name="ground" type="plane" size="0 0 1" pos="0 0 0" condim="1"/>

          <!-- Cube 1: Resting on the plane -->
          <flexcomp name="cube1" type="grid" count="8 8 8" spacing="0.07 0.07 0.07" pos="-0.2 0 0.27"
                    radius="0.001" dim="3" mass="5.0" dof="trilinear">
            <contact selfcollide="none"/>
            <elasticity young="1e4" damping="0.01" poisson="0.1"/>
          </flexcomp>

          <!-- Cube 2: Falling from above onto the corner of Cube 1 -->
          <flexcomp name="cube2" type="grid" count="8 8 8" spacing="0.07 0.07 0.07" pos="0.0 0 1.0"
                    radius="0.001" dim="3" mass="5.0" dof="trilinear">
            <contact selfcollide="none"/>
            <elasticity young="1e4" damping="0.01" poisson="0.1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=16000,
      njmax=16000,
    )

    checkpoints = [0, 250, 500, 1000]
    curr_step = 0

    with wp.ScopedCapture() as capture:
      mjw.forward(m, d)

    for target_step in checkpoints:
      while curr_step < target_step:
        mujoco.mj_step(mjm, mjd)
        curr_step += 1

      d.qpos.assign(np.tile(mjd.qpos, (nworld, 1)).astype(np.float32))
      d.qvel.assign(np.tile(mjd.qvel, (nworld, 1)).astype(np.float32))

      d.nacon.fill_(-1)
      wp.capture_launch(capture.graph)
      mujoco.mj_forward(mjm, mjd)

      for w in range(nworld):
        np.testing.assert_allclose(
          d.flexvert_xpos.numpy()[w],
          mjd.flexvert_xpos,
          atol=1e-4,
          err_msg=f"flexvert_xpos mismatch at step {curr_step} (world {w})",
        )
        np.testing.assert_allclose(
          d.qfrc_passive.numpy()[w],
          mjd.qfrc_passive,
          atol=1e-3,
          rtol=1e-3,
          err_msg=f"qfrc_passive mismatch at step {curr_step} (world {w})",
        )

      # Geom-flex ground plane contacts parity
      for w in range(nworld):
        w_geom_contacts = [
          c for c in self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True) if c["geom"][0] >= 0
        ]
        m_geom_contacts = [c for c in self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False) if c["geom"][0] >= 0]
        self.assertEqual(len(w_geom_contacts), len(m_geom_contacts))
        # Skip per-contact parity when FPS subsamples the symmetric 8x8 grid
        if 0 < len(m_geom_contacts) < types.MJ_MAXCONPAIR:
          self._assert_contact_parity(w_geom_contacts, m_geom_contacts, atol=1e-4)

      # Flex-flex contact count parity and constraint parity
      if curr_step in (0, 250, 500, 1000):
        self.assertEqual(d.nacon.numpy()[0], nworld * mjd.ncon, f"nacon mismatch at step {curr_step}")
        for w in range(nworld):
          self.assertEqual(d.nefc.numpy()[w], mjd.nefc, f"nefc mismatch at step {curr_step} (world {w})")

  @parameterized.parameters(1, 2)
  def test_contact_mesh_flex_3d_parity(self, nworld):
    """Test contact parity for 3D flex soft body colliding with a mesh geom."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="box_mesh" vertex="-0.05 -0.05 -0.05  0.05 -0.05 -0.05  0.05 0.05 -0.05  -0.05 0.05 -0.05
                                        -0.05 -0.05 0.05   0.05 -0.05 0.05   0.05 0.05 0.05   -0.05 0.05 0.05"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="box_mesh" pos="0 0 0.05"/>
          <flexcomp name="tet" type="direct" dim="3" radius="0.01" mass="0.5"
                    point="0 0 -0.01  0.05 0 -0.06  0 0.05 -0.06  -0.05 0 -0.06"
                    element="0 1 2 3">
            <contact condim="3" selfcollide="none" margin="0.02"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    self.assertEqual(d.nacon.numpy()[0], nworld * mjd.ncon)
    for w in range(nworld):
      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts, atol=1e-4)

  @parameterized.parameters(1, 2)
  def test_contact_ellipsoid_cloth_parity(self, nworld):
    """Test contact parity for 2D cloth triangle colliding with an ellipsoid."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="ellipsoid" size="0.05 0.05 0.05" pos="0 0 0.04"/>
          <flexcomp name="cloth" type="direct" dim="2" radius="0.02" mass="0.5"
                    point="-0.05 -0.05 0  0.05 -0.05 0  0 0.05 0"
                    element="0 1 2">
            <contact condim="3" selfcollide="none" margin="0.02"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    self.assertEqual(d.nacon.numpy()[0], nworld * mjd.ncon)
    for w in range(nworld):
      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts, atol=1e-3)

  @parameterized.parameters(1, 2)
  def test_flex_2d_ellipsoid_collision_parity(self, nworld):
    """Test contact dist, pos, and frame parity for 2D cloth vs tilted non-spherical ellipsoid."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <geom type="ellipsoid" size="0.06 0.04 0.03" pos="0.01 -0.01 0.035" euler="20 -15 10"/>
          <flexcomp name="cloth" type="direct" dim="2" radius="0.01" mass="0.3"
                    point="-0.07 -0.05 0  -0.01 -0.05 0  -0.04 0.05 0
                            0.01 -0.05 0   0.07 -0.05 0   0.04 0.05 0"
                    element="0 1 2  3 4 5">
            <contact selfcollide="none" margin="0.01"/>
            <elasticity young="1e2"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1, 2::3] += 0.004
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mjds.append(mjd1)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      self.assertGreater(mjds[w].ncon, 0)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, sum(mjd_w.ncon for mjd_w in mjds))
    w_contacts_all = []
    for w in range(nworld):
      w_contacts = self._get_sorted_contacts(d, nacon, world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjds[w], mjds[w].ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts, atol=3e-3)
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))

  @parameterized.parameters(1, 2)
  def test_contact_flex_flex_none_selfcollide(self, nworld):
    """Test contacts between two distinct flex bodies when selfcollide is none."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="cloth1" type="direct" dim="2" radius="0.01" mass="0.5"
                    point="-0.05 -0.05 0  0.05 -0.05 0  0 0.05 0"
                    element="0 1 2">
          <contact selfcollide="none" contype="1" conaffinity="1" margin="0.01"/>
        </flexcomp>
        <flexcomp name="cloth2" type="direct" dim="2" radius="0.01" mass="0.5"
                    point="-0.05 -0.05 0.015  0.05 -0.05 0.015  0 0.05 0.015"
                    element="0 1 2">
          <contact selfcollide="none" contype="1" conaffinity="1" margin="0.01"/>
        </flexcomp>
      </worldbody>
    </mujoco>
      """,
      nworld=nworld,
    )
    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    self.assertEqual(d.nacon.numpy()[0], nworld * mjd.ncon)
    for w in range(nworld):
      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts, atol=1e-4)

  @parameterized.parameters(1, 2)
  def test_contact_cloth_pinned_to_geom_body_parity(self, nworld):
    """Test that flex elements on the same body as a geom do not collide with that geom."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="carrier" pos="0 0 0">
            <geom name="carrier_box" type="box" size="0.05 0.05 0.05"/>
            <flexcomp name="cloth" type="direct" dim="2" radius="0.01" mass="0.5"
                      point="0 0 0  0.05 0 0  0 0.05 0"
                      element="0 1 2">
              <pin id="0"/>
              <contact condim="3" selfcollide="none" margin="0.02"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)
    mujoco.mj_collision(mjm, mjd)

    self.assertEqual(d.nacon.numpy()[0], nworld * mjd.ncon)
    for w in range(nworld):
      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts, atol=1e-4)

  @parameterized.parameters(1, 2)
  def test_3d_flex_interior_layer_culling_in_bvh(self, nworld):
    """Test that inactive interior elements never produce flex-flex broadphase pairs."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="cube1" type="grid" dim="3" count="4 4 4" spacing="0.05 0.05 0.05"
                    radius="0.01" mass="1.0">
            <contact selfcollide="none" margin="0.02" activelayers="1"/>
          </flexcomp>
          <flexcomp name="cube2" type="grid" dim="3" count="4 4 4" spacing="0.05 0.05 0.05"
                    radius="0.01" mass="1.0" pos="0.025 0.025 0.025">
            <contact selfcollide="none" margin="0.02" activelayers="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=20000,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, :3] += 0.01
      d.qpos.assign(qpos)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    collision_flex.flex_broadphase_aabb(m, d)

    ws = collision_flex._allocate_flex_workspace(m, d)
    bvh_bounds = collision_flex._flex_bvh_update(m, d)
    ctx = collision_core.create_collision_context(d.naconmax)
    ctx.collision_pair.fill_(-1)
    ctx.collision_worldid.fill_(-1)
    collision_flex._flex_bvh_collision(m, d, ctx, ws, is_self=False, bvh_bounds=bvh_bounds, enable_sat=True)

    npair = int(d.ncollision.numpy()[0])
    self.assertLessEqual(npair, d.naconmax)
    self.assertGreater(npair, 0)
    pairs = ctx.collision_pair.numpy()[:npair]
    worldids = ctx.collision_worldid.numpy()[:npair]
    layers = m.flex_elemlayer.numpy()
    np.testing.assert_array_less(layers[pairs.reshape(-1)], 1)

    self.assertLen({(int(w), int(p[0]), int(p[1])) for w, p in zip(worldids, pairs)}, npair)
    for w in range(nworld):
      self.assertTrue(np.any(worldids == w))

  def test_flex_num_groups_zero_on_empty_pass(self):
    """Test flex_num_groups resets to 0 on empty pass (and is unallocated if non-reducible)."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <body name="b1">
            <freejoint/>
            <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
            <flexcomp name="cloth1" type="grid" dim="2" count="2 2 1" spacing="0.05 0.05 0.05"
                      radius="0.01" mass="0.5" rigid="true">
              <contact condim="3" selfcollide="none" margin="0.02"/>
            </flexcomp>
          </body>
          <body name="b2">
            <freejoint/>
            <inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
            <flexcomp name="cloth2" type="grid" dim="2" count="2 2 1" spacing="0.05 0.05 0.05"
                      radius="0.01" mass="0.5" pos="10.0 0 0" rigid="true">
              <contact condim="3" selfcollide="none" margin="0.02"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=1,
    )
    mjw.kinematics(m, d)
    mjw.flex(m, d)

    ws = collision_flex._allocate_flex_workspace(m, d)
    ws.flex_num_groups.fill_(42)
    self.assertEqual(ws.flex_num_groups.numpy()[0], 42)

    collision_flex._flex_geom_collision(m, d, ws)

    self.assertEqual(ws.flex_num_groups.numpy()[0], 0)

    # Non-reducible flexes skip allocating FPS buffers altogether.
    _, _, m_nr, d_nr = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="cloth1" type="grid" dim="2" count="2 2 1" spacing="0.05 0.05 0.05"
                    radius="0.01" mass="0.5">
            <contact condim="3" selfcollide="none" margin="0.02"/>
          </flexcomp>
          <flexcomp name="cloth2" type="grid" dim="2" count="2 2 1" spacing="0.05 0.05 0.05"
                    radius="0.01" mass="0.5" pos="10.0 0 0">
            <contact condim="3" selfcollide="none" margin="0.02"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=1,
    )
    self.assertFalse(m_nr.has_reducible_flex)
    ws_nr = collision_flex._allocate_flex_workspace(m_nr, d_nr)
    self.assertIsNone(ws_nr.flex_num_groups)

  def test_dense_flex_contact_naconmax_zero(self):
    """Dense flex contact Jacobian handles naconmax=0 without zero-stride range errors."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="dense"/>
        <worldbody>
          <geom type="plane" size="2 2 0.1"/>
          <flexcomp name="cloth" type="grid" dim="2" count="2 2 1" spacing="0.05 0.05 0.05"
                    pos="0 0 0.2" radius="0.01" mass="0.5">
            <contact condim="3" selfcollide="none"/>
            <elasticity young="1e3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=1,
      nconmax=0,
    )
    self.assertEqual(d.naconmax, 0)
    # Move cloth into contact with the plane after put_data to exercise runtime clamping.
    qpos = d.qpos.numpy().copy()
    qpos[:, 2::3] -= 0.195
    d.qpos.assign(qpos)
    mjw.forward(m, d)
    self.assertEqual(d.nacon.numpy()[0], 0)

  def test_flex_collision_graph_capture_conditional(self):
    """Nested wp.capture_if with radix_sort_pairs replays accurately across hit and miss states."""
    if not wp.get_device().is_cuda:
      self.skipTest("CUDA graph capture requires a CUDA device")
    xml = """
    <mujoco>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <flexcomp name="cube" type="grid" dim="3" count="3 3 2" spacing="0.05 0.05 0.05"
                  pos="0 0 0.005" radius="0.01" mass="0.5">
          <contact condim="3" selfcollide="bvh"/>
          <elasticity young="1e3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=2, overrides={"opt.graph_conditional": True})
    qpos_hit = d.qpos.numpy().copy()
    qpos_miss = qpos_hit.copy()
    qpos_miss[:, 2::3] += 1.0

    # Eager warmup and reference contact count in colliding pose.
    mjw.forward(m, d)
    ref_nacon = int(d.nacon.numpy()[0])
    ref_qacc = d.qacc.numpy().copy()
    self.assertGreater(ref_nacon, 0)

    with wp.ScopedCapture() as capture:
      mjw.forward(m, d)

    # Replay colliding pose.
    d.qpos.assign(qpos_hit)
    d.qacc.fill_(wp.inf)
    wp.capture_launch(capture.graph)
    self.assertEqual(int(d.nacon.numpy()[0]), ref_nacon)
    np.testing.assert_allclose(d.qacc.numpy(), ref_qacc, atol=1e-5, rtol=1e-5)

    # Replay non-colliding pose to verify conditional skip leaves zero contacts.
    d.qpos.assign(qpos_miss)
    d.qacc.fill_(wp.inf)
    wp.capture_launch(capture.graph)
    self.assertEqual(int(d.nacon.numpy()[0]), 0)
    self.assertTrue(np.all(np.isfinite(d.qacc.numpy())))

  def test_runtime_geom_contype_flex_collision(self):
    """Enabling geom or flex contype/conaffinity after put_model activates flex contacts."""
    xml_template = """
    <mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.1" contype="{ct}" conaffinity="{ct}"/>
        <geom name="pad" type="box" size="0.06 0.06 0.01" pos="0.08 0 0.0" contype="{ct}" conaffinity="{ct}"/>
        <flexcomp name="cloth" type="grid" dim="2" count="3 3 1" spacing="0.05 0.05 0.05"
                  pos="0 0 0.005" radius="0.01" mass="0.5">
          <contact condim="3" selfcollide="none"/>
          <elasticity young="1e3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m_ref, d_ref = test_data.fixture(xml=xml_template.format(ct=1), nworld=1, nconmax=64, njmax=256)
    mjw.forward(m_ref, d_ref)
    ref_nacon = int(d_ref.nacon.numpy()[0])
    ref_geoms = set(int(g[0]) for g in d_ref.contact.geom.numpy()[:ref_nacon])
    self.assertEqual(ref_geoms, {0, 1})

    for init_ct in (0, 2):
      mjm, _, m, d = test_data.fixture(xml=xml_template.format(ct=init_ct), nworld=1, nconmax=64, njmax=256)
      mjw.forward(m, d)
      self.assertEqual(int(d.nacon.numpy()[0]), 0)

      # Enable collision bits and static dispatch flags at runtime without re-running put_model.
      m.geom_contype.assign(np.ones(mjm.ngeom, dtype=np.int32))
      m.geom_conaffinity.assign(np.ones(mjm.ngeom, dtype=np.int32))
      m.has_flex_geom_contact = True
      m.has_flex_elem_geom_contact = True
      d.qacc.fill_(wp.inf)
      mjw.forward(m, d)
      self.assertEqual(int(d.nacon.numpy()[0]), ref_nacon)
      got_geoms = set(int(g[0]) for g in d.contact.geom.numpy()[:ref_nacon])
      self.assertEqual(got_geoms, {0, 1})
      np.testing.assert_allclose(d.qacc.numpy(), d_ref.qacc.numpy(), atol=1e-5, rtol=1e-5)

    # Runtime flex_contype/conaffinity edit activates flex-flex collision via topology-only flag.
    ff_xml = """
    <mujoco>
      <worldbody>
        <flexcomp name="f0" type="grid" dim="2" count="2 2 1" spacing="0.05 0.05 0.05"
                  pos="0 0 0.0" radius="0.01" mass="0.3">
          <contact condim="3" selfcollide="none" contype="{ct}" conaffinity="{ct}"/>
          <elasticity young="1e3"/>
        </flexcomp>
        <flexcomp name="f1" type="grid" dim="2" count="2 2 1" spacing="0.05 0.05 0.05"
                  pos="0 0 0.012" radius="0.01" mass="0.3">
          <contact condim="3" selfcollide="none" contype="{ct}" conaffinity="{ct}"/>
          <elasticity young="1e3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m_ff_ref, d_ff_ref = test_data.fixture(xml=ff_xml.format(ct=1), nworld=1, nconmax=64, njmax=256)
    mjw.forward(m_ff_ref, d_ff_ref)
    ref_ff_nacon = int(d_ff_ref.nacon.numpy()[0])
    self.assertGreater(ref_ff_nacon, 0)

    _, _, m_ff, d_ff = test_data.fixture(xml=ff_xml.format(ct=0), nworld=1, nconmax=64, njmax=256)
    self.assertTrue(m_ff.has_flex_flex_collide)
    mjw.forward(m_ff, d_ff)
    self.assertEqual(int(d_ff.nacon.numpy()[0]), 0)
    m_ff.flex_contype.assign(np.ones(m_ff.nflex, dtype=np.int32))
    m_ff.flex_conaffinity.assign(np.ones(m_ff.nflex, dtype=np.int32))
    m_ff.has_flex_flex_contact = True
    d_ff.qacc.fill_(wp.inf)
    mjw.forward(m_ff, d_ff)
    self.assertEqual(int(d_ff.nacon.numpy()[0]), ref_ff_nacon)
    np.testing.assert_allclose(d_ff.qacc.numpy(), d_ff_ref.qacc.numpy(), atol=1e-5, rtol=1e-5)

  def test_fps_group_capacity_and_determinism(self):
    """Fused FPS caps >MJ_MAXCONPAIR candidates at the group-capacity bound deterministically."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="2 2 0.1"/>
          <flexcomp name="cube" type="grid" dim="3" count="8 8 2" spacing="0.04 0.04 0.04"
                    pos="0 0 0.004" radius="0.01" mass="1.0" dof="trilinear">
            <contact condim="3" selfcollide="none"/>
            <elasticity young="1e3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
      nconmax=70,
      njmax=1024,
      overrides={"opt.deterministic": int(types.DeterminismType.CONTACTS)},
    )
    # 8x8 bottom face produces 64 > MJ_MAXCONPAIR (50) candidates/world, hitting nmax_groups = 2.
    ws = collision_flex._allocate_flex_workspace(m, d)
    self.assertEqual(ws.flex_group_bounds.shape[0], 2)
    qpos = d.qpos.numpy().copy()
    qpos[1, 0::3] += 0.03
    qpos[1, 2::3] -= 0.001
    d.qpos.assign(qpos)

    mjw.forward(m, d)
    nacon1 = int(d.nacon.numpy()[0])
    pos1 = d.contact.pos.numpy()[:nacon1].copy()
    dist1 = d.contact.dist.numpy()[:nacon1].copy()
    elem1 = d.contact.elem.numpy()[:nacon1].copy()
    vert1 = d.contact.vert.numpy()[:nacon1].copy()
    worldid1 = d.contact.worldid.numpy()[:nacon1].copy()
    # Both worlds exceed MJ_MAXCONPAIR and must be capped to exactly MJ_MAXCONPAIR contacts each.
    self.assertEqual(nacon1, 2 * types.MJ_MAXCONPAIR)
    np.testing.assert_array_equal(np.bincount(worldid1, minlength=2), [types.MJ_MAXCONPAIR, types.MJ_MAXCONPAIR])
    self.assertFalse(np.allclose(pos1[worldid1 == 0], pos1[worldid1 == 1]))

    # Repeat forward and assert bit-exact contacts under DeterminismType.CONTACTS.
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    self.assertEqual(int(d.nacon.numpy()[0]), nacon1)
    np.testing.assert_array_equal(d.contact.pos.numpy()[:nacon1], pos1)
    np.testing.assert_array_equal(d.contact.dist.numpy()[:nacon1], dist1)
    np.testing.assert_array_equal(d.contact.elem.numpy()[:nacon1], elem1)
    np.testing.assert_array_equal(d.contact.vert.numpy()[:nacon1], vert1)

  def test_elliptic_condim6_interp_flex_sparse_vs_dense(self):
    """Elliptic condim=6 interpolated flex contacts match across sparse, dense, and MuJoCo C."""
    xml = """
    <mujoco>
      <option cone="elliptic" solver="Newton" timestep="0.005" tolerance="1e-10">
        <flag warmstart="disable"/>
      </option>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <flexcomp name="pad" type="grid" dim="3" count="2 2 2" spacing="0.05 0.05 0.05"
                  pos="0 0 0.005" radius="0.01" mass="0.5" dof="trilinear">
          <contact condim="6" friction="0.8 0.02 0.005" selfcollide="none"/>
          <elasticity young="1e3"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, _, m_sp, d_sp = test_data.fixture(
      xml=xml, nworld=2, qvel_noise=0.1, overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE}
    )
    _, _, m_dn, d_dn = test_data.fixture(
      xml=xml, nworld=2, qvel_noise=0.1, overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_DENSE}
    )
    qvel_np = d_sp.qvel.numpy().copy()
    qvel_np[1] *= 1.3
    d_sp.qvel.assign(qvel_np)
    d_dn.qpos.assign(d_sp.qpos.numpy())
    d_dn.qvel.assign(qvel_np)
    d_sp.qacc.fill_(wp.inf)
    d_dn.qacc.fill_(wp.inf)
    mjw.forward(m_sp, d_sp)
    mjw.forward(m_dn, d_dn)

    self.assertGreater(int(d_sp.nacon.numpy()[0]), 0)
    self.assertEqual(int(d_sp.nacon.numpy()[0]), int(d_dn.nacon.numpy()[0]))
    np.testing.assert_allclose(d_sp.qacc.numpy(), d_dn.qacc.numpy(), atol=1e-4, rtol=1e-4)
    for w in range(2):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = d_sp.qpos.numpy()[w]
      mjd_w.qvel[:] = qvel_np[w]
      mujoco.mj_forward(mjm, mjd_w)
      np.testing.assert_allclose(d_sp.qacc.numpy()[w], mjd_w.qacc, atol=1e-3, rtol=1e-2)
    self.assertFalse(np.allclose(d_sp.qacc.numpy()[0], d_sp.qacc.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_contact_3d_flex_interior_layer_culling(self, nworld):
    """Test that inactive interior 3D flex elements do not collide with geoms."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom size="0.015" pos="0.038 0.052 0.084"/>
          <flexcomp name="cube" type="grid" count="4 4 4" spacing="0.05 0.05 0.05"
                    radius="0.01" dim="3" mass="1">
            <contact selfcollide="none" activelayers="1"/>
            <elasticity young="1e3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, 2::3] += 1e-4
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * 5)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, 5)

      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts)
      for c in w_contacts:
        self.assertLess(mjm.flex_elemlayer[c["elem"][1]], mjm.flex_activelayers[0])
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))

  @parameterized.parameters(1, 2)
  def test_contact_3d_flex_sphere_capsule(self, nworld):
    """Test analytic sphere and capsule contacts with tetrahedra, including radius and margin."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom size="0.01" pos="0.03 0.03 0.015"/>
          </body>
          <body>
            <freejoint/>
            <geom size="0.004" pos="-0.004 -0.004 -0.004"/>
          </body>
          <body>
            <freejoint/>
            <geom type="capsule" size="0.005" fromto="0.35 -0.01 0.012 0.35 0.012 -0.01"/>
          </body>
          <flexcomp name="tet1" type="direct" dim="3" radius="0.001" mass="1"
                    point="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1" element="0 1 2 3">
            <contact selfcollide="none" margin="0.003"/>
          </flexcomp>
          <flexcomp name="tet2" type="direct" dim="3" radius="0.001" mass="1" pos="0.3 0 0"
                    point="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1" element="0 1 2 3">
            <contact selfcollide="none" margin="0.003"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, 2] -= 0.002
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.contact.dist, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    # sphere inside (face), sphere outside within margin (vertex), capsule across an edge
    self.assertEqual(d.nacon.numpy()[0], nworld * 3)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, 3)

      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts)
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))

  @parameterized.parameters(1, 2)
  def test_contact_3d_flex_box(self, nworld):
    """Test analytic box-tetrahedron contacts with radius, margin, and rotated edge/corner."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="box" size="0.02 0.02 0.02" pos="0.03 0.03 -0.015"/>
          </body>
          <body>
            <freejoint/>
            <geom type="box" size="0.01 0.01 0.01" pos="-0.012 -0.012 -0.012"/>
          </body>
          <body>
            <freejoint/>
            <geom type="box" size="0.015 0.015 0.015" pos="0.345 0.045 0.048" euler="25 35 15"/>
          </body>
          <flexcomp name="tet1" type="direct" dim="3" radius="0.002" mass="1"
                    point="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1" element="0 1 2 3">
            <contact selfcollide="none" margin="0.005"/>
          </flexcomp>
          <flexcomp name="tet2" type="direct" dim="3" radius="0.002" mass="1" pos="0.3 0 0"
                    point="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1" element="0 1 2 3">
            <contact selfcollide="none" margin="0.005"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, 2] -= 0.002
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.contact.dist, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * 3)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, 3)

      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      # TODO(team): remove once mujoco >= 4.1.1 is required (4.1.0 uses GJK for box-tet).
      if util_pkg.check_version("mujoco>=4.1.1"):
        self._assert_contact_parity(w_contacts, m_contacts)
      else:
        np.testing.assert_allclose([c["dist"] for c in w_contacts], [c["dist"] for c in m_contacts], atol=2e-5)
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))

  @absltest.skipIf(not _has_c_1d_elem_analytic(), "Requires MuJoCo C analytic 1D:2D/3D flex narrowphase")
  @parameterized.named_parameters(
    ("cap_1d_2d", "capsule", False, 2),
    ("cap_2d_1d", "capsule", True, 2),
    ("box_1d_2d", "box", False, 2),
    ("box_2d_1d", "box", True, 2),
    ("cap_1d_3d", "capsule", False, 3),
    ("cap_3d_1d", "capsule", True, 3),
    ("box_1d_3d", "box", False, 3),
    ("box_3d_1d", "box", True, 3),
  )
  def test_contact_1d_flex_elem_analytic(self, section, swap_order, other_dim):
    """Test analytic 1D rod (capsule/box) vs. 2D triangle and 3D tet contacts match MuJoCo C."""
    if section == "box":
      rod_xml = """
        <flexcomp name="rod" type="direct" dim="1" mass="0.1"
                  point="-0.025 0.015 0.020  0.035 0.020 0.015  0.095 0.025 0.024" element="0 1 1 2">
          <contact selfcollide="none" margin="0.004"/>
          <elasticity young="1e6" damping="0.01" section="box" sectionsize="0.006 0.012"/>
        </flexcomp>"""
    else:
      rod_xml = """
        <flexcomp name="rod" type="direct" dim="1" radius="0.008" mass="0.1"
                  point="0.01 0.02 0.011  0.06 0.02 0.011" element="0 1">
          <contact selfcollide="none" margin="0.004"/>
        </flexcomp>"""

    if other_dim == 2:
      other_xml = """
        <flexcomp name="cloth" type="grid" dim="2" count="2 2 1"
                  spacing="0.1 0.1 0.1" pos="0.04 0.04 0" radius="0.005" mass="1">
          <edge equality="true"/>
          <contact selfcollide="none" margin="0.004"/>
        </flexcomp>"""
    else:
      other_xml = """
        <flexcomp name="tet" type="direct" dim="3" radius="0.003" mass="1"
                  point="0.01 -0.01 -0.1  0.11 0.02 -0.1  -0.02 0.09 -0.1  0.03 0.03 0.0" element="0 1 2 3">
          <contact selfcollide="none" margin="0.004"/>
        </flexcomp>"""

    body_xml = (other_xml + rod_xml) if swap_order else (rod_xml + other_xml)
    # Intentionally omit all geoms (ngeom=0) to also verify _flex_rod_box populates ws.rod_box.
    xml = f"<mujoco><worldbody>{body_xml}</worldbody></mujoco>"
    nworld = 2
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld, nconmax=64)

    qpos = d.qpos.numpy().copy()
    # Perturb world 1 vertically so the two worlds exercise both separated and penetrating depths.
    rod_flexid = 1 if swap_order else 0
    v_adr = int(mjm.flex_vertadr[rod_flexid])
    v_num = int(mjm.flex_vertnum[rod_flexid])
    for v in range(v_adr, v_adr + v_num):
      b = int(mjm.flex_vertbodyid[v])
      j = int(mjm.body_jntadr[b])
      if j >= 0:
        qadr = int(mjm.jnt_qposadr[j])
        qpos[1, qadr + 2] -= 0.006
    d.qpos.assign(qpos)

    _reset_flex_contacts(d)
    d.contact.flex.fill_(-1)
    d.contact.includemargin.fill_(wp.inf)
    d.overflow.zero_()

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertTrue(np.all(d.overflow.numpy() == 0))
    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertGreater(mjd.ncon, 0)

      w_contacts = self._get_sorted_contacts(d, nacon, world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      if section == "box" and other_dim == 2:
        # On a shared interior triangle edge, dedup breaks exact-distance ties between the two
        # incident triangles (which have identical Jacobians along the edge) by 1 ULP under CUDA
        # FMA; compare all geometric fields and IDs sorted by (flex, pos, dist).
        geo_key = lambda c: (tuple(c["flex"]), tuple(np.round(c["pos"], 4)), round(float(c["dist"]), 4))
        w_contacts.sort(key=geo_key)
        m_contacts.sort(key=geo_key)
        self.assertEqual(len(w_contacts), len(m_contacts))
        for i, (wc, mc) in enumerate(zip(w_contacts, m_contacts)):
          np.testing.assert_allclose(wc["dist"], mc["dist"], atol=1e-5, err_msg=f"Contact {i} dist mismatch")
          np.testing.assert_allclose(
            wc["includemargin"], mc["includemargin"], atol=1e-5, err_msg=f"Contact {i} includemargin mismatch"
          )
          np.testing.assert_allclose(wc["pos"], mc["pos"], atol=1e-5, err_msg=f"Contact {i} pos mismatch")
          np.testing.assert_allclose(wc["frame"], mc["frame"], atol=1e-5, err_msg=f"Contact {i} frame mismatch")
          np.testing.assert_equal(wc["geom"], mc["geom"], err_msg=f"Contact {i} geom mismatch")
          np.testing.assert_equal(wc["flex"], mc["flex"], err_msg=f"Contact {i} flex mismatch")
          np.testing.assert_equal(wc["vert"], mc["vert"], err_msg=f"Contact {i} vert mismatch")
          for k in range(2):
            self.assertGreaterEqual(wc["elem"][k], 0)
            self.assertLess(wc["elem"][k], int(mjm.flex_elemnum[wc["flex"][k]]))
      else:
        self._assert_contact_parity(w_contacts, m_contacts)
      w_contacts_all.append(w_contacts)

    d0 = [c["dist"] for c in w_contacts_all[0]]
    d1 = [c["dist"] for c in w_contacts_all[1]]
    self.assertTrue(len(d0) != len(d1) or not np.allclose(d0, d1))

  @absltest.skipIf(not _has_c_1d_elem_analytic(), "Requires MuJoCo C analytic 1D:2D/3D flex narrowphase")
  @parameterized.parameters(False, True)
  def test_contact_1d_2d_skip_body2_neighbor(self, swap_order):
    """Test skip_body2 marks a body-filtered neighbor triangle inactive in C and MJWarp."""
    rod_xml = """
      <flex name="rod" dim="1" radius="0.008"
            body="r0 shared" vertex="0 0 0  0.05 0.08 0.011" element="0 1"/>"""
    cloth_xml = """
      <flex name="cloth" dim="2" radius="0.005"
            body="c0 c1 c2 shared" vertex="0 0 0  0 0 0  0 0 0  0.1 0.1 0"
            element="1 3 2  0 1 2"/>"""
    bodies = """
      <body name="shared" pos="0 0 0"><freejoint/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      </body>
      <body name="r0" pos="0.05 0.02 0.011"><freejoint/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      </body>
      <body name="c0" pos="0 0 0"><freejoint/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      </body>
      <body name="c1" pos="0.1 0 0"><freejoint/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      </body>
      <body name="c2" pos="0 0.1 0"><freejoint/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      </body>"""
    flex_xml = (cloth_xml + rod_xml) if swap_order else (rod_xml + cloth_xml)
    xml = f"<mujoco><worldbody>{bodies}</worldbody><deformable>{flex_xml}</deformable></mujoco>"
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=1, nconmax=32)
    _reset_flex_contacts(d)
    d.contact.flex.fill_(-1)
    d.contact.includemargin.fill_(wp.inf)
    d.overflow.zero_()
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)
    self.assertTrue(np.all(d.overflow.numpy() == 0))
    _run_c_flex_collision(mjm, mjd)
    self.assertGreaterEqual(mjd.ncon, 2)
    diag_contacts = [c for c in mjd.contact[: mjd.ncon] if abs(c.pos[0] - 0.05) < 1e-3 and abs(c.pos[1] - 0.05) < 1e-3]
    self.assertTrue(diag_contacts)
    w_contacts = self._get_sorted_contacts(d, int(d.nacon.numpy()[0]), world_idx=0, is_warp=True)
    m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
    self._assert_contact_parity(w_contacts, m_contacts)

  @parameterized.named_parameters(
    ("cap_1d_3d", "capsule", False),
    ("cap_3d_1d", "capsule", True),
    ("box_1d_3d", "box", False),
    ("box_3d_1d", "box", True),
  )
  def test_contact_1d_3d_flat_tetrahedron_fallback(self, section, swap_order):
    """Test 1D rod (capsule/box) vs. flat degenerate tetrahedron falls back to CCD cleanly."""
    if section == "box":
      rod_xml = """
        <flexcomp name="rod" type="direct" dim="1" mass="0.1"
                  point="0.01 0.02 -0.007  0.05 0.02 -0.020  0.12 0.02 -0.036" element="0 1 1 2">
          <contact selfcollide="none" margin="0.004"/>
          <elasticity young="1e6" damping="0.01" section="box" sectionsize="0.006 0.012"/>
        </flexcomp>"""
    else:
      rod_xml = """
        <flexcomp name="rod" type="direct" dim="1" radius="0.008" mass="0.1"
                  point="0.01 0.02 -0.008  0.05 0.02 -0.014" element="0 1">
          <contact selfcollide="none" margin="0.004"/>
        </flexcomp>"""
    tet_xml = """
      <flexcomp name="ft" type="direct" dim="3" radius="0.003" mass="1"
                point="0 0 0  0.1 0 0  0 0.1 0  0.03 0.03 0" element="0 1 2 3">
        <contact selfcollide="none" margin="0.004"/>
      </flexcomp>"""
    body_xml = (tet_xml + rod_xml) if swap_order else (rod_xml + tet_xml)
    mjm, mjd, m, d = test_data.fixture(xml=f"<mujoco><worldbody>{body_xml}</worldbody></mujoco>", nworld=1)

    _reset_flex_contacts(d)
    d.contact.flex.fill_(-1)
    d.contact.includemargin.fill_(wp.inf)
    d.overflow.zero_()
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertTrue(np.all(d.overflow.numpy() == 0))
    w_contacts = self._get_sorted_contacts(d, int(d.nacon.numpy()[0]), world_idx=0, is_warp=True)
    # Box half-thickness 0.012 puts elem 1 within the 0.008 combined margin too.
    expected_ncon = 2 if section == "box" else 1
    self.assertEqual(len(w_contacts), expected_ncon)
    # TODO(team): remove once mujoco >= 4.2.1 is required.
    if section != "box" or util_pkg.check_version("mujoco>=4.2.1"):
      _run_c_flex_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, expected_ncon)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      if section == "box":
        # Each box top edge is parallel to y in [0.014, 0.026], so 1-pt CCD pos[1] is non-unique.
        for i, (wc, mc) in enumerate(zip(w_contacts, m_contacts)):
          msg = f"Contact {i}"
          np.testing.assert_allclose(wc["dist"], mc["dist"], atol=1e-4, err_msg=msg)
          np.testing.assert_allclose(wc["includemargin"], mc["includemargin"], atol=1e-4, err_msg=msg)
          np.testing.assert_allclose(wc["pos"][[0, 2]], mc["pos"][[0, 2]], atol=1e-4, err_msg=msg)
          self.assertLessEqual(abs(float(wc["pos"][1]) - 0.02), 0.006 + 1e-4, msg=msg)
          np.testing.assert_allclose(wc["frame"], mc["frame"], atol=1e-3, err_msg=msg)
          for key in ("geom", "flex", "elem", "vert"):
            np.testing.assert_equal(wc[key], mc[key], err_msg=f"{msg} {key}")
      else:
        self._assert_contact_parity(w_contacts, m_contacts, atol=1e-4)

  @parameterized.parameters(1, 2)
  def test_rod_box_ccd_uses_oriented_box(self, nworld):
    """Box-section 1D flex rods collide as oriented boxes in CCD and dedup."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="bar"
                vertex="-0.02 -0.004 -0.004  0.02 -0.004 -0.004
                        -0.02  0.004 -0.004  0.02  0.004 -0.004
                        -0.02 -0.004  0.004  0.02 -0.004  0.004
                        -0.02  0.004  0.004  0.02  0.004  0.004"/>
          <mesh name="tiny"
                vertex="-0.004 -0.004 -0.004  0.004 -0.004 -0.004
                        -0.004  0.004 -0.004  0.004  0.004 -0.004
                        -0.004 -0.004  0.004  0.004 -0.004  0.004
                        -0.004  0.004  0.004  0.004  0.004  0.004"/>
        </asset>
        <worldbody>
          <geom name="cyl0" type="cylinder" size="0.004 0.02" pos="-0.05 0.015 0.006" euler="0 90 0"/>
          <geom name="ell0" type="ellipsoid" size="0.02 0.004 0.004" pos="0.05 0.015 0.006"/>
          <geom name="msh0" type="mesh" mesh="bar" pos="-0.05 -0.015 0.006"/>
          <geom name="cyl_m" type="cylinder" size="0.004 0.02" pos="0.05 -0.015 0.009" euler="0 90 0" margin="0.005"/>
          <geom name="ell_m" type="ellipsoid" size="0.02 0.004 0.004" pos="-0.05 0.015 -0.009" margin="0.005"/>
          <geom name="msh_m" type="mesh" mesh="bar" pos="0.05 0.015 -0.009" margin="0.005"/>
          <geom name="twist_ell" type="ellipsoid" size="0.004 0.004 0.004" pos="-0.05 0 0.023"/>
          <geom name="wide_ell" type="ellipsoid" size="0.004 0.004 0.004" pos="0.99 0.075 0.006"/>
          <geom name="wide_msh" type="mesh" mesh="tiny" pos="1.01 -0.075 0.006"/>
          <geom name="seam_ell" type="ellipsoid" size="0.004 0.004 0.004" pos="0 0.015 0.006"/>
          <geom name="bent_ell" type="ellipsoid" size="0.008 0.2 0.02" pos="2 0 -0.0355"/>
          <flexcomp name="ft_before" type="direct" dim="3" radius="0.003" mass="1"
                    point="2.92 0.012 0.005  2.98 0.012 0.005  2.95 0.030 0.005  2.95 0.018 0.005"
                    element="0 1 2 3">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="rod" type="grid" count="3 1 1" spacing="0.1 0.1 0.1" radius="0.003" dim="1" mass="100">
            <contact selfcollide="none"/>
            <elasticity young="1e7" shear="4e6" section="box" sectionsize="0.02 0.003"/>
          </flexcomp>
          <flexcomp name="wide_rod" type="grid" count="3 1 1" spacing="0.02 0.02 0.02" pos="1 0 0"
                    radius="0.003" dim="1" mass="100">
            <contact selfcollide="none"/>
            <elasticity young="1e7" shear="4e6" section="box" sectionsize="0.08 0.003"/>
          </flexcomp>
          <flexcomp name="seam_rod" type="grid" count="3 1 1" spacing="0.1 0.1 0.1" pos="2 0 0"
                    radius="0.003" dim="1" mass="100">
            <contact selfcollide="none"/>
            <elasticity young="1e7" shear="4e6" section="box" sectionsize="0.02 0.003"/>
          </flexcomp>
          <flexcomp name="rod_3d1d" type="grid" count="3 1 1" spacing="0.1 0.1 0.1" pos="3 0 0"
                    radius="0.003" dim="1" mass="100">
            <contact selfcollide="none"/>
            <elasticity young="1e7" shear="4e6" section="box" sectionsize="0.02 0.003"/>
          </flexcomp>
          <flexcomp name="rod_1d3d" type="grid" count="3 1 1" spacing="0.1 0.1 0.1" pos="4 0 0"
                    radius="0.003" dim="1" mass="100">
            <contact selfcollide="none"/>
            <elasticity young="1e7" shear="4e6" section="box" sectionsize="0.02 0.003"/>
          </flexcomp>
          <flexcomp name="ft_after" type="direct" dim="3" radius="0.003" mass="1"
                    point="3.92 0.012 0.005  3.98 0.012 0.005  3.95 0.030 0.005  3.95 0.018 0.005"
                    element="0 1 2 3">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=64,
    )

    def vert_qadr(flex_name, v):
      fid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, flex_name)
      bid = int(mjm.flex_vertbodyid[int(mjm.flex_vertadr[fid]) + v])
      return int(mjm.jnt_qposadr[int(mjm.body_jntadr[bid])])

    def run_warp(qp):
      d.qpos.assign(qp)
      _reset_flex_contacts(d)
      d.contact.flex.fill_(-1)
      d.contact.includemargin.fill_(wp.inf)
      d.overflow.zero_()
      mjw.kinematics(m, d)
      mjw.flex(m, d)
      mjw.collision(m, d)
      self.assertTrue(np.all(d.overflow.numpy() == 0))
      return self._get_sorted_contacts_per_world(d, nworld)

    qpos = d.qpos.numpy().copy()
    dz1 = 0.0005
    if nworld == 2:
      for rname in ("rod", "wide_rod", "seam_rod", "rod_3d1d", "rod_1d3d"):
        for v in range(3):
          qpos[1, vert_qadr(rname, v) + 2] += dz1

    wc_all = run_warp(qpos)
    geom_specs = {
      "cyl0": (-0.001, -1.0),
      "ell0": (-0.001, -1.0),
      "msh0": (-0.001, -1.0),
      "cyl_m": (0.002, -1.0),
      "ell_m": (0.002, 1.0),
      "msh_m": (0.002, 1.0),
      "wide_ell": (-0.001, -1.0),
      "wide_msh": (-0.001, -1.0),
      "seam_ell": (-0.001, -1.0),
    }
    gids = {k: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, k) for k in (*geom_specs, "twist_ell", "bent_ell")}
    f_ft_b = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "ft_before")
    f_r_b = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "rod_3d1d")
    f_r_a = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "rod_1d3d")
    f_ft_a = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "ft_after")

    dists_by_world = []
    for w in range(nworld):
      dz = dz1 if w == 1 else 0.0
      wc = wc_all[w]
      self.assertEqual(len(wc), 11, msg=f"w={w} {[(int(c['geom'][0]), tuple(c['flex']), tuple(c['elem'])) for c in wc]}")
      by_geom = {c["geom"][0]: c for c in wc if c["geom"][0] >= 0}
      self.assertEqual(len(by_geom), 9)
      for name, (d0, nz) in geom_specs.items():
        c = by_geom[gids[name]]
        np.testing.assert_allclose(c["dist"], d0 + nz * dz, atol=1e-4, err_msg=f"{name} w={w}")
        self.assertGreater(float(c["frame"][0][2]) * nz, 0.99, msg=f"{name} w={w}")
      by_flex = {tuple(c["flex"]): c for c in wc if c["geom"][0] < 0}
      self.assertEqual(set(by_flex), {(f_ft_b, f_r_b), (f_r_a, f_ft_a)})
      np.testing.assert_allclose(by_flex[(f_ft_b, f_r_b)]["dist"], -0.001 - dz, atol=1e-4)
      self.assertLess(float(by_flex[(f_ft_b, f_r_b)]["frame"][0][2]), -0.99)
      np.testing.assert_allclose(by_flex[(f_r_a, f_ft_a)]["dist"], -0.001 - dz, atol=1e-4)
      self.assertGreater(float(by_flex[(f_r_a, f_ft_a)]["frame"][0][2]), 0.99)

      # TODO(team): remove once mujoco >= 4.2.1 is required.
      if util_pkg.check_version("mujoco>=4.2.1"):
        _run_c_flex_collision(mjm, mjd, qpos[w])
        mc = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
        self.assertEqual(len(mc), 11)
        mc_geom = {c["geom"][0]: c for c in mc if c["geom"][0] >= 0}
        for name in geom_specs:
          gid = gids[name]
          np.testing.assert_allclose(by_geom[gid]["dist"], mc_geom[gid]["dist"], atol=1e-4, err_msg=name)
          if name == "seam_ell":
            # R=0.004 on the sharp x=0 edge has O(sqrt(ccd_tol / (R - d))) ~ 0.03 rad EPA tilt.
            self.assertGreater(float(np.dot(by_geom[gid]["frame"][0], mc_geom[gid]["frame"][0])), 0.99, msg=name)
          else:
            np.testing.assert_allclose(by_geom[gid]["frame"][0], mc_geom[gid]["frame"][0], atol=1e-3, err_msg=name)
        mc_flex = {tuple(c["flex"]): c for c in mc if c["geom"][0] < 0}
        for pair in ((f_ft_b, f_r_b), (f_r_a, f_ft_a)):
          np.testing.assert_allclose(by_flex[pair]["dist"], mc_flex[pair]["dist"], atol=1e-4)
          np.testing.assert_allclose(by_flex[pair]["frame"][0], mc_flex[pair]["frame"][0], atol=1e-3)
      dists_by_world.append([by_geom[gids[name]]["dist"] for name in geom_specs])

    if nworld == 2:
      self.assertFalse(np.allclose(dists_by_world[0], dists_by_world[1]))
    else:
      # Twist rod by pi/2 (wide axis y -> z) and counter-twist seam_rod (two seam corners at x=2).
      for jname, angle in (
        ("rod_twist_0", 0.5 * np.pi),
        ("rod_twist", 0.5 * np.pi),
        ("seam_rod_twist_0", 0.25 * np.pi),
        ("seam_rod_twist", -0.25 * np.pi),
      ):
        jid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, jname)
        self.assertGreaterEqual(jid, 0, msg=jname)
        qpos[0, int(mjm.jnt_qposadr[jid])] = angle

      wc = run_warp(qpos)[0]
      rod_gids = {gids[k] for k in ("cyl0", "ell0", "msh0", "cyl_m", "ell_m", "msh_m", "seam_ell")}
      self.assertEqual([c for c in wc if c["geom"][0] in rod_gids], [])
      tw = [c for c in wc if c["geom"][0] == gids["twist_ell"]]
      self.assertEqual(len(tw), 1)
      np.testing.assert_allclose(tw[0]["dist"], -0.001, atol=1e-4)
      self.assertLess(float(tw[0]["frame"][0][2]), -0.99)
      seam = [c for c in wc if c["geom"][0] == gids["bent_ell"]]
      self.assertEqual(len(seam), 2)
      self.assertEqual({int(c["elem"][1]) for c in seam}, {0, 1})
      for c in seam:
        self.assertLess(abs(float(c["pos"][0]) - 2.0), 2e-4)
      self.assertGreater(float(np.dot(seam[0]["frame"][0], seam[1]["frame"][0])), 0.99)
      self.assertGreater(abs(float(seam[0]["pos"][1] - seam[1]["pos"][1])), 0.02)
      # TODO(team): remove once mujoco >= 4.2.1 is required.
      if util_pkg.check_version("mujoco>=4.2.1"):
        _run_c_flex_collision(mjm, mjd, qpos[0])
        mc = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
        mc_seam = [c for c in mc if c["geom"][0] == gids["bent_ell"]]
        self.assertEqual(len(mc_seam), 2)
        self.assertEqual({int(c["elem"][1]) for c in mc_seam}, {0, 1})

  @parameterized.parameters(1, 2)
  def test_contact_2d_flex_triangle_triangle(self, nworld):
    """Test analytic 2D triangle-triangle contacts across VF, EE, coplanar, and fallback cases."""
    if not _has_c_tri_tri():
      self.skipTest("Installed mujoco wheel predates analytic 2D triangle-triangle narrowphase")

    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <!-- 1. Separated vertex-face with margin -->
          <flexcomp name="t1" type="direct" dim="2" radius="0.004" mass="1"
                    point="0 0 0  0.1 0 0  0 0.1 0" element="0 1 2">
            <contact selfcollide="none" margin="0.002"/>
          </flexcomp>
          <flexcomp name="t2" type="direct" dim="2" radius="0.005" mass="1"
                    point="0.03 0.03 0.006  0.03 0.08 0.05  0.08 0.03 0.05" element="0 1 2">
            <contact selfcollide="none" margin="0.002"/>
          </flexcomp>
          <!-- 2. True skew edge-edge crossing -->
          <flexcomp name="t3" type="direct" dim="2" radius="0.004" mass="1"
                    point="0.3 0 0  0.4 0 0  0.35 0 -0.08" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t4" type="direct" dim="2" radius="0.004" mass="1"
                    point="0.35 -0.05 0.003  0.35 0.05 0.003  0.35 0 0.08" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
          <!-- 3. Parallel edge over face -->
          <flexcomp name="t5" type="direct" dim="2" radius="0.004" mass="1"
                    point="0.6 0 0  0.7 0 0  0.65 0.1 0" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t6" type="direct" dim="2" radius="0.004" mass="1"
                    point="0.65 -0.05 0.003  0.65 0.05 0.003  0.65 0 0.08" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
          <!-- 4. Coplanar separated -->
          <flexcomp name="t7" type="direct" dim="2" radius="0.004" mass="1"
                    point="0.9 0 0  1.0 0 0  0.95 0.1 0" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t8" type="direct" dim="2" radius="0.004" mass="1"
                    point="1.003 -0.05 0  1.003 0.05 0  1.1 0 0" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
          <!-- 5. Miss outside margin (ncon == 0) -->
          <flexcomp name="t9" type="direct" dim="2" radius="0.004" mass="1"
                    point="1.3 0 0  1.4 0 0  1.3 0.1 0" element="0 1 2">
            <contact selfcollide="none" margin="0.001"/>
          </flexcomp>
          <flexcomp name="t10" type="direct" dim="2" radius="0.004" mass="1"
                    point="1.33 0.03 0.02  1.33 0.08 0.08  1.38 0.03 0.08" element="0 1 2">
            <contact selfcollide="none" margin="0.001"/>
          </flexcomp>
          <!-- 6. 2D flex self-collision (two disjoint overlapping triangles in one flex) -->
          <flexcomp name="self2d" type="direct" dim="2" radius="0.005" mass="1"
                    point="1.6 0 0  1.7 0 0  1.6 0.1 0
                           1.63 0.03 0.004  1.63 0.08 0.05  1.68 0.03 0.05"
                    element="0 1 2  3 4 5">
            <contact selfcollide="bvh"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      # Shift vertex 0 of t2 deeper in world 1.
      qpos[1, 11] -= 0.012
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.contact.dist, d.contact.pos, d.contact.frame, d.contact.includemargin):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert, d.contact.worldid):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, nworld * 5)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, 5)

      w_contacts = self._get_sorted_contacts(d, nacon, world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts)
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))

    # Degenerate (collinear) triangle falls back cleanly through _flex_narrowphase to CCD
    # (CCD itself has O(sqrt(tol/r)) normal error on rounded caps, so check dist/pos/normal).
    mjm_d, mjd_d, m_d, d_d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="deg1" type="direct" dim="2" radius="0.005" mass="1"
                    point="0 0 0  0.1 0 0.02  0.05 0 0.01" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="deg2" type="direct" dim="2" radius="0.005" mass="1"
                    point="-0.05 -0.05 -0.004  0.1 -0.05 -0.004  0.05 0.05 -0.004" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    d_d.nacon.fill_(-1)
    for arr in (d_d.contact.dist, d_d.contact.pos, d_d.contact.frame, d_d.contact.includemargin):
      arr.fill_(wp.inf)
    for arr in (d_d.contact.geom, d_d.contact.flex, d_d.contact.elem, d_d.contact.vert, d_d.contact.worldid):
      arr.fill_(-1)
    mjw.kinematics(m_d, d_d)
    mjw.flex(m_d, d_d)
    mjw.collision(m_d, d_d)
    nacon_d = int(d_d.nacon.numpy()[0])
    self.assertEqual(nacon_d, nworld)
    _run_c_flex_collision(mjm_d, mjd_d)
    self.assertEqual(mjd_d.ncon, 1)
    for w in range(nworld):
      wc = self._get_sorted_contacts(d_d, nacon_d, world_idx=w, is_warp=True)[0]
      mc = self._get_sorted_contacts(mjd_d, mjd_d.ncon, is_warp=False)[0]
      np.testing.assert_allclose(wc["dist"], mc["dist"], atol=1e-4)
      np.testing.assert_allclose(wc["pos"], mc["pos"], atol=1e-3)
      np.testing.assert_allclose(wc["frame"][0], mc["frame"][0], atol=1e-2)

  @parameterized.parameters(1, 2)
  def test_contact_3d_flex_flat_tetrahedron(self, nworld):
    """Test that sphere and capsule contacts with a nearly flat tetrahedron fall back to CCD."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom size="0.01" pos="0.03 0.03 0.012"/>
          </body>
          <body>
            <freejoint/>
            <geom type="capsule" size="0.005" fromto="0.33 0.02 0.008 0.33 0.05 0.011"/>
          </body>
          <flexcomp name="flat1" type="direct" dim="3" radius="0.005" mass="1"
                    point="0 0 0  0.1 0 0  0 0.1 0  0.03 0.03 1e-8" element="0 1 2 3">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="flat2" type="direct" dim="3" radius="0.005" mass="1" pos="0.3 0 0"
                    point="0 0 0  0.1 0 0  0 0.1 0  0.03 0.03 1e-8" element="0 1 2 3">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, 2] -= 0.001
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    for arr in (d.contact.dist, d.contact.pos, d.contact.frame):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * 2)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_flex(mjm, mjd)
      mujoco.mj_collision(mjm, mjd)
      self.assertEqual(mjd.ncon, 2)

      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts, atol=1e-4)
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))

  @parameterized.parameters(1, 2)
  def test_contact_multiflex_local_elem_id(self, nworld):
    """Test that contacts on flexes after the first store flex-local element IDs."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="box_mesh" vertex="-0.05 -0.05 -0.05  0.05 -0.05 -0.05  0.05 0.05 -0.05  -0.05 0.05 -0.05
                                        -0.05 -0.05 0.05   0.05 -0.05 0.05   0.05 0.05 0.05   -0.05 0.05 0.05"/>
        </asset>
        <worldbody>
          <geom size="0.02" pos="-0.066 -0.033 0.06"/>
          <geom size="0.02" pos="0.5 0 0.025"/>
          <geom type="mesh" mesh="box_mesh" pos="1.0 0 0.05"/>
          <flexcomp name="cloth0" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 1.0" dim="2" mass="1">
            <contact selfcollide="none"/>
            <edge equality="true"/>
          </flexcomp>
          <flexcomp name="cloth1" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.05" dim="2" mass="1">
            <contact selfcollide="none"/>
            <edge equality="true"/>
          </flexcomp>
          <flexcomp name="tet2" type="direct" dim="3" radius="0.01" mass="0.5"
                    point="0.5 0 -0.01  0.55 0 -0.06  0.5 0.05 -0.06  0.45 0 -0.06"
                    element="0 1 2 3">
            <contact selfcollide="none" margin="0.02"/>
            <elasticity young="1e3"/>
          </flexcomp>
          <flexcomp name="tet3" type="direct" dim="3" radius="0.01" mass="0.5"
                    point="1.0 0 -0.01  1.05 0 -0.06  1.0 0.05 -0.06  0.95 0 -0.06"
                    element="0 1 2 3">
            <contact selfcollide="none" margin="0.02"/>
            <elasticity young="1e3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy().copy()
    qvel = d.qvel.numpy().copy()
    qvel[0] = 0.01
    if nworld == 2:
      qpos[1, 2::3] += 1e-4
      qvel[1] = -0.01
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.pos, d.contact.frame, d.qfrc_constraint, d.qacc):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)

    mjw.forward(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * 3)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mjd.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjd)
      self.assertEqual(mjd.ncon, 3)

      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts, atol=2e-4)
      np.testing.assert_allclose(d.qfrc_constraint.numpy()[w], mjd.qfrc_constraint, atol=1e-3, rtol=1e-3)
      np.testing.assert_allclose(d.qacc.numpy()[w], mjd.qacc, atol=1e-2, rtol=1e-2)
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))
      self.assertFalse(np.allclose(d.qfrc_constraint.numpy()[0], d.qfrc_constraint.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_contact_1d_flex_capsule_elem(self, nworld):
    """Test that 1D flex segments collide as capsules against primitive, convex, and mesh geoms."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="prism" vertex="-0.05 -0.04 -0.02  0.05 -0.04 -0.02  0.05 0.04 -0.02  -0.05 0.04 -0.02
                                     -0.02 -0.04 0.02   0.02 -0.04 0.02   0.02 0.04 0.02   -0.02 0.04 0.02"/>
        </asset>
        <worldbody>
          <geom size="0.02" pos="-0.5 0 0.075"/>
          <geom type="capsule" size="0.015 0.04" pos="-0.3 0 0.08" euler="90 0 0"/>
          <geom type="box" size="0.02 0.03 0.02" pos="-0.1 0.005 0.075" euler="5 10 0"/>
          <geom type="cylinder" size="0.02 0.03" pos="0.1 0 0.075" euler="90 0 0"/>
          <geom type="ellipsoid" size="0.02 0.025 0.02" pos="0.3 0 0.075"/>
          <geom type="mesh" mesh="prism" pos="0.5 0 0.075" euler="5 0 0"/>
          <flexcomp name="cable" type="grid" dim="1" count="7 1 1" spacing="0.2 0.1 0.1"
                    pos="0 0 0.1" radius="0.01" mass="0.7">
            <contact selfcollide="none"/>
            <edge equality="true"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy().copy()
    qvel = d.qvel.numpy().copy()
    qvel[0] = 0.01
    if nworld == 2:
      qpos[1, 2::3] += 1e-4
      qvel[1] = -0.01
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    d.nacon.fill_(-1)
    for arr in (d.flexvert_xpos, d.contact.dist, d.contact.pos, d.contact.frame, d.qfrc_constraint, d.qacc):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert):
      arr.fill_(-1)

    mjw.forward(m, d)

    self.assertEqual(d.nacon.numpy()[0], nworld * 7)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mjd.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjd)
      self.assertEqual(mjd.ncon, 7)

      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts, atol=2e-3)
      np.testing.assert_allclose(d.qfrc_constraint.numpy()[w], mjd.qfrc_constraint, atol=2e-3, rtol=2e-3)
      np.testing.assert_allclose(d.qacc.numpy()[w], mjd.qacc, atol=2e-2, rtol=2e-2)
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))
      self.assertFalse(np.allclose(d.qfrc_constraint.numpy()[0], d.qfrc_constraint.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_contact_multiflex_elem_parity(self, nworld):
    """Test multi-flex geom collisions write local elem indices and match dynamics."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" ccd_tolerance="1e-8" gravity="0 0 0"/>
        <asset>
          <mesh name="box_mesh" vertex="-0.02 -0.02 -0.02  0.02 -0.02 -0.02  0.02 0.02 -0.02  -0.02 0.02 -0.02  -0.02 -0.02 0.02  0.02 -0.02 0.02  0.02 0.02 0.02  -0.02 0.02 0.02"/>
        </asset>
        <worldbody>
          <geom name="sph" size="0.02" pos="-0.035 -0.018 0.054"/>
          <geom name="ell" type="ellipsoid" size="0.025 0.02 0.015" pos="0.035 0.02 0.049"/>
          <geom name="msh" type="mesh" mesh="box_mesh" pos="0.05 -0.05 0.059"/>
          <flexcomp name="cloth0" count="3 3 1" spacing="0.05 0.05 0.05" pos="2.0 0 0.5" radius="0.005" mass="0.2">
            <contact selfcollide="none"/>
            <elasticity young="1e3" damping="0.01"/>
          </flexcomp>
          <flexcomp name="cloth1" count="3 3 1" spacing="0.05 0.05 0.05" pos="0 0 0.03" radius="0.005" mass="0.2">
            <contact selfcollide="none"/>
            <elasticity young="1e3" damping="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy()
    # Raise vertex (2, 0) of cloth1 (vertex index 6, dof offset (9 + 6) * 3 + 2)
    qpos[:, (9 + 6) * 3 + 2] += 0.005
    mjd.qpos[:] = qpos[0]
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos[1, mjm.nq // 2 + 2 :: 3] -= 0.0005
      mjd1.qpos[:] = qpos[1]
      mjds.append(mjd1)
    d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    d.contact.elem.fill_(-1)
    d.qfrc_passive.fill_(wp.inf)
    d.qacc.fill_(wp.inf)

    mjw.forward(m, d)
    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, sum(mjd_w.ncon for mjd_w in mjds))
    qfrc_passive = d.qfrc_passive.numpy()
    qacc = d.qacc.numpy()
    for w in range(nworld):
      w_contacts = self._get_sorted_contacts(d, nacon, world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjds[w], mjds[w].ncon, is_warp=False)
      self.assertGreater(len(w_contacts), 0)
      for wc in w_contacts:
        self.assertEqual(wc["flex"][1], 1)
        self.assertGreaterEqual(wc["elem"][1], 0)
        self.assertLess(wc["elem"][1], int(mjm.flex_elemnum[1]))
      self._assert_contact_parity(w_contacts, m_contacts, atol=1e-3)
      np.testing.assert_allclose(qfrc_passive[w], mjds[w].qfrc_passive, atol=2e-1, rtol=1e-2)
      np.testing.assert_allclose(qacc[w], mjds[w].qacc, atol=5e-2, rtol=1e-2)

    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))

  @parameterized.parameters(1, 2)
  def test_contact_flex_clears_stale_efc_address(self, nworld):
    """Flex contacts clear efc_address and reset stale flex/elem/vert on non-flex/unused slots."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <geom size="0.05" pos="0 0 -0.04"/>
          <geom size="0.01" pos="5 5 5" condim="6" contype="2" conaffinity="2"/>
          <body pos="5 5 5.015">
            <freejoint/>
            <geom size="0.01" contype="2" conaffinity="2"/>
          </body>
          <flexcomp name="cloth" count="3 3 1" spacing="0.05 0.05 0.05" radius="0.002" mass="0.1">
            <contact selfcollide="none"/>
            <edge equality="true"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 9::3] -= 0.002
      d.qpos.assign(qpos)

    # stale rows and stale flex/elem/vert indices from a previous step
    self.assertEqual(d.contact.efc_address.shape[1], 10)
    d.contact.efc_address.fill_(0)
    d.contact.flex.fill_(wp.vec2i(7, 7))
    d.contact.elem.fill_(wp.vec2i(7, 7))
    d.contact.vert.fill_(wp.vec2i(7, 7))
    d.nacon.fill_(-1)
    d.nefc.fill_(-1)
    mjw.forward(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, nworld)
    dim = d.contact.dim.numpy()[:nacon]
    efc_address = d.contact.efc_address.numpy()[:nacon]
    geom = d.contact.geom.numpy()[:nacon]
    flex_all = d.contact.flex.numpy()
    elem_all = d.contact.elem.numpy()
    vert_all = d.contact.vert.numpy()
    flex = flex_all[:nacon]
    elem = elem_all[:nacon]
    vert = vert_all[:nacon]
    n_nonflex = 0
    for i in range(nacon):
      if geom[i, 1] >= 0:
        n_nonflex += 1
        np.testing.assert_array_equal(flex[i], -1)
        np.testing.assert_array_equal(elem[i], -1)
        np.testing.assert_array_equal(vert[i], -1)
      else:
        self.assertGreaterEqual(flex[i].max(), 0)
        ndim = 1 if dim[i] == 1 else 2 * (dim[i] - 1)
        np.testing.assert_array_equal(efc_address[i, ndim:], -1)
    self.assertEqual(n_nonflex, nworld)
    np.testing.assert_array_equal(flex_all[nacon:], -1)
    np.testing.assert_array_equal(elem_all[nacon:], -1)
    np.testing.assert_array_equal(vert_all[nacon:], -1)

    # every flex contact row's Jacobian touches only its own element's vertices
    efc_id = d.efc.id.numpy()
    efc_type = d.efc.type.numpy()
    rowadr = d.efc.J_rowadr.numpy()
    rownnz = d.efc.J_rownnz.numpy()
    colind = d.efc.J_colind.numpy()[:, 0]
    jval = d.efc.J.numpy()[:, 0]
    nefc = d.nefc.numpy()
    worldid = d.contact.worldid.numpy()[:nacon]
    ea = mjm.flex_elemdataadr[0]
    for w in range(nworld):
      for r in range(nefc[w]):
        if efc_type[w, r] != mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL:
          continue
        i = efc_id[w, r]
        if flex[i].max() < 0:
          continue
        self.assertEqual(worldid[i], w)
        dofs = set()
        for v in mjm.flex_elem[ea + 3 * elem[i][1] : ea + 3 * elem[i][1] + 3]:
          b = mjm.flex_vertbodyid[v]
          dofs |= set(range(mjm.body_dofadr[b], mjm.body_dofadr[b] + mjm.body_dofnum[b]))
        sl = slice(rowadr[w, r], rowadr[w, r] + rownnz[w, r])
        nz = set(colind[w, sl][jval[w, sl] != 0.0].tolist())
        self.assertTrue(nz <= dofs, f"row {r} of contact {i} touches dofs outside its element")

  @parameterized.product(
    point=(
      "0.04 0.0 0.1005  0.06 0.0 0.106  0.05 0.02 0.106",
      "0.1005 0.0 0.05  0.106 0.02 0.05  0.106 0.0 0.07",
    ),
    nworld=(1, 2),
  )
  def test_contact_cylinder_cloth_parity(self, point, nworld):
    """Test contact parity for 2D cloth triangle colliding with a cylinder cap and side wall."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <geom type="cylinder" size="0.1 0.05" pos="0 0 0.05"/>
          <flexcomp name="cloth" type="direct" radius="0.002" mass="0.1" point="{point}" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1] -= 0.0005
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mjds.append(mjd1)

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.pos.fill_(wp.inf)
    d.contact.frame.fill_(wp.inf)

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    for w in range(nworld):
      mujoco.mj_kinematics(mjm, mjds[w])
      mujoco.mj_flex(mjm, mjds[w])
      mujoco.mj_collision(mjm, mjds[w])

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, sum(mjd_w.ncon for mjd_w in mjds))
    for w in range(nworld):
      w_contacts = self._get_sorted_contacts(d, nacon, world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjds[w], mjds[w].ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts, atol=1e-3)

    if nworld == 2:
      w0 = self._get_sorted_contacts(d, nacon, world_idx=0, is_warp=True)
      w1 = self._get_sorted_contacts(d, nacon, world_idx=1, is_warp=True)
      self.assertFalse(np.allclose(w0[0]["dist"], w1[0]["dist"]))

  @parameterized.parameters(1, 2)
  def test_contact_cylinder_ellipsoid_cloth_parity(self, nworld):
    """Test contact parity for cylinders and ellipsoids colliding with 2D flex triangles via CCD."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="cylinder" size="0.03 0.04" pos="-0.25 0.01 0.051" euler="18 -12 0"/>
          <geom type="cylinder" size="0.03 0.05" pos="0.0 0.0 0.026" euler="85 8 15"/>
          <geom type="cylinder" size="0.025 0.03" pos="0.25 -0.005 0.051" euler="12 15 0"/>
          <geom type="cylinder" size="0.06 0.03" pos="0.50 0.0 0.05" euler="6 -4 0"/>
          <geom type="ellipsoid" size="0.05 0.04 0.03" pos="0.76 0.0 0.035" euler="10 -8 5"/>
          <flexcomp name="cloth" type="direct" dim="2" radius="0.01" mass="1.5"
                    point="-0.30 -0.05 0  -0.20 -0.05 0  -0.25 0.06 0
                           -0.04 -0.01 0   0.04 -0.01 0   0.00 0.02 0
                            0.20 -0.05 0   0.30 -0.05 0   0.25 0.06 0
                            0.537007 0.012818 0.023710  0.56 -0.03 -0.02  0.52 0.05 -0.02
                            0.72 -0.03 0   0.80 -0.03 0   0.76 0.05 0"
                    element="0 1 2  3 4 5  6 7 8  9 10 11  12 13 14">
            <contact selfcollide="none" margin="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    ws = collision_flex._allocate_flex_workspace(m, d)
    self.assertEqual(ws.epa_vert.shape[0], min(d.naccdmax, collision_flex._flex_threads(d)))

    qpos = d.qpos.numpy().copy()
    qvel = d.qvel.numpy().copy()
    qvel[0] = np.linspace(0.01, 0.04, mjm.nv)
    if nworld == 2:
      qpos[1, 2::3] += 2e-4
      qvel[1] = -np.linspace(0.015, 0.045, mjm.nv)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    d.nacon.fill_(-1)
    d.overflow.fill_(0)
    for arr in (
      d.flexvert_xpos,
      d.contact.dist,
      d.contact.includemargin,
      d.contact.pos,
      d.contact.frame,
      d.qfrc_constraint,
      d.qacc,
    ):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert, d.contact.worldid):
      arr.fill_(-1)

    mjw.forward(m, d)

    np.testing.assert_equal(d.overflow.numpy(), 0)
    self.assertEqual(d.nacon.numpy()[0], nworld * 5)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mjd.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjd)
      self.assertEqual(mjd.ncon, 5)

      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      # normals on curved surfaces agree to about the square root of the CCD tolerance, which
      # changes the constraint forces and accelerations by up to about 0.5% of their largest entries
      self._assert_contact_parity(w_contacts, m_contacts, atol=1e-4, frame_atol=4e-3)
      np.testing.assert_allclose(d.qfrc_constraint.numpy()[w], mjd.qfrc_constraint, atol=3e-2, rtol=1e-2)
      np.testing.assert_allclose(d.qacc.numpy()[w], mjd.qacc, atol=2.5e-1, rtol=1e-2)
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))
      self.assertFalse(np.allclose(d.qfrc_constraint.numpy()[0], d.qfrc_constraint.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_flex_2d_cylinder_cap_and_side_normal(self, nworld):
    """Cylinder normal fix keeps cap normals and snaps only round-wall contacts."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="cap_cyl" type="cylinder" size="1.0 0.1"/>
          <geom name="side_cyl" type="cylinder" size="1.0 0.1" pos="3 0 0"/>
          <flexcomp name="cap_tri" type="direct" dim="2" radius="0.002" mass="1"
                    point="0.69 0.67 0.08  0.695 0.665 0.085  0.695 0.675 0.085"
                    element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="side_tri" type="direct" dim="2" radius="0.002" mass="1"
                    point="3.594 0.792 0  3.606 0.808 0.01  3.606 0.808 -0.01"
                    element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, 2:9:3] -= 0.003
      qpos[1, 9::3] -= 0.001
    d.qpos.assign(qpos)

    _reset_flex_contacts(d)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, nworld * 2)
    cap_gid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "cap_cyl")
    side_gid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "side_cyl")
    w_contacts_all = []
    for w in range(nworld):
      wc = self._get_sorted_contacts(d, nacon, world_idx=w, is_warp=True)
      self.assertEqual(len(wc), 2)
      by_geom = {c["geom"][0]: c for c in wc}
      cap_c = by_geom[cap_gid]
      cap_pos = cap_c["pos"]
      cap_r = float(np.hypot(cap_pos[0], cap_pos[1]))
      dst_flat = abs(0.1 - abs(float(cap_pos[2])))
      dst_round = abs(1.0 - cap_r)
      self.assertLess(abs(float(cap_pos[2])), 0.95 * 0.1)
      self.assertGreater(dst_flat, 0.25 * dst_round)
      self.assertLess(dst_flat, dst_round)
      np.testing.assert_allclose(cap_c["frame"][0], [0.0, 0.0, 1.0], atol=1e-4)

      side_c = by_geom[side_gid]
      side_dx = float(side_c["pos"][0]) - 3.0
      side_dy = float(side_c["pos"][1])
      side_r = float(np.hypot(side_dx, side_dy))
      self.assertGreaterEqual(abs(0.1 - abs(float(side_c["pos"][2]))), 4.0 * abs(1.0 - side_r))
      np.testing.assert_allclose(side_c["frame"][0], [side_dx / side_r, side_dy / side_r, 0.0], atol=1e-4)

      # TODO(team): remove once mujoco >= 4.2.1 is required.
      if util_pkg.check_version("mujoco>=4.2.1"):
        _run_c_flex_collision(mjm, mjd, qpos[w])
        mc = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
        self._assert_contact_parity(wc, mc, atol=1e-4, frame_atol=1e-3)
      w_contacts_all.append(wc)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))
    else:
      @wp.kernel(module="unique", enable_backward=False)
      def _cyl_axis_kernel(
        # In:
        pos_in: wp.array[wp.vec3],
        # Out:
        normal_out: wp.array[wp.vec3],
      ):
        i = wp.tid()
        # gsize=(1, 10): dst1=10 >= 4*dst2=4 and nrm is in-plane with positive dot at [1e-20, 0, 0],
        # so only the r < MJ_MINVAL guard preserves the input normal there.
        normal_out[i] = collision_flex._fix_cylinder_normal(
          wp.vec3(0.0),
          wp.identity(n=3, dtype=float),
          wp.vec3(1.0, 10.0, 0.0),
          pos_in[i],
          wp.vec3(0.6, 0.8, 0.0),
        )

      pts = wp.array([[0.0, 0.0, 0.0], [1e-20, 0.0, 0.0]], dtype=wp.vec3)
      out = wp.full(2, wp.vec3(wp.nan), dtype=wp.vec3)
      wp.launch(_cyl_axis_kernel, dim=2, inputs=[pts], outputs=[out])
      np.testing.assert_allclose(out.numpy(), [[0.6, 0.8, 0.0], [0.6, 0.8, 0.0]], atol=1e-6)

  @parameterized.parameters(1, 2)
  def test_flex_2d_cylinder_cap_rim_normal(self, nworld):
    """Cylinder normal fix keeps cap-rim and axis-crossing deep side normals."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="rim0" type="cylinder" size="0.06 0.04" pos="0 0 0.04" euler="0 0.01 0"/>
          <geom name="rim_m" type="cylinder" size="0.06 0.04" pos="2 0 0.04" euler="0 0.01 0" margin="0.01"/>
          <geom name="tilted" type="cylinder" size="0.09 0.025" pos="4 0 0" euler="6 -8 0"/>
          <geom name="deep" type="cylinder" size="0.02 0.5" pos="6 0 0"/>
          <flexcomp name="t_rim0" type="direct" dim="2" radius="0.005" mass="1"
                    point="-0.2 -0.2 0  0.2 -0.2 0  0 0.2 0" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t_rim_m" type="direct" dim="2" radius="0.005" mass="1"
                    point="1.8 -0.2 0  2.2 -0.2 0  2 0.2 0" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t_tilted" type="direct" dim="2" radius="0.004" mass="1"
                    point="3.75 -0.25 0.039  4.25 -0.25 0.039  4 0.25 0.039" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t_deep" type="direct" dim="2" radius="0.03" mass="1"
                    point="5.995 -0.2 -0.2  5.995 0.2 -0.2  5.995 0 0.2" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, 2:9:3] += 0.001
      qpos[1, 11:18:3] += 0.001
      qpos[1, 20:27:3] -= 0.001
      qpos[1, 27:36:3] += 0.002
    d.qpos.assign(qpos)

    _reset_flex_contacts(d)
    d.contact.flex.fill_(-1)
    d.contact.includemargin.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, nworld * 4)
    expected = {
      "rim0": [0.0, 0.0, -1.0],
      "rim_m": [0.0, 0.0, -1.0],
      "tilted": [0.0, 0.0, 1.0],
      "deep": [-1.0, 0.0, 0.0],
    }
    gids = {name: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name) for name in expected}
    geom_xpos = mjd.geom_xpos.copy()
    geom_xmat = mjd.geom_xmat.reshape(-1, 3, 3).copy()
    wc_all = self._get_sorted_contacts_per_world(d, nworld)
    dists_by_world = []
    for w in range(nworld):
      wc = wc_all[w]
      self.assertEqual(len(wc), 4)
      by_geom = {c["geom"][0]: c for c in wc}
      for name, want_nrm in expected.items():
        gid = gids[name]
        c = by_geom[gid]
        pos1 = geom_xmat[gid].T @ (c["pos"] - geom_xpos[gid])
        size = mjm.geom_size[gid]
        r = float(np.hypot(pos1[0], pos1[1]))
        dst_flat = abs(float(size[1]) - abs(float(pos1[2])))
        dst_round = abs(float(size[0]) - r)
        self.assertLess(abs(float(pos1[2])), 0.95 * float(size[1]), msg=f"{name} w={w}")
        self.assertGreaterEqual(dst_flat, 4.0 * dst_round, msg=f"{name} w={w}")
        self.assertLess(c["dist"], -0.004, msg=f"{name} w={w}")
        np.testing.assert_allclose(c["frame"][0], want_nrm, atol=1e-4, err_msg=f"{name} w={w}")
        if name == "deep":
          self.assertGreater(float(pos1[0]), 0.0)
          np.testing.assert_allclose(c["dist"], -0.045 if w == 0 else -0.047, atol=1e-4)

      # TODO(team): remove once mujoco >= 4.2.1 is required.
      if util_pkg.check_version("mujoco>=4.2.1"):
        _run_c_flex_collision(mjm, mjd, qpos[w])
        mc = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
        self.assertEqual(len(mc), 4)
        mc_by_geom = {c["geom"][0]: c for c in mc}
        for name, want_nrm in expected.items():
          wc_i = by_geom[gids[name]]
          mc_i = mc_by_geom[gids[name]]
          msg = f"{name} w={w}"
          np.testing.assert_allclose(wc_i["dist"], mc_i["dist"], atol=1e-4, err_msg=msg)
          np.testing.assert_allclose(wc_i["includemargin"], mc_i["includemargin"], atol=1e-4, err_msg=msg)
          np.testing.assert_allclose(wc_i["frame"], mc_i["frame"], atol=1e-3, err_msg=msg)
          # 1-pt CCD pos drifts tangentially as O(sqrt(R * ccd_tol)); deep is flat along z.
          np.testing.assert_allclose(np.dot(wc_i["pos"], want_nrm), np.dot(mc_i["pos"], want_nrm), atol=1e-4, err_msg=msg)
          pos_atol = {"tilted": 1e-3, "deep": 5e-4}.get(name, 2e-3)
          np.testing.assert_allclose(wc_i["pos"][:2], mc_i["pos"][:2], atol=pos_atol, err_msg=msg)
          if name == "deep":
            self.assertLessEqual(abs(float(wc_i["pos"][2])), 0.2, msg=msg)
          for key in ("geom", "flex", "elem", "vert"):
            np.testing.assert_equal(wc_i[key], mc_i[key], err_msg=f"{msg} {key}")
      dists_by_world.append([by_geom[gids[name]]["dist"] for name in expected])

    if nworld == 2:
      self.assertFalse(np.allclose(dists_by_world[0], dists_by_world[1]))
    else:

      @wp.kernel(module="unique", enable_backward=False)
      def _cyl_guard_kernel(
        # In:
        gpos_in: wp.array[wp.vec3],
        grot_in: wp.array[wp.mat33],
        pos_in: wp.array[wp.vec3],
        nrm_in: wp.array[wp.vec3],
        # Out:
        normal_out: wp.array[wp.vec3],
      ):
        i = wp.tid()
        normal_out[i] = collision_flex._fix_cylinder_normal(
          gpos_in[i], grot_in[i], wp.vec3(1.0, 1.0, 0.0), pos_in[i], nrm_in[i]
        )

      c50 = float(np.sqrt(0.75))
      c51 = float(np.sqrt(1.0 - 0.51 * 0.51))
      eye = np.eye(3, dtype=np.float32)
      rot = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
      gpos = [[0.0, 0.0, 0.0]] * 5 + [[1.0, -2.0, 3.0]] * 2
      grot = [eye] * 5 + [rot] * 2
      pts = [
        [0.6, 0.8, 0.0],
        [0.6, 0.8, 0.0],
        [0.6, 0.8, 0.0],
        [1.0, 0.0, 0.0],
        [0.6, 0.8, 0.0],
        [1.0, -1.4, 3.8],
        [1.0, -1.4, 3.8],
      ]
      nrms = [
        [c50, 0.0, 0.5],  # |nrm[2]| == 0.5 snaps
        [c51, 0.0, 0.51],  # |nrm[2]| > 0.5 skips
        [c51, 0.0, -0.51],  # negative axial tilt skips
        [0.0, 1.0, 0.0],  # dot == 0 skips
        [-0.6, -0.8, 0.0],  # dot < 0 skips
        [0.6, 0.8, 0.0],  # rotated: local nrm[2] = 0.6 skips
        [0.28, 0.96, 0.0],  # rotated: local nrm[2] = 0.28 snaps
      ]
      want = [
        [0.6, 0.8, 0.0],
        [c51, 0.0, 0.51],
        [c51, 0.0, -0.51],
        [0.0, 1.0, 0.0],
        [-0.6, -0.8, 0.0],
        [0.6, 0.8, 0.0],
        [0.0, 0.6, 0.8],
      ]
      out = wp.full(len(pts), wp.vec3(wp.nan), dtype=wp.vec3)
      wp.launch(
        _cyl_guard_kernel,
        dim=len(pts),
        inputs=[
          wp.array(gpos, dtype=wp.vec3),
          wp.array(grot, dtype=wp.mat33),
          wp.array(pts, dtype=wp.vec3),
          wp.array(nrms, dtype=wp.vec3),
        ],
        outputs=[out],
      )
      np.testing.assert_allclose(out.numpy(), want, atol=1e-6)

  def test_flex_2d_cylinder_flush_side_normal(self):
    """Flush 2D-flex cylinder wall contacts use the radial normal, not the centroid fallback."""
    # Pairs share the origin via disjoint contype/conaffinity masks to keep float32 precision
    # tight enough to hit the length_sq(diff) < 1e-12 witness-gap fallback; rot_zero is shifted by
    # exact dyadic coordinates to also exercise pos - gpos and non-symmetric grot.
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="pen_m5e7" type="cylinder" size="0.05 0.5"/>
          <geom name="margin_m1e7" type="cylinder" size="0.05 0.5" margin="0.001"
                contype="2" conaffinity="2"/>
          <geom name="margin_zero" type="cylinder" size="0.05 0.5" margin="0.001"
                contype="4" conaffinity="4"/>
          <geom name="margin_p5e7" type="cylinder" size="0.05 0.5" margin="0.001"
                contype="8" conaffinity="8"/>
          <geom name="gap_zero" type="cylinder" size="0.05 0.5" gap="0.001"
                contype="16" conaffinity="16"/>
          <geom name="vtx_p1e7" type="cylinder" size="0.05 0.5" margin="0.001"
                contype="32" conaffinity="32"/>
          <geom name="rot_zero" type="cylinder" size="0.05 0.5" pos="0.125 -0.25 0.0625"
                euler="0 90 0" margin="0.001" contype="64" conaffinity="64"/>
          <geom name="cap_zero" type="cylinder" size="0.05 0.5" margin="0.001"
                contype="128" conaffinity="128"/>
          <geom name="cap_rim" type="cylinder" size="0.05 0.5" contype="256" conaffinity="256"/>
          <flexcomp name="t_pen" type="direct" dim="2" radius="0.01" mass="1"
                    point="0.0599995 -0.05 0.25  0.0599995 0.05 0.25  0.0599995 0 0.4"
                    element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t_mm1" type="direct" dim="2" radius="0.01" mass="1"
                    point="0.0599999 -0.05 0.25  0.0599999 0.05 0.25  0.0599999 0 0.4"
                    element="0 1 2">
            <contact contype="2" conaffinity="2" selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t_m0" type="direct" dim="2" radius="0.01" mass="1"
                    point="0.06 -0.05 0.25  0.06 0.05 0.25  0.06 0 0.4" element="0 1 2">
            <contact contype="4" conaffinity="4" selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t_mp5" type="direct" dim="2" radius="0.01" mass="1"
                    point="0.0600005 -0.05 0.25  0.0600005 0.05 0.25  0.0600005 0 0.4"
                    element="0 1 2">
            <contact contype="8" conaffinity="8" selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t_g0" type="direct" dim="2" radius="0.01" mass="1"
                    point="0.06 -0.05 0.25  0.06 0.05 0.25  0.06 0 0.4" element="0 1 2">
            <contact contype="16" conaffinity="16" selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t_vtx" type="direct" dim="2" radius="0.01" mass="1"
                    point="0.0600001 0 0.3  0.1100001 -0.05 0.3  0.1100001 0.05 0.3"
                    element="0 1 2">
            <contact contype="32" conaffinity="32" selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t_rot" type="direct" dim="2" radius="0.01" mass="1"
                    point="0.375 -0.3 0.0025  0.375 -0.2 0.0025  0.525 -0.25 0.0025"
                    element="0 1 2">
            <contact contype="64" conaffinity="64" selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t_cap0" type="direct" dim="2" radius="0.01" mass="1"
                    point="-0.02 -0.02 0.51  0.02 -0.02 0.51  0 0.04 0.51" element="0 1 2">
            <contact contype="128" conaffinity="128" selfcollide="none"/>
          </flexcomp>
          <flexcomp name="t_capr" type="direct" dim="2" radius="0.01" mass="1"
                    point="0.02 -0.02 0.50999  0.06 -0.02 0.50999  0.04 0.04 0.50999"
                    element="0 1 2">
            <contact contype="256" conaffinity="256" selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )
    _reset_flex_contacts(d)
    d.contact.flex.fill_(-1)
    d.contact.includemargin.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    wc = self._get_sorted_contacts_per_world(d, 1)[0]
    self.assertLen(wc, 9)
    by_geom = {c["geom"][0]: c for c in wc}
    geom_xpos = mjd.geom_xpos.copy()
    geom_xmat = mjd.geom_xmat.reshape(-1, 3, 3).copy()

    side_cases = {
      "pen_m5e7": [1.0, 0.0, 0.0],
      "margin_m1e7": [1.0, 0.0, 0.0],
      "margin_zero": [1.0, 0.0, 0.0],
      "margin_p5e7": [1.0, 0.0, 0.0],
      "gap_zero": [1.0, 0.0, 0.0],
      "vtx_p1e7": [1.0, 0.0, 0.0],
      "rot_zero": [0.0, 0.0, -1.0],
    }
    cap_cases = ("cap_zero", "cap_rim")
    gids = {name: mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name) for name in (*side_cases, *cap_cases)}

    for name, want_nrm in side_cases.items():
      with self.subTest(case=name):
        gid = gids[name]
        c = by_geom[gid]
        self.assertLess(abs(float(c["dist"])), 1e-6)
        if name == "pen_m5e7":
          self.assertLess(float(c["dist"]), 0.0)
        elif name in ("margin_p5e7", "vtx_p1e7"):
          self.assertGreater(float(c["dist"]), 0.0)
        rot = geom_xmat[gid]
        pos1 = rot.T @ (c["pos"] - geom_xpos[gid])
        r = float(np.hypot(pos1[0], pos1[1]))
        radial = rot @ np.array([pos1[0] / r, pos1[1] / r, 0.0])
        np.testing.assert_allclose(c["frame"][0], radial, atol=1e-5)
        # 1-pt CCD witness drifts tangentially by O(sqrt(ccd_tol / R)) (~1e-3 rad).
        np.testing.assert_allclose(c["frame"][0], want_nrm, atol=2e-3)

    for name in cap_cases:
      with self.subTest(case=name):
        gid = gids[name]
        c = by_geom[gid]
        self.assertGreater(abs(float(c["pos"][2])), 0.95 * 0.5)
        if name == "cap_zero":
          self.assertLess(abs(float(c["dist"])), 1e-6)
        np.testing.assert_allclose(c["frame"][0], [0.0, 0.0, 1.0], atol=2e-4)

    # TODO(team): remove once mujoco >= 4.2.1 is required.
    if util_pkg.check_version("mujoco>=4.2.1"):
      _run_c_flex_collision(mjm, mjd)
      mc = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self.assertLen(mc, 9)
      mc_by_geom = {c["geom"][0]: c for c in mc}
      for name, gid in gids.items():
        with self.subTest(case=f"c_parity_{name}"):
          np.testing.assert_allclose(by_geom[gid]["dist"], mc_by_geom[gid]["dist"], atol=1e-5)
          np.testing.assert_allclose(by_geom[gid]["includemargin"], mc_by_geom[gid]["includemargin"], atol=1e-6)
          np.testing.assert_allclose(by_geom[gid]["frame"][0], mc_by_geom[gid]["frame"][0], atol=2e-3)

    # Sub-micron deep side contact (|dist| < 1e-6 but > 0.05 * R) whose midpoint crosses the axis
    # (+X) while the triangle centroid stays at -X must not snap to the +X radial normal.
    mjm_s, mjd_s, m_s, d_s = test_data.fixture(
      xml="""
      <mujoco>
        <option ccd_tolerance="1e-10"/>
        <worldbody>
          <geom type="cylinder" size="2e-7 5e-6"/>
          <flexcomp name="t" type="direct" dim="2" radius="3e-7" mass="1"
                    point="-5e-8 -2e-6 -2e-6  -5e-8 2e-6 -2e-6  -5e-8 0 4e-6" element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )
    _reset_flex_contacts(d_s)
    mjw.kinematics(m_s, d_s)
    mjw.flex(m_s, d_s)
    mjw.collision(m_s, d_s)
    with self.subTest(case="submicron_deep"):
      wc_s = self._get_sorted_contacts_per_world(d_s, 1)[0]
      self.assertLen(wc_s, 1)
      cs = wc_s[0]
      self.assertLess(abs(float(cs["dist"])), 1e-6)
      self.assertGreater(float(cs["pos"][0]), 0.0)
      np.testing.assert_allclose(cs["frame"][0], [-1.0, 0.0, 0.0], atol=1e-5)
      # TODO(team): remove once mujoco >= 4.2.1 is required.
      if util_pkg.check_version("mujoco>=4.2.1"):
        _run_c_flex_collision(mjm_s, mjd_s)
        self.assertEqual(mjd_s.ncon, 1)
        np.testing.assert_allclose(cs["frame"][0], mjd_s.contact.frame[0, :3], atol=1e-5)

  @parameterized.parameters(1, 2)
  def test_flex_2d_ellipsoid_outside_scale_invariance(self, nworld):
    """Outside ellipsoid normal solver stays scale-invariant for small ellipsoids."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option ccd_tolerance="1e-10"/>
        <worldbody>
          <geom type="ellipsoid" size="1e-4 3e-5 3e-5" margin="5e-5"/>
          <flexcomp name="fl" type="direct" dim="2" radius="5e-6" mass="1"
                    point="8e-5 5e-5 0  8.5e-5 5.5e-5 -2e-6  8.5e-5 5.5e-5 2e-6"
                    element="0 1 2">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, 1::3] += 2e-6
    d.qpos.assign(qpos)

    _reset_flex_contacts(d)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, nworld)
    size = np.array([1e-4, 3e-5, 3e-5], dtype=np.float64)
    w_contacts_all = []
    for w in range(nworld):
      wc = self._get_sorted_contacts(d, nacon, world_idx=w, is_warp=True)
      self.assertEqual(len(wc), 1)
      pos = wc[0]["pos"].astype(np.float64)
      nrm = wc[0]["frame"][0].astype(np.float64)
      self.assertGreater(float(np.sum((pos / size) ** 2)), 1.0)
      sn = float(np.sqrt(np.sum((size * nrm) ** 2)))
      q = (size**2) * nrm / sn
      diff = pos - q
      self.assertGreater(float(np.dot(diff, nrm)), 0.0)
      sin_err = float(np.linalg.norm(np.cross(diff, nrm)) / np.linalg.norm(diff))
      self.assertLess(sin_err, 1e-4)

      # TODO(team): remove once mujoco >= 4.2.1 is required.
      if util_pkg.check_version("mujoco>=4.2.1"):
        _run_c_flex_collision(mjm, mjd, qpos[w])
        mc = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
        self._assert_contact_parity(wc, mc, atol=1e-7, frame_atol=1e-3)
      w_contacts_all.append(wc)

    if nworld == 2:
      self.assertFalse(np.allclose(w_contacts_all[0][0]["dist"], w_contacts_all[1][0]["dist"]))

  def test_fix_ellipsoid_normal_inside_and_anisotropic(self):
    """_fix_ellipsoid_normal handles inside large-scale (1e8) and 1000:1 anisotropic ellipsoids."""

    @wp.kernel(module="unique", enable_backward=False)
    def _ell_kernel(
      # In:
      size_in: wp.array[wp.vec3],
      pos_in: wp.array[wp.vec3],
      nrm_in: wp.array[wp.vec3],
      # Out:
      normal_out: wp.array[wp.vec3],
    ):
      i = wp.tid()
      normal_out[i] = collision_flex._fix_ellipsoid_normal(
        wp.vec3(0.0), wp.identity(n=3, dtype=float), size_in[i], pos_in[i], nrm_in[i]
      )

    sizes = np.array(
      [[1.0, 0.4, 0.3], [1e8, 0.4e8, 0.3e8], [1.0, 0.001, 0.001]],
      dtype=np.float32,
    )
    poss = np.array(
      [[0.6, 0.2, 0.1], [0.6e8, 0.2e8, 0.1e8], [0.99, 0.002, 0.0]],
      dtype=np.float32,
    )
    init_n = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    out = wp.full(3, wp.vec3(wp.nan), dtype=wp.vec3)
    wp.launch(
      _ell_kernel,
      dim=3,
      inputs=[wp.array(sizes, dtype=wp.vec3), wp.array(poss, dtype=wp.vec3), wp.array(init_n, dtype=wp.vec3)],
      outputs=[out],
    )
    res = out.numpy().astype(np.float64)
    self.assertTrue(np.all(np.isfinite(res)))
    # Inside path (dst1 <= 1.0) is scale-invariant between S=1 and S=1e8 and matches KKT.
    np.testing.assert_allclose(res[1], res[0], atol=1e-5)
    for idx, outside, tol in ((0, False, 1e-4), (1, False, 1e-4), (2, True, 1e-3)):
      sz = sizes[idx].astype(np.float64)
      pos = poss[idx].astype(np.float64)
      nrm = res[idx]
      if outside:
        self.assertGreater(float(np.sum((pos / sz) ** 2)), 1.0)
      else:
        self.assertLessEqual(float(np.sum((pos / sz) ** 2)), 1.0)
      q = (sz**2) * nrm / float(np.sqrt(np.sum((sz * nrm) ** 2)))
      diff = pos - q
      self.assertGreater(float(np.dot(diff, nrm)) * (1.0 if outside else -1.0), 0.0)
      self.assertLess(float(np.linalg.norm(np.cross(diff, nrm)) / np.linalg.norm(diff)), tol)

  @parameterized.parameters(1, 2)
  def test_contact_mesh_cloth_and_tet_parity(self, nworld):
    """Test contact parity for off-center meshes colliding with 2D and 3D flexes."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="box" vertex="0.20 -0.04 -0.04  0.28 -0.04 -0.04  0.28 0.04 -0.04  0.20 0.04 -0.04
                                   0.20 -0.04  0.04  0.28 -0.04  0.04  0.28 0.04  0.04  0.20 0.04  0.04"/>
          <mesh name="house" vertex="0.20 -0.04 -0.04  0.28 -0.04 -0.04  0.28 0.04 -0.04  0.20 0.04 -0.04
                                     0.20 -0.04  0.04  0.28 -0.04  0.04  0.28 0.04  0.04  0.20 0.04  0.04
                                     0.22  0.00  0.05  0.26  0.00  0.05"/>
        </asset>
        <worldbody>
          <body pos="-0.30 0 0.072" euler="25 -20 10">
            <geom type="mesh" mesh="box" pos="-0.24 0 0"/>
          </body>
          <body pos="0.0 0 0.046" euler="4 -3 0">
            <geom type="mesh" mesh="house" pos="-0.24 0 0"/>
          </body>
          <body pos="0.30 0 0.068" euler="5 4 0">
            <geom type="mesh" mesh="house" pos="-0.24 0 0"/>
          </body>
          <flexcomp name="cloth" type="direct" dim="2" radius="0.02" mass="0.9"
                    point="-0.36 -0.06 0  -0.31 -0.06 0  -0.34 -0.03 0
                           -0.001853 -0.017748 -0.015570  0.032293 -0.047200 -0.096138  -0.027625 -0.046981 -0.099271
                            0.008133  0.026108 -0.011979  0.042279  0.066486 -0.087664  -0.017639  0.066705 -0.090797"
                    element="0 1 2  3 4 5  6 7 8">
            <contact selfcollide="none" margin="0.01"/>
          </flexcomp>
          <flexcomp name="tet" type="direct" dim="3" radius="0.01" mass="0.5"
                    point="0.30 0.018 0.026  0.34 0.00 -0.05  0.30 0.04 -0.05  0.26 0.00 -0.05"
                    element="0 1 2 3">
            <contact selfcollide="none" margin="0.015"/>
            <elasticity young="1e3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    qpos = d.qpos.numpy().copy()
    qvel = d.qvel.numpy().copy()
    qvel[0] = np.linspace(0.01, 0.04, mjm.nv)
    if nworld == 2:
      qpos[1, 2::3] += 2e-4
      qvel[1] = -np.linspace(0.015, 0.045, mjm.nv)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    d.nacon.fill_(-1)
    d.overflow.fill_(0)
    for arr in (
      d.flexvert_xpos,
      d.contact.dist,
      d.contact.includemargin,
      d.contact.pos,
      d.contact.frame,
      d.qfrc_constraint,
      d.qacc,
    ):
      arr.fill_(wp.inf)
    for arr in (d.contact.geom, d.contact.flex, d.contact.elem, d.contact.vert, d.contact.worldid):
      arr.fill_(-1)

    mjw.forward(m, d)

    np.testing.assert_equal(d.overflow.numpy(), 0)
    self.assertEqual(d.nacon.numpy()[0], nworld * 4)

    w_contacts_all = []
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mjd.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjd)
      self.assertEqual(mjd.ncon, 4)

      w_contacts = self._get_sorted_contacts(d, d.nacon.numpy()[0], world_idx=w, is_warp=True)
      m_contacts = self._get_sorted_contacts(mjd, mjd.ncon, is_warp=False)
      self._assert_contact_parity(w_contacts, m_contacts, atol=5e-5, frame_atol=1e-5)
      np.testing.assert_allclose(d.qfrc_constraint.numpy()[w], mjd.qfrc_constraint, atol=1e-3, rtol=1e-3)
      np.testing.assert_allclose(d.qacc.numpy()[w], mjd.qacc, atol=1e-2, rtol=1e-3)
      w_contacts_all.append(w_contacts)

    if nworld == 2:
      self.assertFalse(np.allclose([c["dist"] for c in w_contacts_all[0]], [c["dist"] for c in w_contacts_all[1]]))
      self.assertFalse(np.allclose(d.qfrc_constraint.numpy()[0], d.qfrc_constraint.numpy()[1]))


class FlexContactConstraintTest(parameterized.TestCase):
  """Tests for flex contact constraint generation (efc matrices) parity."""

  @parameterized.product(
    xml=(
      """
          <mujoco>
            <option solver="CG" tolerance="1e-6" timestep=".001"/>
            <worldbody>
              <!-- Sphere positioned to press into the cloth -->
              <body pos="0 0 0.05">
                <freejoint/>
                <geom type="sphere" size=".1" mass="1"/>
              </body>
              <!-- Cloth (dim=2 flex) -->
              <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".3 .3 .1" pos="-.3 -.3 0"
                        radius=".02" dim="2" mass=".5">
                <contact condim="3" selfcollide="none"/>
              </flexcomp>
            </worldbody>
          </mujoco>
          """,
      """
          <mujoco>
            <option solver="CG" tolerance="1e-6" timestep=".001"/>
            <worldbody>
              <!-- Box positioned to press into the soft body -->
              <body pos="0 0 0.1">
                <freejoint/>
                <geom type="box" size=".05 .05 .05" mass="1"/>
              </body>
              <!-- Soft body (dim=3 flex) -->
              <flexcomp name="softbody" type="grid" count="2 2 2" spacing=".15 .15 .15" pos="-.075 -.075 0"
                        radius=".01" dim="3" mass=".5">
                <contact condim="3" selfcollide="none"/>
              </flexcomp>
            </worldbody>
          </mujoco>
          """,
    ),
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    nworld=[1, 2],
  )
  def test_flex_barycentric_jacobian(self, xml, cone, jacobian, nworld):
    """Test barycentric contact Jacobian calculation for flex."""
    mjm, mjd, m, d = test_data.fixture(xml=xml, overrides={"opt.cone": cone, "opt.jacobian": jacobian}, nworld=nworld)

    mjw.kinematics(m, d)
    mjw.make_constraint(m, d)

    self.assertGreater(mjd.nefc, 0, "Expected active contacts")
    for w in range(nworld):
      self.assertEqual(d.nefc.numpy()[w], mjd.nefc, "nefc mismatch")

    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, f"efc_flex_dim{m.flex_dim.numpy()[0]}", m.nv, nworld)

  @parameterized.parameters(True, False)
  def test_efc_address_stale(self, overflow):
    """Flex contacts without constraint rows have efc_address -1, not stale values."""
    _, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <geom type="plane" size="1 1 .01"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".1 .1 .1" pos="0 0 1" radius=".01" dim="2"
                    mass=".5">
            <contact condim="3" selfcollide="none" margin=".02" gap=".01"/>
            <edge equality="false"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      njmax_nnz=40 if overflow else None,
    )

    # tilt the cloth onto the plane: the lower vertices are active, the upper ones in the gap zone
    qpos = mjd.qpos.reshape(-1, 3).copy()
    qpos[:, 2] = np.linspace(-0.995, -0.965, len(qpos))
    d.qpos.assign(qpos.reshape(1, -1))

    d.contact.efc_address.fill_(0)
    mjw.fwd_kinematics(m, d)
    mjw.collision(m, d)

    nacon = d.nacon.numpy()[0]
    active = d.contact.dist.numpy()[:nacon] < d.contact.includemargin.numpy()[:nacon]
    self.assertTrue(np.any(active) and not np.all(active))
    np.testing.assert_array_equal(d.contact.efc_address.numpy()[:nacon][~active], -1)

    # stale addresses on active contacts are reset by make_constraint
    efc_address = d.contact.efc_address.numpy()
    efc_address[:nacon][active] = 0
    d.contact.efc_address.assign(efc_address)
    mjw.make_constraint(m, d)

    # pyramidal condim 3: 4 rows per contact
    efc_address = d.contact.efc_address.numpy()[:nacon, :4]
    efc_id = d.efc.id.numpy()[0]
    dropped = efc_address[:, 0] < 0
    self.assertEqual(np.any(dropped[active]), overflow)
    np.testing.assert_array_equal(efc_address[active & dropped], -1)
    for conid in np.flatnonzero(active & ~dropped):
      np.testing.assert_array_equal(efc_id[efc_address[conid]], conid)

  @parameterized.parameters(1, 2)
  def test_flex_3d_simplex_collision(self, nworld):
    """Test 3D simplex flex collision and constraint generation."""
    xml = """
    <mujoco>
      <option solver="CG" tolerance="1e-6" timestep=".001"/>
      <worldbody>
        <!-- Sphere positioned to press into the soft body shifted -->
        <body pos="-0.055 -0.075 0.1">
          <freejoint/>
          <geom type="sphere" size=".05" mass="1"/>
        </body>
        <!-- Soft body (dim=3 flex, simplex by default) -->
        <flexcomp name="softbody" type="grid" count="2 2 2" spacing=".15 .15 .15" pos="-.075 -.075 0"
                  radius=".01" dim="3" mass=".5">
          <contact condim="3" selfcollide="none" solimp="0.9 0.95 0.1"/>
          <elasticity young="1e4" poisson="0.2" damping="0.002"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)

    mjw.kinematics(m, d)
    mjw.collision(m, d)
    mjw.make_constraint(m, d)

    self.assertGreater(mjd.nefc, 0, "Expected active contacts")
    for w in range(nworld):
      self.assertEqual(d.nefc.numpy()[w], mjd.nefc, "nefc mismatch")

    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc_flex_3d_simplex", m.nv, nworld, tol=1e-3)

  @parameterized.parameters(1, 2)
  def test_mesh_flex_3d_collision(self, nworld):
    """Test contacts for 3D flex soft body colliding with a mesh geom via CCD."""
    xml = """
    <mujoco>
      <asset>
        <mesh name="box_mesh" vertex="-0.05 -0.05 -0.05  0.05 -0.05 -0.05  0.05 0.05 -0.05  -0.05 0.05 -0.05
                                      -0.05 -0.05 0.05   0.05 -0.05 0.05   0.05 0.05 0.05   -0.05 0.05 0.05"/>
      </asset>
      <worldbody>
        <geom type="mesh" mesh="box_mesh" pos="-0.055 -0.075 0.1"/>
        <flexcomp name="softbody" type="grid" count="2 2 2" spacing=".15 .15 .15" pos="-.075 -.075 0"
                  radius=".01" dim="3" mass=".5">
          <contact condim="3" selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)
    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertGreater(d.nacon.numpy()[0], 0, "Expected contacts in Warp for 3D flex vs mesh")

  @parameterized.parameters(1, 2)
  def test_ellipsoid_flex_3d_collision(self, nworld):
    """Test contacts for 3D flex soft body colliding with an ellipsoid geom via CCD."""
    xml = """
    <mujoco>
      <worldbody>
        <geom type="ellipsoid" size="0.05 0.05 0.05" pos="-0.055 -0.075 0.1"/>
        <flexcomp name="softbody" type="grid" count="2 2 2" spacing=".15 .15 .15" pos="-.075 -.075 0"
                  radius=".01" dim="3" mass=".5">
          <contact condim="3" selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)
    d.nacon.fill_(-1)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    self.assertGreater(d.nacon.numpy()[0], 0, "Expected contacts in Warp for 3D flex vs ellipsoid")

  @parameterized.parameters(1, 2)
  def test_flex_interpolated(self, nworld):
    """Test collision and constraint generation for interpolated flex shells."""
    xml = """
      <mujoco>
        <option solver="CG" tolerance="1e-6" timestep=".001"/>
        <worldbody>
          <body pos="0 0 0.07">
            <freejoint/>
            <geom type="box" size=".05 .05 .05" mass="1"/>
          </body>
          <flexcomp name="softbody" type="grid" count="4 2 4" spacing=".025 .05 .025" pos="0 0 0"
                    dim="3" cellcount="2 1 2" radius=".001"
                    mass="5" dof="trilinear">
            <elasticity young="1e4" poisson="0.3" damping="1e-3"/>
            <contact condim="3" selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(
      xml=xml,
      overrides={
        "opt.cone": mujoco.mjtCone.mjCONE_ELLIPTIC,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE,
      },
      nworld=nworld,
    )

    mjw.kinematics(m, d)
    mjw.make_constraint(m, d)

    self.assertGreater(mjd.nefc, 0, "Expected active contacts in MuJoCo")
    for w in range(nworld):
      self.assertEqual(d.nefc.numpy()[w], mjd.nefc, "nefc mismatch")
    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc_flex_interpolated_trilinear", m.nv, nworld)


class FlexBVHTest(parameterized.TestCase):
  """Tests for flex BVH functions."""

  def test_accumulate_flex_vertex_normals(self):
    """Tests flex vertex normal accumulation kernel."""
    nworld = 2
    nvert = 4
    nelem = 2

    flexvert_xpos = wp.array(
      [
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
      ],
      dtype=wp.vec3,
    )
    flex_elem = wp.array([0, 1, 2, 1, 3, 2], dtype=int)
    flex_elemdataadr = wp.array([0], dtype=int)
    flex_elemadr = wp.array([0], dtype=int)
    flex_elemnum = wp.array([len(flex_elem)], dtype=int)
    flex_vertadr = wp.array([0], dtype=int)
    flex_dim = wp.array([2], dtype=int)
    flexvert_norm = wp.zeros((nworld, nvert), dtype=wp.vec3)

    wp.launch(
      kernel=bvh.accumulate_flex_vertex_normals(),
      dim=(nworld, nelem),
      inputs=[1, flex_dim, flex_vertadr, flex_elemadr, flex_elemnum, flex_elemdataadr, flex_elem, flexvert_xpos],
      outputs=[flexvert_norm],
    )

    normals = flexvert_norm.numpy()
    self.assertTrue(np.any(normals != 0), "flexvert_norm")

  @parameterized.parameters(1, 2)
  def test_normalize_vertex_normals(self, nworld):
    """Tests flex vertex normal normalization kernel."""
    nvert = 3

    flexvert_norm = wp.array(
      [[[0, 0, 2], [0, 3, 0], [4, 0, 0]]] * nworld,
      dtype=wp.vec3,
    )

    wp.launch(
      kernel=bvh.normalize_vertex_normals,
      dim=(nworld, nvert),
      inputs=[flexvert_norm],
    )

    normals = flexvert_norm.numpy()
    for w in range(nworld):
      for i in range(nvert):
        norm = np.linalg.norm(normals[w, i])
        np.testing.assert_allclose(norm, 1.0, rtol=1e-5, err_msg="flexvert_norm")

  @parameterized.parameters(1, 2)
  def test_build_flex_bvh(self, nworld):
    """Tests that build_flex_bvh creates a valid BVH."""
    mjm, mjd, m, d = test_data.fixture("flex/floppy.xml", nworld=nworld)

    flex_mesh, group_root = bvh.build_flex_bvh(mjm, mjd, nworld, 0)

    self.assertNotEqual(flex_mesh.id, wp.uint64(0), "flex_mesh id")


class FlexSensorTest(parameterized.TestCase):
  """Tests for flex sensors."""

  @parameterized.parameters(1, 2)
  def test_insidesite_flex_body(self, nworld):
    """Test insidesite uses subtree_com for massless flex parent bodies."""
    _, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <site name="sensor_site" type="sphere" size="2" pos="0 0 .5"/>
        <body name="flex_parent" pos="0 0 .5">
          <flexcomp type="grid" count="3 3 1" spacing=".1 .1 .1"
                    radius=".0" name="softbody" dim="2" mass="1">
            <contact condim="3" selfcollide="none"/>
          </flexcomp>
        </body>
      </worldbody>
      <sensor>
        <insidesite site="sensor_site" objtype="body" objname="flex_parent"/>
      </sensor>
    </mujoco>
    """,
      nworld=nworld,
    )

    d.sensordata.fill_(wp.inf)
    mjw.sensor_pos(m, d)

    for w in range(nworld):
      np.testing.assert_allclose(
        d.sensordata.numpy()[w],
        mjd.sensordata,
        atol=_TOLERANCE,
        err_msg=f"sensordata mismatch (world {w})",
      )


class FlexFlexCollisionTest(parameterized.TestCase):
  """Tests for flex-flex collisions."""

  @parameterized.product(
    test_case=[
      (
        "1d_1d",
        """
        <mujoco>
          <worldbody>
            <!-- Two line flexes overlapping at origin -->
            <flexcomp name="rope1" type="grid" count="2 1 1" spacing=".2 .2 .1" pos="0 -0.01 0"
                      radius=".02" dim="1" mass=".5">
              <contact selfcollide="none" contype="1" conaffinity="1"/>
            </flexcomp>
            <flexcomp name="rope2" type="grid" count="2 1 1" spacing=".2 .2 .1" pos="0 0.01 0"
                      radius=".02" dim="1" mass=".5">
              <contact selfcollide="none" contype="1" conaffinity="1"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        True,
      ),
      (
        "2d_2d",
        """
        <mujoco>
          <worldbody>
            <!-- Two cloth grids placed one slightly above the other, overlapping in X/Y -->
            <flexcomp name="cloth1" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0"
                      radius=".02" dim="2" mass=".5">
              <contact selfcollide="none" contype="1" conaffinity="1"/>
            </flexcomp>
            <flexcomp name="cloth2" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0.1 0.1 0.02"
                      radius=".02" dim="2" mass=".5">
              <contact selfcollide="none" contype="1" conaffinity="1"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        True,
      ),
      (
        "1d_2d",
        """
        <mujoco>
          <worldbody>
            <!-- Cloth at origin -->
            <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0"
                      radius=".02" dim="2" mass=".5">
              <contact selfcollide="none" contype="1" conaffinity="1"/>
            </flexcomp>
            <!-- Rope passing through the cloth -->
            <flexcomp name="rope" type="grid" count="2 1 1" spacing=".2 .2 .1" pos="0 0 0.01"
                      radius=".02" dim="1" mass=".5">
              <contact selfcollide="none" contype="1" conaffinity="1"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        True,
      ),
      (
        "3d_3d",
        """
        <mujoco>
          <worldbody>
            <flexcomp name="cube1" type="grid" count="3 3 3" spacing="0.05 0.05 0.05" pos="0 0 0.1" dim="3" mass="1" radius="0.01">
              <contact selfcollide="none" contype="1" conaffinity="1" condim="3"/>
            </flexcomp>
            <flexcomp name="cube2" type="grid" count="3 3 3" spacing="0.05 0.05 0.05" pos="0.08 0.08 0.18" dim="3" mass="1" radius="0.01">
              <contact selfcollide="none" contype="1" conaffinity="1" condim="3"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        True,
      ),
      (
        "bitmask_filtering",
        """
        <mujoco>
          <worldbody>
            <!-- Two cloths that would overlap, but contype/conaffinity do not match -->
            <flexcomp name="cloth1" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0"
                      radius=".02" dim="2" mass=".5">
              <contact selfcollide="none" contype="1" conaffinity="2"/>
            </flexcomp>
            <flexcomp name="cloth2" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0.02"
                      radius=".02" dim="2" mass=".5">
              <contact selfcollide="none" contype="4" conaffinity="8"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        False,
      ),
    ],
    nworld=[1, 2],
  )
  def test_flex_flex_collisions(self, test_case, nworld):
    name, xml, expect_contacts = test_case
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    self.assertEqual(m.nflex, 2)

    mjw.kinematics(m, d)
    if m.max_flex_dim == 3:
      mjw.flex(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    if expect_contacts:
      self.assertGreater(nacon, 0, f"[{name}] Expected flex-flex contacts")
    else:
      self.assertEqual(nacon, 0, f"[{name}] Expected 0 contacts due to bitmask filtering")

  @parameterized.parameters(1, 2)
  def test_flex_flex_collision_shared_body_filtering(self, nworld):
    """Test that flex-flex collisions exclude elements if vertices share a body."""
    xml = """
    <mujoco>
      <worldbody>
        <flexcomp name="cloth1" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0"
                  radius=".02" dim="2" mass=".5">
          <contact selfcollide="none" contype="1" conaffinity="1"/>
        </flexcomp>
        <flexcomp name="cloth2" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0.02"
                  radius=".02" dim="2" mass=".5">
          <contact selfcollide="none" contype="1" conaffinity="1"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)

    # First verify we get contacts normally
    mjw.kinematics(m, d)
    mjw.collision(m, d)
    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0, "Expected baseline contacts before weld")

    # Now weld all vertices of cloth1 and cloth2 to the same body ID (e.g. 1)
    # So they are treated as sharing bodies.
    vertbody = m.flex_vertbodyid.numpy()
    vertbody[:] = 1
    m.flex_vertbodyid.assign(vertbody)

    # Run collision again
    mjw.collision(m, d)
    nacon = int(d.nacon.numpy()[0])
    self.assertEqual(nacon, 0, "Expected 0 contacts due to shared body exclusion")

  @parameterized.parameters(
    ("max", (0.64, 0.64, 0.16, 0.09, 0.09)),
    ("geometric", (0.32, 0.32, 0.08, 0.03, 0.03)),
    ("min", (0.16, 0.16, 0.04, 0.01, 0.01)),
  )
  def test_flex_fricmix(self, fricmix, expected):
    """Tests option.fricmix modes for geom-flex and flex-flex contacts."""
    _, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option fricmix="{fricmix}"/>
        <worldbody>
          <geom type="plane" size="2 2 0.1" friction="0.16 0.04 0.01"/>
          <flexcomp name="cloth_bottom" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.004" dim="2" mass="1">
            <contact selfcollide="none" condim="6" friction="0.64 0.16 0.09"/>
          </flexcomp>
          <flexcomp name="cloth_top" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.006" dim="2" mass="1">
            <contact selfcollide="none" condim="6" friction="0.16 0.04 0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )

    d.nacon.zero_()
    d.contact.friction.fill_(wp.inf)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0)
    self.assertEqual(int(d.overflow.numpy()[0]), 0)

    w_flex = d.contact.flex.numpy()[:nacon]
    w_geom = d.contact.geom.numpy()[:nacon]
    w_fric = d.contact.friction.numpy()[:nacon]

    has_geom_flex = False
    has_flex_flex = False
    exp_arr = np.array(expected, dtype=np.float32)
    for i in range(nacon):
      if w_geom[i, 0] >= 0 and w_flex[i, 1] == 0:
        has_geom_flex = True
        np.testing.assert_allclose(w_fric[i], exp_arr, rtol=1e-5, atol=1e-5)
      elif w_geom[i, 0] < 0 and tuple(sorted(w_flex[i])) == (0, 1):
        has_flex_flex = True
        np.testing.assert_allclose(w_fric[i], exp_arr, rtol=1e-5, atol=1e-5)

    self.assertTrue(has_geom_flex)
    self.assertTrue(has_flex_flex)
    for i in range(mjd.ncon):
      np.testing.assert_allclose(mjd.contact.friction[i], exp_arr, rtol=1e-5, atol=1e-5)


class FlexContactNnzTest(parameterized.TestCase):
  """Tests for contact Jacobian non-zero (NNZ) bounds across flex types."""

  @parameterized.named_parameters(
    (
      "rope_plane",
      """
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .01"/>
          <flexcomp name="rope" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 .1" radius=".02" dim="1" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      6,
    ),
    (
      "rope_rope",
      """
      <mujoco>
        <worldbody>
          <flexcomp name="rope1" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 0" radius=".02" dim="1" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
          <flexcomp name="rope2" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 .1" radius=".02" dim="1" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      12,
    ),
    (
      "rope_self",
      """
      <mujoco>
        <worldbody>
          <flexcomp name="rope" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 0" radius=".02" dim="1" mass=".5">
            <contact selfcollide="auto" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      12,
    ),
    (
      "cloth_plane",
      """
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .01"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 .1" radius=".02" dim="2" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      9,
    ),
    (
      "cloth_cloth",
      """
      <mujoco>
        <worldbody>
          <flexcomp name="cloth1" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0" radius=".02" dim="2" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
          <flexcomp name="cloth2" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 .1" radius=".02" dim="2" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      18,
    ),
    (
      "cloth_self",
      """
      <mujoco>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0" radius=".02" dim="2" mass=".5">
            <contact selfcollide="auto" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      18,
    ),
    (
      "tet_plane",
      """
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .01"/>
          <flexcomp name="solid" type="grid" count="2 2 2" spacing=".1 .1 .1" pos="0 0 .1" radius=".02" dim="3" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      12,
    ),
    (
      "tet_tet",
      """
      <mujoco>
        <worldbody>
          <flexcomp name="solid1" type="grid" count="2 2 2" spacing=".1 .1 .1" pos="0 0 0" radius=".02" dim="3" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
          <flexcomp name="solid2" type="grid" count="2 2 2" spacing=".1 .1 .1" pos="0 0 .1" radius=".02" dim="3" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      24,
    ),
    (
      "trilinear_3d_solid_plane",
      """
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .01"/>
          <flexcomp name="cube" type="grid" count="3 3 3" spacing=".1 .1 .1" pos="0 0 .1" radius=".02" dim="3" mass=".5" dof="trilinear">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      24,
    ),
    (
      "trilinear_3d_solid_solid",
      """
      <mujoco>
        <worldbody>
          <flexcomp name="cube1" type="grid" count="3 3 3" spacing=".1 .1 .1" pos="0 0 0" radius=".02" dim="3" mass=".5" dof="trilinear">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
          <flexcomp name="cube2" type="grid" count="3 3 3" spacing=".1 .1 .1" pos="0 0 .1" radius=".02" dim="3" mass=".5" dof="trilinear">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      48,
    ),
    (
      "mixed_rope_trilinear",
      """
      <mujoco>
        <worldbody>
          <flexcomp name="rope" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 0" radius=".02" dim="1" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
          <flexcomp name="cube" type="grid" count="3 3 3" spacing=".1 .1 .1" pos="0 0 .1" radius=".02" dim="3" mass=".5" dof="trilinear">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      30,
    ),
    (
      "kinematic_tree_rope",
      """
      <mujoco>
        <worldbody>
          <body name="arm" pos="0 0 0">
            <joint name="hinge" type="hinge" axis="0 0 1"/>
            <geom type="sphere" size=".05"/>
            <flexcomp name="rope" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 0" radius=".02" dim="1" mass=".5">
              <contact selfcollide="none" contype="1" conaffinity="1"/>
              <pin id="0"/>
            </flexcomp>
          </body>
          <geom type="plane" size="1 1 .01"/>
        </worldbody>
      </mujoco>
      """,
      8,
    ),
    (
      "articulated_box_shell",
      """
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <geom type="plane" size="1 1 .01"/>
          <body name="finger" pos="0 0 0.045">
            <joint type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".01" contype="0" conaffinity="0"/>
            <flexcomp name="shell_pad" type="box" count="3 3 3" cellcount="1 1 1" spacing=".04 .04 .04"
                      dim="2" dof="trilinear" radius=".01" mass=".3">
              <pin id="0 1"/>
              <contact selfcollide="none" contype="1" conaffinity="1"/>
              <elasticity young="2e4" poisson="0.3" thickness="0.005" elastic2d="stretch"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
      13,
    ),
  )
  def test_flex_contact_nnz_static_estimates(self, xml: str, expected_nnz: int):
    """Verifies that _calculate_max_contact_nnz produces expected upper bounds."""
    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if "elastic2d=" in xml and not util_pkg.check_version("mujoco>=4.1.1"):
      self.skipTest("Requires MuJoCo >= 4.1.1")
    mjm = mujoco.MjModel.from_xml_string(xml)
    max_nnz = io._calculate_max_contact_nnz(mjm)
    self.assertEqual(max_nnz, expected_nnz)

  @parameterized.named_parameters(
    (
      "rope_collision",
      """
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <flexcomp name="rope1" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 0" radius=".02" dim="1" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
          <flexcomp name="rope2" type="grid" count="4 1 1" spacing=".2 .2 .1" pos="0 0 0.02" radius=".02" dim="1" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    ),
    (
      "cloth_collision",
      """
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <flexcomp name="cloth1" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0" radius=".02" dim="2" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
          <flexcomp name="cloth2" type="grid" count="3 3 1" spacing=".2 .2 .1" pos="0 0 0.02" radius=".02" dim="2" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    ),
    (
      "tet_collision",
      """
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <flexcomp name="solid1" type="grid" count="2 2 2" spacing=".1 .1 .1" pos="0 0 0" radius=".02" dim="3" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
          <flexcomp name="solid2" type="grid" count="2 2 2" spacing=".1 .1 .1" pos="0 0 0.02" radius=".02" dim="3" mass=".5">
            <contact selfcollide="none" contype="1" conaffinity="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    ),
    (
      "articulated_box_shell",
      """
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <geom type="plane" size="1 1 .01"/>
          <body name="finger" pos="0 0 0.045">
            <joint type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".01" contype="0" conaffinity="0"/>
            <flexcomp name="shell_pad" type="box" count="3 3 3" cellcount="1 1 1" spacing=".04 .04 .04"
                      dim="2" dof="trilinear" radius=".01" mass=".3">
              <pin id="0 1"/>
              <contact selfcollide="none" contype="1" conaffinity="1"/>
              <elasticity young="2e4" poisson="0.3" thickness="0.005" elastic2d="stretch"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
    ),
  )
  def test_flex_contact_nnz_runtime_bound(self, xml: str):
    """Verifies that actual contact Jacobian row NNZ never exceeds the estimated upper bound."""
    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if "elastic2d=" in xml and not util_pkg.check_version("mujoco>=4.1.1"):
      self.skipTest("Requires MuJoCo >= 4.1.1")
    mjm, _, m, d = test_data.fixture(xml=xml)
    estimated_max_nnz = io._calculate_max_contact_nnz(mjm)

    mjw.kinematics(m, d)
    if m.max_flex_dim == 3:
      mjw.flex(m, d)
    mjw.collision(m, d)
    mjw.make_constraint(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0, "Expected active contacts")

    nefc = int(d.nefc.numpy()[0])
    efc_types = d.efc.type.numpy()[0, :nefc]
    efc_rownnz = d.efc.J_rownnz.numpy()[0, :nefc]

    contact_types = (
      types.ConstraintType.CONTACT_FRICTIONLESS,
      types.ConstraintType.CONTACT_PYRAMIDAL,
      types.ConstraintType.CONTACT_ELLIPTIC,
    )
    for idx in range(nefc):
      if efc_types[idx] in contact_types:
        actual_nnz = int(efc_rownnz[idx])
        self.assertGreater(actual_nnz, 0)
        self.assertLessEqual(
          actual_nnz,
          estimated_max_nnz,
          f"Contact row {idx} actual NNZ ({actual_nnz}) exceeded static estimate ({estimated_max_nnz})",
        )


class FlexEdgeTest(parameterized.TestCase):
  """Tests for flex edge properties."""

  @parameterized.product(
    nworld=[1, 2],
    spring=(0, DisableBit.SPRING),
    damper=(0, DisableBit.DAMPER),
  )
  def test_flex_edge_passive_and_energy(self, nworld, spring, damper):
    """Test 1D flex edge passive forces and potential energy parity and disable flags."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0">
          <flag energy="enable"/>
        </option>
        <worldbody>
          <flexcomp name="rope" type="grid" count="3 1 1" spacing="0.1 0.1 0.1" dim="1" mass="1">
            <edge stiffness="100" damping="1" equality="false"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.05,
      qvel_noise=0.1,
      overrides={"opt.disableflags": DisableBit.CONTACT | spring | damper},
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      qpos[1, 0] += 0.05
      qvel[1, 0] += 0.1
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = qvel[1]
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)

    d.flexvert_xpos.fill_(wp.inf)
    d.flexedge_length.fill_(wp.inf)
    d.flexedge_velocity.fill_(wp.inf)
    d.flexedge_J.fill_(wp.inf)
    d.energy.fill_(wp.inf)
    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)

    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.energy_pos(m, d)
    mjw.passive(m, d)

    for w in range(nworld):
      np.testing.assert_allclose(
        d.energy.numpy()[w, 0],
        mjds[w].energy[0],
        atol=_TOLERANCE,
        err_msg=f"potential energy mismatch (world {w})",
      )
      np.testing.assert_allclose(
        d.qfrc_spring.numpy()[w],
        mjds[w].qfrc_spring,
        atol=_TOLERANCE,
        err_msg=f"qfrc_spring mismatch (world {w})",
      )
      np.testing.assert_allclose(
        d.qfrc_damper.numpy()[w],
        mjds[w].qfrc_damper,
        atol=_TOLERANCE,
        err_msg=f"qfrc_damper mismatch (world {w})",
      )
      np.testing.assert_allclose(
        d.qfrc_passive.numpy()[w],
        mjds[w].qfrc_passive,
        atol=_TOLERANCE,
        err_msg=f"qfrc_passive mismatch (world {w})",
      )

    if nworld == 2 and not (spring and damper):
      self.assertFalse(np.allclose(d.qfrc_passive.numpy()[0], d.qfrc_passive.numpy()[1]))

  def test_rigid_flex_not_implemented(self):
    """Test rigid flex raises NotImplementedError."""
    with self.assertRaises(NotImplementedError):
      test_data.fixture(
        xml="""
        <mujoco>
          <worldbody>
            <flexcomp name="rope" type="grid" count="3 1 1" spacing="0.1 0.1 0.1" dim="1" mass="1" rigid="true"/>
          </worldbody>
        </mujoco>
        """
      )

  @parameterized.parameters(1, 2)
  def test_flex_2d_edge_passive_and_energy(self, nworld):
    """Test dim=2 flex edge stiffness generates passive forces and potential energy."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0">
          <flag energy="enable" contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1">
            <edge damping="1" equality="false"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      overrides={"flex_edgestiffness": "100.0"},
      qpos_noise=0.05,
      qvel_noise=0.1,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      qpos[1, 0] += 0.05
      qvel[1, 0] += 0.1
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = qvel[1]
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)

    d.flexvert_xpos.fill_(wp.inf)
    d.flexedge_length.fill_(wp.inf)
    d.flexedge_velocity.fill_(wp.inf)
    d.flexedge_J.fill_(wp.inf)
    d.energy.fill_(wp.inf)
    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)

    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.energy_pos(m, d)
    mjw.passive(m, d)

    qfrc_spring = d.qfrc_spring.numpy()
    flexedge_length0 = m.flexedge_length0.numpy()
    flexedge_length = d.flexedge_length.numpy()
    flexedge_rigid = m.flexedge_rigid.numpy()
    energy = d.energy.numpy()
    for w in range(nworld):
      self.assertGreater(float(np.linalg.norm(qfrc_spring[w])), 0.0)
      np.testing.assert_allclose(
        qfrc_spring[w],
        mjds[w].qfrc_spring,
        atol=_TOLERANCE,
        err_msg=f"qfrc_spring mismatch (world {w})",
      )
      displacement = flexedge_length0 - flexedge_length[w]
      expected_energy = 0.5 * 100.0 * np.sum(np.where(flexedge_rigid, 0.0, displacement**2))
      self.assertGreater(energy[w, 0], 0.0)
      np.testing.assert_allclose(energy[w, 0], expected_energy, rtol=1e-5, err_msg=f"energy mismatch (world {w})")
      np.testing.assert_allclose(
        energy[w, 0], mjds[w].energy[0], atol=_TOLERANCE, err_msg=f"energy mismatch with C (world {w})"
      )

    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_spring[0], qfrc_spring[1]))

  @parameterized.parameters(1, 2)
  def test_flex_interpolated_edge_spring_skipped(self, nworld):
    """Test interpolated flex edges are skipped in edge spring energy computation."""
    xml = """
      <mujoco>
        <option gravity="0 0 0">
          <flag energy="enable"/>
        </option>
        <worldbody>
          <flexcomp name="softbody" type="grid" count="4 2 4" spacing=".025 .05 .025" pos="0 0 0"
                    dim="3" cellcount="2 1 2" radius=".001"
                    mass="5" dof="trilinear">
            <contact condim="3" selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    # Simulate runtime modification of flex_edgestiffness.
    mjm.flex_edgestiffness[0] = 100.0
    mjd = mujoco.MjData(mjm)
    mjd.qpos[0] = 0.05
    mujoco.mj_forward(mjm, mjd)

    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 0] = 0.1
      d.qpos.assign(qpos)

    d.energy.fill_(wp.inf)
    mjw.fwd_position(m, d)
    mjw.energy_pos(m, d)

    energy = d.energy.numpy()
    for w in range(nworld):
      self.assertEqual(energy[w, 0], 0.0)
    self.assertEqual(mjd.energy[0], 0.0)

  @parameterized.parameters(1, 2)
  def test_flex_edge_rigid(self, nworld):
    """Test rigid flex edges are skipped in passive force and energy computations."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0">
          <flag energy="enable" contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="rope" type="grid" count="4 1 1" spacing="0.1 0.1 0.1" dim="1" mass="1">
            <pin id="0 1"/>
            <edge stiffness="100" damping="1" equality="false"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.05,
      qvel_noise=0.1,
      nworld=nworld,
    )

    self.assertTrue(m.flexedge_rigid.numpy()[0])
    self.assertFalse(m.flexedge_rigid.numpy()[1])

    mjm.flexedge_length0[0] = 0.2
    m.flexedge_length0.assign(mjm.flexedge_length0)
    mujoco.mj_forward(mjm, mjd)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      qpos[1, 0] += 0.05
      qvel[1, 0] += 0.1
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = qvel[1]
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)

    d.flexvert_xpos.fill_(wp.inf)
    d.flexedge_length.fill_(wp.inf)
    d.flexedge_velocity.fill_(wp.inf)
    d.flexedge_J.fill_(wp.inf)
    d.energy.fill_(wp.inf)
    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)

    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.energy_pos(m, d)
    mjw.passive(m, d)

    for w in range(nworld):
      np.testing.assert_allclose(
        d.energy.numpy()[w, 0],
        mjds[w].energy[0],
        atol=_TOLERANCE,
        err_msg=f"potential energy mismatch (world {w})",
      )
      np.testing.assert_allclose(
        d.qfrc_spring.numpy()[w],
        mjds[w].qfrc_spring,
        atol=_TOLERANCE,
        err_msg=f"qfrc_spring mismatch (world {w})",
      )
      np.testing.assert_allclose(
        d.qfrc_damper.numpy()[w],
        mjds[w].qfrc_damper,
        atol=_TOLERANCE,
        err_msg=f"qfrc_damper mismatch (world {w})",
      )
      np.testing.assert_allclose(
        d.qfrc_passive.numpy()[w],
        mjds[w].qfrc_passive,
        atol=_TOLERANCE,
        err_msg=f"qfrc_passive mismatch (world {w})",
      )

    if nworld == 2:
      self.assertFalse(np.allclose(d.qfrc_passive.numpy()[0], d.qfrc_passive.numpy()[1]))
      self.assertNotAlmostEqual(float(d.energy.numpy()[0, 0]), float(d.energy.numpy()[1, 0]))


_ROD_XML = """
<mujoco>
  <option integrator="discrete"/>
  <worldbody>
    <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 1" dim="2" mass="1">
      <contact selfcollide="none" contype="0" conaffinity="0"/>
      <elasticity young="1e3" thickness="1e-2" damping="1e-3" elastic2d="bend"/>
    </flexcomp>
    <flexcomp name="rod" type="grid" count="8 1 1" spacing="0.05 0.05 0.05" radius="0.01" dim="1" mass="0.1">
      <contact selfcollide="none" contype="0" conaffinity="0"/>
      <elasticity young="1e7" damping="0.01"/>
      <pin id="0 1"/>
    </flexcomp>
    <flexcomp name="box_rod" type="grid" count="5 1 1" spacing="0.05 0.05 0.05" pos="0 0.5 0" radius="0.01" dim="1"
              mass="0.1">
      <contact selfcollide="none" contype="0" conaffinity="0"/>
      <elasticity young="1e6" damping="0.02" section="box" sectionsize="0.02 0.01"/>
    </flexcomp>
  </worldbody>
</mujoco>
"""

# rod on an articulated (non-simple) attachment: vertices are slide bodies of a hinged arm
_ROD_ARTICULATED_XML = """
<mujoco>
  <option integrator="discrete" solver="CG"/>
  <worldbody>
    <body name="arm" pos="0 0 1">
      <joint name="hinge" axis="0 1 0" damping="0.1"/>
      <geom size="0.02" mass="0.1"/>
      <flexcomp name="rod" type="grid" count="6 1 1" spacing="0.05 0.05 0.05" pos="0.125 0 0" radius="0.01" dim="1"
                mass="0.1">
        <contact selfcollide="none" contype="0" conaffinity="0"/>
        <elasticity young="1e6" damping="0.01"/>
        <pin id="0 1"/>
      </flexcomp>
    </body>
  </worldbody>
</mujoco>
"""

_ROD_CURVED_XML = """
<mujoco>
  <option integrator="discrete"/>
  <worldbody>
    <flexcomp name="ring" type="circle" count="10 1 1" spacing="0.15 0.15 0.05" pos="0 0 0.6" radius="0.01" dim="1"
              mass="0.1">
      <contact selfcollide="none" contype="0" conaffinity="0"/>
      <elasticity young="1e6" damping="0.01"/>
      <edge equality="true" solref="0.005 1"/>
      <pin id="0 1"/>
    </flexcomp>
    <flexcomp name="helix" type="direct" pos="0 0.5 0.5" radius="0.01" dim="1" mass="0.1"
              point="0.10 0.00 0.00  0.05 0.0866 0.04  -0.05 0.0866 0.08  -0.10 0.00 0.12
                     -0.05 -0.0866 0.16  0.05 -0.0866 0.20  0.10 0.00 0.24"
              element="0 1  1 2  2 3  3 4  4 5  5 6">
      <contact selfcollide="none" contype="0" conaffinity="0"/>
      <elasticity young="2e6" damping="0.015" section="box" sectionsize="0.015 0.01"/>
      <pin id="0 1"/>
    </flexcomp>
    <flexcomp name="vee" type="direct" pos="0 -0.5 0.5" radius="0.01" dim="1" mass="0.05"
              point="0 0 0  0.08 0 0  0.13 0.06 0"
              element="0 1  1 2">
      <contact selfcollide="none" contype="0" conaffinity="0"/>
      <elasticity young="1e6" damping="0.01"/>
      <pin id="0"/>
    </flexcomp>
    <!-- straight segment ending in an arc: straight single hinges next to hinge pairs -->
    <flexcomp name="hook" type="direct" pos="0.5 0 0.5" radius="0.01" dim="1" mass="0.05"
              point="0 0 0  0.05 0 0  0.10 0 0  0.15 0 0  0.193 0.025 0  0.218 0.068 0  0.218 0.118 0"
              element="0 1  1 2  2 3  3 4  4 5  5 6">
      <contact selfcollide="none" contype="0" conaffinity="0"/>
      <elasticity young="1e6" damping="0.01"/>
      <pin id="0 1"/>
    </flexcomp>
  </worldbody>
</mujoco>
"""

_ROD_CURVED_ARTICULATED_XML = """
<mujoco>
  <option integrator="discrete" solver="CG"/>
  <worldbody>
    <body name="arm" pos="0 0 1">
      <joint name="hinge" axis="0 1 0" damping="0.1"/>
      <geom size="0.02" mass="0.1"/>
      <flexcomp name="arc" type="direct" pos="0.15 0 0" radius="0.01" dim="1" mass="0.1"
                point="0 -0.15 0  0.075 -0.13 0  0.13 -0.075 0  0.15 0 0  0.13 0.075 0  0.075 0.13 0  0 0.15 0"
                element="0 1  1 2  2 3  3 4  4 5  5 6">
        <contact selfcollide="none" contype="0" conaffinity="0"/>
        <elasticity young="1e6" damping="0.01"/>
        <pin id="0 1"/>
      </flexcomp>
    </body>
  </worldbody>
</mujoco>
"""


class FlexRodBendingTest(parameterized.TestCase):
  """Tests for 1D flex discrete elastic rod bending parity with MuJoCo."""

  @parameterized.product(
    xml=[_ROD_XML, _ROD_ARTICULATED_XML, _ROD_CURVED_XML, _ROD_CURVED_ARTICULATED_XML],
    nworld=[1, 2],
    spring=(0, DisableBit.SPRING),
    damper=(0, DisableBit.DAMPER),
  )
  def test_rod_passive_parity(self, xml, nworld, spring, damper):
    """Rod spring and damper forces match MuJoCo C, including curved and articulated rods."""
    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if xml == _ROD_XML and not util_pkg.check_version("mujoco>=4.1.1"):
      self.skipTest("Requires MuJoCo >= 4.1.1")
    mjm, mjd, m, d = test_data.fixture(
      xml=xml,
      qpos_noise=0.02,
      qvel_noise=0.5,
      overrides={"opt.disableflags": spring | damper},
      nworld=nworld,
    )
    self.assertGreater(m.nflexrodhinge, 0)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mjd1.plastic[:] = mjd.plastic
      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      qpos[1] += 0.01 * np.cos(np.arange(mjm.nq))
      qvel[1] -= 0.3 * np.sin(np.arange(mjm.nv))
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = qvel[1]
      mjds.append(mjd1)

    for arr in (d.qfrc_spring, d.qfrc_damper, d.qfrc_passive):
      arr.fill_(wp.inf)
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    for w in range(nworld):
      mujoco.mj_fwdPosition(mjm, mjds[w])
      mujoco.mj_fwdVelocity(mjm, mjds[w])

    qfrc_spring = d.qfrc_spring.numpy()
    qfrc_damper = d.qfrc_damper.numpy()
    qfrc_passive = d.qfrc_passive.numpy()
    # curved hinge pairs amplify float32 roundoff of the vertex positions by the inverse curvature
    # of nearly straightened hinges, through the dihedral torsion term
    ftol = 2e-4 if xml in (_ROD_CURVED_XML, _ROD_CURVED_ARTICULATED_XML) else 3e-5
    for w in range(nworld):
      scale = max(1.0, np.abs(mjds[w].qfrc_spring).max(), np.abs(mjds[w].qfrc_damper).max())
      np.testing.assert_allclose(qfrc_spring[w], mjds[w].qfrc_spring, atol=ftol * scale, rtol=1e-4, err_msg=f"spring {w}")
      np.testing.assert_allclose(qfrc_damper[w], mjds[w].qfrc_damper, atol=ftol * scale, rtol=1e-4, err_msg=f"damper {w}")
      np.testing.assert_allclose(qfrc_passive[w], mjds[w].qfrc_passive, atol=ftol * scale, rtol=1e-4, err_msg=f"passive {w}")
      if not spring:
        self.assertGreater(np.abs(mjds[w].qfrc_spring).max(), 1e-3)
      if not damper:
        self.assertGreater(np.abs(mjds[w].qfrc_damper).max(), 1e-3)

    if nworld == 2:
      if not spring:
        self.assertFalse(np.allclose(qfrc_spring[0], qfrc_spring[1]))
      if not damper:
        self.assertFalse(np.allclose(qfrc_damper[0], qfrc_damper[1]))

  # TODO(team): remove skip once minimum mujoco version includes 1D rod energy in mj_energyPos.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(
    xml=[
      _ROD_XML,
      _ROD_CURVED_XML,
      """
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <flexcomp name="seg" type="direct" dim="1" radius="0.01" mass="0.06"
                    point="0 0 0  0.1 0 0  0.2 0 0  0 0.3 0  0.1 0.3 0  0.18 0.36 0.02"
                    element="0 1  1 2  3 4  4 5">
            <elasticity young="1e6"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    ],
    nworld=[1, 2],
    spring=(0, DisableBit.SPRING),
  )
  def test_rod_energy_pos_parity(self, xml, nworld, spring):
    """1D rod bending and twist potential energy matches MuJoCo C, including plastic state."""
    mjm, mjd, m, d = test_data.fixture(
      xml=xml,
      qpos_noise=0.02,
      qvel_noise=0.2,
      overrides={"opt.disableflags": spring | DisableBit.GRAVITY},
      nworld=nworld,
    )
    self.assertGreater(m.nflexrodhinge, 0)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mjd1.plastic[:] = mjd.plastic
      qpos = d.qpos.numpy()
      qpos[1] += 0.01 * np.cos(np.arange(mjm.nq))
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = d.qvel.numpy()[1]
      mjds.append(mjd1)

    # advance 1 step when rods carry time-parallel director state so d.plastic is populated
    if m.nplastic > 0 and not spring:
      mjw.step(m, d)
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
      # sync CPU pose into Warp to isolate energy_pos roundoff from step drift
      d.qpos.assign(np.stack([mjds[w].qpos for w in range(nworld)]).astype(np.float32))
      d.plastic.assign(np.stack([mjds[w].plastic for w in range(nworld)]).astype(np.float32))

    d.energy.fill_(wp.inf)
    mjw.fwd_position(m, d)
    mjw.energy_pos(m, d)
    energy = d.energy.numpy()
    for w in range(nworld):
      mujoco.mj_fwdPosition(mjm, mjds[w])
      mujoco.mj_energyPos(mjm, mjds[w])
      if spring:
        self.assertEqual(energy[w, 0], 0.0)
        self.assertEqual(mjds[w].energy[0], 0.0)
      else:
        self.assertGreater(mjds[w].energy[0], 0.0)
        np.testing.assert_allclose(energy[w, 0], mjds[w].energy[0], rtol=1e-4, atol=1e-5, err_msg=f"energy world {w}")

    if nworld == 2 and not spring:
      self.assertFalse(np.allclose(energy[0, 0], energy[1, 0]))

  @parameterized.product(xml=[_ROD_XML, _ROD_CURVED_XML], nworld=[1, 2])
  def test_rod_effective_metric(self, xml, nworld):
    """Rod hinge stiffness in efm_K_val, the velocity shift efm_c and qacc_smooth match MuJoCo C."""
    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if xml == _ROD_XML and not util_pkg.check_version("mujoco>=4.1.1"):
      self.skipTest("Requires MuJoCo >= 4.1.1")
    mjm, mjd, m, d = test_data.fixture(
      xml=xml, qpos_noise=0.02, qvel_noise=0.5, overrides={"opt.run_qacc_smooth": True}, nworld=nworld
    )
    self.assertGreater(m.nefmK, 0)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mjd1.plastic[:] = mjd.plastic
      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      qpos[1] += 0.01 * np.cos(np.arange(mjm.nq))
      qvel[1] -= 0.3 * np.sin(np.arange(mjm.nv))
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = qvel[1]
      mjds.append(mjd1)

    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
    d.efm_K_val.fill_(wp.inf)
    d.efm_c.fill_(wp.inf)
    d.qacc_smooth.fill_(wp.inf)
    mjw.forward(m, d)

    efm_K_val = d.efm_K_val.numpy()
    efm_c = d.efm_c.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    lhs_wp = wp.empty((nworld, mjm.nv), dtype=float)
    derivative.eff_mul_m(m, d, lhs_wp, d.qacc_smooth)
    lhs = lhs_wp.numpy()
    for w in range(nworld):
      kscale = np.abs(mjds[w].efm_K_val).max()
      np.testing.assert_allclose(efm_K_val[w], mjds[w].efm_K_val, atol=1e-5 * kscale, rtol=1e-4, err_msg=f"efm_K_val {w}")
      cscale = max(1.0, np.abs(mjds[w].efm_c).max())
      np.testing.assert_allclose(efm_c[w], mjds[w].efm_c, atol=1e-5 * cscale, rtol=1e-4, err_msg=f"efm_c {w}")
      rhs = mjds[w].qfrc_smooth + mjds[w].efm_c
      residual = np.linalg.norm(lhs[w] - rhs) / np.linalg.norm(rhs)
      self.assertLess(residual, 1e-4, f"qacc_smooth residual {w}")
      qscale = max(1.0, np.abs(mjds[w].qacc_smooth).max())
      np.testing.assert_allclose(
        qacc_smooth[w],
        mjds[w].qacc_smooth,
        atol=1e-4 * qscale,
        rtol=1e-3,
        err_msg=f"qacc_smooth {w}",
      )

    if nworld == 2:
      self.assertFalse(np.allclose(efm_K_val[0], efm_K_val[1]))
      self.assertFalse(np.allclose(efm_c[0], efm_c[1]))

  @parameterized.product(
    xml=[
      _ROD_XML,
      _ROD_ARTICULATED_XML,
      _ROD_CURVED_XML,
      _ROD_CURVED_ARTICULATED_XML,
      # slider-crank-like mechanism: a rod clamped by two point equalities
      # at each end to hinged fittings
      """
      <mujoco>
        <option integrator="discrete">
          <flag contact="disable"/>
        </option>
        <default>
          <equality solref="0.005 1"/>
        </default>
        <worldbody>
          <body name="crank" pos="-0.3 0 0.5">
            <joint name="drive" axis="0 1 0" damping="0.1"/>
            <geom type="cylinder" size="0.1 0.02" euler="90 0 0" mass="0.4"/>
            <body name="left_fitting" pos="0.1 0 0">
              <joint axis="0 1 0" damping="0.01"/>
              <geom type="box" size="0.02 0.02 0.02" mass="0.03"/>
            </body>
          </body>
          <body name="slider" pos="0.4 0 0.5">
            <joint name="slide" type="slide" axis="1 0 0" damping="5"/>
            <geom type="box" size="0.04 0.04 0.04" mass="0.5"/>
            <body name="right_fitting">
              <joint axis="0 1 0" damping="0.01"/>
              <geom type="box" size="0.02 0.02 0.02" mass="0.03"/>
            </body>
          </body>
          <body name="frame" pos="-0.2 0 0.5">
            <flexcomp name="rod" type="grid" count="9 1 1" spacing="0.075 0.075 0.075" pos="0.3 0 0" dim="1" mass="0.15"
                      radius="0.02">
              <elasticity young="2e6" damping="0.005" section="box" sectionsize="0.03 0.02"/>
              <edge equality="true" solref="0.005 1"/>
              <contact selfcollide="none" contype="0" conaffinity="0"/>
            </flexcomp>
          </body>
        </worldbody>
        <equality>
          <connect body1="rod_0" body2="left_fitting" anchor="0 0 0"/>
          <connect body1="rod_1" body2="left_fitting" anchor="0 0 0"/>
          <connect body1="rod_7" body2="right_fitting" anchor="0 0 0"/>
          <connect body1="rod_8" body2="right_fitting" anchor="0 0 0"/>
        </equality>
        <actuator>
          <general joint="drive" biastype="affine" gainprm="5" biasprm="10 0 -5"/>
        </actuator>
      </mujoco>
      """,
      # dipper-like arm: a rod clamped around a hinged fulcrum, with a free tip mass
      """
      <mujoco>
        <option integrator="discrete">
          <flag contact="disable"/>
        </option>
        <default>
          <equality solref="0.005 1"/>
        </default>
        <worldbody>
          <body name="fulcrum" pos="0 0 1">
            <joint name="arm" axis="0 1 0" range="-0.45 0.45" damping="1"/>
            <geom type="box" size="0.04 0.05 0.04" mass="0.15"/>
          </body>
          <body name="tip" pos="0.8 0 1">
            <freejoint/>
            <geom type="box" size="0.04 0.05 0.04" mass="0.2"/>
          </body>
          <body name="frame" pos="0 0 1">
            <flexcomp name="arm_flex" type="grid" count="11 1 1" spacing="0.1 0.1 0.1" pos="0.3 0 0" dim="1" mass="0.3"
                      radius="0.0325">
              <elasticity young="3e7" damping="0.007" section="box" sectionsize="0.0375 0.0325"/>
              <edge equality="true" solref="0.005 1"/>
              <contact selfcollide="none" contype="0" conaffinity="0"/>
            </flexcomp>
          </body>
        </worldbody>
        <equality>
          <connect body1="arm_flex_1" body2="fulcrum" anchor="0 0 0"/>
          <connect body1="arm_flex_3" body2="fulcrum" anchor="0 0 0"/>
          <connect body1="arm_flex_9" body2="tip" anchor="0 0 0"/>
          <connect body1="arm_flex_10" body2="tip" anchor="0 0 0"/>
        </equality>
      </mujoco>
      """,
    ],
    nworld=[1, 2],
  )
  def test_rod_dynamics(self, xml, nworld):
    """Short discrete-integrator trajectories with rods match MuJoCo C (CSR and matrix-free)."""
    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if xml == _ROD_XML and not util_pkg.check_version("mujoco>=4.1.1"):
      self.skipTest("Requires MuJoCo >= 4.1.1")
    # TODO(team): remove once mujoco >= 4.2.1 is required.
    if "<connect" in xml and not util_pkg.check_version("mujoco>=4.2.1"):
      self.skipTest("Requires MuJoCo >= 4.2.1")
    mjm, mjd, m, d = test_data.fixture(xml=xml, qvel_noise=0.1, nworld=nworld)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mjd1.plastic[:] = mjd.plastic
      qvel = d.qvel.numpy()
      qvel[1] *= -1.0
      d.qvel.assign(qvel)
      mjd1.qpos[:] = mjd.qpos
      mjd1.qvel[:] = qvel[1]
      mjds.append(mjd1)

    for _ in range(10):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
      mjw.step(m, d)

    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(qpos[w], mjds[w].qpos, atol=1e-4, err_msg=f"qpos {w}")
      np.testing.assert_allclose(qvel[w], mjds[w].qvel, atol=2e-4, err_msg=f"qvel {w}")

    if nworld == 2:
      self.assertFalse(np.allclose(qpos[0], qpos[1]))

  @parameterized.parameters("Euler", "RK4")
  def test_rod_explicit_integrators(self, integrator):
    """Rod bending is integrated explicitly by Euler and RK4, as in MuJoCo C."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="{integrator}" timestep="1e-4"/>
        <worldbody>
          <flexcomp name="rod" type="grid" count="8 1 1" spacing="0.05 0.05 0.05" radius="0.01" dim="1" mass="0.1">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e7" damping="0.01"/>
            <pin id="0 1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=0.1,
    )

    for _ in range(10):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)

    np.testing.assert_allclose(d.qpos.numpy()[0], mjd.qpos, atol=1e-5)
    np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, atol=1e-3)

    for implicit in (types.IntegratorType.IMPLICIT, types.IntegratorType.IMPLICITFAST):
      m.opt.integrator = int(implicit)
      with self.assertRaisesRegex(ValueError, "flex elasticity is no longer integrated implicitly"):
        mjw.forward(m, d)

  def test_rod_curved_zero_force_at_rest(self):
    """Curved rods have zero spring force in their reference configuration, and resist bending."""
    mjm, mjd, m, d = test_data.fixture(xml=_ROD_CURVED_XML)
    d.qfrc_spring.fill_(wp.inf)
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mujoco.mj_fwdPosition(mjm, mjd)
    mujoco.mj_fwdVelocity(mjm, mjd)
    # float32 roundoff of the stiffer box-section helix pairs is about 1e-5
    np.testing.assert_allclose(d.qfrc_spring.numpy()[0], 0.0, atol=3e-5)
    np.testing.assert_allclose(mjd.qfrc_spring, 0.0, atol=1e-10)

    # displace a ring vertex out of plane, which bends the adjacent hinges
    qpos = d.qpos.numpy()
    qpos[0, 5] += 0.02
    d.qpos.assign(qpos)
    mjd.qpos[:] = qpos[0]
    d.qfrc_spring.fill_(wp.inf)
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mujoco.mj_fwdPosition(mjm, mjd)
    mujoco.mj_fwdVelocity(mjm, mjd)
    self.assertGreater(np.abs(mjd.qfrc_spring[5]), 1e-2)
    np.testing.assert_allclose(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, atol=3e-5, rtol=1e-4)

  @parameterized.product(
    section=["", 'section="box" sectionsize="0.01 0.02"'],
    pin=["0 1", "0"],
    zigzag=[False, True],
    nworld=[1, 2],
  )
  def test_rod_twist_parity(self, section, pin, zigzag, nworld):
    """Twist hinge and anisotropic box-section rod forces match MuJoCo C on a rotated rod."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0" integrator="discrete" solver="CG"/>
        <worldbody>
          <body name="turned" euler="15 -25 35">
            <joint type="hinge" axis="1 0 0"/>
            <joint type="hinge" axis="0 1 0"/>
            <joint type="hinge" axis="0 0 1"/>
            <geom size="0.01"/>
            <body name="mount">
              <flexcomp name="rod" type="grid" count="7 1 1" spacing="0.1 0.1 0.1" radius="0.01" dim="1" mass="1">
                <pin id="{pin}"/>
                <contact selfcollide="none" contype="0" conaffinity="0"/>
                <elasticity young="1e7" poisson="0.25" damping="0.01" {section}/>
              </flexcomp>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    twist_name = "rod_twist_1" if pin == "0 1" else "rod_twist_0"
    twist_jnt = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, twist_name)
    self.assertGreaterEqual(twist_jnt, 0)
    twist_dof = mjm.jnt_dofadr[twist_jnt]
    twist_qpos = mjm.jnt_qposadr[twist_jnt]
    self.assertGreater(m.nflexrodhinge, 0)

    qpos = np.zeros((nworld, mjm.nq))
    qvel = np.zeros((nworld, mjm.nv))
    for w in range(nworld):
      qpos[w] = 0.02 * np.sin(1.7 * np.arange(mjm.nq) + 0.3 + w)
      if zigzag:
        nfree = 7 - (2 if pin == "0 1" else 1)
        qpos[w, 4 : 3 + 3 * nfree : 3] = 0.05 * (-1.0) ** np.arange(nfree)
      if twist_jnt >= 0:
        qpos[w, twist_qpos] = 0.4 - 0.3 * w
      qvel[w] = 0.5 * np.cos(1.3 * np.arange(mjm.nv) + w)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    for arr in (d.qfrc_spring, d.qfrc_damper):
      arr.fill_(wp.inf)
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)

    qfrc_spring = d.qfrc_spring.numpy()
    qfrc_damper = d.qfrc_damper.numpy()
    plastic = d.plastic.numpy()
    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qpos[:] = qpos[w]
      mjd.qvel[:] = qvel[w]
      mjd.plastic[:] = plastic[w]
      mujoco.mj_fwdPosition(mjm, mjd)
      mujoco.mj_fwdVelocity(mjm, mjd)
      if twist_jnt >= 0:
        self.assertGreater(np.abs(mjd.qfrc_spring[twist_dof]), 1e-3)
      sscale = max(1.0, np.abs(mjd.qfrc_spring).max())
      dscale = max(1.0, np.abs(mjd.qfrc_damper).max())
      np.testing.assert_allclose(qfrc_spring[w], mjd.qfrc_spring, atol=1e-5 * sscale, rtol=1e-4, err_msg=f"spring {w}")
      np.testing.assert_allclose(qfrc_damper[w], mjd.qfrc_damper, atol=1e-5 * dscale, rtol=1e-4, err_msg=f"damper {w}")
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_spring[0], qfrc_spring[1]))
      self.assertFalse(np.allclose(qfrc_damper[0], qfrc_damper[1]))

  @parameterized.parameters(1, 2)
  def test_rod_twist_state_parity(self, nworld):
    """Twist reference carried in the plastic state and motor-twisted rod match MuJoCo C."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" integrator="discrete"/>
        <worldbody>
          <flexcomp name="rod" type="grid" count="11 1 1" spacing="0.05 0.05 0.05" radius="0.004" dim="1" mass="0.1">
            <pin id="0 1"/>
            <edge equality="true"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e6" shear="4e5" damping="0.02" section="box" sectionsize="0.01 0.004"/>
          </flexcomp>
        </worldbody>
        <actuator>
          <motor joint="rod_twist"/>
        </actuator>
      </mujoco>
      """,
      qvel_noise=0.1,
      nworld=nworld,
    )
    f = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "rod")
    padr = mjm.flex_plasticadr[f]
    self.assertGreaterEqual(padr, 0)
    self.assertEqual(mjm.nplastic, 69)

    qpos0 = d.qpos.numpy().copy()
    qvel0 = d.qvel.numpy().copy()
    plastic0 = d.plastic.numpy().copy()
    ctrl = d.ctrl.numpy()
    for w in range(nworld):
      ctrl[w] = 0.01 * (1.0 - 1.5 * w)
    d.ctrl.assign(ctrl)
    for _ in range(20):
      mjw.step(m, d)

    qpos = d.qpos.numpy()
    plastic = d.plastic.numpy()
    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qpos[:] = qpos0[w]
      mjd.qvel[:] = qvel0[w]
      mjd.plastic[:] = plastic0[w]
      mjd.ctrl[:] = ctrl[w]
      for _ in range(20):
        mujoco.mj_step(mjm, mjd)
      np.testing.assert_allclose(qpos[w], mjd.qpos, atol=1e-4, err_msg=f"qpos {w}")
      np.testing.assert_allclose(plastic[w], mjd.plastic, atol=1e-4, err_msg=f"plastic {w}")
      self.assertGreater(np.linalg.norm(mjd.plastic[padr : padr + 3]), 0.5)
    if nworld == 2:
      self.assertFalse(np.allclose(qpos[0], qpos[1]))
      self.assertFalse(np.allclose(plastic[0], plastic[1]))

  @parameterized.product(
    solver=["CG", "Newton"],
    pin=["0 1", "0"],
    nworld=[1, 2],
  )
  def test_rod_circular_per_edge_twist_and_wrapping(self, solver, pin, nworld):
    """Circular DER rods with per-edge twist DOFs, >pi hinge twist, and CG/Newton match C."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="{solver}"/>
        <worldbody>
          <flexcomp name="cable" type="grid" count="6 1 1" spacing="0.06 0.06 0.06" pos="0 0 0.5"
                    radius="0.008" dim="1" mass="0.06">
            <pin id="{pin}"/>
            <edge equality="true" solref="0.005 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="2e6" poisson="0.3" damping="0.015"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    f = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "cable")
    self.assertEqual(mjm.nplastic, 34)
    self.assertGreaterEqual(mjm.flex_plasticadr[f], 0)

    first_twist = "cable_twist_1" if pin == "0 1" else "cable_twist_0"
    jnt_first = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, first_twist)
    jnt_last = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "cable_twist")
    self.assertGreaterEqual(jnt_first, 0)
    self.assertGreaterEqual(jnt_last, 0)

    qpos = d.qpos.numpy().copy()
    qvel = d.qvel.numpy().copy()
    plastic0 = d.plastic.numpy().copy()
    for w in range(nworld):
      qpos[w] += 0.005 * np.sin(np.arange(mjm.nq) + w)
      # Twist > pi across the last hinge: joint difference stays unwrapped and matches C
      qpos[w, mjm.jnt_qposadr[jnt_last]] += 1.25 * np.pi + 0.2 * (1.0 - 0.5 * w)
      qvel[w] = 0.2 * np.cos(1.1 * np.arange(mjm.nv) + w)
      qvel[w, mjm.jnt_dofadr[jnt_last]] = 1.5 - w
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos[w]
      mjd_w.qvel[:] = qvel[w]
      mjd_w.plastic[:] = plastic0[w]
      mjds.append(mjd_w)

    for _ in range(10):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
      mjw.step(m, d)

    qpos_out = d.qpos.numpy()
    qvel_out = d.qvel.numpy()
    plastic_out = d.plastic.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(qpos_out[w], mjds[w].qpos, atol=2e-4, rtol=1e-3, err_msg=f"qpos {w}")
      np.testing.assert_allclose(qvel_out[w], mjds[w].qvel, atol=5e-4, rtol=2e-3, err_msg=f"qvel {w}")
      np.testing.assert_allclose(plastic_out[w], mjds[w].plastic, atol=2e-4, rtol=1e-3, err_msg=f"plastic {w}")
    if nworld == 2:
      self.assertFalse(np.allclose(qpos_out[0], qpos_out[1]))
      self.assertFalse(np.allclose(plastic_out[0], plastic_out[1]))

  def _assert_efc_world_eq(self, mjm, m, d, mjd, w, name, tol=_TOLERANCE):
    """Assert per-world EFC equality against single-world MuJoCo MjData `mjd`."""
    nefc = int(mjd.nefc)
    self.assertEqual(int(d.nefc.numpy()[w]), nefc, f"{name}: nefc mismatch (world {w})")
    if nefc == 0:
      return

    nv = mjm.nv
    if mujoco.mj_isSparse(mjm):
      mj_J = np.zeros((nefc, nv))
      mujoco.mju_sparse2dense(mj_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
    else:
      mj_J = mjd.efc_J.reshape((nefc, nv))

    if m.is_sparse:
      d_J = np.zeros((nefc, nv))
      mujoco.mju_sparse2dense(
        d_J,
        d.efc.J.numpy()[w, 0],
        d.efc.J_rownnz.numpy()[w, :nefc],
        d.efc.J_rowadr.numpy()[w, :nefc],
        d.efc.J_colind.numpy()[w, 0],
      )
    else:
      d_J = d.efc.J.numpy()[w, :nefc, :nv]

    contact_min_type = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)

    def _row_keys(efc_type, efc_id, J, con_pos_fn):
      counts = {}
      keys = []
      for r in range(nefc):
        tp = int(efc_type[r])
        cid = int(efc_id[r])
        if tp >= contact_min_type:
          idx = counts.get((tp, cid), 0)
          counts[(tp, cid)] = idx + 1
          cp = con_pos_fn(cid)
          keys.append(
            (
              tp,
              round(float(cp[0]), 4),
              round(float(cp[1]), 4),
              round(float(cp[2]), 4),
              idx,
            )
          )
        else:
          nz = np.flatnonzero(np.abs(J[r]) > 1e-6)
          c0 = int(nz[0]) if len(nz) else -1
          c1 = int(nz[-1]) if len(nz) else -1
          idx = counts.get((tp, cid, c0, c1), 0)
          counts[(tp, cid, c0, c1)] = idx + 1
          keys.append((tp, float(cid), float(c0), float(c1), idx))
      return sorted(range(nefc), key=keys.__getitem__)

    d_efc_type = d.efc.type.numpy()[w, :nefc]
    d_efc_id = d.efc.id.numpy()[w, :nefc]
    d_con_pos = d.contact.pos.numpy()
    mjd_order = _row_keys(
      mjd.efc_type[:nefc],
      mjd.efc_id[:nefc],
      mj_J,
      lambda cid: mjd.contact[cid].pos,
    )
    d_order = _row_keys(d_efc_type, d_efc_id, d_J, lambda cid: d_con_pos[cid])

    np.testing.assert_allclose(
      d_efc_type[d_order],
      mjd.efc_type[mjd_order],
      err_msg=f"{name}_type (world {w})",
    )
    np.testing.assert_allclose(
      d.efc.pos.numpy()[w, d_order],
      mjd.efc_pos[mjd_order],
      atol=tol,
      rtol=tol,
      err_msg=f"{name}_pos (world {w})",
    )
    np.testing.assert_allclose(
      d.efc.margin.numpy()[w, d_order],
      mjd.efc_margin[mjd_order],
      atol=tol,
      rtol=tol,
      err_msg=f"{name}_margin (world {w})",
    )
    np.testing.assert_allclose(
      d_J[d_order],
      mj_J[mjd_order],
      atol=tol,
      rtol=tol,
      err_msg=f"{name}_J (world {w})",
    )
    np.testing.assert_allclose(
      d.efc.D.numpy()[w, d_order],
      mjd.efc_D[mjd_order],
      atol=tol,
      rtol=tol,
      err_msg=f"{name}_D (world {w})",
    )
    np.testing.assert_allclose(
      d.efc.vel.numpy()[w, d_order],
      mjd.efc_vel[mjd_order],
      atol=tol,
      rtol=tol,
      err_msg=f"{name}_vel (world {w})",
    )
    np.testing.assert_allclose(
      d.efc.aref.numpy()[w, d_order],
      mjd.efc_aref[mjd_order],
      atol=2 * tol,
      rtol=2 * tol,
      err_msg=f"{name}_aref (world {w})",
    )

  @parameterized.product(
    jacobian=["sparse", "dense"],
    solver=["CG", "Newton"],
    nworld=[1, 2],
  )
  def test_rod_box_collision_and_lever_arm_parity(self, jacobian, solver, nworld):
    """Box-section DER rod collision across primitive/flex pairs and lever arms match C."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="{solver}" jacobian="{jacobian}"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1"/>
          <geom name="sph" size="0.025" pos="0.075 0.032 0.06"/>
          <geom name="cap" type="capsule" size="0.015 0.04" pos="0.175 -0.028 0.06" euler="25 10 0"/>
          <geom name="blk" type="box" size="0.02 0.02 0.02" pos="0.275 0.031 0.06" euler="10 20 15"/>

          <flexcomp name="strip" type="grid" count="6 1 1" spacing="0.07 0.07 0.07" pos="0 0 0.016"
                    radius="0.005" dim="1" mass="0.12">
            <pin id="0"/>
            <edge equality="true" solref="0.005 1"/>
            <contact selfcollide="none"/>
            <elasticity young="2e6" damping="0.02" section="box" sectionsize="0.018 0.008"/>
          </flexcomp>

          <flexcomp name="strip2" type="grid" count="4 1 1" spacing="0.06 0.06 0.06" pos="0.14 -0.08 0.03"
                    euler="0 0 90" radius="0.005" dim="1" mass="0.08">
            <pin id="0"/>
            <edge equality="true" solref="0.005 1"/>
            <contact selfcollide="none"/>
            <elasticity young="2e6" damping="0.02" section="box" sectionsize="0.015 0.008"/>
          </flexcomp>

          <flexcomp name="cable" type="grid" count="4 1 1" spacing="0.06 0.06 0.06" pos="0.22 -0.08 0.026"
                    euler="0 0 90" radius="0.012" dim="1" mass="0.06">
            <pin id="0"/>
            <edge equality="true" solref="0.005 1"/>
            <contact selfcollide="none"/>
            <elasticity young="1e6" damping="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qpos = d.qpos.numpy().copy()
    qvel = d.qvel.numpy().copy()
    jnt_tw = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "strip_twist_1")
    self.assertGreaterEqual(jnt_tw, 0)
    for w in range(nworld):
      qpos[w, mjm.jnt_qposadr[jnt_tw]] = 0.25 - 0.15 * w
      qvel[w] = 0.05 * np.sin(np.arange(mjm.nv) + w)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    plastic0 = d.plastic.numpy().copy()
    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos[w]
      mjd_w.qvel[:] = qvel[w]
      mjd_w.plastic[:] = plastic0[w]
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)

    d.nefc.fill_(-1)
    d.qfrc_constraint.fill_(wp.inf)
    mjw.forward(m, d)
    qfrc_con = d.qfrc_constraint.numpy()
    for w in range(nworld):
      self.assertGreater(mjds[w].ncon, 4)
      self._assert_efc_world_eq(mjm, m, d, mjds[w], w, f"box_rod_efc_{w}", tol=2e-3)
      cscale = max(1.0, np.abs(mjds[w].qfrc_constraint).max())
      con_atol = (2e-2 if solver == "CG" else 2e-3) * cscale
      np.testing.assert_allclose(
        qfrc_con[w],
        mjds[w].qfrc_constraint,
        atol=con_atol,
        rtol=2e-2,
        err_msg=f"qfrc_con {w}",
      )
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_con[0], qfrc_con[1]))

    for _ in range(5):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
      mjw.step(m, d)

    qpos_out = d.qpos.numpy()
    plastic_out = d.plastic.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(qpos_out[w], mjds[w].qpos, atol=2e-3, err_msg=f"qpos {w}")
      np.testing.assert_allclose(plastic_out[w], mjds[w].plastic, atol=5e-3, err_msg=f"plastic {w}")
    if nworld == 2:
      self.assertFalse(np.allclose(qpos_out[0], qpos_out[1]))

  @parameterized.product(
    jacobian=["sparse", "dense"],
    nworld=[1, 2],
  )
  def test_rod_capsule_rolling_contact_parity(self, jacobian, nworld):
    """Circular DER rod rolling contact lever-arm Jacobian (axial twist torque) matches MuJoCo C."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" jacobian="{jacobian}"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" friction="0.8 0.01 0.005"/>
          <geom name="roller" type="capsule" size="0.02 0.06" pos="0.08 0 0.032" euler="90 0 0"
                friction="0.8 0.01 0.005"/>
          <flexcomp name="cable" type="direct" radius="0.015" dim="1" mass="0.1"
                    point="0 0 0.045  0.05 0 0.012  0.11 0 0.012  0.17 0 0.012"
                    element="0 1  1 2  2 3">
            <pin id="0"/>
            <edge equality="true" solref="0.005 1"/>
            <contact selfcollide="none" friction="0.8 0.01 0.005" condim="6"/>
            <elasticity young="1e6" damping="0.02"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    jnt_tw = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "cable_twist_1")
    self.assertGreaterEqual(jnt_tw, 0)
    dof_tw = mjm.jnt_dofadr[jnt_tw]

    qvel = d.qvel.numpy().copy()
    plastic0 = d.plastic.numpy().copy()
    for w in range(nworld):
      qvel[w, dof_tw] = 3.0 - 1.5 * w
    d.qvel.assign(qvel)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qvel[:] = qvel[w]
      mjd_w.plastic[:] = plastic0[w]
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)

    d.nefc.fill_(-1)
    d.qfrc_constraint.fill_(wp.inf)
    mjw.forward(m, d)
    qfrc_con = d.qfrc_constraint.numpy()
    for w in range(nworld):
      self.assertGreater(np.abs(mjds[w].qfrc_constraint[dof_tw]), 1e-4)
      self._assert_efc_world_eq(mjm, m, d, mjds[w], w, f"cap_rod_efc_{w}", tol=1e-3)
      cscale = max(1.0, np.abs(mjds[w].qfrc_constraint).max())
      np.testing.assert_allclose(
        qfrc_con[w],
        mjds[w].qfrc_constraint,
        atol=1e-3 * cscale,
        rtol=1e-2,
        err_msg=f"qfrc_con {w}",
      )
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_con[0], qfrc_con[1]))

  def test_rod_twist_beyond_pi_unwrap_parity(self):
    """Uniform twist >pi per hinge and multi-turn servo windup match C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" integrator="discrete" solver="CG" timestep="0.002"
                tolerance="1e-10" iterations="100">
          <flag energy="enable"/>
        </option>
        <worldbody>
          <flexcomp name="rod" type="grid" count="6 1 1" spacing="0.06 0.06 0.06" radius="0.008"
                    dim="1" mass="0.06">
            <pin id="0 1"/>
            <edge equality="true" solref="0.005 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e6" poisson="0.3" damping="0.01"/>
          </flexcomp>
        </worldbody>
        <actuator>
          <position joint="rod_twist" kp="2.0" kv="0.05"/>
        </actuator>
      </mujoco>
      """,
    )
    self.assertEqual(mjm.nplastic, 34)  # 6*5 + 4
    tw_names = ["rod_twist_1", "rod_twist_2", "rod_twist_3", "rod_twist"]
    tw_jnts = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, nm) for nm in tw_names]
    tw_qpos = [mjm.jnt_qposadr[jnt] for jnt in tw_jnts]
    tw_dofs = [mjm.jnt_dofadr[jnt] for jnt in tw_jnts]
    tail_dof = tw_dofs[-1]

    # 1. Static uniform twist up to 3.5*pi per hinge: monotone energy and negative restoring torque
    prev_energy = 0.0
    for alpha in (0.5 * np.pi, 1.2 * np.pi, 2.3 * np.pi, 3.5 * np.pi):
      qpos = mjm.qpos0.copy()
      for idx, qadr in enumerate(tw_qpos):
        qpos[qadr] = (idx + 1) * alpha
      d.qpos.assign(qpos[None].astype(np.float32))
      d.plastic.zero_()
      mjd.qpos[:] = qpos
      mjd.plastic[:] = 0.0
      mujoco.mj_forward(mjm, mjd)
      mjw.forward(m, d)
      qfrc_sp_wp = d.qfrc_spring.numpy()[0]
      e_wp = -0.5 * float(np.dot(qpos[tw_qpos], qfrc_sp_wp[tw_dofs]))
      e_c = -0.5 * float(np.dot(qpos[tw_qpos], mjd.qfrc_spring[tw_dofs]))
      tau_wp = float(qfrc_sp_wp[tail_dof])
      self.assertGreater(e_wp, prev_energy)
      self.assertLess(tau_wp, 0.0)
      np.testing.assert_allclose(e_wp, e_c, rtol=1e-4, atol=1e-5)
      np.testing.assert_allclose(qfrc_sp_wp, mjd.qfrc_spring, rtol=1e-4, atol=1e-5)
      prev_energy = e_wp

    # 2. Multi-step servo trajectory winding tail toward 3 full turns (6*pi)
    mjw.reset_data(m, d)
    mujoco.mj_resetData(mjm, mjd)
    # Give slight out-of-line bend so reference frames transport and unwrap psi
    qpos0 = d.qpos.numpy().copy()
    qpos0[0, 1] = 0.01
    d.qpos.assign(qpos0)
    mjd.qpos[:] = qpos0[0]
    d.ctrl.fill_(6.0 * np.pi)
    mjd.ctrl[0] = 6.0 * np.pi
    for _ in range(30):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)
    np.testing.assert_allclose(d.qpos.numpy()[0], mjd.qpos, atol=1e-3, rtol=2e-3)
    np.testing.assert_allclose(d.plastic.numpy()[0], mjd.plastic, atol=1e-3, rtol=2e-3)

  def test_rod_tail_clamp_and_no_state_plastic_roundtrip(self):
    """Tail clamp omits <name>_twist; rotated-root no-state and plastic round-trip match C."""
    # 1. Tail-clamped rod on a rolling tail body: <name>_twist omitted, reaction torque on tail body
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" integrator="discrete" solver="CG">
          <flag energy="enable"/>
        </option>
        <worldbody>
          <body name="tail_mount">
            <joint name="tail_roll" type="hinge" axis="1 0 0"/>
            <geom size="0.01" mass="0.05"/>
            <flexcomp name="ribbon" type="grid" count="5 1 1" spacing="0.08 0.08 0.08"
                      radius="0.006" dim="1" mass="0.08">
              <pin id="3 4"/>
              <contact selfcollide="none" contype="0" conaffinity="0"/>
              <elasticity young="2e6" damping="0.02" section="box" sectionsize="0.018 0.006"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
    )
    # Tail edge is pinned -> ribbon_twist is omitted while ribbon_twist_0..ribbon_twist_2 exist
    self.assertEqual(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "ribbon_twist"), -1)
    self.assertGreaterEqual(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "ribbon_twist_2"), 0)
    self.assertTrue(bool(m.flex_rod_tail_clamped.numpy()[0]))

    roll_jnt = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "tail_roll")
    roll_qadr = mjm.jnt_qposadr[roll_jnt]
    roll_dof = mjm.jnt_dofadr[roll_jnt]
    # Step once at rest to initialize plastic frames, then roll the tail mount
    mujoco.mj_step(mjm, mjd)
    mjw.step(m, d)
    qpos = d.qpos.numpy().copy()
    qvel = d.qvel.numpy().copy()
    qpos[0, roll_qadr] = 0.35
    qvel[0, roll_dof] = 1.2
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    mjd.qpos[:] = qpos[0]
    mjd.qvel[:] = qvel[0]

    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)
    self.assertLess(mjd.qfrc_spring[roll_dof], -1e-2)
    self.assertLess(mjd.qfrc_damper[roll_dof], -1e-3)
    np.testing.assert_allclose(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(d.qfrc_damper.numpy()[0], mjd.qfrc_damper, rtol=1e-4, atol=1e-4)

    # 2. Rotated-root no-state start has zero force/energy, and saved plastic state round-trips
    mjm2, mjd2, m2, d2 = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" integrator="discrete" solver="CG">
          <flag energy="enable"/>
        </option>
        <worldbody>
          <body name="root">
            <joint name="root_roll" type="hinge" axis="1 0 0"/>
            <geom size="0.01" mass="0.05"/>
            <flexcomp name="rod" type="grid" count="5 1 1" spacing="0.08 0.08 0.08"
                      radius="0.005" dim="1" mass="0.08">
              <pin id="0 1"/>
              <contact selfcollide="none" contype="0" conaffinity="0"/>
              <elasticity young="1e6" damping="0.01" section="box" sectionsize="0.015 0.005"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
    )
    qpos2 = mjm2.qpos0.copy()
    qpos2[0] = 1.3  # Roll root by 1.3 rad with zero plastic state
    d2.qpos.assign(qpos2[None].astype(np.float32))
    d2.plastic.zero_()
    mjd2.qpos[:] = qpos2
    mjd2.plastic[:] = 0.0
    mujoco.mj_forward(mjm2, mjd2)
    mjw.forward(m2, d2)
    mjw.energy_pos(m2, d2)
    np.testing.assert_allclose(d2.qfrc_spring.numpy()[0], 0.0, atol=1e-5)
    np.testing.assert_allclose(d2.energy.numpy()[0, 0], 0.0, atol=1e-6)

    # Perturb velocities, step 5 steps, save (qpos, qvel, plastic), step 5 more, restore & re-step
    qvel2 = 0.3 * np.cos(np.arange(mjm2.nv, dtype=np.float32))[None]
    d2.qvel.assign(qvel2)
    mjd2.qvel[:] = qvel2[0]
    for _ in range(5):
      mujoco.mj_step(mjm2, mjd2)
      mjw.step(m2, d2)
    saved_qpos = d2.qpos.numpy().copy()
    saved_qvel = d2.qvel.numpy().copy()
    saved_plastic = d2.plastic.numpy().copy()
    for _ in range(5):
      mujoco.mj_step(mjm2, mjd2)
      mjw.step(m2, d2)
    final_qpos = d2.qpos.numpy().copy()
    final_plastic = d2.plastic.numpy().copy()
    np.testing.assert_allclose(final_qpos[0], mjd2.qpos, atol=2e-4)
    np.testing.assert_allclose(final_plastic[0], mjd2.plastic, atol=2e-4)

    mjw.reset_data(m2, d2)
    d2.qpos.assign(saved_qpos)
    d2.qvel.assign(saved_qvel)
    d2.plastic.assign(saved_plastic)
    for _ in range(5):
      mjw.step(m2, d2)
    np.testing.assert_allclose(d2.qpos.numpy(), final_qpos, atol=1e-6)
    np.testing.assert_allclose(d2.plastic.numpy(), final_plastic, atol=1e-6)

  @parameterized.product(
    cone=[mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC],
    jacobian=["sparse", "dense"],
  )
  def test_rod_shuffled_direct_and_circle_longitudinal_contact_parity(self, cone, jacobian):
    """Shuffled direct circular rod contact Jacobian (incl. longitudinal term) matches C."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="CG" jacobian="{jacobian}"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" friction="0.9 0.01 0.005"/>
          <flexcomp name="cable" type="direct" radius="0.015" dim="1" mass="0.12"
                    point="0 0 0.012  0.08 0 0.014  0.16 0 0.012  0.24 0 0.014"
                    element="2 3  0 1  1 2">
            <edge equality="true" solref="0.005 1"/>
            <contact selfcollide="none" friction="0.9 0.01 0.005" condim="6"/>
            <elasticity young="1e6" damping="0.02"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.cone": cone},
    )
    # Give vertical pitch velocity + twist velocity so longitudinal (t x tdot) x r_perp is active
    qvel = np.linspace(-0.4, 0.6, mjm.nv, dtype=np.float32)
    d.qvel.assign(qvel[None])
    mjd.qvel[:] = qvel

    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)
    self.assertGreater(mjd.ncon, 0)
    self._assert_efc_world_eq(mjm, m, d, mjd, 0, "shuffled_circle_efc", tol=1e-3)
    cscale = max(1.0, float(np.abs(mjd.qfrc_constraint).max()))
    np.testing.assert_allclose(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, atol=2e-3 * cscale, rtol=2e-2)

    # Nonzero plastic: store the frames of this configuration, then bend the rod in the plane by
    # moving vertex 2 sideways, so that the reference-roll term g_psi of the contact rows is active
    mujoco.mj_step(mjm, mjd)
    self.assertGreater(np.abs(mjd.plastic).max(), 0.5)
    b2 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "cable_2")
    mjd.qpos[mjm.body_dofadr[b2] + 1] += 0.02
    d.qpos.assign(mjd.qpos[None].astype(np.float32))
    d.qvel.assign(mjd.qvel[None].astype(np.float32))
    d.plastic.assign(mjd.plastic[None].astype(np.float32))
    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)
    self.assertGreater(mjd.ncon, 0)
    self._assert_efc_world_eq(mjm, m, d, mjd, 0, "shuffled_circle_plastic_efc", tol=1e-3)
    cscale = max(1.0, float(np.abs(mjd.qfrc_constraint).max()))
    np.testing.assert_allclose(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, atol=2e-3 * cscale, rtol=2e-2)

  @parameterized.parameters("sparse", "dense")
  def test_rod_tilted_tip_contact_axial_arm(self, jacobian):
    """The normal row of a tilted circular rod tip on a plane couples only the tip vertex."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0" integrator="discrete" solver="CG" cone="elliptic" jacobian="{jacobian}"/>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="tip" type="direct" radius="0.015" dim="1" mass="0.1"
                    point="0 0 0.012  0.05 0 0.062  0.1 0 0.112" element="0 1  1 2">
            <contact selfcollide="none" condim="3"/>
            <elasticity young="1e6" damping="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )
    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)
    self.assertGreater(mjd.ncon, 0)
    self._assert_efc_world_eq(mjm, m, d, mjd, 0, "tilted_tip_efc", tol=1e-4)

    # Contact distance depends only on the tip vertex: its normal row is the plane normal on the tip
    # vertex and zero on the other vertices and on the twist joints
    nefc = int(d.nefc.numpy()[0])
    if m.is_sparse:
      J = np.zeros((nefc, mjm.nv))
      mujoco.mju_sparse2dense(
        J,
        d.efc.J.numpy()[0, 0],
        d.efc.J_rownnz.numpy()[0, :nefc],
        d.efc.J_rowadr.numpy()[0, :nefc],
        d.efc.J_colind.numpy()[0, 0],
      )
    else:
      J = d.efc.J.numpy()[0, :nefc, : mjm.nv]
    tip = [i for i in range(mjd.ncon) if 0 in mjd.contact.vert[i]]
    self.assertLen(tip, 1)
    con = mjd.contact[tip[0]]
    side = 1 if con.flex[1] >= 0 else 0
    expected = np.zeros(mjm.nv)
    b0 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "tip_0")
    expected[mjm.body_dofadr[b0] : mjm.body_dofadr[b0] + 3] = (1.0 if side else -1.0) * con.frame[:3]
    np.testing.assert_allclose(J[con.efc_address], expected, atol=1e-5)

  def test_rod_per_world_body_pose_parity(self):
    """Rod reference frames and curvatures follow per-world body poses, as C recomputes them."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" integrator="discrete" solver="CG"/>
        <worldbody>
          <body name="base" pos="0 0 0.5">
            <flexcomp name="free" type="direct" dim="1" radius="0.005" mass="0.1"
                      point="0 0 0  0.1 0 0  0.19 0.03 0  0.26 0.09 0  0.3 0.17 0"
                      element="0 1  1 2  2 3  3 4">
              <contact selfcollide="none" contype="0" conaffinity="0"/>
              <elasticity young="1e6" damping="0" section="box" sectionsize="0.02 0.006"/>
            </flexcomp>
            <flexcomp name="clamped" type="direct" dim="1" radius="0.005" mass="0.1"
                      point="0 0.4 0  0.1 0.4 0  0.19 0.43 0  0.26 0.49 0  0.3 0.57 0"
                      element="0 1  1 2  2 3  3 4">
              <pin id="0 1 3 4"/>
              <contact selfcollide="none" contype="0" conaffinity="0"/>
              <elasticity young="1e6" damping="0" section="box" sectionsize="0.02 0.006"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
      batch_sizes={"body_pos": 2, "body_quat": 2},
    )
    # World 1: roll and yaw the base, and move the free vertex of the clamped rod (new rest shape)
    base = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "base")
    mid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "clamped_2")
    body_pos = np.tile(mjm.body_pos, (2, 1, 1))
    body_quat = np.tile(mjm.body_quat, (2, 1, 1))
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.array([0.9, 0.0, 0.6]), "xyz")
    body_quat[1, base] = quat
    body_pos[1, base] += np.array([0.1, -0.2, 0.05])
    body_pos[1, mid] += np.array([0.0, 0.02, 0.01])
    m.body_pos.assign(body_pos.astype(np.float32))
    m.body_quat.assign(body_quat.astype(np.float32))

    # Same perturbation of the free vertices and twist joints in both worlds
    qpos = np.tile(mjm.qpos0, (2, 1)) + 0.01 * np.sin(np.arange(mjm.nq))[None]
    d.qpos.assign(qpos.astype(np.float32))
    d.qvel.zero_()
    d.plastic.zero_()
    mjw.forward(m, d)

    body_pos0 = mjm.body_pos.copy()
    body_quat0 = mjm.body_quat.copy()
    for w in range(2):
      mjm.body_pos[:] = body_pos[w]
      mjm.body_quat[:] = body_quat[w]
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[:] = qpos[w]
      mujoco.mj_forward(mjm, mjd)
      sscale = max(1.0, float(np.abs(mjd.qfrc_spring).max()))
      np.testing.assert_allclose(d.qfrc_spring.numpy()[w], mjd.qfrc_spring, atol=1e-4 * sscale, rtol=1e-3)
      np.testing.assert_allclose(
        d.efm_K_val.numpy()[w], mjd.efm_K_val, atol=1e-4 * max(1.0, np.abs(mjd.efm_K_val).max()), rtol=1e-3
      )
    mjm.body_pos[:] = body_pos0
    mjm.body_quat[:] = body_quat0

    # At qpos0 the rods are at rest in every world, whatever the body poses
    d.qpos.assign(np.tile(mjm.qpos0, (2, 1)).astype(np.float32))
    d.plastic.zero_()
    mjw.forward(m, d)
    np.testing.assert_allclose(d.qfrc_spring.numpy(), 0.0, atol=1e-3)

  def test_rod_degenerate_whole_rod_fallback_parity(self):
    """A single collapsed edge falls back to stateless isotropic bending across the whole rod."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" integrator="discrete" solver="CG"/>
        <worldbody>
          <flexcomp name="strip" type="grid" count="6 1 1" spacing="0.1 0.1 0.1"
                    radius="0.005" dim="1" mass="0.1">
            <pin id="0 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e6" damping="0.02" section="box" sectionsize="0.02 0.005"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )
    qpos = mjm.qpos0.copy()
    qvel = 0.2 * np.sin(np.arange(mjm.nv, dtype=np.float64))
    # Bend vertex 2 in +y/+z so hinges 0 and 1 are non-degenerate, and collapse
    # vertex 5 onto vertex 4 (last edge length == 0) so chain transport fails.
    b2 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "strip_2")
    b5 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "strip_5")
    qpos[mjm.body_dofadr[b2] + 1] = 0.03
    qpos[mjm.body_dofadr[b2] + 2] = -0.02
    qpos[mjm.body_dofadr[b5] + 0] = -0.1  # strip_5 at x=0.5 + (-0.1) = 0.4 == strip_4
    jnt_tw1 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "strip_twist_1")
    qpos[mjm.jnt_qposadr[jnt_tw1]] = 0.7

    d.qpos.assign(qpos[None].astype(np.float32))
    d.qvel.assign(qvel[None].astype(np.float32))
    mjd.qpos[:] = qpos
    mjd.qvel[:] = qvel

    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)

    # Non-degenerate hinges produce isotropic bending forces; twist DOFs get zero spring force
    self.assertGreater(np.abs(mjd.qfrc_spring).max(), 1e-2)
    self.assertEqual(mjd.qfrc_spring[mjm.jnt_dofadr[jnt_tw1]], 0.0)
    sscale = max(1.0, float(np.abs(mjd.qfrc_spring).max()))
    dscale = max(1.0, float(np.abs(mjd.qfrc_damper).max()))
    np.testing.assert_allclose(d.qfrc_spring.numpy()[0], mjd.qfrc_spring, atol=1e-4 * sscale, rtol=1e-4)
    np.testing.assert_allclose(d.qfrc_damper.numpy()[0], mjd.qfrc_damper, atol=1e-4 * dscale, rtol=1e-4)
    np.testing.assert_allclose(
      d.efm_K_val.numpy()[0], mjd.efm_K_val, atol=1e-4 * max(1.0, np.abs(mjd.efm_K_val).max()), rtol=1e-4
    )

  @parameterized.parameters("discrete", "Euler")
  def test_rod_sleep_and_island_parity(self, integrator):
    """Twist trees share their rod's island, sleep at rest, and wake together when disturbed."""
    if integrator == "Euler":
      edge_tag = '<edge equality="true" solref="0.005 1"/>'
      flag_tag = '<flag island="enable"/>'
    else:
      edge_tag = ""
      flag_tag = '<flag sleep="enable" island="enable"/>'
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0" integrator="{integrator}" solver="Newton" timestep="0.002" sleep_tolerance="1e-2">
          {flag_tag}
        </option>
        <worldbody>
          <flexcomp name="rod_a" type="grid" count="4 1 1" spacing="0.08 0.08 0.08" pos="0 0 0.5"
                    radius="0.008" dim="1" mass="0.08">
            <pin id="0 1"/>
            {edge_tag}
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5e5" damping="0.05"/>
          </flexcomp>
          <flexcomp name="rod_b" type="grid" count="4 1 1" spacing="0.08 0.08 0.08" pos="0 0.4 0.5"
                    radius="0.008" dim="1" mass="0.08">
            <pin id="0 1"/>
            {edge_tag}
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5e5" damping="0.05"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )
    if integrator == "Euler":
      mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
      m.opt.enableflags |= types.EnableBit.SLEEP
      mujoco.mj_resetData(mjm, mjd)
      mjw.reset_data(m, d)

    # Collect trees of rod_a (free vertex trees + twist trees) and rod_b
    def _rod_trees(model, prefix):
      trees = set()
      for v in (2, 3):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_{v}")
        trees.add(int(model.body_treeid[bid]))
      for suffix in ("_twist_1", "_twist"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{suffix}")
        trees.add(int(model.dof_treeid[model.jnt_dofadr[jid]]))
      return sorted(trees)

    trees_a = _rod_trees(mjm, "rod_a")
    trees_b = _rod_trees(mjm, "rod_b")
    self.assertLen(trees_a, 4)
    self.assertLen(trees_b, 4)

    if integrator == "discrete":
      # Metric-coupled rods with nefc == 0 union vertex + twist trees per awake rod in island()
      mujoco.mj_forward(mjm, mjd)
      self.assertEqual(mjd.nefc, 0)
      mjw.island(m, d)
      self.assertEqual(int(d.nisland.numpy()[0]), int(mjd.nisland))
      np.testing.assert_array_equal(d.tree_island.numpy()[0], mjd.tree_island[: mjm.ntree])

      awake = np.ones((1, mjm.ntree), dtype=np.int32)
      awake[0, trees_b] = 0
      d.tree_awake.assign(awake)
      mjw.island(m, d)
      self.assertEqual(int(d.nisland.numpy()[0]), 1)
      ti_wp = d.tree_island.numpy()[0]
      self.assertTrue(np.all(ti_wp[trees_a] == 0))
      self.assertTrue(np.all(ti_wp[trees_b] == -1))

      with self.assertRaisesRegex(ValueError, "sleep with flex not yet supported"):
        mjw.forward(m, d)
      return

    # Euler + edge equality: each rod forms a 4-tree island, sleeps at rest, and wakes together
    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)
    self.assertEqual(int(d.nisland.numpy()[0]), int(mjd.nisland))
    np.testing.assert_array_equal(d.tree_island.numpy()[0], mjd.tree_island[: mjm.ntree])

    # Zero-gravity rods are already at rest and sleep after mjMINAWAKE (10) steps.
    for _ in range(15):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)

    awake_wp = d.tree_awake.numpy()[0]
    self.assertTrue(np.all(awake_wp[trees_a] == 0))
    self.assertTrue(np.all(awake_wp[trees_b] == 0))
    self.assertEqual(int(d.ntree_awake.numpy()[0]), int(mjd.ntree_awake))
    self.assertEqual(int(d.nisland.numpy()[0]), int(mjd.nisland))

    # Apply torque ONLY to rod_a_twist: all 4 trees of rod_a must wake while rod_b stays asleep
    jnt_a_tw = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "rod_a_twist")
    dof_a_tw = mjm.jnt_dofadr[jnt_a_tw]
    qfrc_app = np.zeros((1, mjm.nv), dtype=np.float32)
    qfrc_app[0, dof_a_tw] = 0.05
    d.qfrc_applied.assign(qfrc_app)
    mjd.qfrc_applied[dof_a_tw] = 0.05

    mujoco.mj_step(mjm, mjd)
    mjw.step(m, d)
    awake_wp = d.tree_awake.numpy()[0]
    self.assertTrue(np.all(awake_wp[trees_a] == 1))
    self.assertTrue(np.all(awake_wp[trees_b] == 0))
    self.assertEqual(int(d.ntree_awake.numpy()[0]), int(mjd.ntree_awake))
    self.assertEqual(int(d.nisland.numpy()[0]), int(mjd.nisland))
    np.testing.assert_allclose(d.qpos.numpy()[0], mjd.qpos, atol=1e-4)

    # Without <edge equality>, non-metric flexes keep both vertex and twist trees awake
    mjm2, mjd2, m2, d2 = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" integrator="Euler" solver="Newton" timestep="0.002" sleep_tolerance="1e-2">
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <flexcomp name="rod_c" type="grid" count="4 1 1" spacing="0.08 0.08 0.08" pos="0 0 0.5"
                    radius="0.008" dim="1" mass="0.08">
            <pin id="0 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5e5" damping="0.05"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )
    trees_c = _rod_trees(mjm2, "rod_c")
    for _ in range(25):
      mujoco.mj_step(mjm2, mjd2)
      mjw.step(m2, d2)
    self.assertTrue(np.all(d2.tree_awake.numpy()[0, trees_c] == 1))
    self.assertEqual(int(d2.ntree_awake.numpy()[0]), int(mjd2.ntree_awake))

  @parameterized.parameters('stiffness="10"', 'damping="1"', 'stiffness="-10"', 'damping="-1"')
  def test_edge_stiffness_damping_disallowed_in_discrete(self, edge_attr):
    """Flex edge stiffness and damping are disallowed under the discrete integrator."""
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="rope" type="grid" count="3 1 1" spacing="0.1 0.1 0.1" radius="0.01" dim="1" mass="1">
            <edge {edge_attr}/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )
    for integrator in (
      types.IntegratorType.EULER,
      types.IntegratorType.RK4,
      types.IntegratorType.IMPLICIT,
      types.IntegratorType.IMPLICITFAST,
    ):
      m.opt.integrator = int(integrator)
      mjw.forward(m, d)
    m.opt.integrator = int(types.IntegratorType.DISCRETE)
    with self.assertRaisesRegex(ValueError, "discrete integrator: flex edge stiffness and damping are not supported"):
      mjw.forward(m, d)

  @parameterized.parameters("average", "series")
  def test_flex_solmix(self, solmix):
    """Tests that geom-flex and flex-flex contacts match MuJoCo under option.solmix."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solmix="{solmix}"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.01"
                solref="0.02 1" solimp="0.9 0.95 0.0 0.5 2"/>
          <flexcomp name="f1" type="grid" count="2 2 1" spacing="0.1 0.1 0.1"
                    pos="0 0 0.005" radius="0.015" dim="2" mass="0.2">
            <contact selfcollide="none" solref="0.004 0.5" solimp="0.0 0.8 0.01 0.3 3"/>
          </flexcomp>
          <flexcomp name="f2" type="grid" count="2 2 1" spacing="0.1 0.1 0.1"
                    pos="0 0 0.02" radius="0.015" dim="2" mass="0.2">
            <contact selfcollide="none" solref="-1000 -20" solimp="0.5 0.9 0.004 0.7 2"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )
    d.nacon.fill_(-1)
    d.contact.solref.fill_(wp.inf)
    d.contact.solimp.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)

    nacon = int(d.nacon.numpy()[0])
    self.assertGreater(nacon, 0)
    self.assertGreater(mjd.ncon, 0)

    c_geom = d.contact.geom.numpy()[:nacon]
    c_flex = d.contact.flex.numpy()[:nacon]
    c_solref = d.contact.solref.numpy()[:nacon]
    c_solimp = d.contact.solimp.numpy()[:nacon]

    has_geom_flex = False
    has_flex_flex = False
    for g0, f0, f1 in set(zip(c_geom[:, 0], c_flex[:, 0], c_flex[:, 1])):
      mjw_mask = (c_geom[:, 0] == g0) & (c_flex[:, 0] == f0) & (c_flex[:, 1] == f1)
      mj_mask = (mjd.contact.geom[:, 0] == g0) & (mjd.contact.flex[:, 0] == f0) & (mjd.contact.flex[:, 1] == f1)
      self.assertTrue(mj_mask.any())
      if g0 >= 0:
        has_geom_flex = True
      else:
        has_flex_flex = True
      np.testing.assert_allclose(c_solref[mjw_mask][0], mjd.contact.solref[mj_mask][0], rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(c_solimp[mjw_mask][0], mjd.contact.solimp[mj_mask][0], rtol=1e-5, atol=1e-5)
    self.assertTrue(has_geom_flex)
    self.assertTrue(has_flex_flex)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(
    integrator=["Euler", "discrete"],
    section=["circle", "box"],
    nworld=[1, 2],
  )
  def test_rod_der_plasticity(self, integrator, section, nworld):
    """DER 1D rod bending and torsion plasticity matches MuJoCo across integrators and sections."""
    sec_attr = 'section="box" sectionsize="0.01 0.004"' if section == "box" else ""
    rad_attr = "" if section == "box" else 'radius="0.005"'
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="{integrator}">
          <flag energy="enable"/>
        </option>
        <worldbody>
          <flexcomp name="rod" type="grid" count="7 1 1" spacing="0.05 0.05 0.05"
                    pos="0 0 0.5" {rad_attr} dim="1" mass="0.12">
            <pin id="0 1"/>
            <edge equality="true" solref="0.005 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5e5" poisson="0.3" damping="0.01" yield="0.005" {sec_attr}/>
          </flexcomp>
        </worldbody>
        <actuator>
          <motor joint="rod_twist"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )
    f = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "rod")
    nhinge = 5
    nedge = 6
    padr = int(mjm.flex_plasticadr[f])
    self.assertEqual(int(mjm.flex_plasticmode[f]), 1)
    self.assertGreaterEqual(padr, 0)
    self.assertEqual(mjm.nplastic, 6 * nedge + nhinge + 3 * nhinge)

    qpos = d.qpos.numpy().copy()
    qvel = d.qvel.numpy().copy()
    ctrl = d.ctrl.numpy().copy()
    for w in range(nworld):
      qpos[w, 2] -= 0.02 + 0.005 * w
      qvel[w, 2] = -1.5 - 0.5 * w
      ctrl[w, 0] = 0.08 * (1.0 - 1.5 * w)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.ctrl.assign(ctrl)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos[w]
      mjd_w.qvel[:] = qvel[w]
      mjd_w.ctrl[:] = ctrl[w]
      mjds.append(mjd_w)

    d.qfrc_spring.fill_(wp.inf)
    d.energy.fill_(wp.inf)
    for step_idx in range(15):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjds[w])
      mjw.step(m, d)
      plastic_np = d.plastic.numpy()
      qpos_np = d.qpos.numpy()
      qvel_np = d.qvel.numpy()
      qfrc_spring_np = d.qfrc_spring.numpy()
      energy_np = d.energy.numpy()
      for w in range(nworld):
        np.testing.assert_allclose(
          plastic_np[w], mjds[w].plastic, atol=2e-4, rtol=1e-3, err_msg=f"plastic w={w} step={step_idx}"
        )
        np.testing.assert_allclose(qpos_np[w], mjds[w].qpos, atol=2e-4, rtol=1e-3, err_msg=f"qpos w={w} step={step_idx}")
        np.testing.assert_allclose(qvel_np[w], mjds[w].qvel, atol=5e-4, rtol=2e-3, err_msg=f"qvel w={w} step={step_idx}")
        np.testing.assert_allclose(
          qfrc_spring_np[w], mjds[w].qfrc_spring, atol=5e-3, rtol=2e-3, err_msg=f"qfrc_spring w={w} step={step_idx}"
        )
        np.testing.assert_allclose(energy_np[w], mjds[w].energy, atol=1e-4, rtol=2e-3, err_msg=f"energy w={w} step={step_idx}")

    bp_start = padr + 6 * nedge + nhinge
    plastic_out = d.plastic.numpy()
    for w in range(nworld):
      bp = plastic_out[w, bp_start : bp_start + 3 * nhinge]
      self.assertGreater(np.linalg.norm(bp), 1e-2, f"Expected plastic yield in world {w}")
    if nworld == 2:
      self.assertFalse(np.allclose(plastic_out[0, bp_start:], plastic_out[1, bp_start:]))

    # Verify State.PLASTIC get_state/set_state roundtrip and reset_data
    spec = int(types.State.QPOS | types.State.QVEL | types.State.PLASTIC)
    state_sz = mujoco.mj_stateSize(mjm, spec)
    state_buf = wp.zeros((nworld, state_sz), dtype=float)
    mjw.get_state(m, d, state_buf, spec)
    mjw.reset_data(m, d)
    np.testing.assert_array_equal(d.plastic.numpy(), 0.0)
    mjw.set_state(m, d, state_buf, spec)
    np.testing.assert_allclose(d.plastic.numpy(), plastic_out, atol=1e-6)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  def test_rod_der_curved_and_clamped_rotation_plasticity(self):
    """Curved-rest DER rod and clamped rotating-root DER rod plasticity match MuJoCo."""
    # Quarter-circle curved rod + straight rod attached to a rotating hinge body
    n_arc = 7
    r_arc = 0.25
    arc_pts = " ".join(
      f"{r_arc * np.cos(0.5 * np.pi * i / (n_arc - 1)):.8g} {r_arc * np.sin(0.5 * np.pi * i / (n_arc - 1)):.8g} 0.4"
      for i in range(n_arc)
    )
    arc_elems = " ".join(f"{i} {i + 1}" for i in range(n_arc - 1))
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0" timestep="0.002" integrator="discrete">
          <flag energy="enable"/>
        </option>
        <worldbody>
          <flexcomp name="arc" type="direct" dim="1" mass="0.1" radius="0.005"
                    point="{arc_pts}" element="{arc_elems}">
            <pin id="0 1"/>
            <edge equality="true" solref="0.005 1"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5e5" poisson="0.3" damping="0.01" yield="0.004"/>
          </flexcomp>
          <body name="rotor" pos="0 -0.4 0.4">
            <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
            <joint name="spin" type="hinge" axis="1 0 0" damping="0"/>
            <flexcomp name="clamped" type="grid" count="5 1 1" spacing="0.06 0.06 0.06"
                      radius="0.005" dim="1" mass="0.04">
              <pin id="0 1"/>
              <edge equality="true" solref="0.005 1"/>
              <contact selfcollide="none" contype="0" conaffinity="0"/>
              <elasticity young="1e7" poisson="0.3" damping="0.01" yield="0.004"/>
            </flexcomp>
          </body>
          <body name="far_hold" pos="0.2 -0.4 0.4">
            <inertial pos="0 0 0" mass="1.0" diaginertia="0.5 0.5 0.5"/>
            <joint name="hold" type="hinge" axis="1 0 0" damping="10"/>
          </body>
        </worldbody>
        <equality>
          <joint joint1="hold" joint2="clamped_twist" solref="0.002 1"/>
        </equality>
      </mujoco>
      """,
    )
    spin_dof = mjm.jnt_dofadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "spin")]
    qvel = np.zeros(mjm.nv)
    qvel[0] = 2.0
    qvel[1] = -2.0
    qvel[spin_dof] = 8.0
    mjd.qvel[:] = qvel
    d.qvel.assign(qvel[None, :])

    d.energy.fill_(wp.inf)
    for step_idx in range(25):
      mjd.qvel[spin_dof] = 8.0
      qv = d.qvel.numpy()
      qv[0, spin_dof] = 8.0
      d.qvel.assign(qv)
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)
      np.testing.assert_allclose(d.plastic.numpy()[0], mjd.plastic, atol=2e-4, rtol=1e-3, err_msg=f"plastic step={step_idx}")
      np.testing.assert_allclose(d.qpos.numpy()[0], mjd.qpos, atol=2e-4, rtol=1e-3, err_msg=f"qpos step={step_idx}")
      np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, atol=5e-4, rtol=2e-3, err_msg=f"qvel step={step_idx}")
      np.testing.assert_allclose(d.energy.numpy()[0], mjd.energy, atol=1e-4, rtol=2e-3, err_msg=f"energy step={step_idx}")

    # Confirm both the curved arc and the rotating clamped-root rod yielded
    plastic_out = d.plastic.numpy()[0]
    for name in ("arc", "clamped"):
      f = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, name)
      nh = int(mjm.flex_bending[mjm.flex_bendingadr[f]])
      ne = nh + 1
      bp0 = int(mjm.flex_plasticadr[f]) + 6 * ne + nh
      self.assertGreater(np.linalg.norm(plastic_out[bp0 : bp0 + 3 * nh]), 1e-2, f"{name} did not yield")

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(
    integrator=["Euler", "discrete"],
    nworld=[1, 2],
  )
  def test_rod_nonder_plasticity(self, integrator, nworld):
    """Non-DER 1D rods (single-hinge and closed-loop hinge pairs) match MuJoCo with plasticity."""
    n_loop = 8
    r_loop = 0.15
    loop_pts = " ".join(
      f"{r_loop * np.cos(2.0 * np.pi * i / n_loop):.8g} {r_loop * np.sin(2.0 * np.pi * i / n_loop):.8g} 0.3"
      for i in range(n_loop)
    )
    loop_elems = " ".join(f"{i} {(i + 1) % n_loop}" for i in range(n_loop))
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0" integrator="{integrator}">
          <flag energy="enable"/>
        </option>
        <worldbody>
          <body name="v0" pos="0 0 0"/>
          <body name="v1" pos="0.1 0 0"/>
          <body name="v2" pos="0.2 0 0">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
            <geom size="0.005" mass="0.01" contype="0" conaffinity="0"/>
          </body>
          <flexcomp name="loop" type="direct" dim="1" dof="full" mass="0.08"
                    radius="0.005" point="{loop_pts}" element="{loop_elems}">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5e5" poisson="0.3" damping="0.01" yield="0.01"/>
          </flexcomp>
        </worldbody>
        <deformable>
          <flex name="single" dim="1" radius="0.005" body="v0 v1 v2" element="0 1 1 2">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="5e5" damping="0.01" yield="0.01"/>
          </flex>
        </deformable>
      </mujoco>
      """,
      nworld=nworld,
    )
    f_single = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "single")
    f_loop = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "loop")
    has_twist = m.flex_rod_has_twist.numpy()
    self.assertFalse(bool(has_twist[f_single]))
    self.assertFalse(bool(has_twist[f_loop]))
    self.assertEqual(int(mjm.flex_plasticmode[f_single]), 1)
    self.assertEqual(int(mjm.flex_plasticmode[f_loop]), 1)

    # Displace both the single-hinge rod and the closed loop (in-plane + out-of-plane) past yield,
    # with distinct per-world displacements when nworld > 1 to exercise batched indexing.
    qpos = d.qpos.numpy().copy()
    mjds = []
    for w in range(nworld):
      scale = 1.0 + 0.35 * w
      sign = -1.0 if w % 2 else 1.0
      qpos[w, 2] = sign * 0.05 * scale  # single-hinge tip z
      qpos[w, 3 + 3 * 0 + 0] = -0.06 * scale  # loop vertex 0 x
      qpos[w, 3 + 3 * 2 + 2] = sign * 0.08 * scale  # loop vertex 2 z
      qpos[w, 3 + 3 * 6 + 2] = -sign * 0.08 * scale  # loop vertex 6 z
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos[w]
      mjds.append(mjd_w)
    d.qpos.assign(qpos)

    d.qfrc_spring.fill_(wp.inf)
    d.energy.fill_(wp.inf)
    for step_idx in range(15):
      for mjd_w in mjds:
        mujoco.mj_step(mjm, mjd_w)
      mjw.step(m, d)
      plastic_out = d.plastic.numpy()
      qpos_out = d.qpos.numpy()
      qvel_out = d.qvel.numpy()
      qfrc_out = d.qfrc_spring.numpy()
      energy_out = d.energy.numpy()
      for w, mjd_w in enumerate(mjds):
        np.testing.assert_allclose(
          plastic_out[w], mjd_w.plastic, atol=2e-4, rtol=1e-3, err_msg=f"plastic w={w} step={step_idx}"
        )
        np.testing.assert_allclose(qpos_out[w], mjd_w.qpos, atol=2e-4, rtol=1e-3, err_msg=f"qpos w={w} step={step_idx}")
        np.testing.assert_allclose(qvel_out[w], mjd_w.qvel, atol=5e-4, rtol=2e-3, err_msg=f"qvel w={w} step={step_idx}")
        np.testing.assert_allclose(
          qfrc_out[w], mjd_w.qfrc_spring, atol=5e-3, rtol=2e-3, err_msg=f"qfrc_spring w={w} step={step_idx}"
        )
        np.testing.assert_allclose(energy_out[w], mjd_w.energy, atol=1e-4, rtol=2e-3, err_msg=f"energy w={w} step={step_idx}")

    plastic_all = d.plastic.numpy()
    padr_s = int(mjm.flex_plasticadr[f_single])
    padr_l = int(mjm.flex_plasticadr[f_loop])
    for w in range(nworld):
      plastic = plastic_all[w]
      self.assertGreater(abs(plastic[padr_s + 1]), 0.1)
      self.assertGreater(np.linalg.norm(plastic[padr_l : padr_l + n_loop]), 0.1)
      self.assertGreater(np.linalg.norm(plastic[padr_l + n_loop : padr_l + 2 * n_loop]), 0.05)

  # TODO(team): remove version check once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1.dev0"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters(1, 2)
  def test_flex_dim0_geom_and_self_collision_parity(self, nworld):
    """Test dim=0 particle flex collisions vs primitives, mesh, plane, and self-collision."""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" solver="CG"/>
      <asset>
        <mesh name="wedge" vertex="0 0 0  0.1 0 0  0 0.1 0  0.1 0.1 0  0.05 0.05 0.08"/>
      </asset>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.1"/>
        <geom name="sph" type="sphere" pos="0.0 0.0 0.025" size="0.03"/>
        <geom name="cap" type="capsule" pos="0.12 0.0 0.025" size="0.02 0.03"/>
        <geom name="cyl" type="cylinder" pos="-0.12 0.0 0.025" size="0.025 0.03"/>
        <geom name="box" type="box" pos="0.0 0.12 0.025" size="0.03 0.03 0.03"/>
        <geom name="ell" type="ellipsoid" pos="0.0 -0.12 0.025" size="0.035 0.025 0.02"/>
        <geom name="msh" type="mesh" mesh="wedge" pos="0.08 0.08 0.0"/>
        <flexcomp name="pts" type="direct" dim="0" radius="0.02" mass="0.5"
                  point="0.0 0.0 0.068   0.12 0.0 0.085   -0.12 0.0 0.068
                         0.0 0.12 0.068  0.008 -0.115 0.056   0.13 0.13 0.095
                         0.30 0.0 0.015  0.33 0.0 0.015    0.36 0.0 0.015">
          <contact selfcollide="auto"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld, nconmax=512, njmax=1024)

    self.assertEqual(int(mjm.flex_dim[0]), 0)
    self.assertEqual(int(mjm.nflexedge), 0)

    def _sig_c(data):
      sigs = []
      for i in range(data.ncon):
        c = data.contact[i]
        sigs.append((
          int(c.geom[0]),
          int(c.flex[0]),
          int(c.flex[1]),
          int(c.elem[0]),
          int(c.elem[1]),
          int(c.vert[0]),
          int(c.vert[1]),
          float(c.dist),
        ))
      return sorted(sigs)

    def _sig_w(data, w):
      n = int(data.nacon.numpy()[0])
      worldids = data.contact.worldid.numpy()[:n]
      geom = data.contact.geom.numpy()[:n]
      flex = data.contact.flex.numpy()[:n]
      elem = data.contact.elem.numpy()[:n]
      vert = data.contact.vert.numpy()[:n]
      dist = data.contact.dist.numpy()[:n]
      sigs = []
      for i in range(n):
        if worldids[i] == w:
          sigs.append((
            int(geom[i, 0]),
            int(flex[i, 0]),
            int(flex[i, 1]),
            int(elem[i, 0]),
            int(elem[i, 1]),
            int(vert[i, 0]),
            int(vert[i, 1]),
            float(dist[i]),
          ))
      return sorted(sigs)

    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, 2] -= 0.004  # perturb world 1 particle 0 depth on sphere
      qpos[1, 3 * 6 + 0] += 0.003  # perturb world 1 self-collision spacing
    d.qpos.assign(qpos)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos[w]
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.geom.fill_(-1)
    d.contact.flex.fill_(-1)
    mjw.forward(m, d)

    for w, mjd_w in enumerate(mjds):
      sc = _sig_c(mjd_w)
      sw = _sig_w(d, w)
      self.assertGreaterEqual(len(sc), 9)
      self.assertEqual(len(sw), len(sc))
      for c_row, w_row in zip(sc, sw):
        self.assertEqual(w_row[:7], c_row[:7])
        self.assertAlmostEqual(w_row[7], c_row[7], delta=1e-4)

    for _ in range(5):
      for mjd_w in mjds:
        mujoco.mj_step(mjm, mjd_w)
      mjw.step(m, d)
    qpos_w = d.qpos.numpy()
    qvel_w = d.qvel.numpy()
    for w, mjd_w in enumerate(mjds):
      np.testing.assert_allclose(qpos_w[w], mjd_w.qpos, atol=2e-4, rtol=1e-3)
      np.testing.assert_allclose(qvel_w[w], mjd_w.qvel, atol=2e-3, rtol=2e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(qpos_w[0], qpos_w[1]))

  # TODO(team): remove version check once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1.dev0"), "Requires MuJoCo >= 4.2.1")
  def test_flex_dim0_uncapped_contacts(self):
    """Test dim=0 particle clouds are not capped at MJ_MAXCONPAIR=50 by FPS."""
    xml = """
    <mujoco>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <flexcomp name="beads" type="grid" count="8 8 1" spacing="0.021 0.021 0.021"
                  dim="0" radius="0.01" pos="0 0 0.009" mass="1">
          <contact selfcollide="auto"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=1, nconmax=1024, njmax=4096)
    # Compress grid slightly so adjacent beads overlap as well as touching the plane.
    qpos = d.qpos.numpy().copy()
    for v in range(mjm.nflexvert):
      bp = mjm.body_pos[mjm.flex_vertbodyid[v]]
      qpos[0, 3 * v + 0] = -0.1 * bp[0]
      qpos[0, 3 * v + 1] = -0.1 * bp[1]
    mjd.qpos[:] = qpos[0]
    d.qpos.assign(qpos)
    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)
    # 64 plane contacts + 112 grid-neighbor self contacts = 176 (> 50).
    self.assertGreater(mjd.ncon, 150)
    self.assertEqual(int(d.nacon.numpy()[0]), mjd.ncon)

  # TODO(team): remove version check once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1.dev0"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters(1, 2)
  def test_flex_dim0_cross_flex_parity(self, nworld):
    """Test dim=0 colliding against dim=0, dim=1, dim=2, and dim=3 flexes."""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 0"/>
      <worldbody>
        <flexcomp name="p0" type="direct" dim="0" radius="0.02" mass="0.4"
                  point="0.0 0.0 0.0   0.3 0.0 0.025   0.6 0.0 0.025   0.9 0.0 0.085">
          <contact selfcollide="none"/>
        </flexcomp>
        <flexcomp name="p1" type="direct" dim="0" radius="0.02" mass="0.2"
                  point="0.03 0.0 0.0   0.09 0.0 0.0">
          <contact selfcollide="none"/>
        </flexcomp>
        <flexcomp name="rod" type="direct" dim="1" radius="0.01" mass="0.1"
                  point="0.25 0.0 0.0   0.35 0.0 0.0" element="0 1">
          <contact selfcollide="none"/>
        </flexcomp>
        <flexcomp name="tri" type="direct" dim="2" radius="0.01" mass="0.1"
                  point="0.55 -0.05 0.0   0.65 -0.05 0.0   0.60 0.05 0.0" element="0 1 2">
          <contact selfcollide="none"/>
        </flexcomp>
        <flexcomp name="tet" type="direct" dim="3" radius="0.01" mass="0.1"
                  point="0.85 -0.05 0.0   0.95 -0.05 0.0   0.90 0.05 0.0   0.90 0.0 0.07"
                  element="0 1 2 3">
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld, nconmax=256, njmax=512)
    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, 0] += 0.005  # perturb world 1 particle 0 toward p1
    d.qpos.assign(qpos)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos[w]
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)

    d.nacon.fill_(-1)
    d.contact.dist.fill_(wp.inf)
    d.contact.flex.fill_(-1)
    mjw.forward(m, d)

    n = int(d.nacon.numpy()[0])
    worldids = d.contact.worldid.numpy()[:n]
    flex = d.contact.flex.numpy()[:n]
    dist = d.contact.dist.numpy()[:n]
    w_dists = []
    for w, mjd_w in enumerate(mjds):
      c_pairs = sorted(
        (int(mjd_w.contact[i].flex[0]), int(mjd_w.contact[i].flex[1]), float(mjd_w.contact[i].dist))
        for i in range(mjd_w.ncon)
      )
      w_pairs = sorted((int(flex[i, 0]), int(flex[i, 1]), float(dist[i])) for i in range(n) if worldids[i] == w)
      self.assertEqual(len(c_pairs), 4)
      self.assertEqual(len(w_pairs), len(c_pairs))
      for c_row, w_row in zip(c_pairs, w_pairs):
        self.assertEqual(w_row[:2], c_row[:2])
        self.assertAlmostEqual(w_row[2], c_row[2], delta=1e-4)
      w_dists.append([r[2] for r in w_pairs])
    if nworld == 2:
      self.assertFalse(np.allclose(w_dists[0], w_dists[1]))

  @staticmethod
  def _visc_fixture(xml, viscosities, nworld=1, overrides=None):
    spec = mujoco.MjSpec.from_string(xml)
    for i, v in enumerate(viscosities):
      spec.flexes[i].viscosity = v
    mjm = spec.compile()
    if overrides:
      test_data.override_model(mjm, overrides)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    mjd.qacc_warmstart = mjd.qacc
    m = mjw.put_model(mjm)
    if overrides:
      test_data.override_model(m, overrides)
    d = mjw.put_data(mjm, mjd, nworld=nworld)
    return mjm, mjd, m, d

  # TODO(team): remove version check once mujoco >= 4.2.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.2.1"),
    "Requires MuJoCo >= 4.2.1",
  )
  @parameterized.parameters((1, 0.5), (2, 0.5), (2, 100.0))
  def test_flex_dim0_viscosity_parity(self, nworld, viscosity):
    """Test dim=0 SPH viscosity parity with MuJoCo C in unclipped and clipped regimes."""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
      <worldbody>
        <flexcomp name="blob" type="grid" count="3 3 2" spacing="0.022 0.022 0.022"
                  dim="0" radius="0.01" mass="0.36" pos="0 0 0.1">
          <contact contype="0" conaffinity="0" selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = self._visc_fixture(xml, [viscosity], nworld=nworld)
    self.assertTrue(m.has_flex_viscosity)
    np.testing.assert_allclose(m.flex_viscosity.numpy(), mjm.flex_viscosity, atol=1e-6)

    rng = np.random.default_rng(42)
    qpos = d.qpos.numpy().copy()
    qvel = np.zeros_like(d.qvel.numpy())
    base_vel = rng.uniform(-0.8, 0.8, size=mjm.nv).astype(np.float32)
    for w in range(nworld):
      qvel[w] = base_vel
    if nworld == 2:
      qpos[1] += rng.uniform(-0.003, 0.003, size=mjm.nq).astype(np.float32)
      qvel[1] += rng.uniform(-0.4, 0.4, size=mjm.nv).astype(np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos[w]
      mjd_w.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)

    d.qfrc_damper.fill_(wp.inf)
    d.qfrc_passive.fill_(wp.inf)
    mjw.forward(m, d)

    qfrc_damper_w = d.qfrc_damper.numpy()
    qfrc_passive_w = d.qfrc_passive.numpy()
    for w, mjd_w in enumerate(mjds):
      self.assertGreater(np.linalg.norm(mjd_w.qfrc_damper), 1e-2)
      np.testing.assert_allclose(
        qfrc_damper_w[w],
        mjd_w.qfrc_damper,
        rtol=1e-4,
        atol=1e-4,
        err_msg=f"qfrc_damper mismatch (w={w})",
      )
      np.testing.assert_allclose(
        qfrc_passive_w[w],
        mjd_w.qfrc_passive,
        rtol=1e-4,
        atol=1e-4,
        err_msg=f"qfrc_passive mismatch (w={w})",
      )
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_damper_w[0], qfrc_damper_w[1]))

    # Verify CUDA-graph capture and multi-step rollout parity.
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(10):
      for mjd_w in mjds:
        mujoco.mj_step(mjm, mjd_w)
      wp.capture_launch(capture.graph)

    qpos_w = d.qpos.numpy()
    qvel_w = d.qvel.numpy()
    for w, mjd_w in enumerate(mjds):
      np.testing.assert_allclose(
        qpos_w[w],
        mjd_w.qpos,
        rtol=1e-4,
        atol=1e-4,
        err_msg=f"qpos mismatch (w={w})",
      )
      np.testing.assert_allclose(
        qvel_w[w],
        mjd_w.qvel,
        rtol=1e-3,
        atol=1e-3,
        err_msg=f"qvel mismatch (w={w})",
      )
    if nworld == 2:
      self.assertFalse(np.allclose(qpos_w[0], qpos_w[1]))

  # TODO(team): remove version check once mujoco >= 4.2.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.2.1"),
    "Requires MuJoCo >= 4.2.1",
  )
  @parameterized.parameters(1, 2)
  def test_flex_dim0_viscosity_pinned_and_moving_body_parity(self, nworld):
    """Test dim=0 SPH viscosity with world-pinned and moving-body-pinned vertices."""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 0"/>
      <worldbody>
        <body name="dyn_w0" pos="0 0 0.02">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
        <body name="dyn_w1" pos="0.02 0 0.02">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
        <body name="wall" pos="0.5 0 0">
          <joint type="slide" axis="1 0 0"/>
          <joint type="hinge" axis="0 1 0"/>
          <inertial pos="0 0 0" mass="1.0" diaginertia="1e-2 1e-2 1e-2"/>
        </body>
        <body name="dyn_m0" pos="0.5 0 0.02">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
        <body name="dyn_m1" pos="0.52 0 0.02">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
      </worldbody>
      <deformable>
        <flex name="world_pin" dim="0" radius="0.01"
              body="world world dyn_w0 dyn_w1"
              vertex="0 0 0  0.02 0 0  0 0 0  0 0 0"
              element="0 1 2 3">
          <contact contype="0" conaffinity="0" selfcollide="none"/>
        </flex>
        <flex name="moving_pin" dim="0" radius="0.01"
              body="wall wall dyn_m0 dyn_m1"
              vertex="0 0 0  0.02 0 0  0 0 0  0 0 0"
              element="0 1 2 3">
          <contact contype="0" conaffinity="0" selfcollide="none"/>
        </flex>
      </deformable>
    </mujoco>
    """
    mjm, mjd, m, d = self._visc_fixture(xml, [0.8, 0.8], nworld=nworld)
    self.assertTrue(m.has_flex_viscosity)

    qvel = np.zeros_like(d.qvel.numpy())
    qvel[:, 0] = 1.0  # dyn_w0 vx
    qvel[:, 3] = 0.7  # dyn_w1 vx
    qvel[:, 6] = -0.3  # wall slide vx
    qvel[:, 7] = 0.5  # wall hinge omega_y
    qvel[:, 8] = 1.2  # dyn_m0 vx
    qvel[:, 11] = 0.9  # dyn_m1 vx
    if nworld == 2:
      qvel[1] *= 1.5
      qvel[1, 7] = -0.8
    d.qvel.assign(qvel)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)

    d.qfrc_damper.fill_(wp.inf)
    d.qfrc_passive.fill_(wp.inf)
    mjw.forward(m, d)

    qfrc_damper_w = d.qfrc_damper.numpy()
    qfrc_passive_w = d.qfrc_passive.numpy()
    for w, mjd_w in enumerate(mjds):
      # World-pinned particles drag dyn_w0/dyn_w1; moving wall experiences reaction force & torque.
      self.assertLess(mjd_w.qfrc_damper[0], -1e-3)
      self.assertGreater(abs(mjd_w.qfrc_damper[6]), 1e-3)
      self.assertGreater(abs(mjd_w.qfrc_damper[7]), 1e-5)
      np.testing.assert_allclose(qfrc_damper_w[w], mjd_w.qfrc_damper, rtol=1e-4, atol=1e-5)
      np.testing.assert_allclose(qfrc_passive_w[w], mjd_w.qfrc_passive, rtol=1e-4, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_damper_w[0], qfrc_damper_w[1]))

  # TODO(team): remove version check once mujoco >= 4.2.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.2.1"),
    "Requires MuJoCo >= 4.2.1",
  )
  def test_flex_dim0_viscosity_disable_damper(self):
    """Test DisableBit.DAMPER suppresses dim=0 SPH viscosity forces."""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 0">
        <flag damper="disable"/>
      </option>
      <worldbody>
        <flexcomp name="blob" type="grid" count="2 2 2" spacing="0.022 0.022 0.022"
                  dim="0" radius="0.01" mass="0.16" pos="0 0 0.1">
          <contact contype="0" conaffinity="0" selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = self._visc_fixture(xml, [2.0], nworld=1)
    qvel = np.linspace(-1.0, 1.0, mjm.nv, dtype=np.float32)
    mjd.qvel[:] = qvel
    d.qvel.assign(qvel[None, :])
    mujoco.mj_forward(mjm, mjd)
    d.qfrc_damper.fill_(wp.inf)
    mjw.forward(m, d)
    np.testing.assert_array_equal(mjd.qfrc_damper, np.zeros_like(mjd.qfrc_damper))
    np.testing.assert_array_equal(d.qfrc_damper.numpy()[0], np.zeros_like(mjd.qfrc_damper))

  # TODO(team): remove version check once mujoco >= 4.2.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.2.1"),
    "Requires MuJoCo >= 4.2.1",
  )
  @parameterized.parameters(1, 2)
  def test_flex_dim0_viscosity_spatial_hash_multiflex_offset_parity(self, nworld):
    """Test O(N) spatial hash viscosity with multiple flexes and large world offset."""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
      <worldbody>
        <flexcomp name="large_offset" type="grid" count="5 5 4" spacing="0.022 0.022 0.022"
                  dim="0" radius="0.01" mass="2.0" pos="100 -50 25">
          <contact contype="0" conaffinity="0" selfcollide="none"/>
        </flexcomp>
        <flexcomp name="second_visc" type="grid" count="3 3 2" spacing="0.015 0.015 0.015"
                  dim="0" radius="0.007" mass="0.36" pos="100 -50 25">
          <contact contype="0" conaffinity="0" selfcollide="none"/>
        </flexcomp>
        <flexcomp name="dry" type="grid" count="2 2 2" spacing="0.022 0.022 0.022"
                  dim="0" radius="0.01" mass="0.16" pos="100 -50 25">
          <contact contype="0" conaffinity="0" selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = self._visc_fixture(xml, [1.2, 3.0], nworld=nworld)
    self.assertTrue(m.has_flex_viscosity)

    rng = np.random.default_rng(7)
    qpos = d.qpos.numpy().copy()
    qvel = rng.uniform(-1.0, 1.0, size=(nworld, mjm.nv)).astype(np.float32)
    if nworld == 2:
      qpos[1] += rng.uniform(-0.004, 0.004, size=mjm.nq).astype(np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos[w]
      mjd_w.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)

    d.qfrc_damper.fill_(wp.inf)
    mjw.forward(m, d)

    qfrc_damper_w = d.qfrc_damper.numpy()
    for w, mjd_w in enumerate(mjds):
      self.assertGreater(np.linalg.norm(mjd_w.qfrc_damper), 1.0)
      # Dry flex (last 8*3 = 24 DOFs) must receive zero viscous force even though overlapping.
      np.testing.assert_array_equal(mjd_w.qfrc_damper[-24:], np.zeros(24))
      np.testing.assert_array_equal(qfrc_damper_w[w, -24:], np.zeros(24))
      # At |x| = 100 m, float32 ULP (~1.2e-5 m) is ~0.05% of particle spacing (0.022 m).
      np.testing.assert_allclose(qfrc_damper_w[w], mjd_w.qfrc_damper, rtol=3e-3, atol=5e-4)
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_damper_w[0], qfrc_damper_w[1]))

  # TODO(team): remove version check once mujoco >= 4.2.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.2.1"),
    "Requires MuJoCo >= 4.2.1",
  )
  @parameterized.parameters(1, 2)
  def test_flex_dim0_viscosity_mocap_and_welded_child_parity(self, nworld):
    """Test dim=0 SPH viscosity parity with mocap and massless welded-child bodies."""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 0"/>
      <worldbody>
        <body name="mc" mocap="true" pos="0 0 0">
          <inertial pos="0 0 0" mass="5.0" diaginertia="1e-2 1e-2 1e-2"/>
        </body>
        <body name="dyn_mc0" pos="0 0 0.02">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
        <body name="dyn_mc1" pos="0.02 0 0.02">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
        <body name="wall" pos="0.5 0 0">
          <joint type="slide" axis="1 0 0"/>
          <joint type="hinge" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="1.0" diaginertia="1e-2 1e-2 1e-2"/>
          <body name="wall_child" pos="0 0 0"/>
        </body>
        <body name="dyn_ch0" pos="0.5 0 0.02">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
        <body name="dyn_ch1" pos="0.52 0 0.02">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
      </worldbody>
      <deformable>
        <flex name="mocap_fluid" dim="0" radius="0.01"
              body="mc mc dyn_mc0 dyn_mc1"
              vertex="0 0 0  0.02 0 0  0 0 0  0 0 0"
              element="0 1 2 3">
          <contact contype="0" conaffinity="0" selfcollide="none"/>
        </flex>
        <flex name="welded_child_fluid" dim="0" radius="0.01"
              body="wall_child wall_child dyn_ch0 dyn_ch1"
              vertex="0 0.01 0  0.02 -0.01 0  0 0 0  0 0 0"
              element="0 1 2 3">
          <contact contype="0" conaffinity="0" selfcollide="none"/>
        </flex>
      </deformable>
    </mujoco>
    """
    mjm, mjd, m, d = self._visc_fixture(xml, [0.8, 0.8], nworld=nworld)

    mc_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "mc")
    wall_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "wall")
    child_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "wall_child")
    self.assertEqual(mjm.body_weldid[mc_id], mc_id)
    self.assertEqual(mjm.body_dofnum[mc_id], 0)
    self.assertEqual(mjm.body_mass[child_id], 0.0)
    self.assertEqual(mjm.body_weldid[child_id], wall_id)

    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qvel[0] = np.array([1.2, 0.0, 0.0, 1.2, 0.0, 0.0, 0.1, -0.2, 1.5, 0.2, 0.0, 1.1, -0.3, 0.0], dtype=np.float32)
    if nworld == 2:
      qvel[1] = -0.7 * qvel[0]
    d.qvel.assign(qvel)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)

    d.qfrc_damper.fill_(wp.inf)
    d.qfrc_passive.fill_(wp.inf)
    mjw.forward(m, d)

    qfrc_damper_w = d.qfrc_damper.numpy()
    qfrc_passive_w = d.qfrc_passive.numpy()
    for w, mjd_w in enumerate(mjds):
      # Mocap-pinned particles drag dyn_mc0; welded child transmits reaction force & torque to wall.
      self.assertGreater(abs(mjd_w.qfrc_damper[0]), 1e-3)
      self.assertGreater(abs(mjd_w.qfrc_damper[6]), 1e-3)
      self.assertGreater(abs(mjd_w.qfrc_damper[7]), 1e-5)
      np.testing.assert_allclose(qfrc_damper_w[w], mjd_w.qfrc_damper, rtol=1e-4, atol=1e-5)
      np.testing.assert_allclose(qfrc_passive_w[w], mjd_w.qfrc_passive, rtol=1e-4, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_damper_w[0], qfrc_damper_w[1]))

  # TODO(team): remove version check once mujoco >= 4.2.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.2.1"),
    "Requires MuJoCo >= 4.2.1",
  )
  @parameterized.product(nworld=(1, 2), solver=("CG", "Newton"))
  def test_flex_dim0_viscosity_discrete_parity(self, nworld, solver):
    """Implicit discrete SPH viscosity matches MuJoCo C across CG, Newton, and inverse dynamics."""
    xml = f"""
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="discrete"
              solver="{solver}" tolerance="1e-10" iterations="300"/>
      <worldbody>
        <geom type="plane" size="1 1 0.1"/>
        <body name="arm" pos="0 0 0.01">
          <joint name="hinge" type="hinge" axis="0 0 1"/>
          <inertial pos="0.01 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
        <body name="p1" pos="0.02 0 0.01">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
        <body name="p2" pos="0.01 0.02 0.01">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
      </worldbody>
      <deformable>
        <flex name="f" dim="0" radius="0.01" body="world arm p1 p2"
              vertex="0 0 0.01  0.01 0 0.01  0.02 0 0.01  0.01 0.02 0.01"
              element="0 1 2 3"/>
      </deformable>
    </mujoco>
    """
    mjm, _, m, d = self._visc_fixture(xml, [50.0], nworld=nworld)

    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qvel[0] = np.array([2.5, 1.2, -0.8, 0.5, -1.5, 0.9, -0.4], dtype=np.float32)
    if nworld == 2:
      qvel[1] = np.array([-1.5, -0.6, 1.1, -0.3, 0.7, -1.2, 0.6], dtype=np.float32)
    d.qvel.assign(qvel)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)

    d.qfrc_damper.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    qfrc_damper_w = d.qfrc_damper.numpy()
    qacc_w = d.qacc.numpy()
    for w, mjd_w in enumerate(mjds):
      np.testing.assert_allclose(qfrc_damper_w[w], mjd_w.qfrc_damper, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qacc_w[w], mjd_w.qacc, rtol=1e-3, atol=1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_damper_w[0], qfrc_damper_w[1]))
      self.assertFalse(np.allclose(qacc_w[0], qacc_w[1]))

    # Verify discrete inverse dynamics parity as well.
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_INVDISCRETE
    m.opt.enableflags |= int(mjw.EnableBit.INVDISCRETE)
    qacc_inv = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qacc_inv[0] = np.array([1.0, -0.5, 0.2, 0.3, -0.4, 0.1, -0.8], dtype=np.float32)
    if nworld == 2:
      qacc_inv[1] = np.array([-0.6, 0.9, -0.5, -0.4, 0.2, -0.7, 0.7], dtype=np.float32)
    d.qacc.assign(qacc_inv)
    d.qfrc_inverse.fill_(wp.inf)
    mjw.inverse(m, d)
    qfrc_inv_w = d.qfrc_inverse.numpy()
    for w, mjd_w in enumerate(mjds):
      mjd_w.qacc[:] = qacc_inv[w]
      mujoco.mj_inverse(mjm, mjd_w)
      np.testing.assert_allclose(qfrc_inv_w[w], mjd_w.qfrc_inverse, rtol=1e-3, atol=1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_inv_w[0], qfrc_inv_w[1]))

  # TODO(team): remove version check once mujoco >= 4.2.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.2.1"),
    "Requires MuJoCo >= 4.2.1",
  )
  @parameterized.parameters(1, 2)
  def test_flex_dim0_viscosity_discrete_free_joint_parity(self, nworld):
    """Contact-free free-joint bodies coupled by dim=0 SPH viscosity skip decoupled free-gyro."""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 0" integrator="discrete"
              solver="CG" tolerance="1e-10" iterations="300"/>
      <worldbody>
        <body name="p0" pos="0 0 0">
          <freejoint/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 2e-5 3e-5"/>
        </body>
        <body name="p1" pos="0.02 0 0">
          <freejoint/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 2e-5 3e-5"/>
        </body>
      </worldbody>
      <deformable>
        <flex name="f" dim="0" radius="0.01" body="p0 p1"
              vertex="0 0 0  0.02 0 0" element="0 1"/>
      </deformable>
    </mujoco>
    """
    mjm, _, m, d = self._visc_fixture(xml, [50.0], nworld=nworld)

    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qvel[0] = np.array([1.2, -0.5, 0.3, 0.8, -0.4, 0.2, -0.9, 0.4, -0.2, -0.3, 0.6, -0.5], dtype=np.float32)
    if nworld == 2:
      qvel[1] = np.array([-0.7, 0.8, -0.4, -0.5, 0.3, -0.6, 0.5, -0.7, 0.6, 0.4, -0.2, 0.9], dtype=np.float32)
    d.qvel.assign(qvel)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)

    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    qacc_w = d.qacc.numpy()
    for w, mjd_w in enumerate(mjds):
      np.testing.assert_allclose(qacc_w[w], mjd_w.qacc, rtol=1e-3, atol=1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(qacc_w[0], qacc_w[1]))

    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_INVDISCRETE
    m.opt.enableflags |= int(mjw.EnableBit.INVDISCRETE)
    qacc_inv = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qacc_inv[0] = np.array([1.0, -0.5, 0.2, 0.3, -0.4, 0.1, -0.8, 0.6, -0.3, -0.2, 0.5, -0.1], dtype=np.float32)
    if nworld == 2:
      qacc_inv[1] = np.array([-0.6, 0.9, -0.5, -0.4, 0.2, -0.7, 0.7, -0.3, 0.4, 0.5, -0.6, 0.8], dtype=np.float32)
    d.qacc.assign(qacc_inv)
    d.qfrc_inverse.fill_(wp.inf)
    mjw.inverse(m, d)
    qfrc_inv_w = d.qfrc_inverse.numpy()
    for w, mjd_w in enumerate(mjds):
      mjd_w.qacc[:] = qacc_inv[w]
      mujoco.mj_inverse(mjm, mjd_w)
      np.testing.assert_allclose(qfrc_inv_w[w], mjd_w.qfrc_inverse, rtol=1e-3, atol=1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(qfrc_inv_w[0], qfrc_inv_w[1]))

  # TODO(team): remove version check once mujoco >= 4.2.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.2.1"),
    "Requires MuJoCo >= 4.2.1",
  )
  def test_flex_dim0_viscosity_discrete_newton_deterministic_atomics(self):
    """Row-parallel deterministic metric H matches non-deterministic Newton and handles large clouds."""
    # 1. Articulated shared-ancestor chain + unpinned particles with DeterminismType.ATOMICS.
    xml_chain = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="discrete"
              solver="Newton" tolerance="1e-10" iterations="100"/>
      <worldbody>
        <geom type="plane" size="1 1 0.1"/>
        <body name="link1" pos="0 0 0.02">
          <joint name="j1" type="hinge" axis="0 0 1"/>
          <inertial pos="0.005 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
          <body name="link2" pos="0.01 0 0">
            <joint name="j2" type="hinge" axis="0 1 0"/>
            <inertial pos="0.005 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
          </body>
        </body>
        <body name="p0" pos="0.02 0 0.02">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
        <body name="p1" pos="0.01 0.018 0.02">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
        </body>
      </worldbody>
      <deformable>
        <flex name="f" dim="0" radius="0.01" body="world link1 link2 p0 p1"
              vertex="0 0 0.02  0.005 0 0.02  0.012 0 0.02  0.02 0 0.02  0.01 0.018 0.02"
              element="0 1 2 3 4"/>
      </deformable>
    </mujoco>
    """
    mjm, _, m, d = self._visc_fixture(xml_chain, [50.0], nworld=2)
    qvel = np.array(
      [
        [1.5, -1.1, 0.8, -0.6, 0.4, -0.9, 0.7, -0.3],
        [-0.8, 0.9, -0.5, 0.7, -0.3, 0.6, -0.4, 0.5],
      ],
      dtype=np.float32,
    )
    d.qvel.assign(qvel)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    qacc_nondet = d.qacc.numpy().copy()

    m.opt.deterministic = int(types.DeterminismType.ATOMICS)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    qacc_det = d.qacc.numpy().copy()
    np.testing.assert_allclose(qacc_det, qacc_nondet, rtol=1e-5, atol=1e-5)

    for w in range(2):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjd_w)
      np.testing.assert_allclose(qacc_det[w], mjd_w.qacc, rtol=1e-3, atol=1e-3)

    # 2. Large particle count (512 vertices, nv=1536) where an O(nflexvert * nv^2)
    # scatter bound would exceed Warp's 2^31-1 deterministic scatter capacity.
    xml_large = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="discrete"
              solver="Newton" tolerance="1e-6" iterations="20"/>
      <worldbody>
        <flexcomp name="cloud" type="grid" dim="0" count="8 8 8"
                  spacing="0.022 0.022 0.022" radius="0.01" mass="0.5"
                  pos="0 0 0.2">
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm_l, _, m_l, d_l = self._visc_fixture(xml_large, [10.0], nworld=1)
    self.assertEqual(m_l.nflexvert, 512)
    self.assertEqual(m_l.nv, 1536)
    rng = np.random.default_rng(0)
    d_l.qvel.assign(rng.normal(scale=0.2, size=(1, mjm_l.nv)).astype(np.float32))
    m_l.opt.deterministic = int(types.DeterminismType.ATOMICS)
    d_l.qacc.fill_(wp.inf)
    mjw.forward(m_l, d_l)
    qacc_l_det = d_l.qacc.numpy().copy()
    self.assertTrue(np.all(np.isfinite(qacc_l_det)))

    # Verify row-parallel CSR metric H (+ qH diagonal) matches mul_add action on a random vector.
    sph_state = sph.sph_build_state(m_l, d_l)
    h_mat = wp.zeros((1, m_l.nv, m_l.nv), dtype=float, device=d_l.qacc.device)
    done = wp.zeros(1, dtype=bool, device=d_l.qacc.device)
    sph.flex_visc_add_metric_h(m_l, d_l, h_mat, done, sph_state=sph_state)
    qh_visc = wp.zeros((1, m_l.nC), dtype=float, device=d_l.qacc.device)
    sph.flex_visc_add_qH_diag(m_l, d_l, qh_visc, sph_state=sph_state)
    diag_idx = mjm_l.M_rowadr + mjm_l.M_rownnz - 1
    h_np = h_mat.numpy()[0]
    h_full = h_np + h_np.T + np.diag(qh_visc.numpy()[0, diag_idx])
    vec_np = rng.normal(scale=1.0, size=(1, m_l.nv)).astype(np.float32)
    vec_wp = wp.array(vec_np, dtype=float, device=d_l.qacc.device)
    res_wp = wp.zeros((1, m_l.nv), dtype=float, device=d_l.qacc.device)
    sph.flex_visc_mul_add(m_l, d_l, res_wp, vec_wp, sph_state=sph_state)
    res_np = res_wp.numpy()[0]
    self.assertTrue(np.all(np.isfinite(h_full)))
    self.assertGreater(float(np.abs(res_np).max()), 0.0)
    np.testing.assert_allclose(h_full @ vec_np[0], res_np, rtol=1e-4, atol=1e-5)

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters(1, 2)
  def test_flex_dim0_viscosity_islands(self, nworld):
    """Test viscous dim=0 clusters stay separate under implicitfast and merge under discrete."""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <flexcomp name="fluid" type="direct" dim="0" radius="0.01" mass="0.04"
                  point="0 0 0.008  0.02 0 0.008  2 0 0.008  2.02 0 0.008">
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = self._visc_fixture(xml, [1.0], nworld=nworld)
    mjd_list = [mujoco.MjData(mjm) for _ in range(nworld)]
    if nworld == 2:
      # Lift first particle off the floor in world 1 so worlds have distinct contact counts.
      qpos = d.qpos.numpy()
      qpos[1, 2] += 0.5
      d.qpos.assign(qpos)
      mjd_list[1].qpos[2] += 0.5

    for w in range(nworld):
      mujoco.mj_forward(mjm, mjd_list[w])
    mjw.forward(m, d)
    d.nisland.fill_(-1)
    mjw.island(m, d)
    nisland_w = d.nisland.numpy()
    for w in range(nworld):
      self.assertGreater(mjd_list[w].nisland, 1)
      self.assertEqual(int(nisland_w[w]), mjd_list[w].nisland)
    if nworld == 2:
      self.assertNotEqual(int(nisland_w[0]), int(nisland_w[1]))

    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    m.opt.integrator = mjw.IntegratorType.DISCRETE
    for w in range(nworld):
      mujoco.mj_forward(mjm, mjd_list[w])
    mjw.forward(m, d)
    d.nisland.fill_(-1)
    mjw.island(m, d)
    nisland_w = d.nisland.numpy()
    for w in range(nworld):
      self.assertEqual(mjd_list[w].nisland, 1)
      self.assertEqual(int(nisland_w[w]), 1)

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters(1, 2)
  def test_flex_dim0_viscosity_discrete_ipc_multistep(self, nworld):
    """Test in-place sph_state refresh across multi-step discrete IPC (including njmax=0)."""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="discrete"
              solver="Newton" tolerance="1e-6" iterations="50">
        <flag ipc="enable"/>
      </option>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <flexcomp name="cloth" type="grid" dim="2" count="2 2 1"
                  spacing="0.05 0.05 0.05" radius="0.005" mass="0.04"
                  pos="0 0 0.008">
          <elasticity young="1e3" poisson="0.2" thickness="0.002"/>
          <contact selfcollide="none"/>
        </flexcomp>
        <flexcomp name="particles" type="direct" dim="0" radius="0.01" mass="0.02"
                  point="1.0 0.0 0.2  1.028 0.0 0.2">
          <contact contype="0" conaffinity="0" selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, _, m, d = self._visc_fixture(xml, [0.0, 80.0], nworld=nworld)
    # Move the two particles toward each other from outside h=0.025 into interaction range.
    p0_dof = int(mjm.body_dofadr[mjm.flex_vertbodyid[mjm.flex_vertadr[1]]])
    p1_dof = int(mjm.body_dofadr[mjm.flex_vertbodyid[mjm.flex_vertadr[1] + 1]])
    qvel_init = np.zeros((nworld, mjm.nv), dtype=np.float64)
    qvel_init[0, p0_dof] = 1.0
    qvel_init[0, p1_dof] = -1.0
    if nworld == 2:
      qvel_init[1, p0_dof] = 1.5
      qvel_init[1, p1_dof] = -0.5
    mjd_list = [mujoco.MjData(mjm) for _ in range(nworld)]
    for w in range(nworld):
      mjd_list[w].qvel[:] = qvel_init[w]
    d.qvel.assign(qvel_init.astype(np.float32))
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2:12:3] += 0.003
      d.qpos.assign(qpos)
      mjd_list[1].qpos[2:12:3] += 0.003

    for _ in range(6):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjd_list[w])
      mjw.step(m, d)

    for w in range(nworld):
      np.testing.assert_allclose(d.qpos.numpy()[w], mjd_list[w].qpos, rtol=1e-3, atol=1e-3)
      np.testing.assert_allclose(d.qvel.numpy()[w], mjd_list[w].qvel, rtol=2e-3, atol=2e-3)
    # Confirm viscosity actually slowed the approaching particles once inside h.
    self.assertLess(abs(float(d.qvel.numpy()[0, p0_dof])), 0.95)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qvel.numpy()[0], d.qvel.numpy()[1]))

    # Also verify njmax=0 IPC path refreshes sph_state in-place without entering _solve.
    xml_nf = xml.replace('<geom name="floor" type="plane" size="5 5 0.1"/>', "")
    mjm_nf, mjd_nf0, m_nf, _ = self._visc_fixture(xml_nf, [0.0, 80.0], nworld=nworld)
    mjd_nf_list = [mujoco.MjData(mjm_nf) for _ in range(nworld)]
    for w in range(nworld):
      mjd_nf_list[w].qvel[:] = qvel_init[w]
    d_nf = mjw.put_data(mjm_nf, mjd_nf0, nworld=nworld, njmax=0)
    d_nf.qvel.assign(qvel_init.astype(np.float32))
    for _ in range(6):
      for w in range(nworld):
        mujoco.mj_step(mjm_nf, mjd_nf_list[w])
      mjw.step(m_nf, d_nf)
    for w in range(nworld):
      np.testing.assert_allclose(d_nf.qpos.numpy()[w], mjd_nf_list[w].qpos, rtol=1e-3, atol=1e-3)
      np.testing.assert_allclose(d_nf.qvel.numpy()[w], mjd_nf_list[w].qvel, rtol=2e-3, atol=2e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(d_nf.qvel.numpy()[0], d_nf.qvel.numpy()[1]))

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters((1, ConeType.PYRAMIDAL), (2, ConeType.ELLIPTIC))
  def test_flex_dim0_adhesion_parity(self, nworld, cone):
    """Test dim=0 contact adhesion parity vs MuJoCo C across self, cross-flex, and geom contacts."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" solver="CG"/>
        <worldbody>
          <!-- Sticky plane for vert-only geom-flex contact (equal priority sum) -->
          <geom name="floor" type="plane" size="10 10 0.1" adhesion="0.1" priority="1"/>
          <!-- Higher-priority non-stick sphere overrides flex adhesion to 0 -->
          <geom name="g_ns" type="sphere" size="0.05" pos="1 0 0.05" adhesion="0" priority="3"/>

          <!-- Multi-particle dim=0 probes: v0 plane in-gap, v1 g_ns, v2 c_b, v3 tri -->
          <flexcomp name="p0" type="direct" dim="0" radius="0.02" mass="0.2"
                    point="0 0 0.023  1 0.065 0.05  5 0 0.5  6.01 0.02 0.522">
            <contact selfcollide="none" adhesion="150" gap="0.006" priority="1"/>
          </flexcomp>

          <!-- Cross-flex dim=0 with different radius (v1 distant to avoid flex_rigid) -->
          <flexcomp name="c_b" type="direct" dim="0" radius="0.03" mass="0.1"
                    point="5.042 0 0.5  5.3 0 0.5">
            <contact selfcollide="none" adhesion="200" priority="1"/>
          </flexcomp>

          <!-- Adhesive dim=0 self-collision: (0,1) penetrating (dim=3), (2,3) in-gap (dim=1), (4,5) beyond 2*gap -->
          <flexcomp name="wet_self" type="direct" dim="0" radius="0.02" mass="0.12"
                    point="2 0 0.5     2.035 0 0.5
                           2.5 0 0.5   2.544 0 0.5
                           3.0 0 0.5   3.056 0 0.5">
            <contact selfcollide="auto" condim="3" gap="0.005" adhesion="250"/>
          </flexcomp>

          <!-- Dry dim=0 with margin > 0 and gap > 0: (0,1) active within 2*margin, (2,3) excluded in-gap, (4,5) beyond -->
          <flexcomp name="dry_self" type="direct" dim="0" radius="0.02" mass="0.12"
                    point="4 0 0.5     4.042 0 0.5
                           4.5 0 0.5   4.548 0 0.5
                           4.8 0 0.5   4.856 0 0.5">
            <contact selfcollide="auto" condim="3" margin="0.002" gap="0.005" adhesion="0"/>
          </flexcomp>

          <!-- Non-IPC dim=2: only dim=0 contributes; force distributes to triangle vertices -->
          <flexcomp name="tri" type="direct" dim="2" radius="0.01" mass="0.15"
                    point="6 -0.1 0.5  6.1 0.1 0.5  5.9 0.1 0.5" element="0 1 2">
            <contact adhesion="999"/>
            <edge equality="true"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=256,
      njmax=1024,
      overrides={"opt.cone": cone},
    )
    self.assertTrue(m.flg_adhesion)

    qpos = d.qpos.numpy().copy()
    if nworld == 2:
      qpos[1, 2] -= 0.002  # vary p0[0] plane gap depth in world 1
      qpos[1, 18 + 6 + 0] += 0.002  # vary wet_self in-gap distance
    d.qpos.assign(qpos)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos[w]
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)

    _reset_flex_contacts(d)
    d.contact.flex.fill_(-1)
    d.contact.dim.fill_(-1)
    d.contact.includemargin.fill_(wp.inf)
    d.contact.adhesion.fill_(wp.inf)
    d.qfrc_adhesion.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)

    n = int(d.nacon.numpy()[0])
    wids = d.contact.worldid.numpy()[:n]
    geom = d.contact.geom.numpy()[:n]
    flex = d.contact.flex.numpy()[:n]
    elem = d.contact.elem.numpy()[:n]
    vert = d.contact.vert.numpy()[:n]
    dim = d.contact.dim.numpy()[:n]
    dist = d.contact.dist.numpy()[:n]
    includemargin = d.contact.includemargin.numpy()[:n]
    adh = d.contact.adhesion.numpy()[:n]

    cids = wp.array(np.arange(n, dtype=np.int32), dtype=int)
    w_forces = wp.empty(n, dtype=wp.spatial_vector)
    w_forces.fill_(wp.spatial_vector(wp.inf, wp.inf, wp.inf, wp.inf, wp.inf, wp.inf))
    mjw.contact_force(m, d, cids, False, w_forces)
    w_forces_np = w_forces.numpy()

    def _norm_key(g0, f0, f1, e0, e1, v1):
      if f0 >= 0 and f0 == f1 and e0 > e1:
        e0, e1 = e1, e0
      return (int(g0), int(f0), int(f1), int(e0), int(e1), int(v1))

    def _key_c(c):
      return _norm_key(c.geom[0], c.flex[0], c.flex[1], c.elem[0], c.elem[1], c.vert[1])

    def _key_w(i):
      return _norm_key(geom[i, 0], flex[i, 0], flex[i, 1], elem[i, 0], elem[i, 1], vert[i, 1])

    for w, mjd_w in enumerate(mjds):
      c_map = {_key_c(mjd_w.contact[i]): i for i in range(mjd_w.ncon)}
      w_map = {_key_w(i): i for i in range(n) if wids[i] == w}
      self.assertEqual(set(w_map.keys()), set(c_map.keys()))
      self.assertEqual(len(c_map), 8)
      for key, ci in c_map.items():
        wi = w_map[key]
        cc = mjd_w.contact[ci]
        self.assertEqual(int(dim[wi]), int(cc.dim), key)
        self.assertAlmostEqual(float(dist[wi]), float(cc.dist), delta=1e-4, msg=key)
        self.assertAlmostEqual(float(includemargin[wi]), float(cc.includemargin), delta=1e-6, msg=key)
        self.assertAlmostEqual(float(adh[wi]), float(cc.adhesion), delta=1e-5, msg=key)
        cf = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(mjm, mjd_w, ci, cf)
        np.testing.assert_allclose(w_forces_np[wi], cf, atol=2e-3, rtol=2e-3, err_msg=str(key))

    qacc_np = d.qacc.numpy()
    np.testing.assert_allclose(d.qfrc_adhesion.numpy(), np.stack([md.qfrc_adhesion for md in mjds]), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(qacc_np, np.stack([md.qacc for md in mjds]), atol=5e-2, rtol=2e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(qacc_np[0], qacc_np[1]))

    for _ in range(5):
      for mjd_w in mjds:
        mujoco.mj_step(mjm, mjd_w)
      mjw.step(m, d)
    np.testing.assert_allclose(d.qpos.numpy(), np.stack([md.qpos for md in mjds]), atol=2e-4, rtol=1e-3)
    np.testing.assert_allclose(d.qvel.numpy(), np.stack([md.qvel for md in mjds]), atol=2e-3, rtol=2e-3)

    # Verify DeterminismType.ATOMICS on mixed flex model.
    m.opt.determinism = int(types.DeterminismType.ATOMICS)
    d.qpos.assign(qpos)
    d.qvel.zero_()
    mjw.forward(m, d)
    ref_qfrc = d.qfrc_adhesion.numpy().copy()
    d.qfrc_adhesion.fill_(wp.inf)
    mjw.forward(m, d)
    np.testing.assert_array_equal(d.qfrc_adhesion.numpy(), ref_qfrc)

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  def test_flex_dim0_adhesion_only_and_disable_contact(self):
    """Test pure dim=0 adhesion fast path, ATOMICS determinism, and DisableBit.CONTACT."""
    _, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.002" gravity="0 0 -9.81"/>
        <worldbody>
          <flexcomp name="pts" type="direct" dim="0" radius="0.02" mass="0.04"
                    point="0 0 0  0 0 -0.044">
            <pin id="0"/>
            <contact selfcollide="auto" gap="0.005" adhesion="200"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nconmax=64,
      njmax=128,
    )
    m.opt.determinism = int(types.DeterminismType.ATOMICS)
    d.qfrc_adhesion.fill_(wp.inf)
    mjw.forward(m, d)
    expected = 2.0 * 200.0 * np.pi * 0.02 * 0.02
    np.testing.assert_allclose(d.qfrc_adhesion.numpy()[0], [0.0, 0.0, expected], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(d.qfrc_adhesion.numpy()[0], mjd.qfrc_adhesion, atol=1e-4, rtol=1e-4)

    m.opt.disableflags |= int(DisableBit.CONTACT)
    mjw.forward(m, d)
    np.testing.assert_array_equal(d.qfrc_adhesion.numpy()[0], np.zeros(3, dtype=np.float32))

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  def test_flex_dim0_adhesion_interp_parity(self):
    """Test dim=0 contact adhesion force distribution onto an interpolated trilinear 3D flex."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.002" gravity="0 0 -9.81"/>
        <worldbody>
          <flexcomp name="block" type="grid" count="2 2 2" spacing="0.1 0.1 0.1"
                    dim="3" dof="trilinear" cellcount="1 1 1" radius="0.01" mass="0.5"
                    pos="0 0 0">
            <elasticity young="1e4" poisson="0.2"/>
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="pts" type="direct" dim="0" radius="0.02" mass="0.04"
                    point="0.01 -0.02 0.072  0.5 0.5 0.5">
            <contact selfcollide="none" adhesion="300"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nconmax=64,
      njmax=256,
    )
    self.assertGreater(m.nflexnode, 0)
    self.assertGreater(mjd.ncon, 0)
    d.qfrc_adhesion.fill_(wp.inf)
    mjw.forward(m, d)
    np.testing.assert_allclose(d.qfrc_adhesion.numpy()[0], mjd.qfrc_adhesion, atol=1e-4, rtol=1e-4)

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.product(
    integrator=["implicitfast", "discrete"],
    nworld=[1, 2],
  )
  def test_flex_dim0_fluid_primal_parity(self, integrator, nworld):
    """Test matrix-free primal CG fluid incompressibility parity against C MuJoCo."""
    xml = f"""
    <mujoco>
      <option integrator="{integrator}"/>
      <worldbody>
        <geom name="floor" type="box" pos="0 0 -0.01" size="0.06 0.06 0.01" condim="1"/>
        <geom name="px" type="box" pos="0.041 0 0.08" size="0.01 0.06 0.08" condim="1"/>
        <geom name="nx" type="box" pos="-0.041 0 0.08" size="0.01 0.06 0.08" condim="1"/>
        <geom name="py" type="box" pos="0 0.041 0.08" size="0.06 0.01 0.08" condim="1"/>
        <geom name="ny" type="box" pos="0 -0.041 0.08" size="0.06 0.01 0.08" condim="1"/>
        <flexcomp name="water" type="grid" dim="0" count="3 3 3"
                  spacing="0.02 0.02 0.02" pos="0 0 0.031" radius="0.01" mass="0.216">
          <contact selfcollide="none" condim="1" priority="1"/>
        </flexcomp>
        <body name="piston" pos="0 0 0.075">
          <joint name="pz" type="slide"/>
          <geom type="box" size="0.030 0.030 0.012" mass="1.0" condim="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="press" joint="pz"/>
      </actuator>
    </mujoco>
    """
    spec = mujoco.MjSpec.from_string(xml)
    spec.flexes[0].restdensity = 1000.0
    if integrator == "discrete":
      spec.flexes[0].viscosity = 0.01
    mjm = spec.compile()
    m = mjw.put_model(mjm)
    self.assertTrue(m.has_flex_pressure)
    np.testing.assert_allclose(m.flex_restdensity.numpy(), mjm.flex_restdensity, atol=1e-5)

    d = mjw.make_data(mjm, nworld=nworld, nconmax=128, njmax=256)
    rng = np.random.default_rng(13)
    qpos_base = mjm.qpos0.copy()
    # Compress initial cloud by 15% around its center so fluid pressure is active on step 1.
    center = np.array([0.0, 0.0, 0.031])
    for i in range(mjm.flex_vertnum[0]):
      b = int(mjm.flex_vertbodyid[i])
      qa = int(mjm.jnt_qposadr[mjm.body_jntadr[b]])
      qpos_base[qa : qa + 3] = -0.15 * (mjm.body_pos[b] - center)
    qpos0 = np.tile(qpos_base, (nworld, 1)).astype(np.float32)
    qvel0 = np.zeros((nworld, mjm.nv), dtype=np.float32)
    if nworld == 2:
      qvel0[1] = rng.uniform(-0.15, 0.15, size=mjm.nv).astype(np.float32)
    d.qpos.assign(qpos0)
    d.qvel.assign(qvel0)
    ctrl = np.full((nworld, mjm.nu), -10.0, dtype=np.float32)
    d.ctrl.assign(ctrl)

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos0[w]
      mjd_w.qvel[:] = qvel0[w]
      mjd_w.ctrl[:] = ctrl[w]
      mjds.append(mjd_w)

    for _ in range(5):
      for mjd_w in mjds:
        mujoco.mj_step(mjm, mjd_w)
      mjw.step(m, d)

    qpos_w = d.qpos.numpy()
    qvel_w = d.qvel.numpy()
    qacc_w = d.qacc.numpy()
    for w, mjd_w in enumerate(mjds):
      self.assertGreater(np.linalg.norm(mjd_w.qfrc_constraint), 1.0)
      np.testing.assert_allclose(qpos_w[w], mjd_w.qpos, rtol=1e-3, atol=2e-4)
      np.testing.assert_allclose(qvel_w[w], mjd_w.qvel, rtol=5e-3, atol=5e-3)
      np.testing.assert_allclose(qacc_w[w], mjd_w.qacc, rtol=2e-2, atol=5e-2)
    if nworld == 2:
      self.assertFalse(np.allclose(qpos_w[0], qpos_w[1]))

    # Verify inverse dynamics parity (stateless fluid + contact constraint forces).
    for mjd_w in mjds:
      mujoco.mj_forward(mjm, mjd_w)
      mujoco.mj_inverse(mjm, mjd_w)
    mjw.forward(m, d)
    mjw.inverse(m, d)
    qfrc_con_inv = d.qfrc_constraint.numpy()
    qfrc_inv = d.qfrc_inverse.numpy()
    for w, mjd_w in enumerate(mjds):
      np.testing.assert_allclose(qfrc_con_inv[w], mjd_w.qfrc_constraint, rtol=1e-2, atol=1e-2)
      np.testing.assert_allclose(qfrc_inv[w], mjd_w.qfrc_inverse, rtol=2e-2, atol=5e-2)

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  def test_flex_dim0_fluid_edge_cases(self):
    """Test fluid primal CG with njmax=0, sparse nefc=0, timestep=0, iterations=0, and skip."""
    xml = """
    <mujoco>
      <option timestep="0.002" gravity="0 0 0" integrator="discrete"/>
      <worldbody>
        <flexcomp name="water" type="grid" dim="0" count="3 3 3"
                  spacing="0.02 0.02 0.02" pos="0 0 0.05" radius="0.01" mass="0.216">
          <contact selfcollide="none" contype="0" conaffinity="0"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    spec = mujoco.MjSpec.from_string(xml)
    spec.flexes[0].restdensity = 1000.0
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    center = np.array([0.0, 0.0, 0.05])
    for i in range(mjm.flex_vertnum[0]):
      b = int(mjm.flex_vertbodyid[i])
      qa = int(mjm.jnt_qposadr[mjm.body_jntadr[b]])
      mjd.qpos[qa : qa + 3] = -0.2 * (mjm.body_pos[b] - center)

    # njmax == 0 (fluid-only, zero efc rows): forward + inverse parity.
    m = mjw.put_model(mjm)
    d0 = mjw.put_data(mjm, mjd, nworld=1, nconmax=0, njmax=0)
    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d0)
    self.assertGreater(np.linalg.norm(mjd.qfrc_constraint), 0.1)
    np.testing.assert_allclose(d0.qacc.numpy()[0], mjd.qacc, rtol=1e-2, atol=2e-2)
    np.testing.assert_allclose(d0.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, rtol=1e-2, atol=2e-2)
    mujoco.mj_inverse(mjm, mjd)
    mjw.inverse(m, d0)
    np.testing.assert_allclose(d0.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, rtol=1e-2, atol=2e-2)

    # Sparse world with njmax > 0 and nefc == 0: stale qfrc_constraint must be cleared.
    d_sp = mjw.put_data(mjm, mjd, nworld=2, nconmax=16, njmax=32)
    d_sp.qfrc_constraint.fill_(999.0)
    mjw.forward(m, d_sp)
    np.testing.assert_allclose(d_sp.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, rtol=1e-2, atol=2e-2)

    # skip mask: skipped world's qacc and qfrc_constraint must remain untouched.
    d_sk = mjw.put_data(mjm, mjd, nworld=2, nconmax=16, njmax=32)
    mjw.fwd_position(m, d_sk)
    mjw.fwd_velocity(m, d_sk)
    mjw.fwd_actuation(m, d_sk)
    mjw.fwd_acceleration(m, d_sk)
    qacc_sentinel = np.full((2, mjm.nv), 7.5, dtype=np.float32)
    qfrc_sentinel = np.full((2, mjm.nv), -3.25, dtype=np.float32)
    d_sk.qacc.assign(qacc_sentinel)
    d_sk.qfrc_constraint.assign(qfrc_sentinel)
    skip = wp.array(np.array([0, 1], dtype=np.int32), dtype=int)
    mjw._src.solver.solve(m, d_sk, skip=skip)
    np.testing.assert_array_equal(d_sk.qacc.numpy()[1], qacc_sentinel[1])
    np.testing.assert_array_equal(d_sk.qfrc_constraint.numpy()[1], qfrc_sentinel[1])
    np.testing.assert_allclose(d_sk.qacc.numpy()[0], mjd.qacc, rtol=1e-2, atol=2e-2)

    # opt.timestep == 0: no divide-by-zero / NaN.
    m.opt.timestep.fill_(0.0)
    d_dt0 = mjw.put_data(mjm, mjd, nworld=1, nconmax=0, njmax=0)
    mjw.forward(m, d_dt0)
    self.assertTrue(np.all(np.isfinite(d_dt0.qacc.numpy())))
    self.assertTrue(np.all(np.isfinite(d_dt0.qfrc_constraint.numpy())))

    # Runtime dual noslip with pressure active must raise NotImplementedError.
    m_noslip = mjw.put_model(mjm)
    m_noslip.opt.noslip_iterations = 5
    d_ns = mjw.put_data(mjm, mjd, nworld=1, nconmax=0, njmax=0)
    with self.assertRaises(NotImplementedError):
      mjw.solve(m_noslip, d_ns)

    # IPC with pressure active must raise NotImplementedError at put_model and runtime.
    m_ipc = mjw.put_model(mjm)
    m_ipc.opt.enableflags |= mjw.EnableBit.IPC
    d_ipc = mjw.put_data(mjm, mjd, nworld=1, nconmax=0, njmax=0)
    with self.assertRaises(NotImplementedError):
      mjw._src.ipc.ipc(m_ipc, d_ipc)
    mjm_ipc = mujoco.MjModel.from_xml_string(xml)
    mjm_ipc.flex_restdensity[0] = 1000.0
    mjm_ipc.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_IPC
    with self.assertRaises(NotImplementedError):
      mjw.put_model(mjm_ipc)

    # opt.iterations == 0: zero solver iterations and finite output.
    mjm.opt.iterations = 0
    m0 = mjw.put_model(mjm)
    d_it0 = mjw.put_data(mjm, mjd, nworld=1, nconmax=0, njmax=0)
    mjw.forward(m0, d_it0)
    self.assertEqual(int(d_it0.solver_niter.numpy()[0]), 0)
    self.assertTrue(np.all(np.isfinite(d_it0.qacc.numpy())))

    # PGS solver with fluid restdensity > 0 must raise NotImplementedError.
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_PGS
    with self.assertRaises(NotImplementedError):
      mjw.put_model(mjm)

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters(
    ("implicitfast", "Newton"),
    ("implicitfast", "CG"),
    ("discrete", "Newton"),
  )
  def test_flex_dim0_fluid_primal_multiflex_articulated_sleep_parity(self, integrator, solver):
    """Test multi-flex (flex_vertadr > 0), articulated tree (non-compact M), and sleep parity."""
    opt_attrs = []
    if integrator != "Euler":
      opt_attrs.append(f'integrator="{integrator}"')
    if solver != "Newton":
      opt_attrs.append(f'solver="{solver}"')
    opt_tag = f"<option {' '.join(opt_attrs)}>" if opt_attrs else "<option>"
    sleep_flag = '<flag sleep="enable"/>' if integrator == "discrete" else ""
    xml = f"""
    <mujoco>
      {opt_tag}
        {sleep_flag}
      </option>
      <worldbody>
        <geom name="floor" type="box" pos="0 0 -0.01" size="0.5 0.5 0.01" condim="1"/>
        <flexcomp name="dummy" type="grid" dim="0" count="2 2 1"
                  spacing="0.02 0.02 0.02" pos="-0.25 0 0.02" radius="0.01" mass="0.04">
          <contact selfcollide="none" condim="1"/>
        </flexcomp>
        <flexcomp name="water" type="grid" dim="0" count="2 2 2"
                  spacing="0.02 0.02 0.02" pos="0 0 0.03" radius="0.01" mass="0.08">
          <contact selfcollide="none" condim="1" priority="1"/>
        </flexcomp>
        <body name="as0" pos="0.25 0 0.03" gravcomp="1">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide"/>
          <inertial pos="0 0 0" mass="0.002" diaginertia="1e-6 1e-6 1e-6"/>
        </body>
        <body name="as1" pos="0.26 0 0.03" gravcomp="1">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide"/>
          <inertial pos="0 0 0" mass="0.002" diaginertia="1e-6 1e-6 1e-6"/>
        </body>
        <body name="arm0" pos="0 0 0.09">
          <freejoint/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.03" size="0.01" mass="0.2" condim="1"/>
          <body name="arm1" pos="0 0 -0.03">
            <joint name="j1" axis="0 1 0"/>
            <geom type="box" pos="0 0 -0.015" size="0.025 0.025 0.01" mass="0.3" condim="1"/>
          </body>
        </body>
      </worldbody>
      <deformable>
        <flex name="asleep_water" dim="0" radius="0.01"
              body="as0 as1" vertex="0 0 0  0 0 0" element="0 1">
          <contact selfcollide="none" contype="0" conaffinity="0"/>
        </flex>
      </deformable>
    </mujoco>
    """
    spec = mujoco.MjSpec.from_string(xml)
    for fl in spec.flexes:
      if fl.name in ("water", "asleep_water"):
        fl.restdensity = 1000.0
    mjm = spec.compile()
    water_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "water")
    asleep_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "asleep_water")
    mjd = mujoco.MjData(mjm)
    asleep_vadr = int(mjm.flex_vertadr[asleep_id])
    asleep_trees = [
      int(mjm.body_treeid[mjm.flex_vertbodyid[asleep_vadr + k]]) for k in range(int(mjm.flex_vertnum[asleep_id]))
    ]
    if integrator == "discrete":
      # Let asleep_water (rho ~ 800 < 1000, gravcomp=1) settle naturally to sleep.
      for _ in range(30):
        mujoco.mj_step(mjm, mjd)
        if all(mjd.tree_asleep[t] >= 0 for t in asleep_trees):
          break
      self.assertTrue(all(mjd.tree_asleep[t] >= 0 for t in asleep_trees))
      # Lower asleep_water restdensity below its current density so unmasked fluid would trigger.
      mjm.flex_restdensity[asleep_id] = 500.0
    m = mjw.put_model(mjm)
    self.assertGreater(int(mjm.flex_vertadr[water_id]), 0)
    self.assertTrue(any(tile.elemid.size > 0 for tile in m.M_tiles))

    # Compress awake water so fluid pressure is active while asleep_water stays asleep (under discrete).
    vadr = int(mjm.flex_vertadr[water_id])
    center = np.array([0.0, 0.0, 0.03])
    for k in range(int(mjm.flex_vertnum[water_id])):
      b = int(mjm.flex_vertbodyid[vadr + k])
      qa = int(mjm.jnt_qposadr[mjm.body_jntadr[b]])
      mjd.qpos[qa : qa + 3] = -0.15 * (mjm.body_pos[b] - center)
    d = mjw.put_data(mjm, mjd, nworld=1, nconmax=128, njmax=256)

    for _ in range(3):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)

    qpos_w = d.qpos.numpy()[0]
    qvel_w = d.qvel.numpy()[0]
    qfrc_w = d.qfrc_constraint.numpy()[0]
    np.testing.assert_allclose(qpos_w, mjd.qpos, rtol=1e-3, atol=2e-4)
    np.testing.assert_allclose(qvel_w, mjd.qvel, rtol=5e-3, atol=5e-3)
    if integrator == "discrete":
      # Sleeping fluid flex DOFs must have zero constraint force.
      asleep_vadr = int(mjm.flex_vertadr[asleep_id])
      for k in range(int(mjm.flex_vertnum[asleep_id])):
        b = int(mjm.flex_vertbodyid[asleep_vadr + k])
        da = int(mjm.body_dofadr[b])
        np.testing.assert_array_equal(qfrc_w[da : da + 3], np.zeros(3, dtype=np.float32))

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not wp.get_device().is_cuda, "CUDA graph batch test requires GPU")
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  def test_flex_dim0_fluid_cuda_graph(self):
    """Test CUDA graph capture, batched rollout, and memory footprint for fluid primal CG."""
    xml = """
    <mujoco>
      <option timestep="0.005" integrator="discrete" solver="CG" iterations="80"/>
      <worldbody>
        <geom name="floor" type="box" pos="0 0 -0.01" size="0.12 0.12 0.01" condim="1"/>
        <geom name="px" type="box" pos="0.092 0 0.12" size="0.01 0.12 0.12" condim="1"/>
        <geom name="nx" type="box" pos="-0.092 0 0.12" size="0.01 0.12 0.12" condim="1"/>
        <geom name="py" type="box" pos="0 0.092 0.12" size="0.12 0.01 0.12" condim="1"/>
        <geom name="ny" type="box" pos="0 -0.092 0.12" size="0.12 0.01 0.12" condim="1"/>
        <flexcomp name="water" type="grid" dim="0" count="8 8 8"
                  spacing="0.02 0.02 0.02" pos="0 0 0.081" radius="0.01" mass="4.096">
          <contact selfcollide="none" condim="1" priority="1"/>
        </flexcomp>
        <body name="piston" pos="0 0 0.177">
          <joint name="pz" type="slide"/>
          <geom type="box" size="0.081 0.081 0.015" mass="2.0" condim="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="press" joint="pz"/>
      </actuator>
    </mujoco>
    """
    spec = mujoco.MjSpec.from_string(xml)
    spec.flexes[0].restdensity = 1000.0
    spec.flexes[0].viscosity = 0.005
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    piston_bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "piston")
    m = mjw.put_model(mjm)

    for nworld in (1, 16):
      d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=640, njmax=768, njmax_nnz=4096)
      d.ctrl.fill_(-50.0)
      # Warmup JIT + allocations before graph capture.
      mjw.step(m, d)
      with wp.ScopedCapture() as capture:
        mjw.step(m, d)
      for _ in range(10):
        wp.capture_launch(capture.graph)
      wp.synchronize()
      self.assertTrue(np.all(np.isfinite(d.qpos.numpy())))
      piston_z = float(d.xpos.numpy()[0, piston_bid, 2] - 0.015)
      self.assertGreater(piston_z, 0.08)
      del capture, d

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters("elliptic_pinned", "primalnoslip", "capstan")
  def test_flex_dim0_fluid_primal_features_parity(self, mode):
    """Tight single-forward parity for elliptic cone + pinned vertex, primalnoslip, and capstan."""
    cone = 'cone="elliptic"' if mode == "elliptic_pinned" else ""
    noslip = 'noslip_iterations="5"' if mode == "primalnoslip" else ""
    primal_flag = (
      '<flag warmstart="disable" primalnoslip="enable"/>'
      if mode == "primalnoslip"
      else '<flag warmstart="disable"/>'
    )
    pin_tag = '<pin id="0"/>' if mode == "elliptic_pinned" else ""
    condim = "3" if mode in ("elliptic_pinned", "primalnoslip") else "1"
    capstan_body = (
      """
      <site name="cs0" pos="0.2 0 0.05"/>
      <site name="cp1" pos="0.25 0.04 0.05"/>
      <site name="cp2" pos="0.30 -0.04 0.05"/>
      <body name="slider" pos="0.35 0 0.05">
        <joint name="s_jnt" type="slide" axis="1 0 0"/>
        <geom size="0.015" mass="0.2" contype="0" conaffinity="0"/>
        <site name="cs1"/>
      </body>
      """
      if mode == "capstan"
      else ""
    )
    capstan_tendon = (
      """
      <tendon>
        <spatial name="cap" stiffness="200">
          <site site="cs0"/>
          <site site="cp1" capstan="0.4"/>
          <site site="cp2" capstan="0.4"/>
          <site site="cs1"/>
        </spatial>
      </tendon>
      <actuator>
        <motor name="pull" joint="s_jnt"/>
      </actuator>
      """
      if mode == "capstan"
      else ""
    )
    xml = f"""
    <mujoco>
      <option integrator="discrete" solver="CG" {cone} {noslip} iterations="100" tolerance="1e-10">
        {primal_flag}
      </option>
      <worldbody>
        <geom name="floor" type="box" pos="0 0 -0.01" size="0.5 0.5 0.01" condim="{condim}"/>
        <flexcomp name="water" type="grid" dim="0" count="3 3 3"
                  spacing="0.02 0.02 0.02" pos="0 0 0.024" radius="0.01" mass="0.216">
          <contact selfcollide="none" condim="{condim}" priority="1"/>
          {pin_tag}
        </flexcomp>
        {capstan_body}
      </worldbody>
      {capstan_tendon}
    </mujoco>
    """
    spec = mujoco.MjSpec.from_string(xml)
    spec.flexes[0].restdensity = 1000.0
    spec.flexes[0].viscosity = 0.005
    mjm = spec.compile()
    m = mjw.put_model(mjm)
    if mode == "capstan":
      self.assertGreater(m.ncapblock, 0)

    nworld = 2
    d = mjw.make_data(mjm, nworld=nworld, nconmax=128, njmax=256)
    center = np.array([0.0, 0.0, 0.024])
    qpos0 = np.tile(mjm.qpos0, (nworld, 1)).astype(np.float32)
    qvel0 = np.zeros((nworld, mjm.nv), dtype=np.float32)
    for w, comp in enumerate((0.18, 0.22)):
      for i in range(mjm.flex_vertnum[0]):
        b = int(mjm.flex_vertbodyid[i])
        if mjm.body_dofnum[b] == 0:
          continue
        qa = int(mjm.jnt_qposadr[mjm.body_jntadr[b]])
        da = int(mjm.body_dofadr[b])
        qpos0[w, qa : qa + 3] = -comp * (mjm.body_pos[b] - center)
        qvel0[w, da] = 0.2 if w == 0 else -0.3
      if mode == "capstan":
        s_qa = int(mjm.jnt_qposadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "s_jnt")])
        qpos0[w, s_qa] = 0.05 if w == 0 else 0.08
    d.qpos.assign(qpos0)
    d.qvel.assign(qvel0)
    if mode == "capstan":
      d.ctrl.assign(np.array([[2.0], [5.0]], dtype=np.float32))

    mjds = []
    for w in range(nworld):
      mjd_w = mujoco.MjData(mjm)
      mjd_w.qpos[:] = qpos0[w]
      mjd_w.qvel[:] = qvel0[w]
      if mode == "capstan":
        mjd_w.ctrl[0] = 2.0 if w == 0 else 5.0
      mujoco.mj_forward(mjm, mjd_w)
      mjds.append(mjd_w)

    mjw.forward(m, d)
    qacc_w = d.qacc.numpy()
    qfrc_w = d.qfrc_constraint.numpy()
    for w, mjd_w in enumerate(mjds):
      self.assertGreater(mjd_w.nefc, 0)
      self.assertGreater(np.linalg.norm(mjd_w.qfrc_constraint), 1.0)
      np.testing.assert_allclose(qacc_w[w], mjd_w.qacc, rtol=1e-3, atol=2e-3)
      np.testing.assert_allclose(qfrc_w[w], mjd_w.qfrc_constraint, rtol=1e-3, atol=2e-3)
    self.assertFalse(np.allclose(qacc_w[0], qacc_w[1]))


if __name__ == "__main__":
  wp.init()
  absltest.main()
