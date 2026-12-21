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

"""Tests for constraint functions."""

import itertools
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
from mujoco_warp._src import constraint
from mujoco_warp._src import island
from mujoco_warp._src import types
from mujoco_warp._src import util_pkg

# tolerance for difference between MuJoCo and MJWarp constraint calculations,
# mostly due to float precision
_TOLERANCE = 5e-4


def _assert_eq(a, b, name, tol=_TOLERANCE):
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


def _assert_jtdaj_blocks(d):
  """Blocks and DOF friction rows cover each row once; block rows share columns, back to back."""
  nefc = d.nefc.numpy()[0]
  nblock = d.efc.jtdaj_nblock.numpy()[0]
  rownnz = d.efc.J_rownnz.numpy()[0]
  rowadr = d.efc.J_rowadr.numpy()[0]
  colind = d.efc.J_colind.numpy()[0, 0]
  friction_rows = d.dof_frictionadr.numpy()[0]
  covered = [friction_rows[friction_rows >= 0]]
  for head, nrow in zip(d.efc.jtdaj_adr.numpy()[0, :nblock], d.efc.jtdaj_nrow.numpy()[0, :nblock]):
    rows = np.arange(head, head + nrow)
    covered.append(rows)
    width = rownnz[head]
    np.testing.assert_array_equal(rownnz[rows], width)
    np.testing.assert_array_equal(rowadr[rows], rowadr[head] + (rows - head) * width)
    head_cols = colind[rowadr[head] : rowadr[head] + width]
    for row in rows:
      np.testing.assert_array_equal(colind[rowadr[row] : rowadr[row] + width], head_cols)
  np.testing.assert_array_equal(np.sort(np.concatenate(covered)), np.arange(nefc))


def _assert_efc_eq(mjm, m, d, mjd, nefc, name, nv, tol=_TOLERANCE):
  """Assert equality of efc fields after sorting both sides."""
  # Get the ordering indices based on efc fields for MJWarp
  efc_type = d.efc.type.numpy()[0, :nefc]
  efc_id = d.efc.id.numpy()[0, :nefc]
  efc_pos = d.efc.pos.numpy()[0, :nefc]
  efc_vel = d.efc.vel.numpy()[0, :nefc]
  efc_aref = d.efc.aref.numpy()[0, :nefc]
  efc_d = d.efc.D.numpy()[0, :nefc]
  # Get the ordering indices based on efc fields for MuJoCo
  mjd_efc_type = mjd.efc_type[:nefc]
  mjd_efc_id = mjd.efc_id[:nefc]
  mjd_efc_pos = mjd.efc_pos[:nefc]
  mjd_efc_vel = mjd.efc_vel[:nefc]
  mjd_efc_aref = mjd.efc_aref[:nefc]
  mjd_efc_d = mjd.efc_D[:nefc]

  # Snap sub-1e-10 numerical zeros in sort keys so float64 noise does not shuffle tied rows
  def _snap(a):
    return np.where(np.abs(a) < 1e-10, 0.0, a)

  d_sort_indices = np.lexsort((_snap(efc_pos), _snap(efc_vel), _snap(efc_aref), efc_d, efc_id, efc_type))
  mjd_sort_indices = np.lexsort(
    (_snap(mjd_efc_pos), _snap(mjd_efc_vel), _snap(mjd_efc_aref), mjd_efc_d, mjd_efc_id, mjd_efc_type)
  )

  # convert sparse to dense if necessary
  if m.is_sparse:
    efc_J = np.zeros((nefc, nv))
    mujoco.mju_sparse2dense(
      efc_J,
      d.efc.J.numpy()[0, 0],
      d.efc.J_rownnz.numpy()[0, :nefc],
      d.efc.J_rowadr.numpy()[0, :nefc],
      d.efc.J_colind.numpy()[0, 0],
    )
  else:
    efc_J = d.efc.J.numpy()[0]

  # Sort MJWarp efc fields
  d_sorted = efc_J[d_sort_indices, :nv].reshape(-1)

  # Sort MuJoCo efc fields
  # For J matrix, need to reshape to 2D, sort rows, then flatten
  nefc = len(mjd_sort_indices)

  if mujoco.mj_isSparse(mjm):
    mj_efc_J = np.zeros((mjd.nefc, mjm.nv))
    mujoco.mju_sparse2dense(mj_efc_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
  else:
    # efc_J can be preallocated for rows that are later dropped (empty Jacobian)
    mj_efc_J = mjd.efc_J[: mjd.nefc * mjm.nv].reshape((mjd.nefc, mjm.nv))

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

  # Compare sorted data
  _assert_eq(d_sorted, mjd_sorted_J, f"{name}_J", tol=tol)

  d_sorted = d.efc.D.numpy()[0, d_sort_indices]
  _assert_eq(d_sorted, mjd_sorted_D, f"{name}_D", tol=tol)

  d_sorted = d.efc.vel.numpy()[0, d_sort_indices]
  _assert_eq(d_sorted, mjd_sorted_vel, f"{name}_vel", tol=tol)

  d_sorted = d.efc.aref.numpy()[0, d_sort_indices]
  _assert_eq(d_sorted, mjd_sorted_aref, f"{name}_aref", tol=tol * 2)

  d_sorted = d.efc.pos.numpy()[0, d_sort_indices]
  _assert_eq(d_sorted, mjd_sorted_pos, f"{name}_pos", tol=tol)

  d_sorted = d.efc.margin.numpy()[0, d_sort_indices]
  _assert_eq(d_sorted, mjd_sorted_margin, f"{name}_margin", tol=tol)

  d_sorted = d.efc.type.numpy()[0, d_sort_indices]
  _assert_eq(d_sorted, mjd_sorted_type, f"{name}_type")


class ConstraintTest(parameterized.TestCase):
  @parameterized.parameters(
    *itertools.product(
      (ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
      itertools.combinations_with_replacement((1, 3, 4, 6), 2),
      (mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    )
  )
  def test_condim(self, cone, condims, jacobian):
    """Test condim."""
    condim1, condim2 = condims
    xml = f"""
      <mujoco>
        <worldbody>
          <body>
            <geom type="sphere" size=".1" condim="{condim1}"/>
            <freejoint/>
          </body>
          <body>
            <geom type="sphere" size=".1" condim="{condim2}"/>
          </body>
          <body>
            <geom type="ellipsoid" size=".1 .1 .1" condim="{condim2}"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos=".10 .11 .12 .7071 .7071 0 0" />
        </keyframe>
      </mujoco>
    """

    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0, overrides={"opt.cone": cone, "opt.jacobian": jacobian})

    # fill with nan to check whether we are not reading uninitialized values
    for arr in (d.efc.J, d.efc.D, d.efc.aref, d.efc.pos, d.efc.margin):
      arr.fill_(wp.nan)

    mjw.make_constraint(m, d)

    _assert_eq(d.nacon.numpy()[0], mjd.ncon, "nacon")
    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc", m.nv)

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    condim=(3, 4, 6),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    with_flex=(False, True),
  )
  def test_contact_margin(self, cone, condim, jacobian, with_flex):
    """Contact rows of geoms with a margin match MuJoCo C, including elliptic friction rows."""
    # an unused flex makes m.nflex > 0, which dispatches _efc_contact_update_flex
    flex = '<flexcomp name="unused" type="grid" count="2 2 2" spacing=".1 .1 .1" pos="0 0 5" dim="3"/>' if with_flex else ""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .1" margin=".02" gap=".005" condim="{condim}"/>
          <body pos="0 0 .09">
            <freejoint/>
            <geom type="box" size=".1 .1 .1" margin=".03" condim="{condim}"/>
          </body>
          {flex}
        </worldbody>
      </mujoco>
      """,
      qvel_noise=0.1,
      overrides={"opt.cone": cone, "opt.jacobian": jacobian},
    )

    self.assertGreater(mjd.ncon, 0)

    # fill with sentinels to check that every asserted value is written by make_constraint
    for arr in (d.nefc, d.efc.type, d.efc.id):
      arr.fill_(-1)
    for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos, d.efc.margin):
      arr.fill_(wp.inf)

    mjw.make_constraint(m, d)

    _assert_eq(d.nefc.numpy()[0], mjd.nefc, "nefc")
    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc", m.nv)

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    nworld=(1, 2),
    block_dim=(64, 128),
  )
  def test_sparse_contact_jac_shared_ancestor(self, cone, nworld, block_dim):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <body pos="0 0 0.5">
            <freejoint/>
            <geom size="0.02" contype="0" conaffinity="0"/>
            <body pos="0 0.04 0">
              <joint axis="1 0 0"/>
              <joint axis="0 1 0"/>
              <joint/>
              <geom size="0.02" contype="0" conaffinity="0"/>
              <body pos="0 0 -0.15">
                <joint axis="1 0 0"/>
                <joint axis="0 1 0"/>
                <geom size="0.02" contype="0" conaffinity="0"/>
                <body pos="0 -0.02 -0.15">
                  <geom size="0.06" condim="6" friction="0.7 0.02 0.005"/>
                </body>
              </body>
            </body>
            <body pos="0 -0.04 0">
              <joint axis="1 0 0"/>
              <joint axis="0 1 0"/>
              <joint/>
              <geom size="0.02" contype="0" conaffinity="0"/>
              <body pos="0 0 -0.15">
                <joint axis="1 0 0"/>
                <joint axis="0 1 0"/>
                <geom pos="0 0.02 -0.15" size="0.06" condim="6" friction="0.7 0.02 0.005"/>
              </body>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.cone": cone},
      nworld=nworld,
      qvel_noise=0.5,
    )
    m.block_dim.contact_jac_sparse = block_dim
    self.assertTrue(m.is_sparse)
    self.assertEqual(mjd.ncon, 1)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      qpos[1, 7:] += 0.05
      qvel[1] *= -0.7
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = qvel[1]
      mujoco.mj_forward(mjm, mjd1)
      self.assertEqual(mjd1.ncon, 1)
      mjds.append(mjd1)
      mjw.fwd_kinematics(m, d)
      mjw.collision(m, d)

    for arr in (d.efc.J, d.efc.Jqvel, d.efc.vel):
      arr.fill_(wp.inf)
    for arr in (d.efc.J_colind, d.efc.J_rownnz, d.efc.J_rowadr):
      arr.fill_(-1)
    mjw.make_constraint(m, d)

    nefc = mjd.nefc
    np.testing.assert_array_equal(d.nefc.numpy(), nefc)
    efc_J = d.efc.J.numpy()
    efc_rownnz = d.efc.J_rownnz.numpy()
    efc_rowadr = d.efc.J_rowadr.numpy()
    efc_colind = d.efc.J_colind.numpy()
    efc_vel = d.efc.vel.numpy()

    J_dense = np.zeros((nworld, nefc, mjm.nv))
    for w in range(nworld):
      np.testing.assert_array_equal(efc_rownnz[w, :nefc], 10)
      mujoco.mju_sparse2dense(
        J_dense[w],
        efc_J[w, 0].astype(np.float64),
        efc_rownnz[w, :nefc],
        efc_rowadr[w, :nefc],
        efc_colind[w, 0],
      )
      self.assertEqual(mjds[w].nefc, nefc)
      mj_J = np.zeros((nefc, mjm.nv))
      mujoco.mju_sparse2dense(mj_J, mjds[w].efc_J, mjds[w].efc_J_rownnz, mjds[w].efc_J_rowadr, mjds[w].efc_J_colind)
      np.testing.assert_allclose(J_dense[w], mj_J, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(efc_vel[w, :nefc], mjds[w].efc_vel[:nefc], rtol=1e-5, atol=1e-5)

    if nworld == 2:
      self.assertFalse(np.allclose(J_dense[0], J_dense[1]))
      self.assertFalse(np.allclose(efc_vel[0, :nefc], efc_vel[1, :nefc]))

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    nworld=(1, 2),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_contact_row_stride(self, cone, nworld, jacobian):
    """Active contact rows match MuJoCo across launch widths and heterogeneous worlds."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <default>
          <geom size="0.1" condim="6" priority="1" adhesion="12"/>
        </default>
        <worldbody>
          <geom type="plane" size="3 3 0.1" priority="0" adhesion="0"/>
          <body pos="0 0 0.095">
            <joint type="free" frictionloss="0.01"/>
            <geom condim="1"/>
          </body>
          <body pos="0.3 0 0.095">
            <freejoint/>
            <geom condim="3"/>
          </body>
          <body pos="0.6 0 0.095">
            <freejoint/>
            <geom condim="4"/>
          </body>
          <body pos="0.9 0 0.095">
            <freejoint/>
            <geom/>
          </body>
          <body pos="1.2 0 0.095">
            <freejoint/>
            <geom adhesion="0"/>
          </body>
          <body pos="1.5 0 0.095">
            <freejoint/>
            <geom/>
          </body>
          <body pos="1.8 0 0.095">
            <freejoint/>
            <geom/>
          </body>
          <body pos="2.1 0 0.095">
            <freejoint/>
            <geom/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      njmax=128,
      qvel_noise=0.1,
      overrides={"opt.cone": cone, "opt.jacobian": jacobian},
    )
    # the rows in world order (islands disabled)
    m.opt.disableflags |= int(DisableBit.ISLAND)
    qpos = np.tile(mjm.qpos0, (nworld, 1))
    qvel = d.qvel.numpy()
    if nworld == 2:
      qpos[1, 0::7] += 0.02
      qpos[1, 2::7] -= 0.001
      qpos[1].reshape(-1, 7)[-2:, 2] += 0.2  # the last two spheres have no contact in world 1
      qpos[1, 3:7] = [0.9238795, 0, 0.3826834, 0]
      qvel[1] *= -0.5
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    mjds = []
    for world in range(nworld):
      reference = mujoco.MjData(mjm)
      reference.qpos[:] = qpos[world]
      reference.qvel[:] = qvel[world]
      mujoco.mj_forward(mjm, reference)
      mjds.append(reference)
    self.assertGreater(mjds[0].nefc - mjds[0].nf, 32)
    self.assertGreater(mjds[0].nf, 0)
    if nworld == 2:
      self.assertNotEqual(mjds[0].nefc, mjds[1].nefc)

    mjw.fwd_kinematics(m, d)
    mjw.collision(m, d)
    for width in (32, d.njmax):
      for arr in (d.ne, d.nf, d.nl, d.nefc, d.efc.type, d.efc.id, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind):
        arr.fill_(-1)
      for arr in (d.efc.J, d.efc.Jqvel, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos, d.efc.margin, d.efc.frictionloss):
        arr.fill_(wp.inf)
      d.contact.efc_address.fill_(-1)

      with mock.patch.object(constraint, "efc_threads_per_world", return_value=width):
        mjw.make_constraint(m, d)

      if nworld == 2:
        common_rows = min(reference.nefc for reference in mjds)
        aref = d.efc.aref.numpy()
        self.assertFalse(np.allclose(aref[0, :common_rows], aref[1, :common_rows]))
      contact_geom = d.contact.geom.numpy()
      contact_efc_address = d.contact.efc_address.numpy()
      efc_J = d.efc.J.numpy()
      for world, reference in enumerate(mjds):
        nefc = reference.nefc
        self.assertEqual(d.ne.numpy()[world], reference.ne)
        self.assertEqual(d.nf.numpy()[world], reference.nf)
        self.assertEqual(d.nl.numpy()[world], reference.nl)
        self.assertEqual(d.nefc.numpy()[world], reference.nefc)
        order = np.arange(nefc)
        ids = d.efc.id.numpy()[world, :nefc].copy()
        contact_ids = {tuple(con.geom): i for i, con in enumerate(reference.contact)}
        start = reference.ne + reference.nf + reference.nl
        for row in range(start, nefc):
          conid = ids[row]
          self.assertGreaterEqual(conid, 0)
          ids[row] = contact_ids[tuple(contact_geom[conid])]
          dimid = row - contact_efc_address[conid, 0]
          order[row] = reference.contact[ids[row]].efc_address + dimid

        if m.is_sparse:
          rownnz = d.efc.J_rownnz.numpy()[world, :nefc]
          rowadr = d.efc.J_rowadr.numpy()[world, :nefc]
          colind = d.efc.J_colind.numpy()[world, 0]
          self.assertTrue(np.all(rownnz > 0))
          self.assertTrue(np.all((rowadr >= 0) & (rowadr + rownnz <= d.njmax_nnz)))
          for adr, nnz in zip(rowadr, rownnz):
            self.assertTrue(np.all((colind[adr : adr + nnz] >= 0) & (colind[adr : adr + nnz] < mjm.nv)))
          actual_j = np.zeros((nefc, mjm.nv))
          reference_j = np.zeros_like(actual_j)
          mujoco.mju_sparse2dense(actual_j, efc_J[world, 0], rownnz, rowadr, colind)
          mujoco.mju_sparse2dense(
            reference_j, reference.efc_J, reference.efc_J_rownnz, reference.efc_J_rowadr, reference.efc_J_colind
          )
        else:
          actual_j = efc_J[world, :nefc, : mjm.nv]
          reference_j = reference.efc_J.reshape(nefc, mjm.nv)

        _assert_eq(actual_j, reference_j[order], "J")
        np.testing.assert_array_equal(ids, reference.efc_id[order])
        np.testing.assert_array_equal(d.efc.type.numpy()[world, :nefc], reference.efc_type[order])
        for actual, expected in (
          (d.efc.D, reference.efc_D),
          (d.efc.vel, reference.efc_vel),
          (d.efc.aref, reference.efc_aref),
          (d.efc.pos, reference.efc_pos),
          (d.efc.margin, reference.efc_margin),
          (d.efc.frictionloss, reference.efc_frictionloss),
        ):
          _assert_eq(actual.numpy()[world, :nefc], expected[order], "efc")
        _assert_eq(d.efc.Jqvel.numpy()[world, start:nefc], reference.efc_vel[order[start:]], "Jqvel")

  @parameterized.product(impratio=(0.5, 20.0), with_flex=(False, True))
  def test_elliptic_regularization_floor(self, impratio, with_flex):
    # Pack all (condim, hinged) combinations into one scene to avoid repeated kernel compiles.
    flex = (
      '<flexcomp name="unused" count="2 2 1" spacing=".1 .1 .1" pos="0 0 5">'
      '<contact selfcollide="none" contype="2" conaffinity="2"/>'
      "</flexcomp>"
      if with_flex
      else ""
    )
    jacobian = ' jacobian="sparse"' if with_flex else ""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
        <mujoco>
          <option cone="elliptic" impratio="{impratio}"{jacobian}/>
          <worldbody>
            <geom name="ground" type="plane" size="5 5 .1" contype="3" conaffinity="3"/>
            <body name="free_3" pos="0 0 .09">
              <freejoint/>
              <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
              <geom name="ball_f3" pos=".1 0 0" size=".1"/>
            </body>
            <body name="free_4" pos="0 .5 .09">
              <freejoint/>
              <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
              <geom name="ball_f4" pos=".1 0 0" size=".1"/>
            </body>
            <body name="free_6" pos="0 1 .09">
              <freejoint/>
              <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
              <geom name="ball_f6" pos=".1 0 0" size=".1"/>
            </body>
            <body name="hinge_3" pos="0 1.5 .09">
              <joint axis="0 1 0"/>
              <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
              <geom name="ball_h3" pos=".1 0 0" size=".1"/>
            </body>
            <body name="hinge_4" pos="0 2 .09">
              <joint axis="0 1 0"/>
              <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
              <geom name="ball_h4" pos=".1 0 0" size=".1"/>
            </body>
            <body name="hinge_6" pos="0 2.5 .09">
              <joint axis="0 1 0"/>
              <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
              <geom name="ball_h6" pos=".1 0 0" size=".1"/>
            </body>
            {flex}
          </worldbody>
          <contact>
            <pair geom1="ground" geom2="ball_f3" condim="3" friction=".7 .3 .02 .004 .006"/>
            <pair geom1="ground" geom2="ball_f4" condim="4" friction=".7 .3 .02 .004 .006"/>
            <pair geom1="ground" geom2="ball_f6" condim="6" friction=".7 .3 .02 .004 .006"/>
            <pair geom1="ground" geom2="ball_h3" condim="3" friction=".7 .3 .02 .004 .006"/>
            <pair geom1="ground" geom2="ball_h4" condim="4" friction=".7 .3 .02 .004 .006"/>
            <pair geom1="ground" geom2="ball_h6" condim="6" friction=".7 .3 .02 .004 .006"/>
          </contact>
        </mujoco>
      """,
      nworld=2,
    )
    # Match unused flex only against the plane to skip elem-geom narrowphase.
    self.assertEqual(m.has_flex_geom_contact, with_flex)
    self.assertFalse(m.has_flex_elem_geom_contact)
    for bid in range(1, 7):
      self.assertEqual(mjm.body_invweight0[bid, 0] == 0, bid >= 4)
    self.assertEqual(mjd.ncon, 6)

    mjd1 = mujoco.MjData(mjm)
    qpos = d.qpos.numpy()
    for bid in range(1, 7):
      qpos[1, mjm.jnt_qposadr[mjm.body_jntadr[bid]]] += 0.05
    d.qpos.assign(qpos)
    mjd1.qpos[:] = qpos[1]
    mujoco.mj_forward(mjm, mjd1)
    self.assertEqual(mjd1.ncon, 6)
    mjds = [mjd, mjd1]

    # Refresh per-world contact data after changing the second world's state.
    mjw.fwd_kinematics(m, d)
    mjw.collision(m, d)

    d.efc.D.fill_(wp.inf)
    mjw.make_constraint(m, d)

    nacon = d.nacon.numpy()[0]
    worldid = d.contact.worldid.numpy()[:nacon]
    geom = d.contact.geom.numpy()[:nacon]
    address = d.contact.efc_address.numpy()
    efc_d = d.efc.D.numpy()
    for w in range(2):
      conids = np.flatnonzero(worldid == w)
      self.assertLen(conids, 6)
      by_geom = {int(geom[c, 1]): int(c) for c in conids}
      for i in range(6):
        con = mjds[w].contact[i]
        condim = int(con.dim)
        actual_address = address[by_geom[int(con.geom[1])], :condim]
        self.assertTrue(np.all(actual_address >= 0))
        expected = mjds[w].efc_D[con.efc_address : con.efc_address + condim]
        np.testing.assert_allclose(efc_d[w, actual_address], expected, rtol=5e-5, atol=0)

  @parameterized.parameters(
    *itertools.product(
      (mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC),
      (mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    )
  )
  def test_constraints(self, cone, jacobian):
    """Test constraints."""
    for key in range(3):
      mjm, mjd, m, d = test_data.fixture(
        "constraints.xml", keyframe=key, overrides={"opt.cone": cone, "opt.jacobian": jacobian}
      )
      # the rows in world order (islands disabled)
      m.opt.disableflags |= int(DisableBit.ISLAND)
      for arr in (d.ne, d.nefc, d.nf, d.nl, d.efc.type):
        arr.fill_(-1)
      for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos, d.efc.margin):
        arr.fill_(wp.inf)

      mjw.make_constraint(m, d)

      _assert_eq(d.ne.numpy()[0], mjd.ne, "ne")
      _assert_eq(d.nefc.numpy()[0], mjd.nefc, "nefc")
      _assert_eq(d.nf.numpy()[0], mjd.nf, "nf")
      _assert_eq(d.nl.numpy()[0], mjd.nl, "nl")
      _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc", m.nv)

  @parameterized.parameters(
    *itertools.product(
      (
        ("constraints.xml", (0, 1, 2)),
        ("humanoid/humanoid.xml", (None,)),
        ("aloha_pot/scene.xml", (None,)),
        ("jdotv/connect_3d.xml", (None,)),
        ("jdotv/weld_3d.xml", (None,)),
        ("flex/moving_base_strain.xml", (0,)),
        ("flex/rope.xml", (None,)),
        ("tendon/tendon_limit.xml", (0,)),
      ),
      (mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC),
    )
  )
  def test_jtdaj_blocks(self, xml_keys, cone):
    """Sparse Newton constraints group their rows into JTDAJ blocks."""
    xml, keys = xml_keys
    overrides = {"opt.cone": cone, "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE, "opt.solver": mujoco.mjtSolver.mjSOL_NEWTON}
    for key in keys:
      mjm, _, m, d = test_data.fixture(xml, keyframe=key, overrides=overrides)
      # the rows in world order (islands disabled)
      m.opt.disableflags |= int(DisableBit.ISLAND)
      d.efc.jtdaj_nblock.fill_(-1)
      # Reuse fixture-populated contacts so flex models skip narrowphase JIT here.
      if mjm.nflex > 0:
        mjw.kinematics(m, d)
        mjw.com_pos(m, d)
        mjw.flex(m, d)
      mjw.make_constraint(m, d)
      _assert_jtdaj_blocks(d)

  @parameterized.parameters(
    mujoco.mjtJacobian.mjJAC_DENSE,
    mujoco.mjtJacobian.mjJAC_SPARSE,
  )
  def test_limit_tendon(self, jacobian):
    """Test limit tendon constraints."""
    for keyframe in range(-1, 1):
      mjm, mjd, m, d = test_data.fixture("tendon/tendon_limit.xml", keyframe=keyframe, overrides={"opt.jacobian": jacobian})

      for arr in (d.nefc, d.nl, d.efc.type):
        arr.fill_(-1)
      for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos, d.efc.margin):
        arr.fill_(wp.nan)

      mjw.make_constraint(m, d)

      _assert_eq(d.nefc.numpy()[0], mjd.nefc, "nefc")
      _assert_eq(d.nl.numpy()[0], mjd.nl, "nl")
      _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc", m.nv)

  @parameterized.product(
    xml=(
      # no tendon touches a dof, so nJten is 0
      """
      <mujoco>
        <worldbody>
          <site name="w1"/>
          <site name="w2" pos="1 0 0"/>
          <body pos="0 0 1">
            <freejoint/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="empty1" frictionloss="1">
            <site site="w1"/>
            <site site="w2"/>
          </spatial>
          <spatial name="empty2" limited="true" range="0 .5">
            <site site="w1"/>
            <site site="w2"/>
          </spatial>
        </tendon>
        <equality>
          <tendon tendon1="empty1" polycoef=".5 0 0 0 0"/>
          <tendon tendon1="empty1" tendon2="empty2"/>
        </equality>
      </mujoco>
      """,
      # empty tendons next to a tendon with dofs
      """
      <mujoco>
        <worldbody>
          <site name="w1"/>
          <site name="w2" pos="1 0 0"/>
          <body pos="0 0 1">
            <freejoint/>
            <geom size=".1"/>
            <site name="b"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="empty1" frictionloss="1">
            <site site="w1"/>
            <site site="w2"/>
          </spatial>
          <spatial name="empty2" limited="true" range="0 .5">
            <site site="w1"/>
            <site site="w2"/>
          </spatial>
          <spatial name="active" frictionloss="1">
            <site site="w1"/>
            <site site="b"/>
          </spatial>
        </tendon>
        <equality>
          <tendon tendon1="empty1" polycoef=".5 0 0 0 0"/>
          <tendon tendon1="empty1" tendon2="empty2"/>
          <tendon tendon1="empty1" tendon2="active"/>
          <tendon tendon1="active" tendon2="empty1"/>
        </equality>
      </mujoco>
      """,
      # no dofs
      """
      <mujoco>
        <worldbody>
          <site name="w1"/>
          <site name="w2" pos="1 0 0"/>
        </worldbody>
        <tendon>
          <spatial name="empty1" frictionloss="1">
            <site site="w1"/>
            <site site="w2"/>
          </spatial>
          <spatial name="empty2" limited="true" range="0 .5">
            <site site="w1"/>
            <site site="w2"/>
          </spatial>
        </tendon>
        <equality>
          <tendon tendon1="empty1" polycoef=".5 0 0 0 0"/>
          <tendon tendon1="empty1" tendon2="empty2"/>
        </equality>
      </mujoco>
      """,
    ),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_tendon_empty_jacobian(self, xml, jacobian):
    """Tendons with an empty Jacobian do not add equality, friction or limit rows."""
    mjm, mjd, m, d = test_data.fixture(
      xml=xml,
      overrides={"opt.jacobian": jacobian},
      qvel_noise=0.1,
    )

    for arr in (d.nefc, d.ne, d.nf, d.nl, d.efc.type):
      arr.fill_(-1)
    for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos, d.efc.margin):
      arr.fill_(wp.inf)

    mjw.make_constraint(m, d)

    _assert_eq(d.nefc.numpy()[0], mjd.nefc, "nefc")
    _assert_eq(d.ne.numpy()[0], mjd.ne, "ne")
    _assert_eq(d.nf.numpy()[0], mjd.nf, "nf")
    _assert_eq(d.nl.numpy()[0], mjd.nl, "nl")
    if mjd.nefc > 0:
      _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc", m.nv)

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    deterministic=(mjw.DeterminismType.NONE, mjw.DeterminismType.CONSTRAINT),
  )
  def test_limit_bilateral_margin(self, jacobian, deterministic):
    """Test limits with both sides of the range within the margin."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag contact="disable"/>
        </option>
        <worldbody>
          <site name="anchor" pos="0 0 1"/>
          <body>
            <joint axis="0 1 0"/>
            <joint name="hinge" axis="1 0 0" range="0 0.1" margin="0.2"/>
            <geom size=".1"/>
          </body>
          <body pos="1 0 0">
            <joint name="slide" type="slide" axis="0 0 1" range="0 0.1" margin="0.2"/>
            <geom size=".1"/>
            <site name="end"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="tendon" range="1.4 1.42" margin="0.1">
            <site site="anchor"/>
            <site site="end"/>
          </spatial>
        </tendon>
        <sensor>
          <jointlimitpos joint="hinge"/>
          <jointlimitvel joint="hinge"/>
          <jointlimitfrc joint="hinge"/>
          <tendonlimitpos tendon="tendon"/>
          <tendonlimitvel tendon="tendon"/>
          <tendonlimitfrc tendon="tendon"/>
        </sensor>
        <keyframe>
          <key qvel="0.1 0.3 -0.2"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      overrides={"opt.jacobian": jacobian},
    )
    m.opt.deterministic = deterministic

    for arr in (d.nefc, d.nl, d.efc.type):
      arr.fill_(-1)
    for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos, d.efc.margin):
      arr.fill_(wp.inf)

    mjw.make_constraint(m, d)

    # two rows for each limit
    _assert_eq(d.nefc.numpy()[0], 6, "nefc")
    _assert_eq(d.nl.numpy()[0], mjd.nl, "nl")
    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc", m.nv)

    if m.is_sparse:
      # each two-row limit block covers its own rows, so the blocks tile [0, nefc)
      nblock = d.efc.jtdaj_nblock.numpy()[0]
      adr = d.efc.jtdaj_adr.numpy()[0, :nblock]
      nrow = d.efc.jtdaj_nrow.numpy()[0, :nblock]
      rows = sorted(r for a, n in zip(adr, nrow) for r in range(a, a + n))
      self.assertEqual(rows, list(range(d.nefc.numpy()[0])))

    d = mjw.put_data(mjm, mjd)
    for arr in (d.qfrc_constraint, d.sensordata, d.cfrc_ext):
      arr.fill_(wp.inf)
    mjw.forward(m, d)
    mjw.rne_postconstraint(m, d)
    mujoco.mj_rnePostConstraint(mjm, mjd)

    _assert_eq(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, "qfrc_constraint")
    _assert_eq(d.sensordata.numpy()[0], mjd.sensordata, "sensordata")
    _assert_eq(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, "cfrc_ext")

  @parameterized.parameters(
    mujoco.mjtJacobian.mjJAC_DENSE,
    mujoco.mjtJacobian.mjJAC_SPARSE,
  )
  def test_equality_tendon(self, jacobian):
    """Test equality tendon constraints."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body>
            <geom type="sphere" size=".1"/>
            <joint name="joint0" type="hinge"/>
          </body>
          <body>
            <geom type="sphere" size=".1"/>
            <joint name="joint1" type="hinge"/>
          </body>
          <body>
            <geom type="sphere" size=".1"/>
            <joint name="joint2" type="hinge"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="tendon0">
            <joint joint="joint0" coef=".1"/>
          </fixed>
          <fixed name="tendon1">
            <joint joint="joint1" coef=".2"/>
          </fixed>
          <fixed name="tendon2">
            <joint joint="joint2" coef=".3"/>
          </fixed>
        </tendon>
        <equality>
          <tendon tendon1="tendon0" tendon2="tendon1" polycoef=".1 .2 .3 .4 .5"/>
          <tendon tendon1="tendon2" polycoef="-.1 0 0 0 0"/>
        </equality>
        <keyframe>
          <key qpos=".1 .2 .3"/>
        </keyframe>
      </mujoco>
    """,
      keyframe=0,
      overrides={"opt.jacobian": jacobian},
    )

    for arr in (d.nefc, d.ne, d.efc.type):
      arr.fill_(-1)
    for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos, d.efc.margin):
      arr.fill_(wp.nan)

    mjw.make_constraint(m, d)

    _assert_eq(d.nefc.numpy()[0], mjd.nefc, "nefc")
    _assert_eq(d.ne.numpy()[0], mjd.ne, "ne")
    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc", m.nv)

  def test_equality_tendon_nan(self):
    """A NaN tendon equality row keeps MuJoCo's columns, within its sparse Jacobian storage."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"/>
        <default>
          <geom type="sphere" size=".1" contype="0" conaffinity="0"/>
        </default>
        <worldbody>
          <body>
            <geom/>
            <joint name="joint0" type="hinge"/>
            <body pos=".2 0 0">
              <geom/>
              <joint name="joint1" type="hinge"/>
              <body pos=".2 0 0">
                <geom/>
                <joint name="joint2" type="hinge"/>
              </body>
            </body>
          </body>
        </worldbody>
        <tendon>
          <fixed name="tendon0">
            <joint joint="joint1" coef=".1"/>
          </fixed>
          <fixed name="tendon1">
            <joint joint="joint2" coef=".2"/>
          </fixed>
        </tendon>
        <equality>
          <joint joint1="joint0"/>
          <tendon tendon1="tendon1" tendon2="tendon0"/>
        </equality>
        <keyframe>
          <key qpos=".3 -.2 .1"/>
        </keyframe>
      </mujoco>
    """,
      keyframe=0,
      nworld=2,
    )
    self.assertTrue(m.is_sparse)

    # world 0 has a NaN state, so the coupling derivative of its tendon equality row is NaN
    mjd_nan = mujoco.MjData(mjm)
    mjd_nan.qpos[:] = np.nan
    mujoco.mj_forward(mjm, mjd_nan)
    d.qpos.assign(np.stack((mjd_nan.qpos, mjd.qpos)))

    for arr in (d.nefc, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind):
      arr.fill_(-1)
    for arr in (d.efc.J, d.qacc):
      arr.fill_(wp.inf)

    mjw.forward(m, d)

    nefc = d.nefc.numpy()
    rownnz = d.efc.J_rownnz.numpy()
    rowadr = d.efc.J_rowadr.numpy()
    colind = d.efc.J_colind.numpy()
    for worldid, mjd_world in enumerate((mjd_nan, mjd)):
      _assert_eq(nefc[worldid], mjd_world.nefc, f"nefc[{worldid}]")
      _assert_eq(rownnz[worldid, : nefc[worldid]], mjd_world.efc_J_rownnz, f"J_rownnz[{worldid}]")
      for r in range(mjd_world.nefc):
        adr = rowadr[worldid, r]
        nnz = rownnz[worldid, r]
        mj_adr = mjd_world.efc_J_rowadr[r]
        mj_nnz = mjd_world.efc_J_rownnz[r]
        _assert_eq(
          colind[worldid, 0, adr : adr + nnz],
          mjd_world.efc_J_colind[mj_adr : mj_adr + mj_nnz],
          f"J_colind[{worldid}, {r}]",
        )

    # world 1 is unaffected by world 0
    J = np.zeros((mjd.nefc, mjm.nv))
    mujoco.mju_sparse2dense(
      J,
      d.efc.J.numpy()[1, 0].astype(np.float64),
      rownnz[1, : mjd.nefc],
      rowadr[1, : mjd.nefc],
      colind[1, 0],
    )
    mj_J = np.zeros((mjd.nefc, mjm.nv))
    mujoco.mju_sparse2dense(mj_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
    _assert_eq(J, mj_J, "J[1]")
    _assert_eq(d.qacc.numpy()[1], mjd.qacc, "qacc[1]")

  def test_efc_address_inactive_contacts(self):
    """Test that efc_address is -1 for inactive contacts in the gap zone."""
    # Sphere at z=0.35 with radius 0.1: dist ~ 0.15 to ground plane.
    # margin=0.1, gap=0.4 => detection at margin+gap=0.5, forces at margin=0.1.
    # dist(0.15) < margin+gap(0.5) => contact is detected.
    # dist(0.15) >= margin(0.1) => contact is NOT active (in gap zone).
    xml = f"""
      <mujoco>
        <worldbody>
          <geom type="plane" size="10 10 .001" margin="0.1" gap="0.4"/>
          <body pos="0 0 0.35">
            <geom type="sphere" size=".1" margin="0.1" gap="0.4"/>
            <freejoint/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="0 0 0.35 1 0 0 0" />
        </keyframe>
      </mujoco>
    """

    for cone in (ConeType.PYRAMIDAL, ConeType.ELLIPTIC):
      mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0, overrides={"opt.cone": cone})

      # Verify MuJoCo detected a contact but it's not active (nefc == 0)
      self.assertGreater(mjd.ncon, 0, "Expected at least one contact")
      self.assertEqual(mjd.nefc, 0, "Expected no active constraints")

      # Pre-fill efc_address with stale positive values to simulate the bug
      d.contact.efc_address.fill_(999)

      mjw.collision(m, d)
      mjw.make_constraint(m, d)

      # efc_address for written contacts should be -1 (inactive, in gap zone)
      nacon = d.nacon.numpy()[0]
      self.assertGreater(nacon, 0, "Expected at least one contact")
      efc_address = d.contact.efc_address.numpy()[:nacon]
      _assert_eq(efc_address, -1, f"efc_address (cone={cone})")

  @parameterized.product(
    eq_type=("connect", "weld"),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_equality_rows_past_njmax(self, eq_type, jacobian):
    """Equality blocks that straddle njmax keep the rows that fit."""
    nrow = 3 if eq_type == "connect" else 6
    for njmax in (nrow - 1, nrow):
      mjm, mjd, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <option>
            <flag contact="disable"/>
          </option>
          <worldbody>
            <body name="body" pos="0 0 1">
              <freejoint/>
              <geom type="box" size=".1 .2 .3"/>
            </body>
          </worldbody>
          <equality>
            <{eq_type} body1="body" anchor=".1 .2 .3" active="false"/>
          </equality>
          <keyframe>
            <key qpos=".1 .2 1.3 .9 .1 .2 .3"/>
          </keyframe>
        </mujoco>
        """,
        keyframe=0,
        njmax=njmax,
        overrides={"opt.jacobian": jacobian},
      )

      mjd.eq_active[0] = 1
      mujoco.mj_forward(mjm, mjd)
      self.assertEqual(mjd.nefc, nrow)
      mj_J = np.zeros((mjd.nefc, mjm.nv))
      if mujoco.mj_isSparse(mjm):
        mujoco.mju_sparse2dense(mj_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
      else:
        mj_J = mjd.efc_J.reshape(mjd.nefc, mjm.nv)

      d.eq_active.fill_(True)
      for arr in (d.nefc, d.ne, d.efc.type):
        arr.fill_(-1)
      for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos):
        arr.fill_(wp.inf)

      mjw.make_constraint(m, d)

      self.assertEqual(d.nefc.numpy()[0], nrow)
      n = min(nrow, njmax)
      if m.is_sparse:
        J = np.zeros((n, mjm.nv))
        mujoco.mju_sparse2dense(
          J,
          d.efc.J.numpy()[0, 0].astype(np.float64),
          d.efc.J_rownnz.numpy()[0, :n],
          d.efc.J_rowadr.numpy()[0, :n],
          d.efc.J_colind.numpy()[0, 0],
        )
      else:
        J = d.efc.J.numpy()[0, :n, : mjm.nv]
      _assert_eq(J, mj_J[:n], "J")
      _assert_eq(d.efc.type.numpy()[0, :n], mjd.efc_type[:n], "type")
      _assert_eq(d.efc.pos.numpy()[0, :n], mjd.efc_pos[:n], "pos")
      _assert_eq(d.efc.D.numpy()[0, :n], mjd.efc_D[:n], "D")
      _assert_eq(d.efc.vel.numpy()[0, :n], mjd.efc_vel[:n], "vel")
      _assert_eq(d.efc.aref.numpy()[0, :n], mjd.efc_aref[:n], "aref")

  @parameterized.product(
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    nworld=(1, 2),
  )
  def test_equality_welded_body(self, jacobian, nworld):
    """Connect and weld equalities on offset welded child bodies use each body's invweight0."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag contact="disable" island="disable"/>
        </option>
        <worldbody>
          <body name="parent1">
            <freejoint/>
            <geom size="0.2"/>
            <body name="child1" pos="0.5 0.2 -0.1">
              <geom size="0.05"/>
              <site name="s1" pos="0.1 0 0"/>
            </body>
          </body>
          <body name="parent2" pos="0.8 0 0">
            <joint axis="0 1 0"/>
            <geom size="0.2"/>
            <body name="child2" pos="-0.3 0.2 -0.1">
              <geom size="0.05"/>
              <site name="s2" pos="0.1 0 0"/>
            </body>
          </body>
        </worldbody>
        <equality>
          <connect body1="child1" body2="child2" anchor="0.1 0 0"/>
          <connect site1="s1" site2="s2"/>
          <weld body1="child1" body2="child2" anchor="0.1 0 0"/>
          <weld site1="s1" site2="s2"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.jacobian": jacobian},
    )
    self.assertEqual(m.is_sparse, jacobian == mujoco.mjtJacobian.mjJAC_SPARSE)

    # confirm each welded child has a distinct translational invweight0 from its weld root
    for name in ("child1", "child2"):
      bid = mjm.body(name).id
      weldid = mjm.body_weldid[bid]
      self.assertNotEqual(bid, weldid)
      self.assertFalse(np.isclose(mjm.body_invweight0[bid, 0], mjm.body_invweight0[weldid, 0], rtol=1e-2))

    # assign deterministic velocities to exercise Jdotv, and offset world 1 to vary impedance
    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    qvel[0] = [0.1, -0.2, 0.15, 0.3, -0.1, 0.25, 0.4]
    if nworld == 2:
      qpos[1, 0] += 0.05
      qpos[1, 7] += 0.1
      qvel[1] = -0.5 * qvel[0]
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    mjds = []
    for w in range(nworld):
      ref = mjd if w == 0 else mujoco.MjData(mjm)
      ref.qpos[:] = qpos[w]
      ref.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, ref)
      mjds.append(ref)

    mjw.fwd_kinematics(m, d)
    mjw.com_vel(m, d)

    for arr in (d.ne, d.nefc, d.efc.type, d.efc.id, d.efc.J_rownnz, d.efc.J_rowadr, d.efc.J_colind):
      arr.fill_(-1)
    for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos):
      arr.fill_(wp.inf)

    mjw.make_constraint(m, d)

    ne = d.ne.numpy()
    nefc_arr = d.nefc.numpy()
    efc_type = d.efc.type.numpy()
    efc_id = d.efc.id.numpy()
    efc_d = d.efc.D.numpy()
    efc_pos = d.efc.pos.numpy()
    efc_vel = d.efc.vel.numpy()
    efc_aref = d.efc.aref.numpy()
    efc_j = d.efc.J.numpy()
    efc_rownnz = d.efc.J_rownnz.numpy()
    efc_rowadr = d.efc.J_rowadr.numpy()
    efc_colind = d.efc.J_colind.numpy()

    ordered_d = []
    for w, ref in enumerate(mjds):
      nefc = ref.nefc
      self.assertEqual(nefc, 18)
      self.assertEqual(ne[w], ref.ne)
      self.assertEqual(nefc_arr[w], nefc)

      # match each equality's contiguous block by id so atomic row allocation order does not matter
      order = np.concatenate([np.flatnonzero(efc_id[w, :nefc] == eqid) for eqid in range(mjm.neq)])
      self.assertLen(order, nefc)
      np.testing.assert_array_equal(efc_id[w, order], ref.efc_id[:nefc])
      np.testing.assert_array_equal(efc_type[w, order], ref.efc_type[:nefc])
      np.testing.assert_allclose(efc_d[w, order], ref.efc_D[:nefc], rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(efc_pos[w, order], ref.efc_pos[:nefc], rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(efc_vel[w, order], ref.efc_vel[:nefc], rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(efc_aref[w, order], ref.efc_aref[:nefc], rtol=1e-5, atol=1e-5)

      if m.is_sparse:
        dtype = ref.efc_J.dtype
        actual_j = np.zeros((nefc, mjm.nv), dtype=dtype)
        ref_j = np.zeros((nefc, mjm.nv), dtype=dtype)
        mujoco.mju_sparse2dense(
          actual_j, efc_j[w, 0].astype(dtype), efc_rownnz[w, :nefc], efc_rowadr[w, :nefc], efc_colind[w, 0]
        )
        mujoco.mju_sparse2dense(ref_j, ref.efc_J, ref.efc_J_rownnz, ref.efc_J_rowadr, ref.efc_J_colind)
      else:
        actual_j = efc_j[w, :nefc, : mjm.nv]
        ref_j = ref.efc_J[: nefc * mjm.nv].reshape((nefc, mjm.nv))
      np.testing.assert_allclose(actual_j[order], ref_j, rtol=1e-5, atol=1e-5)
      ordered_d.append(efc_d[w, order])

    if nworld == 2:
      self.assertFalse(np.allclose(ordered_d[0], ordered_d[1]))

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    nworld=(1, 2),
    overflow=(True, False),
  )
  def test_njmax_nnz_overflow_rows(self, cone, nworld, overflow):
    """Rows that do not fit in njmax_nnz are dropped instead of keeping stale sparse layouts."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <geom type="plane" size="10 10 .01"/>
          <body pos="0 0 1">
            <joint range="-.1 .1"/>
            <geom size=".05" contype="0" conaffinity="0"/>
          </body>
          <body pos="1 0 1">
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body pos="2 0 1">
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body pos="3 0 1">
            <freejoint/>
            <geom size=".1"/>
          </body>
          <body pos="4 0 1">
            <freejoint/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos=".5  1 0 .09 1 0 0 0  2 0 .09 1 0 0 0  3 0 .09 1 0 0 0  4 0 .09 1 0 0 0"/>
        </keyframe>
      </mujoco>
      """,
      overrides={"opt.cone": cone},
      nworld=nworld,
      njmax_nnz=30 if overflow else None,
    )
    self.assertTrue(m.is_sparse)
    self.assertLessEqual(mjm.nv, d.njmax_nnz)

    # limit and contacts active: needs more Jacobian storage than njmax_nnz
    mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
    d.qpos.assign(np.tile(mjd.qpos, (nworld, 1)))

    # stale layout from a previous step: rows covering the whole storage
    d.efc.J_rowadr.fill_(0)
    d.efc.J_rownnz.fill_(mjm.nv)
    d.overflow.zero_()

    mjw.fwd_position(m, d)

    nefc = d.nefc.numpy()
    efc_type = d.efc.type.numpy()
    rowadr = d.efc.J_rowadr.numpy()
    rownnz = d.efc.J_rownnz.numpy()
    colind = d.efc.J_colind.numpy()
    nnz_overflow = d.overflow.numpy() & int(mjw.OverflowType.NJMAX_NNZ)
    for worldid in range(nworld):
      self.assertEqual(bool(nnz_overflow[worldid]), overflow)
      nrow = min(nefc[worldid], d.njmax)
      self.assertGreater(nrow, 0)
      adr, nnz = rowadr[worldid, :nrow], rownnz[worldid, :nrow]

      np.testing.assert_array_less(-1, adr)
      np.testing.assert_array_less(adr + nnz, d.njmax_nnz + 1)
      order = np.argsort(adr)
      np.testing.assert_array_less((adr + nnz)[order][:-1], adr[order][1:] + 1, err_msg="overlapping rows")

      is_contact = efc_type[worldid, :nrow] >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
      _assert_eq(nnz[is_contact], 6, "contact rownnz")
      for a, n in zip(adr, nnz):
        cols = colind[worldid, 0, a : a + n]
        self.assertTrue(np.all((cols >= 0) & (cols < mjm.nv)), f"colind {cols}")

  @parameterized.parameters(
    *itertools.product(
      ("jdotv/connect_2d.xml", "jdotv/connect_3d.xml", "jdotv/weld_3d.xml"),
      (mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    )
  )
  def test_jdotv(self, xml, jacobian):
    """Test Jdotv correction."""
    mjm, mjd, m, d = test_data.fixture(xml, keyframe=0, overrides={"opt.jacobian": jacobian})

    mujoco.mj_forward(mjm, mjd)
    wp.copy(d.qvel, wp.array(mjd.qvel, dtype=float))

    for arr in (d.ne, d.nefc, d.nf, d.nl, d.efc.type):
      arr.fill_(-1)
    for arr in (d.efc.J, d.efc.D, d.efc.vel, d.efc.aref, d.efc.pos, d.efc.margin):
      arr.fill_(wp.inf)

    mjw.make_constraint(m, d)

    _assert_eq(d.ne.numpy()[0], mjd.ne, "ne")
    _assert_eq(d.nefc.numpy()[0], mjd.nefc, "nefc")
    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc", m.nv)

  # TODO(thowell): Add support for quadratic flex interpolation.
  @parameterized.parameters(
    ("2 1 2", "none"),
    ("2 2 2", "bend"),
  )
  def test_flex_interpolated(self, cellcount, elastic2d):
    """Test collision and constraint generation for interpolated volume and shell flexes."""
    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if elastic2d != "none" and not util_pkg.check_version("mujoco>=4.1.1"):
      self.skipTest("Requires MuJoCo >= 4.1.1")
    xml = f"""
      <mujoco>
        <option solver="CG" tolerance="1e-6" timestep=".001"/>
        <worldbody>
          <body pos="0 0 0.07">
            <freejoint/>
            <geom type="box" size=".05 .05 .05" mass="1"/>
          </body>
          <flexcomp name="softbody" type="grid" count="4 2 4" spacing=".025 .05 .025" pos="0 0 0"
                    dim="3" cellcount="{cellcount}" radius=".001"
                    mass="5" dof="trilinear">
            <elasticity young="1e4" poisson="0.3" damping="1e-3" elastic2d="{elastic2d}" thickness="0.01"/>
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
    )

    mjw.kinematics(m, d)
    mjw.make_constraint(m, d)

    self.assertGreater(mjd.nefc, 0, "Expected active contacts in MuJoCo")
    self.assertEqual(d.nefc.numpy()[0], mjd.nefc, "nefc mismatch")
    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, f"efc_flex_interpolated_trilinear_{elastic2d}", m.nv)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.1.1"),
    "Requires MuJoCo >= 4.1.1",
  )
  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE)
  def test_flex_cage_selfcollide(self, jacobian):
    """Test shell-cage self-collision filtering and contact constraint parity."""
    xml = """
      <mujoco>
        <option solver="CG" tolerance="1e-6" timestep=".001"/>
        <worldbody>
          <geom type="plane" size="2 2 0.05"/>
          <flexcomp name="shell" type="grid" count="4 4 3" cellcount="2 2 1"
                    spacing=".04 .04 .04" pos="0 0 0.04" dim="3" radius=".008"
                    mass="1" dof="trilinear">
            <elasticity young="1e4" poisson="0.3" elastic2d="both" thickness="0.01"/>
            <contact selfcollide="auto"/>
          </flexcomp>
        </worldbody>
      </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(
      xml=xml,
      qpos_noise=0.005,
      qvel_noise=0.05,
      # sort contacts: the constraint comparison assumes MuJoCo's contact order
      overrides={"opt.jacobian": jacobian, "opt.deterministic": mjw.DeterminismType.CONTACTS},
    )

    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.collision(m, d)
    mjw.make_constraint(m, d)

    self.assertGreater(mjd.nefc, 0)
    self.assertEqual(d.nefc.numpy()[0], mjd.nefc, "nefc mismatch")
    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, f"efc_flex_cage_selfcollide_{jacobian}", m.nv)

  @parameterized.parameters(mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC)
  def test_flex_interpolated_articulated_sparse(self, cone):
    """Test sparse contact Jacobians for an interpolated flex mounted on an articulated chain."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
        <mujoco>
          <worldbody>
            <geom type="plane" size="2 2 0.05"/>
            <body name="finger" pos="0 0 0.25">
              <joint axis="0 1 0"/>
              <geom size="0.03" mass="0.3"/>
              <body name="mount" pos="0.04 0 -0.08">
                <geom size="0.02" mass="0.1"/>
                <flexcomp name="pad" type="grid" count="2 2 2" spacing="0.08 0.08 0.08"
                          pos="0 0 -0.14" dim="3" dof="trilinear" radius="0.02" mass="0.4">
                  <pin id="2 3 6 7"/>
                  <contact condim="3" selfcollide="none"/>
                  <elasticity young="2e4" poisson="0.3" elastic2d="none"/>
                </flexcomp>
              </body>
            </body>
          </worldbody>
        </mujoco>
      """,
      qvel_noise=0.5,
      overrides={
        "opt.cone": cone,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE,
      },
    )

    mjw.kinematics(m, d)
    mjw.make_constraint(m, d)

    self.assertGreater(mjd.nefc, 0, "Expected active contacts in MuJoCo")
    self.assertEqual(d.nefc.numpy()[0], mjd.nefc, "nefc mismatch")
    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, f"efc_flex_interp_articulated_{cone}", m.nv)

  def test_flex_interpolated_empty_cell(self):
    """Test contact Jacobians of interpolated flex vertices redirected from an empty cell."""
    # cell 1 (x in [0.5, 1]) only contains a 1% sliver and is pruned as empty, so the vertices at
    # x = 0.5 and x = 0.505 are redirected to cell 0 and extrapolated, also for contact weights
    mjm, mjd, m, d = test_data.fixture(
      xml="""
        <mujoco>
          <option solver="CG" tolerance="1e-6" timestep=".001"/>
          <worldbody>
            <geom type="plane" size="5 5 .1"/>
            <flexcomp name="sliver" type="direct" dim="3" dof="trilinear" mass="1"
                      cellcount="2 1 1" radius="0.001"
                      point="0.0 0 0  0.5 0 0  0.0 1 0  0.5 1 0
                             0.0 0 1  0.5 0 1  0.0 1 1  0.5 1 1
                             0.505 0 0  0.505 1 0  0.505 0 1  0.505 1 1
                             1.0 0.5 0.5"
                      element="0 1 2 4  3 2 1 7  5 1 4 7  6 2 4 7  1 2 4 7
                               1 8 3 5  9 3 8 11  10 8 5 11  7 3 5 11  8 3 5 11">
              <contact condim="3" selfcollide="none"/>
              <elasticity young="1e4" poisson="0.3" elastic2d="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
      """,
      overrides={
        "opt.cone": mujoco.mjtCone.mjCONE_ELLIPTIC,
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE,
      },
    )

    # some contact vertex is redirected away from its natural cell
    self.assertGreater(mjm.flex_interp[0], 0)
    cellnum = mjm.flex_cellnum[0]
    natcell = np.clip(np.floor(mjm.flex_vert0 * cellnum).astype(int), 0, cellnum - 1)
    natcell = natcell[:, 0] * cellnum[1] * cellnum[2] + natcell[:, 1] * cellnum[2] + natcell[:, 2]
    redirected = (mjm.flex_vertcell >= 0) & (mjm.flex_vertcell != natcell)
    contact_verts = [v for v, f in zip(mjd.contact.vert.flat, mjd.contact.flex.flat) if f == 0 and v >= 0]
    self.assertTrue(any(redirected[v] for v in contact_verts), "Expected contacts at redirected vertices")

    mjw.kinematics(m, d)
    mjw.make_constraint(m, d)

    self.assertGreater(mjd.nefc, 0, "Expected active contacts in MuJoCo")
    self.assertEqual(d.nefc.numpy()[0], mjd.nefc, "nefc mismatch")
    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc_flex_interpolated_empty_cell", m.nv)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  def test_flex_cage_near_cancel_invweight(self):
    """Test shell-cage (flex_interp < 0) squared weights when linear invweight nearly cancels."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="probe" pos="0 0 -0.081">
            <joint type="slide"/>
            <geom size="0.03" mass="1" condim="1" solimp="0.9 0.9 0.001"/>
          </body>
          <flexcomp name="shell" type="grid" count="2 2 2" spacing="0.1 0.1 0.1"
                    dim="3" mass="0.08" radius="0.001" dof="trilinear" cellcount="1 1 1">
            <elasticity young="1e4" poisson="0.2" thickness="0.01" elastic2d="both"/>
            <contact selfcollide="none" condim="1" solimp="0.9 0.9 0.001"/>
            <pin id="0 2 4 6"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE},
    )
    self.assertLess(mjm.flex_interp[0], 0)

    nstart = int(mjm.flex_nodeadr[0])
    free_node = next(
      n for n in range(int(mjm.flex_nodenum[0])) if mjm.body_invweight0[mjm.flex_nodebodyid[nstart + n], 0] > 0.0
    )
    free_invw = float(np.float32(mjm.body_invweight0[mjm.flex_nodebodyid[nstart + free_node], 0]))
    probe_body = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "probe")
    probe_invw = float(np.float32(mjm.body_invweight0[probe_body, 0]))

    eps = 1e-5
    w_neg = float(np.float32(-(probe_invw - eps) / free_invw))
    lin_f32 = float(np.float32(probe_invw) + np.float32(w_neg) * np.float32(free_invw))
    self.assertGreater(lin_f32, 0.0)
    self.assertLess(lin_f32, 2.0 * eps)

    cvadr = int(mjm.flex_cagevertadr[0])
    vertnode = np.array(mjm.flex_vertnode, dtype=np.int32, copy=True)
    vertweight = np.array(mjm.flex_vertweight, dtype=np.float64, copy=True)
    assigned = 0
    for v in range(int(mjm.flex_vertnum[0])):
      best_k = int(np.argmax(vertweight[cvadr + v]))
      n0 = int(vertnode[cvadr + v, best_k])
      if mjm.body_invweight0[mjm.flex_nodebodyid[nstart + n0], 0] == 0.0:
        vertnode[cvadr + v] = [n0, free_node, n0, n0]
        vertweight[cvadr + v] = [1.0 - w_neg, w_neg, 0.0, 0.0]
        assigned += 1
    self.assertEqual(assigned, 4)

    mjm.flex_vertnode[:] = vertnode
    mjm.flex_vertweight[:] = vertweight
    m.flex_vertnode.assign(vertnode)
    m.flex_vertweight.assign(vertweight.astype(np.float32))

    mujoco.mj_forward(mjm, mjd)
    # Reuse C-computed contacts to test make_constraint without compiling flex elem narrowphase.
    d = mjw.put_data(mjm, mjd)
    d.nefc.fill_(-1)
    d.efc.type.fill_(-1)
    d.efc.id.fill_(-1)
    d.efc.pos.fill_(wp.inf)
    d.efc.vel.fill_(wp.inf)
    d.efc.aref.fill_(wp.inf)
    d.efc.D.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mjw.make_constraint(m, d)

    self.assertGreater(mjd.nefc, 0)
    nefc = int(d.nefc.numpy()[0])
    self.assertEqual(nefc, mjd.nefc)
    efc_type = d.efc.type.numpy()[0, :nefc]
    efc_d = d.efc.D.numpy()[0, :nefc]
    np.testing.assert_array_equal(efc_type, int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))
    expected_diag = probe_invw + w_neg * w_neg * free_invw
    expected_d = 1.0 / (expected_diag * (1.0 - 0.9) / 0.9)
    np.testing.assert_allclose(efc_d, expected_d, rtol=1e-5, atol=1e-5)
    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "efc_flex_cage_near_cancel", m.nv)

  def test_flex_interp_negative_invweight_fallback(self):
    """Test invweight <= 0 squared fallback for extrapolated flex_interp == 1 vertices."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="5 5 .1" condim="1" solimp="0.9 0.9 0.001"/>
          <flexcomp name="sliver" type="direct" dim="3" dof="trilinear" mass="1"
                    cellcount="2 1 1" radius="0.001"
                    point="0.0 0 0  0.5 0 0  0.0 1 0  0.5 1 0
                           0.0 0 1  0.5 0 1  0.0 1 1  0.5 1 1
                           0.505 0 0  0.505 1 0  0.505 0 1  0.505 1 1
                           1.0 0.5 0.5"
                    element="0 1 2 4  3 2 1 7  5 1 4 7  6 2 4 7  1 2 4 7
                             1 8 3 5  9 3 8 11  10 8 5 11  7 3 5 11  8 3 5 11">
            <pin id="4 5 6 7"/>
            <contact condim="1" selfcollide="none" solimp="0.9 0.9 0.001"/>
            <elasticity young="1e4" poisson="0.3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE},
    )
    self.assertEqual(mjm.flex_interp[0], 1)

    d.nefc.fill_(-1)
    d.efc.type.fill_(-1)
    d.efc.J_rownnz.fill_(-1)
    d.efc.D.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.make_constraint(m, d)

    nacon = int(d.nacon.numpy()[0])
    nefc = int(d.nefc.numpy()[0])
    self.assertEqual(nacon, mjd.ncon)
    con_flex = d.contact.flex.numpy()[:nacon]
    con_vert = d.contact.vert.numpy()[:nacon]
    con_efc = d.contact.efc_address.numpy()[:nacon, 0]
    efc_type = d.efc.type.numpy()[0, :nefc]
    efc_rownnz = d.efc.J_rownnz.numpy()[0, :nefc]
    efc_d = d.efc.D.numpy()[0, :nefc]

    nstart = int(mjm.flex_nodeadr[0])
    vstart = int(mjm.flex_vertadr[0])
    cellnum = mjm.flex_cellnum[0]
    checked_negative = 0
    for c in range(nacon):
      efcid = int(con_efc[c])
      if efcid < 0:
        continue
      for side in (0, 1):
        v = int(con_vert[c, side])
        if con_flex[c, side] != 0 or v < 0:
          continue
        coord = mjm.flex_vert0[vstart + v]
        if coord[0] <= 0.5 or coord[2] != 0.0:
          continue
        w_extrap = 1.0 - float(cellnum[0]) * float(coord[0])
        self.assertLess(w_extrap, 0.0)
        gj = 1 if coord[1] > 0.5 else 0
        free_nidx = nstart + gj * (int(cellnum[2]) + 1)
        pinned_nidx = nstart + ((int(cellnum[1]) + 1) + gj) * (int(cellnum[2]) + 1)
        self.assertEqual(mjm.body_invweight0[mjm.flex_nodebodyid[pinned_nidx], 0], 0.0)
        free_invw = float(mjm.body_invweight0[mjm.flex_nodebodyid[free_nidx], 0])
        self.assertGreater(free_invw, 0.0)
        expected_d = 1.0 / (w_extrap * w_extrap * free_invw * (1.0 - 0.9) / 0.9)
        self.assertEqual(int(efc_type[efcid]), int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))
        np.testing.assert_allclose(efc_d[efcid], expected_d, rtol=1e-4, atol=1e-4)
        checked_negative += 1
    self.assertGreater(checked_negative, 0)

    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if util_pkg.check_version("mujoco>=4.1.1"):
      # MJWarp keeps rownnz == 0 rows for all-pinned static-plane contacts; MuJoCo omits them.
      for c in range(nacon):
        efcid = int(con_efc[c])
        mj_efcid = int(mjd.contact.efc_address[c])
        if mj_efcid >= 0:
          self.assertGreaterEqual(efcid, 0)
          self.assertGreater(int(efc_rownnz[efcid]), 0)
          _assert_eq(efc_d[efcid], mjd.efc_D[mj_efcid], f"efc_D_con_{c}", tol=1e-4)
        elif efcid >= 0:
          self.assertEqual(int(efc_rownnz[efcid]), 0)

  def test_weld_coriolis(self):
    """Test weld Coriolis term Jdotv_r with default torquescale and high velocity."""
    xml = """
      <mujoco>
        <worldbody>
          <body name="body1" pos="0 0 0">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
          <body name="body2" pos="0 0 1">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
        </worldbody>
        <equality>
          <weld body1="body1" body2="body2"/>
        </equality>
        <keyframe>
          <key qpos="0.1 0.2 0.3 0.5940885257860046 0.3960590171906697 0.49507377148833714 0.49507377148833714
                     -0.1 0.5 0.8 0.502518907629606 -0.30151134457776363 0.8040302522073697 0.10050378152592121"
               qvel="1.0 -2.0 3.0 5.0 10.0 -8.0 -3.0 2.0 1.0 -7.0 4.0 6.0"/>
        </keyframe>
      </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=0)

    mjw.make_constraint(m, d)

    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "weld_coriolis", m.nv, tol=1e-3)

  @parameterized.product(
    xml=[
      """
          <mujoco>
            <worldbody>
              <geom type="plane" size="5 5 .1" surfacevel=".5 0 0  0 0 0"/>
              <body pos="0 0 .099">
                <freejoint/>
                <geom type="box" size=".1 .1 .1" mass="1"/>
              </body>
            </worldbody>
          </mujoco>
          """,
      """
          <mujoco>
            <worldbody>
              <geom type="plane" size="5 5 .1" condim="6" surfacevel="0 0 0  0 0 1"/>
              <body pos="0 0 .099">
                <freejoint/>
                <geom type="box" size=".1 .1 .1" mass="1" condim="6"/>
              </body>
            </worldbody>
          </mujoco>
          """,
      """
          <mujoco>
            <worldbody>
              <geom type="plane" size="5 5 .1" surfacevel="0 0 1  0 0 0"/>
              <body pos="0 0 .099">
                <freejoint/>
                <geom type="box" size=".1 .1 .1" mass="1"/>
              </body>
            </worldbody>
          </mujoco>
          """,
      """
          <mujoco>
            <worldbody>
              <geom type="box" size=".05 .3 .5" pos="-.152 0 .5" surfacevel="0 0 1  0 0 0"/>
              <geom type="box" size=".05 .3 .5" pos=".152 0 .5" surfacevel="0 0 1  0 0 0"/>
              <body pos="0 0 .5">
                <freejoint/>
                <geom type="box" size=".103 .1 .1" mass=".2"/>
              </body>
            </worldbody>
          </mujoco>
          """,
      """
          <mujoco>
            <worldbody>
              <geom type="plane" size="10 10 .1" friction="0 0 0" condim="1" priority="1"/>
              <body name="vehicle" pos="0 0 .15">
                <freejoint/>
                <geom type="box" size=".5 .3 .04" mass="10"/>
                <geom type="box" size=".4 .25 .01" pos="0 0 .05" mass=".01" surfacevel=".3 0 0  0 0 0"/>
              </body>
              <body name="cargo" pos="0 0 .28">
                <freejoint/>
                <geom type="box" size=".08 .08 .08" mass=".1"/>
              </body>
            </worldbody>
            <keyframe>
              <key qvel=".2 0 0 0 0 0  0 0 0 0 0 0"/>
            </keyframe>
          </mujoco>
          """,
    ],
    cone=[ConeType.PYRAMIDAL, ConeType.ELLIPTIC],
    jacobian=[mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE],
  )
  def test_surfacevel(self, xml, cone, jacobian):
    """Test surfacevel calculation."""
    keyframe = 0 if "<keyframe>" in xml else None
    mjm, mjd, m, d = test_data.fixture(xml=xml, keyframe=keyframe, overrides={"opt.cone": cone, "opt.jacobian": jacobian})

    d.efc.vel.fill_(wp.inf)
    d.efc.aref.fill_(wp.inf)
    mjw.make_constraint(m, d)

    self.assertGreater(mjd.nefc, 0)
    _assert_efc_eq(mjm, m, d, mjd, mjd.nefc, "surfacevel", m.nv)

  @parameterized.product(
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    nworld=(1, 2),
  )
  def test_contact_surfacevel_external(self, cone, nworld):
    """Applies external contact.surfacevel when geom_surfacevel is zero."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="2 2 0.01" condim="4" friction="0.8 0.02 0.001"/>
          <body pos="0 0 0.095">
            <freejoint/>
            <geom size="0.1" condim="4" friction="0.8 0.02 0.001"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.cone": cone},
      nworld=nworld,
    )
    self.assertFalse(mjm.flg_surfacevel)
    self.assertFalse(m.flg_surfacevel)
    self.assertEqual(mjd.ncon, 1)

    mjm.flg_surfacevel = 1
    m.flg_surfacevel = True

    sv_worlds = [np.array([0.4, -0.25, 0.8], dtype=np.float32)]
    if nworld == 2:
      sv_worlds.append(np.array([-0.3, 0.5, -0.6], dtype=np.float32))

    sv_np = d.contact.surfacevel.numpy()
    worldid = d.contact.worldid.numpy()[:nworld]
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)

    for w in range(nworld):
      conid = int(np.flatnonzero(worldid == w)[0])
      sv_np[conid] = sv_worlds[w]
      mjds[w].contact.surfacevel[0] = sv_worlds[w]
      mujoco.mj_makeConstraint(mjm, mjds[w])
      mujoco.mj_fwdVelocity(mjm, mjds[w])

    d.contact.surfacevel.assign(sv_np)
    d.efc.Jqvel.fill_(wp.inf)
    d.efc.vel.fill_(wp.inf)
    d.efc.aref.fill_(wp.inf)
    mjw.make_constraint(m, d)

    nefc = mjd.nefc
    self.assertGreater(nefc, 1)
    efc_vel = d.efc.vel.numpy()
    efc_aref = d.efc.aref.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(efc_vel[w, :nefc], mjds[w].efc_vel[:nefc], rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(efc_aref[w, :nefc], mjds[w].efc_aref[:nefc], rtol=1e-5, atol=1e-5)

    if nworld == 2:
      self.assertFalse(np.allclose(efc_vel[0, :nefc], efc_vel[1, :nefc]))

  @parameterized.parameters(1, 2)
  def test_discrete_reference_constraint(self, nworld):
    """Verifies that discrete efc_aref and efc_D match MuJoCo C after forward actuation."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco model="test_discrete_ref">
        <option integrator="discrete"/>
        <worldbody>
          <body name="body1" pos="0 0 1">
            <joint name="jnt1" type="slide" axis="0 0 1" damping="2.0"/>
            <geom type="sphere" size="0.1" mass="1.0"/>
          </body>
          <body name="body2" pos="0 0 0.5">
            <joint name="jnt2" type="slide" axis="0 0 1" damping="1.0"/>
            <geom type="sphere" size="0.1" mass="1.0"/>
          </body>
        </worldbody>
        <equality>
          <joint joint1="jnt1" joint2="jnt2" polycoef="0 1 0 0 0" solref="0.01 1" solimp="0.9 0.95 0.001"/>
        </equality>
        <actuator>
          <position joint="jnt1" kp="100" dampratio="1"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      ctrl = d.ctrl.numpy()
      ctrl[1] = 0.5
      d.ctrl.assign(ctrl)
      mjd1.ctrl[:] = ctrl[1]
      qvel = d.qvel.numpy()
      qvel[1, 0] = 0.8
      qvel[1, 1] = -0.4
      d.qvel.assign(qvel)
      mjd1.qvel[:] = qvel[1]
      mjds.append(mjd1)

    d.efc.D.fill_(wp.inf)
    d.efc.aref.fill_(wp.inf)

    mjw.forward(m, d)

    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      nefc = mjds[w].nefc
      np.testing.assert_allclose(d.efc.D.numpy()[w, :nefc], mjds[w].efc_D[:nefc], rtol=1e-4, atol=1e-5)
      np.testing.assert_allclose(d.efc.aref.numpy()[w, :nefc], mjds[w].efc_aref[:nefc], rtol=1e-4, atol=1e-5)

    if nworld == 2:
      self.assertFalse(np.allclose(d.efc.aref.numpy()[0], d.efc.aref.numpy()[1]))

  @parameterized.product(
    nworld=(1, 2),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_discrete_jdotv(self, nworld, jacobian):
    """Discrete connect and weld rows scale Jdot*v by -0.5 * (1 + 1 / f) without fp32 overflow."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.02" integrator="discrete" gravity="0 0 0">
          <flag contact="disable" island="disable" warmstart="disable"/>
        </option>
        <worldbody>
          <body name="b1" pos="0 0 1">
            <freejoint/>
            <geom type="box" size="0.1 0.15 0.2" mass="1.2"/>
          </body>
          <body name="b2" pos="0.4 0.1 1">
            <joint type="ball"/>
            <geom type="box" size="0.12 0.08 0.15" mass="0.8"/>
          </body>
          <body name="planar" pos="1 0 0">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
        <equality>
          <connect body1="b1" body2="b2" anchor="0.2 0.05 -0.1"/>
          <connect body1="b1" body2="b2" anchor="0.2 0.05 -0.1" solref="1e-9 1"/>
          <weld body1="b1" body2="b2" anchor="0.2 0.05 -0.1" torquescale="0.7"/>
          <weld body1="b1" body2="b2" anchor="0.2 0.05 -0.1" solref="1e-9 1" torquescale="0.7"/>
          <connect body1="planar" anchor="-1 0 0" solimp="0.9 0.9 0.001"/>
          <connect body1="planar" anchor="-1 0 0" solref="1e-9 1" solimp="0.9 0.9 0.001"/>
          <connect body1="planar" anchor="-1 0 0" solref="0 -1e37" solimp="0.9 0.9 0.001"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.jacobian": jacobian},
    )

    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    qpos[:, 0] += 1e-4
    qpos[:, 1] -= 2e-4
    tilt = np.zeros(4)
    axis = np.array([1.0, -1.0, 1.0]) / np.sqrt(3.0)
    mujoco.mju_axisAngle2Quat(tilt, axis, 2e-3)
    qpos[:, 7:11] = tilt.astype(np.float32)

    omegas = [60.0] if nworld == 1 else [60.0, 40.0]
    qvel[0, :9] = [0.05, -0.04, 0.03, 2.0, -1.5, 3.0, -1.0, 2.5, -2.0]
    qvel[0, 9:] = [0.0, omegas[0], omegas[0]]
    if nworld == 2:
      qpos[1, 0] -= 3e-4
      qvel[1, :9] = [-0.03, 0.06, -0.02, -1.5, 2.0, -2.5, 1.8, -1.2, 2.2]
      qvel[1, 9:] = [0.0, omegas[1], omegas[1]]
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)

    mjw.fwd_kinematics(m, d)
    mjw.com_vel(m, d)

    for arr in (d.ne, d.nefc, d.efc.type, d.efc.id):
      arr.fill_(-1)
    for arr in (d.efc.D, d.efc.pos, d.efc.vel, d.efc.aref):
      arr.fill_(wp.inf)

    mjw.make_constraint(m, d)

    ne = d.ne.numpy()
    nefc_arr = d.nefc.numpy()
    efc_id = d.efc.id.numpy()
    efc_d = d.efc.D.numpy()
    efc_aref = d.efc.aref.numpy()

    # analytic check on the planar circle (pos = 0, vel = 0, Jdot*v = (w^2, 0, 0))
    h = 0.02
    imp = 0.9
    tc = 0.02
    f_mod = 1.0 + h * (2.0 / (imp * tc)) + h * h * (1.0 / (imp * tc) ** 2) * imp
    ordered_aref = []
    for w in range(nworld):
      nefc = 27  # 3 + 3 + 6 + 6 + 3 + 3 + 3
      self.assertEqual(ne[w], nefc)
      self.assertEqual(nefc_arr[w], nefc)
      order = np.concatenate([np.flatnonzero(efc_id[w, :nefc] == eqid) for eqid in range(mjm.neq)])
      self.assertLen(order, nefc)
      aref_w = efc_aref[w, order]
      self.assertTrue(np.all(np.isfinite(aref_w)))

      jdv_x = omegas[w] ** 2
      np.testing.assert_allclose(aref_w[18], -0.5 * (1.0 + 1.0 / f_mod) * jdv_x, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(aref_w[21], -0.5 * jdv_x, rtol=1e-5, atol=1e-5)
      # 0.5 * f * jdv_x exceeds FLT_MAX at w = 60, verifying no intermediate overflow
      np.testing.assert_allclose(aref_w[24], -0.5 * jdv_x, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(aref_w[[19, 20, 22, 23, 25, 26]], 0.0, atol=1e-5)

      # TODO(team): remove once mujoco >= 4.2.1 is required.
      if util_pkg.check_version("mujoco>=4.2.1"):
        ref = mjd if w == 0 else mujoco.MjData(mjm)
        ref.qpos[:] = qpos[w]
        ref.qvel[:] = qvel[w]
        mujoco.mj_forward(mjm, ref)
        self.assertEqual(ref.nefc, nefc)
        # stiff rows hit the MJ_MAXIMP ceiling, where fp32 (1 - 0.9999) differs by ~1.7e-4
        np.testing.assert_allclose(efc_d[w, order], ref.efc_D[:nefc], rtol=1e-3, atol=1e-4)
        # stiff rows (tc = 1e-9) amplify fp32 anchor-position rounding by 1 / h^2 = 2500
        np.testing.assert_allclose(aref_w, ref.efc_aref[:nefc], rtol=1e-4, atol=1e-4)
      ordered_aref.append(aref_w)

    if nworld == 2:
      self.assertFalse(np.allclose(ordered_aref[0], ordered_aref[1]))

  @parameterized.product(
    nworld=(1, 2),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_discrete_refsafe_elliptic_friction(self, nworld, jacobian):
    """Elliptic friction rows use the unclamped normal regularization under discrete refsafe."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.02" integrator="discrete" cone="elliptic" impratio="10">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 0.1" euler="0 20 0" friction="0.5 0.5 0.01" solref="0.002 1"/>
          <body pos="0 0 0.0995">
            <freejoint/>
            <geom size="0.1" mass="1" friction="0.5 0.5 0.01" solref="0.002 1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.jacobian": jacobian},
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qvel = d.qvel.numpy()
      qvel[1, :3] = [0.3, -0.2, -0.5]
      d.qvel.assign(qvel)
      mjd1.qvel[:] = qvel[1]
      mjds.append(mjd1)

    d.efc.D.fill_(wp.inf)
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)

    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      nefc = mjds[w].nefc
      self.assertEqual(nefc, 3)
      # refsafe clamps the normal row, so the friction-to-normal ratio is no longer 1/impratio
      self.assertGreater(mjds[w].efc_R[0] / mjds[w].efc_R[1], 2.0 * mjm.opt.impratio)
      _assert_eq(d.efc.D.numpy()[w, :nefc], mjds[w].efc_D[:nefc], f"efc_D_world_{w}")
      _assert_eq(d.qacc.numpy()[w], mjds[w].qacc, f"qacc_world_{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_regularize_constraint_ceiling(self, nworld):
    """Verifies that regularize_constraint clamps D within the impedance ceiling."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco model="test_reg_ceiling">
        <option integrator="discrete"/>
        <worldbody>
          <body name="body1" pos="0 0 1">
            <joint name="jnt1" type="slide" axis="0 0 1"/>
            <geom type="sphere" size="0.1" mass="1.0"/>
          </body>
        </worldbody>
        <equality>
          <joint joint1="jnt1" polycoef="0 1 0 0 0" solref="0.001 1" solimp="0.999 0.9999 0.001"/>
        </equality>
        <actuator>
          <velocity joint="jnt1" kv="1000"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1] = 0.005
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      ctrl = d.ctrl.numpy()
      ctrl[1] = 2.0
      d.ctrl.assign(ctrl)
      mjd1.ctrl[:] = ctrl[1]
      mjds.append(mjd1)

    d.efc.D.fill_(wp.inf)

    mjw.forward(m, d)

    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      nefc = mjds[w].nefc
      np.testing.assert_allclose(d.efc.D.numpy()[w, :nefc], mjds[w].efc_D[:nefc], rtol=1e-3, atol=1e-4)

    if nworld == 2:
      self.assertFalse(np.allclose(d.efc.D.numpy()[0], d.efc.D.numpy()[1]))

  @parameterized.product(
    cone=(mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC),
    nworld=(1, 2),
  )
  def test_regularize_constraint_contact_and_adhesion(self, cone, nworld):
    """Verifies regularize_constraint scales contact rows by r0 and updates adhesion aref."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.01"/>
        <worldbody>
          <geom type="plane" size="2 2 0.01" friction="0.8 0.01 0.001"/>
          <body name="b0" pos="0 0 0.095">
            <joint name="jx" type="slide" axis="1 0 0" stiffness="10" damping="0.5"/>
            <joint name="jz" type="slide" axis="0 0 1" stiffness="500" damping="20"/>
            <geom type="sphere" size="0.1" mass="1.0" margin="0.02"/>
          </body>
        </worldbody>
        <actuator>
          <adhesion name="adh" body="b0" ctrlrange="0 10" gain="5"/>
        </actuator>
      </mujoco>
      """,
      overrides={"opt.cone": cone},
      nworld=nworld,
    )
    mjd.ctrl[0] = 4.0
    ctrl_np = np.full((nworld, 1), 4.0, dtype=np.float32)
    if nworld == 2:
      ctrl_np[1, 0] = 8.0
      qvel_np = d.qvel.numpy()
      qvel_np[1] = [0.2, -0.3]
      d.qvel = wp.array(qvel_np, dtype=float)
    d.ctrl = wp.array(ctrl_np, dtype=float)
    d.efc.D.fill_(wp.inf)
    d.efc.aref.fill_(wp.inf)

    mujoco.mj_forward(mjm, mjd)
    mjw.forward(m, d)

    nefc = mjd.nefc
    self.assertGreater(nefc, 1)
    _assert_eq(d.efc.D.numpy()[0, :nefc], mjd.efc_D[:nefc], "efc_D")
    _assert_eq(d.efc.aref.numpy()[0, :nefc], mjd.efc_aref[:nefc], "efc_aref")
    if nworld == 2:
      self.assertFalse(np.allclose(d.efc.aref.numpy()[0, :nefc], d.efc.aref.numpy()[1, :nefc]))

  @parameterized.product(
    nworld=(1, 2),
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    has_flex=(False, True),
  )
  def test_contact_partial_njmax_overflow(self, nworld, cone, jacobian, has_flex):
    """Rejects contacts straddling njmax as a whole and clears unused efc rows."""
    flex_xml = (
      """
          <flexcomp name="f1" type="grid" count="2 2 1" spacing="0.1 0.1 0.1" pos="0 0 5" radius="0.01" dim="2" mass="0.1">
            <contact selfcollide="none" contype="2" conaffinity="2"/>
          </flexcomp>
      """
      if has_flex
      else ""
    )
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 0.1" contype="3" conaffinity="3"/>
          <body name="b1" pos="0 0 1">
            <freejoint/>
            <geom size="0.1" pos="-0.2 0 0"/>
            <geom size="0.1" pos="0.2 0 0"/>
          </body>
          {flex_xml}
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      njmax=5,
      # Reserve enough sparse nnz so parallel contacts overflow njmax rather than njmax_nnz.
      njmax_nnz=200,
      overrides={"opt.cone": cone, "opt.jacobian": jacobian},
    )
    # Match f1 only against the plane so flex contact constraints run without elem-geom narrowphase.
    self.assertEqual(m.has_flex_geom_contact, has_flex)
    self.assertFalse(m.has_flex_elem_geom_contact)

    qpos = d.qpos.numpy()
    qpos[:, 2] = 0.05 if nworld == 1 else [0.05, 0.04]
    d.qpos.assign(qpos)

    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.crb(m, d)
    mjw.collision(m, d)

    d.efc.D.fill_(wp.inf)
    d.efc.aref.fill_(wp.inf)
    d.efc.type.fill_(99)
    d.efc.id.fill_(99)
    if m.is_sparse:
      d.efc.J_rownnz.fill_(99)
    else:
      d.efc.J.fill_(wp.inf)

    mjw.make_constraint(m, d)

    ndim = 3 if cone == ConeType.ELLIPTIC else 4
    self.assertTrue(np.all(d.nefc.numpy() == 2 * ndim))

    # Exactly one contact per world fits; the straddling contact is rejected across all rows.
    efc_addr = d.contact.efc_address.numpy()[: 2 * nworld, :ndim]
    valid_mask = efc_addr[:, 0] >= 0
    rejected_mask = efc_addr[:, 0] == -1
    self.assertEqual(np.sum(valid_mask), nworld)
    self.assertEqual(np.sum(rejected_mask), nworld)
    np.testing.assert_array_equal(efc_addr[valid_mask], np.tile(np.arange(ndim, dtype=np.int32), (nworld, 1)))
    self.assertTrue(np.all(efc_addr[rejected_mask] == -1))

    # Straddling rows [ndim, njmax) must be cleared rather than retaining stale values.
    tail = slice(ndim, d.njmax)
    efc_aref = d.efc.aref.numpy()
    self.assertTrue(np.all(d.efc.D.numpy()[:, tail] == 0.0))
    self.assertTrue(np.all(efc_aref[:, tail] == 0.0))
    self.assertTrue(np.all(d.efc.type.numpy()[:, tail] == -1))
    self.assertTrue(np.all(d.efc.id.numpy()[:, tail] == -1))
    if m.is_sparse:
      self.assertTrue(np.all((d.overflow.numpy() & int(mjw.OverflowType.NJMAX_NNZ)) == 0))
      self.assertTrue(np.all(d.efc.J_rownnz.numpy()[:, tail] == 0))
      if island.island_rows(m):
        # sleep solves islands: the kept contact's rows are dense rows, which have no JTDAJ block
        self.assertTrue(np.all(d.efc.jtdaj_nblock.numpy() == 0))
      else:
        self.assertTrue(np.all(d.efc.jtdaj_nblock.numpy() == 1))
        self.assertTrue(np.all(d.efc.jtdaj_nrow.numpy()[:, 0] == ndim))
    else:
      self.assertTrue(np.all(d.efc.J.numpy()[:, tail, : m.nv] == 0.0))

    # Verify host transfer compacts rejected contacts and remaps island maps cleanly.
    mjw.forward(m, d)
    mjd_out = mujoco.MjData(mjm)
    for w in range(nworld):
      mjw.get_data_into(mjd_out, mjm, d, world_id=w)
      self.assertEqual(mjd_out.nefc, ndim)
      self.assertEqual(np.sum(mjd_out.contact.efc_address == -1), 1)
      if has_flex:
        self.assertEqual(mjd_out.nisland, 1)
        self.assertEqual(int(mjd_out.island_nefc[0]), ndim)
        np.testing.assert_array_equal(mjd_out.map_efc2iefc[mjd_out.map_iefc2efc[:ndim]], np.arange(ndim, dtype=np.int32))
        np.testing.assert_array_equal(mjd_out.map_iefc2efc[mjd_out.map_efc2iefc[:ndim]], np.arange(ndim, dtype=np.int32))

    if nworld == 2:
      self.assertFalse(np.allclose(efc_aref[0, :ndim], efc_aref[1, :ndim]))

  @parameterized.product(
    nworld=(1, 2),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
  )
  def test_regularize_constraint_njmax_overflow(self, nworld, jacobian):
    """regularize_constraint stays within njmax and skips cleared rows when nefc > njmax."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.01"/>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          <body pos="0 0 1">
            <joint name="jx" type="slide" axis="1 0 0" stiffness="10" damping="0.5"/>
            <joint name="jz" type="slide" axis="0 0 1" stiffness="500" damping="20"/>
            <geom size="0.1" pos="-0.2 0 0" mass="1"/>
            <geom size="0.1" pos="0.2 0 0" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      njmax=5,
      njmax_nnz=32,
      overrides={"opt.jacobian": jacobian},
    )

    qpos = d.qpos.numpy()
    qpos[:, 1] = -0.95
    if nworld == 2:
      qpos[1, 1] = -0.96
      qvel = d.qvel.numpy()
      qvel[1] = [0.2, -0.3]
      d.qvel.assign(qvel)
    d.qpos.assign(qpos)

    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)

    self.assertTrue(np.all(d.nefc.numpy() == 8))
    self.assertGreater(d.efc.D.shape[1], d.njmax)

    # Sentinel in padded efc.D slots past njmax must remain untouched.
    efc_D_before = d.efc.D.numpy()
    efc_D_before[:, d.njmax :] = 1234.0
    d.efc.D.assign(efc_D_before)

    mjw.fwd_actuation(m, d)

    efc_D = d.efc.D.numpy()
    efc_aref = d.efc.aref.numpy()
    self.assertTrue(np.all(np.isfinite(efc_D[:, :4]) & (efc_D[:, :4] > 0.0)))
    self.assertTrue(np.all(np.isfinite(efc_aref[:, :4])))
    self.assertTrue(np.all(efc_D[:, 4] == 0.0))
    self.assertTrue(np.all(efc_aref[:, 4] == 0.0))
    self.assertTrue(np.all(efc_D[:, d.njmax :] == 1234.0))
    if nworld == 2:
      self.assertFalse(np.allclose(efc_aref[0, :4], efc_aref[1, :4]))

  @parameterized.product(
    deterministic=(mjw.DeterminismType.NONE, mjw.DeterminismType.CONSTRAINT),
    flex=(False, True),
  )
  def test_dense_efc_J_padding_zeroed(self, deterministic, flex):
    """Non-contact dense Jacobian rows must zero nv..nv_pad padding columns."""
    if flex:
      # Flex edge equality + flex strain equality with an extra hinge so nv = 37 (nv_pad = 40).
      mjm, mjd, m, d_ref = test_data.fixture(
        xml="""
          <mujoco>
            <option jacobian="dense">
              <flag contact="disable"/>
            </option>
            <worldbody>
              <body pos="0 0 2">
                <joint/>
                <geom size="0.05"/>
              </body>
              <flexcomp name="fc_edge" type="grid" count="2 2 1" spacing="0.1 0.1 0.1"
                        pos="0 0 1" dim="2" radius="0.01" mass="1">
                <contact selfcollide="none"/>
                <edge equality="true"/>
              </flexcomp>
              <flexcomp name="fc_strain" type="grid" count="2 2 2" spacing="0.1 0.1 0.1"
                        pos="1 0 1" dim="3" radius="0.01" mass="1" dof="trilinear">
                <contact selfcollide="none"/>
                <edge equality="strain"/>
              </flexcomp>
            </worldbody>
          </mujoco>
        """,
        overrides={"opt.deterministic": deterministic},
      )
    else:
      # Rigid non-contact constraints: connect, weld, joint/tendon eq, dof/tendon friction,
      # slide/hinge/ball/tendon limits, with nv = 13 (nv_pad = 16); keyframe violates all limits.
      mjm, mjd, m, d_ref = test_data.fixture(
        xml="""
          <mujoco>
            <option jacobian="dense"/>
            <worldbody>
              <body name="b1" pos="0 0 1">
                <joint name="j1" range="-0.1 0.1" limited="true" frictionloss="0.5"/>
                <geom size="0.1"/>
              </body>
              <body name="b2" pos="0.5 0 1">
                <joint name="j2" type="slide" axis="1 0 0" range="-0.05 0.05" limited="true"/>
                <geom size="0.1"/>
              </body>
              <body name="b3" pos="1.0 0 1">
                <joint name="jb" type="ball" range="0 0.1" limited="true"/>
                <geom size="0.1"/>
              </body>
              <body name="b4" pos="1.5 0 1">
                <joint name="j4"/>
                <geom size="0.1"/>
              </body>
              <body name="b5" pos="2.0 0 1">
                <freejoint/>
                <geom size="0.1"/>
              </body>
              <body name="b6" pos="2.5 0 1">
                <joint name="j6"/>
                <geom size="0.1"/>
              </body>
            </worldbody>
            <tendon>
              <fixed name="t1" range="-0.05 0.05" limited="true" frictionloss="0.3">
                <joint joint="j1" coef="1.0"/>
                <joint joint="j4" coef="1.0"/>
              </fixed>
              <fixed name="t2">
                <joint joint="j2" coef="1.0"/>
                <joint joint="j6" coef="1.0"/>
              </fixed>
            </tendon>
            <equality>
              <connect body1="b1" body2="b4" anchor="0 0 0"/>
              <weld body1="b5" body2="b6"/>
              <joint joint1="j1" joint2="j4"/>
              <tendon tendon1="t1" tendon2="t2"/>
            </equality>
            <keyframe>
              <key qpos="0.2 0.1 0.9800666 0.1986693 0 0 0 2 0 1 1 0 0 0 0"/>
            </keyframe>
          </mujoco>
        """,
        keyframe=0,
        overrides={"opt.deterministic": deterministic},
      )

    self.assertFalse(m.is_sparse)
    self.assertLess(m.nv, m.nv_pad)

    d_tst = mjw.put_data(mjm, mjd)
    d_tst.efc.J.fill_(np.nan)

    mjw.step(m, d_ref)
    mjw.step(m, d_tst)

    nefc = int(d_tst.nefc.numpy()[0])
    self.assertGreater(nefc, 0)
    self.assertTrue(np.all(d_tst.efc.J.numpy()[:, :nefc, m.nv :] == 0.0))
    np.testing.assert_allclose(d_tst.qacc.numpy(), d_ref.qacc.numpy(), atol=1e-5, rtol=1e-5)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.product(
    model=("capstan", "hand"),
    jacobian=(mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE),
    nworld=(1, 2),
  )
  def test_capstan_rows(self, model, jacobian, nworld):
    """Tests capstan friction rows, block layout and reference tension against MuJoCo."""
    path, xml = ("tendon/capstan.xml", None) if model == "capstan" else (None, _capstan_hand_xml())
    mjm, mjds, m, d = _capstan_fixture(path, xml, nworld, {"opt.jacobian": jacobian})

    for arr in (d.nefc, d.nf, d.efc.type, d.efc.id, d.capblock_efcadr, d.capblock_num):
      arr.fill_(-1)
    for arr in (
      d.efc.J,
      d.efc.D,
      d.efc.vel,
      d.efc.aref,
      d.efc.frictionloss,
      d.ten_tref,
      d.capblock_beta,
      d.capblock_weight,
    ):
      arr.fill_(wp.nan)

    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.fwd_actuation(m, d)
    constraint.capstan_tref_refresh(m, d)

    nefc = d.nefc.numpy()
    nf = d.nf.numpy()
    efc_type = d.efc.type.numpy()
    efc_id = d.efc.id.numpy()
    efc_D = d.efc.D.numpy()
    efc_vel = d.efc.vel.numpy()
    efc_aref = d.efc.aref.numpy()
    efc_frictionloss = d.efc.frictionloss.numpy()
    ten_tref = d.ten_tref.numpy()
    efcadr = d.capblock_efcadr.numpy()
    capnum = d.capblock_num.numpy()
    beta = d.capblock_beta.numpy()
    cap_beta_w = d.cap_beta.numpy()
    weight = d.capblock_weight.numpy()
    efc_J_all = d.efc.J.numpy()
    if m.is_sparse:
      efc_J_rownnz = d.efc.J_rownnz.numpy()
      efc_J_rowadr = d.efc.J_rowadr.numpy()
      efc_J_colind = d.efc.J_colind.numpy()
    capblock = np.nonzero(mjm.tendon_capnum > 0)[0]
    nonfric = mjm.tendon_capnum == 0

    ndropped = 0
    for w, mjd in enumerate(mjds):
      if m.is_sparse:
        efc_J = np.zeros((nefc[w], m.nv))
        mujoco.mju_sparse2dense(
          efc_J,
          efc_J_all[w, 0],
          efc_J_rownnz[w, : nefc[w]],
          efc_J_rowadr[w, : nefc[w]],
          efc_J_colind[w, 0],
        )
      else:
        efc_J = efc_J_all[w, : nefc[w], : m.nv]
      if mujoco.mj_isSparse(mjm):
        mj_efc_J = np.zeros((mjd.nefc, mjm.nv))
        mujoco.mju_sparse2dense(mj_efc_J, mjd.efc_J, mjd.efc_J_rownnz, mjd.efc_J_rowadr, mjd.efc_J_colind)
      else:
        mj_efc_J = mjd.efc_J.reshape((mjd.nefc, mjm.nv))
      is_cap = mjd.efc_type[: mjd.nefc] == types.ConstraintType.FRICTION_CAPSTAN
      mj_row = {mjd.efc_id[r]: r for r in np.nonzero(is_cap)[0]}
      if nonfric.any():
        np.testing.assert_array_equal(ten_tref[w, nonfric], 0.0)
        np.testing.assert_array_equal(mjd.ten_tref[nonfric], 0.0)

      nf_eps = 0
      for i, t in enumerate(capblock):
        adr, num, nnz = mjm.tendon_capadr[t], mjm.tendon_capnum[t], mjm.ten_J_rownnz[t]
        colind = mjm.ten_J_colind[mjm.ten_J_rowadr[t] : mjm.ten_J_rowadr[t] + nnz]
        mj_all = [adr + k for k in range(num) if adr + k in mj_row]
        # skip bends where C keeps f64 rounding noise (e.g. 5.55e-17) that rounds to 0 in f32
        mj_ids = [c for c in mj_all if not (mjd.cap_beta[c] <= 1e-12 and cap_beta_w[w, c] == 0.0)]
        nf_eps += len(mj_all) - len(mj_ids)
        ndropped += num - len(mj_ids)

        # the reference tension is per tendon
        _assert_eq(ten_tref[w, t], mjd.ten_tref[t], f"ten_tref (world {w}, tendon {t})", tol=1e-3)
        if not mj_ids:
          self.assertEqual(efcadr[w, i], -1)
          self.assertEqual(capnum[w, i], 0)
          np.testing.assert_array_equal(beta[w, i], 0.0)
          np.testing.assert_array_equal(weight[w, i], 0.0)
          continue

        n = len(mj_ids)
        rows = efcadr[w, i] + np.arange(n)
        self.assertGreaterEqual(efcadr[w, i], 0)
        self.assertEqual(capnum[w, i], n)
        np.testing.assert_array_equal(efc_type[w, rows], types.ConstraintType.FRICTION_CAPSTAN)
        np.testing.assert_array_equal(efc_id[w, rows], mj_ids)

        # group weights from the tail weights of emitted bends, as mj_capstanSolveBlock
        tail = mjd.cap_weight[mj_ids]
        wgrp = np.maximum(0.0, np.concatenate(([1.0], tail)) - np.concatenate((tail, [0.0])))
        wgrp = wgrp / wgrp.sum() if wgrp.sum() > mujoco.mjMINVAL else np.full(n + 1, 1.0 / (n + 1))
        _assert_eq(weight[w, i, : n + 1], wgrp, f"capblock_weight (world {w}, block {i})")
        np.testing.assert_array_equal(weight[w, i, n + 1 :], 0.0)

        # frictionloss is 0 on capstan rows as in MuJoCo
        np.testing.assert_array_equal(efc_frictionloss[w, rows], 0.0)
        for out_k, c in enumerate(mj_ids):
          k, r, mr = c - adr, rows[out_k], mj_row[c]
          jslip = np.zeros(mjm.nv)
          jslip[colind] = mjd.ten_Jslip[mjm.tendon_slipadr[t] + k * nnz : mjm.tendon_slipadr[t] + (k + 1) * nnz]
          _assert_eq(efc_J[r], jslip, f"efc_J (world {w}, bend {c})")
          _assert_eq(efc_J[r], mj_efc_J[mr], f"efc_J vs MuJoCo row (world {w}, bend {c})")
          _assert_eq(efc_D[w, r], mjd.efc_D[mr], f"efc_D (world {w}, bend {c})", tol=1e-3)
          _assert_eq(1.0 / efc_D[w, r], mjd.efc_R[mr], f"efc_R (world {w}, bend {c})", tol=1e-3)
          _assert_eq(efc_vel[w, r], mjd.efc_vel[mr], f"efc_vel (world {w}, bend {c})")
          _assert_eq(efc_aref[w, r], mjd.efc_aref[mr], f"efc_aref (world {w}, bend {c})", tol=1e-3)
          _assert_eq(beta[w, i, out_k], mjd.cap_beta[c], f"capblock_beta (world {w}, bend {c})")
        np.testing.assert_array_equal(beta[w, i, n:], 0.0)

      self.assertEqual(nf[w], mjd.nf - nf_eps)

    if model == "capstan":
      self.assertGreater(ndropped, 0)
      self.assertTrue(nonfric.any())
    if nworld == 2:
      self.assertFalse(np.allclose(ten_tref[0], ten_tref[1]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.product(disableflag=(DisableBit.FRICTIONLOSS, DisableBit.CONSTRAINT), nworld=(1, 2))
  def test_capstan_disabled(self, disableflag, nworld):
    """Tests that capstan blocks have no rows without friction constraints."""
    mjm, mjds, m, d = _capstan_fixture("tendon/capstan.xml", None, nworld, {"opt.disableflags": disableflag})
    d.capblock_efcadr.fill_(0)

    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.fwd_actuation(m, d)
    constraint.capstan_tref_refresh(m, d)

    np.testing.assert_array_equal(d.capblock_efcadr.numpy(), -1)
    nf, nefc, efc_type = d.nf.numpy(), d.nefc.numpy(), d.efc.type.numpy()
    for w, mjd in enumerate(mjds):
      self.assertEqual(nf[w], mjd.nf)
      self.assertNotIn(types.ConstraintType.FRICTION_CAPSTAN, efc_type[w, : nefc[w]])

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.parameters(
    '<dcmotor tendon="rope" gear="3" motorconst="2" resistance="1" input="none"/>',
    '<pid tendon="rope" gear="3" input="pos vel ff" kp="10" kv="2"/>',
  )
  def test_capstan_tref_nu_mismatch(self, actuator):
    """Tests capstan_tref_refresh when m.nu != m.nactuator."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <site name="s0"/>
          <site name="peg" pos="0.3 0.2 0"/>
          <body pos="0.6 0 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size="0.05" mass="1"/>
            <site name="s1"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="rope">
            <site site="s0"/>
            <site site="peg" capstan="0.4"/>
            <site site="s1"/>
          </spatial>
        </tendon>
        <actuator>{actuator}</actuator>
      </mujoco>
      """,
      nworld=2,
    )
    self.assertNotEqual(m.nu, m.nactuator)
    qvel = np.array([[2.0], [1.0]], dtype=np.float32)
    ctrl = np.array([[1.0, 0.5, -5.0], [1.0, 0.5, -2.0]], dtype=np.float32)
    d.qvel.assign(qvel)
    if m.nu > 0:
      d.ctrl.assign(ctrl)

    d.ten_tref.fill_(wp.nan)
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.fwd_actuation(m, d)
    constraint.capstan_tref_refresh(m, d)

    ten_tref = d.ten_tref.numpy()
    for w in range(2):
      mjd = mujoco.MjData(mjm)
      mjd.qvel[:] = qvel[w]
      if m.nu > 0:
        mjd.ctrl[:] = ctrl[w]
      mujoco.mj_forward(mjm, mjd)
      self.assertGreater(mjd.ten_tref[0], 0.0)
      _assert_eq(ten_tref[w], mjd.ten_tref, f"ten_tref (world {w})", tol=1e-3)
    self.assertFalse(np.allclose(ten_tref[0], ten_tref[1]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_tref_disable_actuation(self):
    """Tests that capstan_tref_refresh skips stale actuator_force when ACTUATION is disabled."""
    mjm, _, m, d = test_data.fixture("tendon/capstan.xml", nworld=2)
    ctrl = np.array([np.linspace(-6.0, -2.0, mjm.nu), np.linspace(-3.0, -1.0, mjm.nu)], dtype=np.float32)
    d.ctrl.assign(ctrl)
    mjw.forward(m, d)
    tref_active = d.ten_tref.numpy().copy()
    self.assertTrue(np.any(np.abs(d.actuator_force.numpy()) > 0.0))

    mjm.opt.disableflags |= int(DisableBit.ACTUATION)
    m.opt.disableflags |= int(DisableBit.ACTUATION)
    mjw.inverse(m, d)
    tref_disabled = d.ten_tref.numpy()
    for w in range(2):
      mjd = mujoco.MjData(mjm)
      mjd.ctrl[:] = ctrl[w]
      mujoco.mj_inverse(mjm, mjd)
      _assert_eq(tref_disabled[w], mjd.ten_tref, f"ten_tref (world {w})", tol=1e-3)
    self.assertFalse(np.allclose(tref_disabled, tref_active))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_tref_sleep(self):
    """Tests that capstan_tref_refresh zeroes sleeping 1-tree and 2-tree tendons only."""
    mjm, _, m, d = test_data.fixture("tendon/capstan.xml", nworld=2, overrides={"opt.enableflags": types.EnableBit.SLEEP})
    d.ctrl.assign(np.full((2, mjm.nu), -10.0, dtype=np.float32))
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.fwd_actuation(m, d)

    # World 0: all trees asleep -> branch (tree 0) and wrap (trees 3, 4) zero out.
    # World 1: tree 0 awake, tree 3 asleep, tree 4 awake -> both tendons stay positive.
    d.tree_awake.assign(np.array([[0, 0, 0, 0, 0], [1, 0, 0, 0, 1]], dtype=np.int32))
    d.ten_tref.fill_(wp.nan)
    constraint.capstan_tref_refresh(m, d)
    tref = d.ten_tref.numpy()
    b_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TENDON, "branch")
    w_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TENDON, "wrap")
    np.testing.assert_array_equal(tref[0, [b_id, w_id]], 0.0)
    self.assertTrue(np.all(tref[1, [b_id, w_id]] > 0.0))


def _capstan_fixture(path, xml, nworld, overrides):
  """Capstan friction model with distinct states per world, and the MuJoCo forward of each world."""
  mjm, _, m, d = test_data.fixture(path, xml, nworld=nworld, overrides=overrides)
  rng = np.random.default_rng(0)
  mjds = []
  for _ in range(nworld):
    mjd = mujoco.MjData(mjm)
    mujoco.mj_integratePos(mjm, mjd.qpos, rng.uniform(-0.3, 0.3, mjm.nv), 1.0)
    mjd.qvel = rng.uniform(-1.0, 1.0, mjm.nv)
    mjd.ctrl = rng.uniform(-5.0, 1.0, mjm.nu)
    mujoco.mj_forward(mjm, mjd)
    mjds.append(mjd)
  d.qpos.assign(np.stack([mjd.qpos for mjd in mjds]).astype(np.float32))
  d.qvel.assign(np.stack([mjd.qvel for mjd in mjds]).astype(np.float32))
  d.ctrl.assign(np.stack([mjd.ctrl for mjd in mjds]).astype(np.float32))
  return mjm, mjds, m, d


def _capstan_hand_xml():
  """Five fingers, each with a flexor (tensionref first) and an extensor (mean) of five bends."""
  bodies, tendons, actuators = [], [], []
  site_xdz = ((-0.015, 0.012), (0.01, 0.012), (0.03, 0.012), (0.01, 0.01), (0.028, 0.01), (0.012, 0.009), (0.028, 0.009))
  for f in range(5):
    sites = {}
    for side, z in (("f", -1.0), ("e", 1.0)):
      sites[side] = [f'<site name="f{f}{side}{k}" pos="{x} 0 {z * dz}"/>' for k, (x, dz) in enumerate(site_xdz)]
    bodies.append(f"""
      <body name="f{f}" pos="0 {(f - 2) * 0.03} 0.1">
        {sites["f"][0]}{sites["e"][0]}
        <body name="f{f}b0">
          <joint axis="0 1 0" damping="0.02"/>
          <geom type="capsule" fromto="0 0 0 0.04 0 0" size="0.008" mass="0.04"/>
          {sites["f"][1]}{sites["f"][2]}{sites["e"][1]}{sites["e"][2]}
          <body name="f{f}b1" pos="0.04 0 0">
            <joint axis="0 1 0" damping="0.02"/>
            <geom type="capsule" fromto="0 0 0 0.035 0 0" size="0.007" mass="0.025"/>
            {sites["f"][3]}{sites["f"][4]}{sites["e"][3]}{sites["e"][4]}
            <body name="f{f}b2" pos="0.035 0 0">
              <joint axis="0 1 0" damping="0.01"/>
              <geom type="capsule" fromto="0 0 0 0.03 0 0" size="0.006" mass="0.015"/>
              {sites["f"][5]}{sites["f"][6]}{sites["e"][5]}{sites["e"][6]}
            </body>
          </body>
        </body>
      </body>""")
    for side, ref, stiffness, damping in (("f", "first", 80, 0.5), ("e", "mean", 60, 0.4)):
      capstan = ["" if k in (0, 6) else ' capstan="0.35"' for k in range(7)]
      path = "".join(f'<site site="f{f}{side}{k}"{capstan[k]}/>' for k in range(7))
      tendons.append(
        f'<spatial name="f{f}{side}" tensionref="{ref}" stiffness="{stiffness}" damping="{damping}" '
        f'springlength="0.08">{path}</spatial>'
      )
      actuators.append(f'<motor tendon="f{f}{side}" gear="-1"/>')
  return f"""
    <mujoco>
      <option>
        <flag contact="disable"/>
      </option>
      <worldbody>{"".join(bodies)}</worldbody>
      <tendon>{"".join(tendons)}</tendon>
      <actuator>{"".join(actuators)}</actuator>
    </mujoco>
  """


if __name__ == "__main__":
  absltest.main()
