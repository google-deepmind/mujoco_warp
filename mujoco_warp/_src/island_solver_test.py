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
"""Tests for the island Newton solver."""

import contextlib
import dataclasses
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
from mujoco_warp import SolverType
from mujoco_warp import test_data
from mujoco_warp._src import io
from mujoco_warp._src import island
from mujoco_warp._src import island_solver
from mujoco_warp._src import solver
from mujoco_warp._src import types


def _holding(islands: bool):
  """Unless islands, the world solver holds the sleeping model's sleeping DOFs."""
  return contextlib.nullcontext() if islands else mock.patch.object(island, "island_rows", lambda m: False)


def _islands(m, on: bool):
  """Islands on (the default) or off (mjDSBL_ISLAND)."""
  if on:
    m.opt.disableflags &= ~int(DisableBit.ISLAND)
  else:
    m.opt.disableflags |= int(DisableBit.ISLAND)


def _megakernel_groups():
  """Every group on the island megakernel: groups solved on-chip leave no state in the context."""
  return mock.patch.object(island_solver, "_onchip_groups", return_value=0)


def _prefill(d):
  """The solve's outputs prefilled: every entry must be written."""
  for out in (d.qacc, d.qfrc_constraint, d.efc.Ma):
    out.fill_(wp.inf)
  d.solver_niter.fill_(-1)


def _sleep_chains(equality: str) -> str:
  """A sphere on a plane and three chains of 12, 15 and 21 DOFs in the air, tied by equality.

  The last chain (q0 to b) is the one the tests put to sleep: a row lists its DOFs first.
  """
  # (soft equalities: stiff ones leave the float32 solvers 1e-3 apart)
  return f"""
    <mujoco>
      <option jacobian="sparse">
        <flag sleep="enable"/>
      </option>
      <default>
        <equality solimp=".01 .01 .001"/>
      </default>
      <worldbody>
        <geom type="plane" size="10 10 .1"/>
        <body pos="0 0 .049">
          <freejoint/>
          <geom size=".05"/>
        </body>
        <body name="r0" pos="0 2 3">
          <freejoint/>
          <geom size=".05"/>
          <body name="r1" pos=".2 0 0">
            <joint type="ball"/>
            <geom size=".05"/>
            <body name="a1" pos=".2 0 0">
              <joint type="ball"/>
              <geom size=".05"/>
            </body>
          </body>
        </body>
        <body name="p0" pos="0 3 3">
          <freejoint/>
          <geom size=".05"/>
          <body name="p1" pos=".2 0 0">
            <joint type="ball"/>
            <geom size=".05"/>
            <body name="p2" pos=".2 0 0">
              <joint type="ball"/>
              <geom size=".05"/>
              <body name="a2" pos=".2 0 0">
                <joint type="ball"/>
                <geom size=".05"/>
              </body>
            </body>
          </body>
        </body>
        <body name="q0" pos="0 4 3">
          <freejoint/>
          <geom size=".05"/>
          <body name="q1" pos=".2 0 0">
            <joint type="ball"/>
            <geom size=".05"/>
            <body name="q2" pos=".2 0 0">
              <joint type="ball"/>
              <geom size=".05"/>
              <body name="q3" pos=".2 0 0">
                <joint type="ball"/>
                <geom size=".05"/>
                <body name="q4" pos=".2 0 0">
                  <joint type="ball"/>
                  <geom size=".05"/>
                  <body name="b" pos=".2 0 0">
                    <joint type="ball"/>
                    <geom size=".05"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
      <equality>
        {equality}
      </equality>
    </mujoco>
  """


def _fixture(dense: bool = True, merge: bool = True, cone: int = ConeType.PYRAMIDAL):
  """Islands of every kind: single boxes, stacks (every factorization), a weld, an arm, a chain."""
  # the chain (18 DOFs) is a group wider than a tile; the arm's first hinge is past its limit
  mjm, mjd, m, _ = test_data.fixture(
    xml="""
    <mujoco>
      <worldbody>
        <geom type="plane" size="10 10 .1"/>
      <body name="c0" pos="8 0 .03"><freejoint/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        <body pos=".1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        <body pos=".1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        <body pos=".1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        <body pos=".1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        <body pos=".1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        <body pos=".1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
        </body></body></body></body></body></body></body></body></body></body></body></body>
      </body>
        <body name="arm" pos="7 0 1">
          <joint type="hinge" axis="0 1 0" range="-.5 -.1" frictionloss=".5"/>
          <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
          <body pos=".3 0 0">
            <joint type="hinge" axis="0 1 0" frictionloss=".2"/>
            <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
          </body>
        </body>
        <body name="s0" pos="0 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
        <body name="s1" pos="1 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
        <replicate count="6" offset="0 0 .099"><body name="k" pos="2 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body></replicate>
        <replicate count="9" offset="0 0 .099"><body name="b" pos="5 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body></replicate>
        <replicate count="12" offset="0 0 .099"><body name="t" pos="6 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body></replicate>
        <body name="fly" pos="4 0 2"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
        <body name="w0" pos="3 0 1"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
        <body name="w1" pos="3.2 0 1"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
      </worldbody>
      <equality><weld body1="w0" body2="w1"/></equality>
    </mujoco>
    """,
    overrides={"opt.cone": cone},
  )
  # the first single box slides (its contacts have a velocity); the second welded box spins (the
  # weld loads every DOF of the pair)
  mjd.qvel[20] = 1.0
  mjd.qvel[-3:] = (1.0, 2.0, 3.0)
  mujoco.mj_forward(mjm, mjd)
  d = mjw.put_data(mjm, mjd)
  _islands(m, True)
  # rows in island order, dense rows for small groups if dense; no stale Jacobian entry may be
  # used
  d.efc.J.fill_(wp.inf)
  with mock.patch.object(island, "_DENSE", dense), mock.patch.object(island, "_MERGE", merge):
    mjw.make_constraint(m, d)
  # start away from the solution so every island iterates
  d.qacc_warmstart.zero_()
  return mjm, mjd, m, d


def _world_states(mjm, mjd):
  """Four states of the fixture: itself; no contacts; other velocities; every other body lifted."""
  free = mjm.jnt_qposadr[mjm.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
  qpos, qvel = np.tile(mjd.qpos, (4, 1)), np.tile(mjd.qvel, (4, 1))
  qpos[1, free + 2] += 3.0 + 0.5 * np.arange(free.size)
  qvel[2] += 0.5 * np.random.default_rng(0).standard_normal(mjm.nv)
  qpos[3, free[::2] + 2] += 3.0
  return qpos, qvel


def _assert_Ma(mjm, mjd, d):
  """efc.Ma is M qacc at the solution, as the world solver leaves it."""
  M = np.zeros((mjm.nv, mjm.nv))
  mujoco.mj_fullM(mjm, mjd, M)
  np.testing.assert_allclose(d.efc.Ma.numpy()[0], M @ d.qacc.numpy()[0], rtol=1e-4, atol=1e-4)


def _dense_J(d):
  """World 0's Jacobian, including the rows of islands in slots (kept only there)."""
  nefc = d.nefc.numpy()[0]
  rownnz, rowadr = d.efc.J_rownnz.numpy()[0], d.efc.J_rowadr.numpy()[0]
  colind, J = d.efc.J_colind.numpy()[0, 0], d.efc.J.numpy()[0, 0]
  nv = d.qacc.shape[1]
  out = np.zeros((nefc, nv))
  for r in range(nefc):
    out[r, colind[rowadr[r] : rowadr[r] + rownnz[r]]] = J[rowadr[r] : rowadr[r] + rownnz[r]]
  if d.island_order:
    io._island_dense_rows(out, d, d.island_groups, 0)
  return out


_ROWS_XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="10 10 .1"/>
    <body pos="0 0 1"><joint name="a" type="hinge" axis="0 1 0" range="-.2 .2" frictionloss=".1"/>
      <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/></body>
    <body pos="1 0 1"><joint name="b" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/></body>
    <body pos="2 0 1"><joint name="c" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/></body>
    <body pos="3 0 1"><joint name="d" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/></body>
    <body name="e" pos="4 0 1"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
    <body name="f" pos="4.2 0 1"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
    <body pos="5 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
    <body pos="6 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
    <body pos="6 0 .148"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
    <body pos="7 0 1"><joint name="g" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/></body>
    <body pos="8 0 1"><joint name="h" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/></body>
    <body pos="9 0 1"><joint type="ball" range="0 30"/><geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/></body>
  </worldbody>
  <tendon>
    <fixed name="ab" limited="true" range="-.01 .01" frictionloss=".2"><joint joint="a" coef="1"/><joint joint="b" coef="-1"/></fixed>
    <fixed name="g"><joint joint="g" coef="1"/></fixed>
    <fixed name="h"><joint joint="h" coef="1"/></fixed>
  </tendon>
  <equality>
    <joint joint1="c" joint2="d"/>
    <connect body1="e" body2="f" anchor=".1 0 0"/>
    <tendon tendon1="g" tendon2="h"/>
  </equality>
  <keyframe>
    <key qpos=".3 .1 0 0 4 0 1 1 0 0 0 4.2 0 1 1 0 0 0 5 0 .049 1 0 0 0 6 0 .049 1 0 0 0 6 0 .148 1 0 0 0 .2 -.1 .866 .5 0 0"/>
  </keyframe>
</mujoco>
"""


class IslandSolverTest(parameterized.TestCase):
  def test_rows_in_island_order(self):
    """Island-mode constraint rows: the same rows, grouped by island, and the same islands."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    mjm, mjd, m, d = test_data.fixture(xml=_ROWS_XML, keyframe=0, overrides={"opt.cone": ConeType.PYRAMIDAL})
    self.assertTrue(m.is_sparse)

    def rows(island_solve):
      _islands(m, island_solve)
      # without slots, so islands can be rediscovered from the sparse rows
      with mock.patch.object(island, "_DENSE", False):
        mjw.make_constraint(m, d)
      nefc = d.nefc.numpy()[0]
      etype, eid = d.efc.type.numpy()[0, :nefc], d.efc.id.numpy()[0, :nefc]
      order = np.lexsort((np.arange(nefc), eid, etype))
      J = _dense_J(d)
      fields = [etype, eid, d.efc.D.numpy()[0, :nefc], d.efc.aref.numpy()[0, :nefc], J]
      return [f[order] for f in fields]

    world = rows(False)
    d.efc_islandid.fill_(-1)
    island_rows = rows(True)
    for name, a, b in zip(("type", "id", "D", "aref", "J"), island_rows, world):
      np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6, err_msg=name)

    # same islands as discovery from the finished rows
    tree_island, nisland = d.tree_island.numpy().copy(), d.nisland.numpy().copy()
    d.tree_island.fill_(-1)
    d.nisland.fill_(-1)
    d.island_order = False
    island.island(m, d)
    d.island_order = True
    np.testing.assert_array_equal(tree_island, d.tree_island.numpy())
    np.testing.assert_array_equal(nisland, d.nisland.numpy())
    # tendon (a, b), joint equality (c, d), connect (e, f), floor box, stack, tendon equality
    # (g, h), ball joint at its limit
    self.assertEqual(nisland[0], 7)

    # each island's rows are contiguous, its contacts last; MuJoCo's equality and friction counts
    nefc = d.nefc.numpy()[0]
    row_island = d.efc.island.numpy()[0, :nefc]
    self.assertTrue(np.all(np.diff(row_island) >= 0))
    np.testing.assert_array_equal(d.efc_islandid.numpy()[0, :nefc], row_island)
    etype = d.efc.type.numpy()[0, :nefc]
    for i in range(nisland[0]):
      types_i = etype[row_island == i]
      contact = types_i >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
      self.assertTrue(np.all(np.diff(contact.astype(int)) >= 0))
      self.assertEqual(d.island_ne.numpy()[0, i], np.count_nonzero(types_i == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)))
      friction = (types_i == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)) | (
        types_i == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON)
      )
      self.assertEqual(d.island_nf.numpy()[0, i], np.count_nonzero(friction))
      self.assertEqual(d.island_nefc.numpy()[0, i], len(types_i))

  def test_dense_rows(self):
    """Narrow island groups write their rows only as dense rows of whole tiles, local columns."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    rows_fixture = test_data.fixture(xml=_ROWS_XML, keyframe=0, overrides={"opt.cone": ConeType.PYRAMIDAL})
    widths = set()
    multi_tree = False
    for merge, (_, _, m, d) in itertools.product((True, False), (rows_fixture, _fixture())):
      _islands(m, True)
      self.enterContext(mock.patch.object(island, "_MERGE", merge))

      def rows():
        nefc = d.nefc.numpy()[0]
        etype, eid = d.efc.type.numpy()[0, :nefc], d.efc.id.numpy()[0, :nefc]
        order = np.lexsort((np.arange(nefc), eid, etype))
        return _dense_J(d)[order]

      with mock.patch.object(island, "_DENSE", False):
        mjw.make_constraint(m, d)
      expect = rows()
      # every dense entry must be written (stale values from other steps are not zero)
      d.efc.J.fill_(wp.inf)
      mjw.make_constraint(m, d)
      np.testing.assert_allclose(rows(), expect, atol=1e-6)

      g = island.group_buffers(m, d)
      group_dense = g.group_dense.numpy()[0]
      nv, rownnz = g.group_nv.numpy()[0], d.efc.J_rownnz.numpy()[0]
      ngroup = g.ngroup.numpy()[0]
      # dense rows for groups up to the dense width, of one tree or several: rows of its DOFs
      idof2dof, idofadr = d.map_idof2dof.numpy()[0], g.group_idofadr.numpy()[0]
      wide = np.where(nv[:ngroup] <= island.dense_width(m), nv[:ngroup], 0)
      np.testing.assert_array_equal(group_dense[:ngroup, 0], wide)
      widths.update(group_dense[:ngroup, 0])
      for i in range(ngroup):
        width, _, nrow, rowadr = group_dense[i]
        if width:
          np.testing.assert_array_equal(rownnz[rowadr : rowadr + nrow], 0)
          trees = np.unique(m.dof_treeid.numpy()[idof2dof[idofadr[i] : idofadr[i] + nv[i]]])
          multi_tree |= len(trees) > 1
    # dense rows (the chain; the welded pair, two trees) and sparse rows (the stacks)
    self.assertTrue(multi_tree)
    self.assertIn(0, widths)
    self.assertGreater(max(widths), 0)

  def test_dense_width(self):
    """Dense problems are as wide as the model's largest tree of 17 to 32 DOFs (padded to 4).

    The box falls freely, so the chain is the only group: the island solver's own path is skipped.
    """
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="10 10 .1"/>
          <body name="c0" pos="8 0 .03"><freejoint/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            <body pos=".1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            <body pos=".1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            <body pos=".1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            <body pos=".1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            <body pos=".1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            <body pos=".1 0 0"><joint type="hinge" axis="0 0 1"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .1 0 0" size=".03"/>
            </body></body></body></body></body></body></body></body></body></body></body></body>
          </body>
          <body pos="0 0 2"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.cone": ConeType.PYRAMIDAL, "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE},
    )
    # trees: the chain (18 DOFs, padded to 20) and the box (6)
    self.assertEqual(m.island_tree_nv, 20)
    _islands(m, True)
    self.assertTrue(island.island_rows(m))
    mjw.make_constraint(m, d)
    d.qacc_warmstart.zero_()
    # every DOF must be written, the box's too
    d.qacc.fill_(wp.inf)
    d.qfrc_constraint.fill_(wp.inf)
    d.efc.Ma.fill_(wp.inf)
    island_solver.solve(m, d)
    g = island.group_buffers(m, d)
    # one dense group, its rows as long as its DOFs
    self.assertEqual(
      list(g.group_dense.numpy()[0, : g.ngroup.numpy()[0], 0]), list(g.group_nv.numpy()[0, : g.ngroup.numpy()[0]])
    )
    # the chain ends within 4e-3 of MuJoCo, as the world solver does with a dense Jacobian
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-3, atol=5e-3)
    np.testing.assert_allclose(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, rtol=1e-3, atol=1e-3)
    _assert_Ma(mjm, mjd, d)

  def test_solve(self):
    """The island solve reaches MuJoCo's solution, with dense, mixed and sparse islands.

    Single trees (boxes, the chain, the arm) take the dense world solver; several trees (stacks, the
    welded pair, merged groups) the block path.
    """
    for (dense, merge), cone in itertools.product(
      ((True, True), (True, False), (False, True)), (ConeType.PYRAMIDAL, ConeType.ELLIPTIC)
    ):
      with self.subTest(dense=dense, merge=merge, cone=cone.name):
        mjm, mjd, m, d = _fixture(dense, merge, cone)
        _prefill(d)
        island_solver.solve(m, d)
        # the chain ends within 4e-3 of MuJoCo, as the world solver does with a dense Jacobian
        np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-3, atol=5e-3)
        np.testing.assert_allclose(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, rtol=1e-3, atol=1e-3)
        _assert_Ma(mjm, mjd, d)
        # from a nonzero start point (M qacc at the start matters)
        mjm, mjd, m, d = _fixture(dense, merge, cone)
        d.qacc_warmstart.assign(0.5 * mjd.qacc[None])
        _prefill(d)
        island_solver.solve(m, d)
        np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-3, atol=2e-3)

  def test_hessian(self):
    """Each island's H block is M + J'DJ over its quadratic rows, after incremental updates.

    The contacts in the cone's middle zone of an elliptic model are not in H.
    """
    niter = 0
    for dense, merge, cone in (
      (True, True, ConeType.PYRAMIDAL),
      (True, False, ConeType.PYRAMIDAL),
      (False, True, ConeType.PYRAMIDAL),
      (True, True, ConeType.ELLIPTIC),
      (True, False, ConeType.ELLIPTIC),
      (False, True, ConeType.ELLIPTIC),
    ):
      with self.subTest(dense=dense, merge=merge, cone=cone.name):
        niter = max(niter, self._check_hessian(dense, merge, cone))
    # incremental updates (niter is unwritten for dense groups)
    self.assertGreater(niter, 1)

  def _check_hessian(self, dense, merge, cone):
    mjm, mjd, m, d = _fixture(dense, merge, cone)
    with _megakernel_groups():
      ctx = island_solver.solve(m, d)

    M = np.zeros((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, mjd, M)
    J = _dense_J(d)
    D = d.efc.D.numpy()[0]
    H, row2dof = ctx.H.numpy()[0], ctx.row2dof.numpy()[0]
    row_quad = ctx.row_quad.numpy()[0]
    iefc2efc = d.map_iefc2efc.numpy()[0]
    g = island.group_buffers(m, d)
    island_nv, island_nefc, island_iefcadr = (a.numpy()[0] for a in (g.group_nv, g.group_nefc, g.group_iefcadr))
    ntiles = []
    width = g.group_dense.numpy()[0, :, 0]
    state = d.efc.state.numpy()[0]
    ndense = 0
    for i in range(g.ngroup.numpy()[0]):
      # groups with dense rows (single trees) and sparse ones alike: a block of the pool
      ndense += width[i] > 0
      c, tilebase, vbase = ctx.ntile.numpy()[0, i], ctx.tilebase.numpy()[0, i], ctx.vbase.numpy()[0, i]
      ntiles.append(c)
      dofs = row2dof[vbase : vbase + island_nv[i]]
      rows = range(island_iefcadr[i], island_iefcadr[i] + island_nefc[i])
      Hi = M[np.ix_(dofs, dofs)].copy()
      # convergence is measured relative to the island's inertia trace, as in MuJoCo
      np.testing.assert_allclose(ctx.scale.numpy()[0, i], 1.0 / np.trace(Hi), rtol=1e-5)
      for r in rows:
        if row_quad[r]:
          Jr = J[iefc2efc[r], dofs]
          Hi += D[iefc2efc[r]] * np.outer(Jr, Jr)
      for a in range(len(dofs)):
        for b in range(a, len(dofs)):
          T = island_solver._TILE
          entry = H[T * (tilebase + (a // T) * c + b // T) + a % T, b % T]
          np.testing.assert_allclose(entry, Hi[a, b], rtol=1e-4, atol=1e-4, err_msg=f"group {i} ({a}, {b})")
    # a block over one tile per side
    self.assertGreater(max(ntiles), 1)
    # H holds the rows that are quadratic at the end
    quadratic = state[: d.nefc.numpy()[0]] == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    np.testing.assert_array_equal(row_quad[: d.nefc.numpy()[0]], quadratic)
    if cone == ConeType.ELLIPTIC:
      self.assertIn(mujoco.mjtConstraintState.mjCNSTRSTATE_CONE, state[: d.nefc.numpy()[0]])
    # merging joins the single trees with their neighbours
    if dense and not merge:
      self.assertGreater(ndense, 0)
    return ctx.niter.numpy()[0, : g.ngroup.numpy()[0]].max()

  def test_blocked_flips(self):
    """A blocked group whose rows flip is factored again: its factor is that of its Hessian."""
    spheres = "".join(
      f'<body pos="{0.09 * i:.2f} {0.09 * j:.2f} {0.049 + 0.09 * k:.3f}"><freejoint/><geom type="sphere" size=".05"/></body>'
      for i in range(3)
      for j in range(2)
      for k in range(2)
    )
    # without warmstart, the first steps cross state boundaries
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option jacobian="sparse" cone="pyramidal" tolerance="1e-12"><flag warmstart="disable"/></option>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          {spheres}
          <body pos="3 3 1"><freejoint/><geom type="sphere" size=".05"/></body>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=1.0,
      nworld=16,
    )
    _islands(m, True)
    _prefill(d)
    mjw.forward(m, d)
    _prefill(d)
    ctx = island_solver.solve(m, d)
    g = island.group_buffers(m, d)
    H, U, niter = ctx.H.numpy(), ctx.U.numpy(), ctx.niter.numpy()
    nblocked = 0
    for w in range(d.nworld):
      for i in range(g.ngroup.numpy()[w]):
        n = g.group_nv.numpy()[w, i]
        if n <= island_solver._ONE_TILE_NV:
          continue
        nblocked += 1
        # U packs the group's factor row-major; H keeps its upper tiles in the pool
        tile = island_solver._TILE
        ntile, tilebase = ctx.ntile.numpy()[w, i], ctx.tilebase.numpy()[w, i]
        size = ntile * tile
        factor = np.triu(U[w].reshape(-1)[tilebase * tile * tile :][: size * size].reshape(size, size)[:n, :n])
        r, c = np.triu_indices(n)
        hess = np.zeros((n, n))
        hess[r, c] = H[w, tile * (tilebase + (r // tile) * ntile + c // tile) + r % tile, c % tile]
        hess = hess + np.triu(hess, 1).T
        np.testing.assert_allclose(factor.T @ factor, hess, atol=1e-5 * np.abs(hess).max(), err_msg=f"world {w}")
    self.assertGreater(nblocked, 0)
    self.assertGreater(niter.max(), 1)

  def test_blocked_cone_leaves(self):
    """A blocked group whose cone contact leaves the cone is factored again without it."""
    # a body of 50 DOFs slides slowly on the plane; gravity lifts it off
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
    <mujoco>
      <option cone="elliptic" jacobian="sparse" gravity="0 0 5" tolerance="1e-10"/>
      <worldbody>
        <geom type="plane" size="10 10 .1"/>
        <body pos="0 0 .0299">
          <freejoint/>
          <geom type="sphere" size=".03"/>
          <replicate count="44" euler="0 0 8">
            <body pos=".2 0 .2">
              <joint type="hinge" axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 .1 0 0" size=".01"/>
            </body>
          </replicate>
        </body>
        <body pos="0 3 1">
          <freejoint/>
          <geom type="sphere" size=".05"/>
        </body>
      </worldbody>
    </mujoco>
    """
    )
    mjd.qvel[0] = 0.02
    mujoco.mj_forward(mjm, mjd)
    d = mjw.put_data(mjm, mjd)
    # the contact is in the cone's middle zone at the start point
    d.qacc_warmstart.zero_()
    mjw.forward(m, d)
    _prefill(d)
    ctx = island_solver.solve(m, d)
    group = int(np.argmax(d.island_groups.group_nv.numpy()[0]))
    n = d.island_groups.group_nv.numpy()[0, group]
    self.assertGreater(n, island_solver._ONE_TILE_NV)
    self.assertGreater(ctx.niter.numpy()[0, group], 1)
    self.assertNotIn(mujoco.mjtConstraintState.mjCNSTRSTATE_CONE, d.efc.state.numpy()[0, : d.nefc.numpy()[0]])
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-4, atol=1e-3)
    # the factor is that of H, which never holds cone contacts
    tile = island_solver._TILE
    ntile, tilebase = ctx.ntile.numpy()[0, group], ctx.tilebase.numpy()[0, group]
    size = ntile * tile
    factor = np.triu(ctx.U.numpy()[0].reshape(-1)[tilebase * tile * tile :][: size * size].reshape(size, size)[:n, :n])
    r, c = np.triu_indices(n)
    hess = np.zeros((n, n))
    hess[r, c] = ctx.H.numpy()[0, tile * (tilebase + (r // tile) * ntile + c // tile) + r % tile, c % tile]
    hess = hess + np.triu(hess, 1).T
    np.testing.assert_allclose(factor.T @ factor, hess, atol=1e-5 * np.abs(hess).max())

  def test_gradient_scale(self):
    """The stored gradient times grad_scale is the gradient at the final point.

    Islands whose rows keep their states keep their search direction and gradient (scaled), as in
    the world solver's stable-state fast path; the welded pair has only equality rows.
    """
    _, _, m, d = _fixture()
    with _megakernel_groups():
      ctx = island_solver.solve(m, d)
    g = island.group_buffers(m, d)
    nisland = g.ngroup.numpy()[0]
    grad_true = ctx.Ma.numpy()[0] - ctx.qfrc_smooth.numpy()[0] - ctx.frc.numpy()[0]
    grad, scale = ctx.grad.numpy()[0, :, 0], ctx.grad_scale.numpy()[0, :nisland]
    vbase, nv = ctx.vbase.numpy()[0, :nisland], g.group_nv.numpy()[0, :nisland]
    for i in range(nisland):
      rows = slice(vbase[i], vbase[i] + nv[i])
      # the gradient is a difference of force terms: its float32 noise scales with them, not with
      # the (converged, near zero) gradient
      forces = max(np.abs(t[rows]).max() for t in (ctx.Ma.numpy()[0], ctx.qfrc_smooth.numpy()[0], ctx.frc.numpy()[0]))
      atol = 1e-4 + 1e-5 * forces
      np.testing.assert_allclose(scale[i] * grad[rows], grad_true[rows], rtol=1e-3, atol=atol, err_msg=f"island {i}")
    self.assertTrue(np.any(np.abs(scale - 1.0) > 1e-3))

  def test_islands_converge_independently(self):
    """Islands stop at their own iteration; the world reports the slowest."""
    _, _, m, d = _fixture(merge=False)
    with _megakernel_groups():
      ctx = island_solver.solve(m, d)
    g = island.group_buffers(m, d)
    niter = ctx.niter.numpy()[0, : g.ngroup.numpy()[0]]
    self.assertLess(niter.min(), niter.max())
    self.assertGreaterEqual(d.solver_niter.numpy()[0], niter.max())

  def test_nefc_overflow(self):
    """Rows past njmax drop as in the world solver: the last contacts, one straddling it whole."""
    mjm, mjd, m, d = _fixture(cone=ConeType.ELLIPTIC)
    # njmax ends inside a contact's cone
    nefc = int(d.nefc.numpy()[0])
    efc_type, efc_id = d.efc.type.numpy()[0, :nefc], d.efc.id.numpy()[0, :nefc]
    rows = np.nonzero(efc_type == mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)[0]
    conid = efc_id[rows[len(rows) // 2]]
    njmax = int(np.nonzero((efc_type == mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC) & (efc_id == conid))[0][0]) + 2
    kept = []
    for island_solve in (False, True):
      _islands(m, island_solve)
      # put_data checks njmax against mjd's rows: start from fresh data with the same state
      d = mjw.put_data(mjm, mujoco.MjData(mjm), nconmax=d.naconmax, njmax=njmax)
      d.qpos.assign(mjd.qpos[None])
      d.qvel.assign(mjd.qvel[None])
      # a stale force, which the rejected rows must not keep
      d.efc.force.fill_(wp.inf)
      mjw.forward(m, d)
      t, f = (a.numpy()[0, :njmax] for a in (d.efc.type, d.efc.force))
      np.testing.assert_array_equal(t[njmax - 2 :], -1)
      np.testing.assert_array_equal(f[njmax - 2 :], 0.0)
      self.assertTrue(np.isfinite(d.qacc.numpy()).all())
      kept.append(np.unique(t, return_counts=True))
    self.assertGreater(d.nefc.numpy()[0], njmax)
    for k1, k0 in zip(kept[1], kept[0]):
      np.testing.assert_array_equal(k1, k0)
    g = island.group_buffers(m, d)
    n, ng = d.nisland.numpy()[0], g.ngroup.numpy()[0]
    for adr, nrow in ((d.island_iefcadr, d.island_nefc), (g.group_iefcadr, g.group_nefc)):
      adr, nrow = adr.numpy()[0, : max(n, ng)], nrow.numpy()[0, : max(n, ng)]
      self.assertLessEqual((adr + nrow)[nrow > 0].max(), njmax)

  def test_sleeping_island(self):
    """A sleeping island keeps sparse rows; merged with awake ones by nefc overflow, it's solved."""
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option jacobian="sparse">
        <flag sleep="enable"/>
      </option>
      <worldbody>
        <geom type="plane" size="5 5 .1"/>
        <body pos="0 2 1">
          <joint type="hinge" axis="0 0 1" frictionloss=".05"/>
          <geom type="capsule" fromto="0 0 0 .5 0 0" size=".05"/>
        </body>
        <replicate count="4" offset="1 0 0">
          <body pos="0 0 .099">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
        </replicate>
      </worldbody>
    </mujoco>
    """)
    mjd = mujoco.MjData(mjm)
    # put_data checks njmax against MuJoCo's rows: its state without the boxes' contacts
    disableflags = mjm.opt.disableflags
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    mujoco.mj_forward(mjm, mjd)
    mjm.opt.disableflags = disableflags
    m = mjw.put_model(mjm)
    self.assertTrue(island.island_rows(m))
    for njmax, overflow in ((128, False), (24, True)):
      # the hinge (the first tree, and the first island) sleeps
      mjd.tree_asleep[0] = 0
      d = mjw.put_data(mjm, mjd, njmax=njmax)
      _prefill(d)
      mjw.forward(m, d)
      self.assertEqual(d.tree_awake.numpy()[0, 0], 0)
      self.assertEqual(d.nefc.numpy()[0] > njmax, overflow)
      if overflow:
        self.assertEqual(d.nisland.numpy()[0], 1)
        self.assertGreater(np.abs(d.efc.force.numpy()[0]).max(), 0.0)
      else:
        g = island.group_buffers(m, d)
        ngroup = g.ngroup.numpy()[0]
        asleep = g.group_asleep.numpy()[0, :ngroup]
        self.assertFalse(g.group_dense.numpy()[0, :ngroup][asleep, 0].any())

  @parameterized.parameters(True, False)
  def test_limit_both_sides(self, dense):
    """A limit with both sides within its margin has two rows in its island, as in MuJoCo."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    self.enterContext(mock.patch.object(island, "_DENSE", dense))
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"><flag contact="disable"/></option>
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
          <spatial range="1.4 1.42" margin="0.1"><site site="anchor"/><site site="end"/></spatial>
        </tendon>
        <keyframe><key qvel="0.1 0.3 -0.2"/></keyframe>
      </mujoco>
      """,
      keyframe=0,
    )
    self.assertTrue(island.island_rows(m))
    _prefill(d)
    mjw.forward(m, d)
    self.assertEqual(d.nefc.numpy()[0], 6)
    nisland = d.nisland.numpy()[0]
    self.assertEqual(d.island_nefc.numpy()[0, :nisland].sum(), 6)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-4, atol=1e-4)

  def test_layout_chunks(self):
    """A layout in chunks of a few trees (as of models past SCAN_CHUNK trees) is the same."""
    out = []
    for chunk in (island.SCAN_CHUNK, 3):
      with mock.patch.object(island, "SCAN_CHUNK", chunk):
        mjm, mjd, m, d = _fixture()
        g = island.group_buffers(m, d)
        fields = [d.nisland, d.tree_island, d.island_nefc, d.island_iefcadr, d.map_dof2idof, d.efc.island, g.ngroup, g.group_nv]
        fields += [g.group_dense, g.dof_group]
        layout = [f.numpy().copy() for f in fields]
        island_solver.solve(m, d)
        out.append((layout, d.qacc.numpy().copy()))
    self.assertGreater(m.ntree, 3 * 2)
    for a, b in zip(out[0][0], out[1][0]):
      np.testing.assert_array_equal(a, b)
    # atomic sums are unordered
    np.testing.assert_allclose(out[0][1], out[1][1], rtol=1e-4, atol=1e-4 * np.abs(out[0][1]).max())

  def test_sleep_islands(self):
    """With sleep, the islands sleep reads are those of the rows the island solver solves."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    xml = """
    <mujoco>
      <option jacobian="sparse"><flag sleep="enable"/></option>
      <worldbody>
        <geom type="plane" size="5 5 .1"/>
        <body pos="0 0 .09"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
        <body pos="2 0 1">
          <joint name="j0" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
          <body pos=".3 0 0">
            <joint name="j1" type="hinge" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
          </body>
        </body>
      </worldbody>
      <equality><joint joint1="j0" joint2="j1"/></equality>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    # one island per group: the arm's joint equality gets dense rows, without sparse entries
    with mock.patch.object(island, "_MERGE", False):
      partitions = []
      for islands in (False, True):
        with _holding(islands):
          m = mjw.put_model(mjm)
          d = mjw.put_data(mjm, mjd, nconmax=16, njmax=64)
          self.assertEqual(island.island_rows(m), islands)
          mjw.forward(m, d)
          labels = d.tree_island.numpy()[0]
          # islands as sets of trees, independent of their numbering
          partitions.append(sorted(tuple(np.flatnonzero(labels == i)) for i in range(d.nisland.numpy()[0])))
    self.assertEqual(partitions[0], [(0,), (1,)])
    self.assertEqual(partitions[1], partitions[0])

  def test_sleeping_rows(self):
    """As MuJoCo, constraints whose trees all sleep get no rows, in island and world order."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))

    def kit(k):
      return f"""
      <body name="a{k}" pos="0 {3 * k} 1"><freejoint/><geom size=".1"/></body>
      <body name="b{k}" pos="1 {3 * k} 1">
        <joint name="ball{k}" type="ball" range="0 20"/><geom size=".1"/>
        <body pos=".3 0 0"><joint name="s{k}" type="slide" range="-.05 .05" frictionloss="1"/><geom size=".1"/></body>
      </body>
      <body name="c{k}" pos="2 {3 * k} 1"><joint name="h{k}" range="-.1 .1" frictionloss="1"/><geom size=".1"/></body>
      """

    def eq(k):
      return f'<connect body1="a{k}" body2="b{k}" anchor="0 0 0"/><weld body1="a{k}" body2="c{k}"/><joint joint1="h{k}" joint2="s{k}"/>'

    def ten(k):
      return f'<fixed range="-.02 .02" frictionloss=".5"><joint joint="s{k}" coef="1"/><joint joint="h{k}" coef="1"/></fixed>'

    mjm = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option jacobian="sparse" gravity="0 0 0" sleep_tolerance="100"><flag sleep="enable"/></option>
      <worldbody>{kit(0)}{kit(1)}</worldbody>
      <tendon>{ten(0)}{ten(1)}</tendon>
      <equality>{eq(0)}{eq(1)}</equality>
    </mujoco>
    """)
    mjd = mujoco.MjData(mjm)
    for k in range(2):
      ball = mjm.jnt_qposadr[mjm.joint(f"ball{k}").id]
      mjd.qpos[ball : ball + 4] = [np.cos(0.3), 0, np.sin(0.3), 0]
      mjd.qpos[mjm.jnt_qposadr[mjm.joint(f"s{k}").id]] = 0.08
      mjd.qpos[mjm.jnt_qposadr[mjm.joint(f"h{k}").id]] = 0.2
    # kit 0 falls asleep past its limits (MuJoCo wakes trees whose qpos is set); kit 1 is kept awake
    awake = [mjm.jnt_dofadr[mjm.joint(f"{name}1").id] for name in ("s", "h")]
    for _ in range(2 * mujoco.mjMINAWAKE):
      mjd.qvel[awake] = 1000.0
      mujoco.mj_step(mjm, mjd)
    mujoco.mj_forward(mjm, mjd)
    np.testing.assert_array_equal(mjd.tree_asleep[:3] >= 0, True)
    np.testing.assert_array_equal(mjd.tree_asleep[3:] < 0, True)

    for island_solve in (False, True):
      m = mjw.put_model(mjm)
      _islands(m, island_solve)
      d = mjw.put_data(mjm, mjd)
      self.assertEqual(island.island_rows(m), island_solve)
      _prefill(d)
      mjw.forward(m, d)
      counts = [x.numpy()[0] for x in (d.ne, d.nf, d.nl, d.nefc)]
      self.assertEqual(counts, [mjd.ne, mjd.nf, mjd.nl, mjd.nefc])
      np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-5, atol=0.1)

  def test_sleep(self):
    """Sleeping islands are skipped as the world solver holds them: same states, no force."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    xml = """
    <mujoco>
      <option jacobian="sparse"><flag sleep="enable"/></option>
      <worldbody>
        <geom type="plane" size="5 5 .1"/>
        <body pos="0 0 .1"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
        <body pos="0 0 .35"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
        <body pos="1 0 .1"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
        <body pos="1 0 4"><freejoint/><geom type="sphere" size=".08"/></body>
        <body pos="0 2 1">
          <joint type="hinge" axis="0 1 0" range="-10 10" limited="true" damping=".1"/>
          <geom type="capsule" fromto="0 0 0 .5 0 0" size=".05"/>
        </body>
        <body pos="2 2 .5"><joint name="spin" type="hinge" axis="0 0 1"/><geom type="box" size=".3 .05 .05"/></body>
      </worldbody>
      <actuator><motor joint="spin"/></actuator>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    mjd.ctrl[0] = 0.5
    mujoco.mj_forward(mjm, mjd)
    hinge = mjm.jnt_dofadr[4]
    runs = []
    for islands in (False, True):
      with _holding(islands):
        m = mjw.put_model(mjm)
        d = mjw.put_data(mjm, mjd, nconmax=32, njmax=128)
        self.assertEqual(island.island_rows(m), islands)
        states = []
        for i in range(800):
          # trees fall asleep after the solve: check those asleep before and after the step
          awake_before = d.tree_awake.numpy()[0].copy()
          mjw.step(m, d)
          if i % 10 == 9:
            states.append(d.tree_asleep.numpy()[0].copy())
            if islands:
              awake = d.tree_awake.numpy()[0] | awake_before
              for t in range(mjm.ntree):
                if not awake[t]:
                  dofs = slice(mjm.tree_dofadr[t], mjm.tree_dofadr[t] + mjm.tree_dofnum[t])
                  for a in (d.qacc, d.qfrc_constraint, d.efc.Ma):
                    np.testing.assert_array_equal(a.numpy()[0, dofs], 0.0, err_msg=f"step {i} tree {t}")
              # the limit row of the hinge, which falls asleep at its limit
              nefc = d.nefc.numpy()[0]
              limit = (d.efc.type.numpy()[0, :nefc] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT).nonzero()[0]
              if not awake[mjm.dof_treeid[hinge]] and len(limit):
                np.testing.assert_array_equal(d.efc.force.numpy()[0, limit], 0.0, err_msg=f"step {i}")
        runs.append((np.array(states), d.qpos.numpy()[0]))
    (states0, qpos0), (states1, qpos1) = runs
    asleep0, asleep1 = states0 >= 0, states1 >= 0
    # a ball wakes a sleeping box mid-run; both then fall asleep again (rounding shifts when trees
    # cross the sleep threshold, so compare the settled end)
    self.assertTrue((asleep1[:-1] & ~asleep1[1:]).any())
    np.testing.assert_array_equal(asleep1[-1], asleep0[-1])
    self.assertEqual(asleep1[-1].sum(), mjm.ntree - 1)
    np.testing.assert_allclose(qpos1, qpos0, atol=1e-3)

  @parameterized.parameters(ConeType.PYRAMIDAL, ConeType.ELLIPTIC)
  def test_graph_capture(self, cone):
    """The island solve replays from a graph capture (with side-stream branches), any loop."""
    mjm, mjd, m, _ = _fixture(cone=cone)
    self.assertTrue(island.island_rows(m))
    # one step from a cold start, so the islands iterate (atomics make several steps drift apart)
    mjd.qacc_warmstart[:] = 0.0
    qacc, niter = [], []
    for capture, conditional in ((False, True), (True, True), (True, False)):
      m.opt.graph_conditional = conditional
      d = mjw.put_data(mjm, mjd)
      if capture:
        with wp.ScopedCapture() as cap:
          mjw.step(m, d)
        wp.capture_launch(cap.graph)
      else:
        mjw.step(m, d)
      qacc.append(d.qacc.numpy()[0])
      niter.append(d.solver_niter.numpy()[0])
    self.assertGreater(niter[0], 1)
    for i in (1, 2):
      self.assertEqual(niter[i], niter[0])
      np.testing.assert_allclose(qacc[i], qacc[0], rtol=1e-5, atol=1e-5 * np.abs(qacc[0]).max())

  @parameterized.product(dense=(True, False), asleep=(0, 1))
  def test_sleeping_tree_of_constraint(self, dense, asleep):
    """A constraint between an awake and a sleeping tree: the sleeping tree is in no island.

    The awake tree is solved against the sleeping one at rest, as the world solver holds it.
    """
    # a weld, and a tendon with friction and a limit, between the first two trees
    xml = """
      <mujoco>
        <option jacobian="sparse"><flag sleep="enable"/></option>
        <worldbody>
          <geom type="plane" size="10 10 .1"/>
          <body name="a" pos="0 0 1"><freejoint/><geom type="box" size=".05 .05 .05"/><site name="sa"/></body>
          <body name="b" pos=".3 0 1"><freejoint/><geom type="box" size=".05 .05 .05"/><site name="sb"/></body>
          <body name="c" pos="2 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
        </worldbody>
        <tendon>
          <spatial frictionloss=".5" limited="true" range="0 .2"><site site="sa"/><site site="sb"/></spatial>
        </tendon>
        <equality><weld body1="a" body2="b"/></equality>
      </mujoco>
    """
    awake_dofs = slice(6 * (1 - asleep), 6 * (1 - asleep) + 6)
    asleep_dofs = slice(6 * asleep, 6 * asleep + 6)
    results = []
    for islands in (False, True):
      mjm = mujoco.MjModel.from_xml_string(xml)
      mjd = mujoco.MjData(mjm)
      mjd.qvel[awake_dofs][3:] = (1.0, 2.0, 3.0)
      mujoco.mj_forward(mjm, mjd)
      # the wake passes of a step can leave one tree of a constraint asleep: set that state
      mjd.tree_asleep[asleep] = asleep
      m = mjw.put_model(mjm)
      _islands(m, islands)
      d = mjw.put_data(mjm, mjd)
      for out in (d.qacc, d.qfrc_constraint):
        out.fill_(wp.inf)
      with mock.patch.object(island, "_DENSE", dense):
        mjw.make_constraint(m, d)
        d.qacc_warmstart.zero_()
        mjw.solve(m, d)
      self.assertEqual(d.island_order, islands)
      self.assertEqual((d.ne.numpy()[0], d.nf.numpy()[0], d.nl.numpy()[0]), (6, 1, 1))
      results.append((d.qacc.numpy()[0], d.qfrc_constraint.numpy()[0]))
    tree_island = d.tree_island.numpy()[0]
    self.assertEqual(tree_island[asleep], -1)
    self.assertGreaterEqual(tree_island[1 - asleep], 0)
    (qacc0, qfrc0), (qacc1, qfrc1) = results
    self.assertGreater(np.abs(qfrc0[awake_dofs]).max(), 0.1)
    np.testing.assert_array_equal(qacc1[asleep_dofs], 0.0)
    np.testing.assert_array_equal(qfrc1[asleep_dofs], 0.0)
    np.testing.assert_allclose(qacc1, qacc0, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(qfrc1, qfrc0, rtol=1e-4, atol=1e-4)

  def test_limit_sensors(self):
    """Joint and tendon limit sensors find their rows in island order."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <body>
            <joint name="j0" type="hinge" axis="0 1 0" limited="true" range="-5 5"/>
            <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
          </body>
          <body pos="0 1 0"><joint name="j1" type="slide" axis="0 0 1"/><geom type="sphere" size=".05"/></body>
          <body pos="0 2 0"><joint name="j2" type="slide" axis="0 0 1"/><geom type="sphere" size=".05"/></body>
          <body pos="0 3 0"><joint name="j3" type="slide" axis="0 0 1" limited="true" range="-.1 .1"/>
            <geom type="sphere" size=".05"/></body>
        </worldbody>
        <tendon>
          <fixed name="t" limited="true" range="-.05 .05"><joint joint="j1" coef="1"/><joint joint="j2" coef="-1"/></fixed>
        </tendon>
        <sensor>
          <jointlimitpos joint="j0"/><jointlimitvel joint="j0"/><jointlimitfrc joint="j0"/>
          <jointlimitpos joint="j3"/><jointlimitvel joint="j3"/><jointlimitfrc joint="j3"/>
          <tendonlimitpos tendon="t"/><tendonlimitvel tendon="t"/><tendonlimitfrc tendon="t"/>
        </sensor>
      </mujoco>
      """
    )
    # both joints and the tendon are past their limits, and moving
    mjd.qpos[:] = (0.2, 0.2, -0.2, 0.3)
    mjd.qvel[:] = (1.0, 0.5, -0.5, 2.0)
    mujoco.mj_forward(mjm, mjd)
    self.assertEqual(mjd.nefc, 3)
    d = mjw.put_data(mjm, mjd)
    d.sensordata.fill_(wp.inf)
    mjw.forward(m, d)
    self.assertTrue(d.island_order)
    # the rows are not in MuJoCo's order: the tendon's island comes before the last joint's
    self.assertFalse(np.array_equal(d.efc.type.numpy()[0, :3], mjd.efc_type))
    np.testing.assert_allclose(d.sensordata.numpy()[0], mjd.sensordata, rtol=1e-4, atol=1e-4)

  @parameterized.parameters(True, False)
  def test_get_data_into(self, dense):
    """get_data_into rebuilds MuJoCo's rows from rows in island order, dense rows included."""
    mjm, mjd, m, d = _fixture(dense=dense)
    island_solver.solve(m, d)
    if dense:
      self.assertGreater(d.island_groups.group_dense.numpy()[0, :, 0].max(), 0)
    result = mujoco.MjData(mjm)
    mjw.get_data_into(result, mjm, d)
    self.assertEqual(result.nefc, mjd.nefc)
    np.testing.assert_array_equal(result.efc_type, mjd.efc_type)
    np.testing.assert_array_equal(result.efc_id, mjd.efc_id)

    def jacobian(data):
      J = np.zeros((data.nefc, mjm.nv))
      if mujoco.mj_isSparse(mjm):
        mujoco.mju_sparse2dense(J, data.efc_J, data.efc_J_rownnz, data.efc_J_rowadr, data.efc_J_colind)
      else:
        J[:] = data.efc_J.reshape(data.nefc, mjm.nv)
      return J

    np.testing.assert_allclose(jacobian(result), jacobian(mjd), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(result.efc_aref, mjd.efc_aref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(result.qacc, mjd.qacc, rtol=1e-3, atol=5e-3)

  def test_reset_data(self):
    """reset_data leaves no island rows or groups for a solve before the next make_constraint."""
    mjm, mjd, m, _ = _fixture()
    d = mjw.put_data(mjm, mjd, nworld=2)
    mjw.forward(m, d)
    self.assertTrue(d.island_order)
    self.assertTrue((d.island_groups.ngroup.numpy() > 0).all())
    mjw.reset_data(m, d, reset=wp.array([False, True], dtype=bool))
    self.assertTrue(d.island_order)
    np.testing.assert_array_equal(d.island_groups.ngroup.numpy() > 0, [True, False])
    mjw.reset_data(m, d)
    self.assertFalse(d.island_order)
    np.testing.assert_array_equal(d.island_groups.ngroup.numpy(), 0)
    d.qacc.fill_(wp.inf)
    mjw.solve(m, d)
    self.assertTrue(np.isfinite(d.qacc.numpy()).all())

  def test_njmax_zero(self):
    """Without room for rows there are no island rows: DOFs take the unconstrained acceleration."""
    mjm, _, m, _ = _fixture()
    d = mjw.make_data(mjm, njmax=0)
    groups = d.island_groups
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    self.assertFalse(d.island_order)
    self.assertIs(d.island_groups, groups)
    np.testing.assert_array_equal(d.qacc.numpy(), d.qacc_smooth.numpy())

  def test_solve_arguments(self):
    """Rows in island order are not solved with a skip mask or after the options changed."""
    _, _, m, d = _fixture()
    self.assertTrue(d.island_order)
    with self.assertRaises(ValueError):
      mjw.solve(m, d, skip=wp.zeros(d.nworld, dtype=bool))
    m.opt.solver = SolverType.CG
    with self.assertRaises(ValueError):
      mjw.solve(m, d)

  def test_elliptic_small_njmax(self):
    """Elliptic sparse groups with fewer than 32 rows per world."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option cone="elliptic" jacobian="sparse"><flag sleep="enable"/></option>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body pos="0 0 .099"><freejoint/><geom type="sphere" size=".1"/></body>
          <body pos="1 0 .099"><freejoint/><geom type="sphere" size=".1"/></body>
        </worldbody>
      </mujoco>
      """
    )
    # the spheres slide: their contacts are in the cone state
    mjd.qvel[0] = 1.0
    mjd.qvel[6] = -1.0
    mujoco.mj_forward(mjm, mjd)
    d = mjw.put_data(mjm, mjd, njmax=8)
    self.assertTrue(island.island_rows(m))
    for out in (d.qacc, d.qfrc_constraint):
      out.fill_(wp.inf)
    with mock.patch.object(island, "_DENSE", False):
      mjw.make_constraint(m, d)
    d.qacc_warmstart.zero_()
    island_solver.solve(m, d)
    nefc = d.nefc.numpy()[0]
    self.assertLess(nefc, 32)
    self.assertIn(mujoco.mjtConstraintState.mjCNSTRSTATE_CONE, d.efc.state.numpy()[0, :nefc])
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, rtol=1e-3, atol=1e-3)

  @parameterized.parameters(ConeType.PYRAMIDAL, ConeType.ELLIPTIC)
  def test_frictionloss_disabled(self, cone):
    """DOF friction row addresses are not read while frictionloss is off (make_data leaves 0)."""
    mjm, mjd, m, d = _fixture(dense=False, cone=cone)
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS
    m.opt.disableflags |= int(DisableBit.FRICTIONLOSS)
    mujoco.mj_forward(mjm, mjd)
    # as make_data leaves them: every DOF points at row 0
    d.dof_frictionadr.zero_()
    d.qacc.fill_(wp.inf)
    with mock.patch.object(island, "_DENSE", False):
      mjw.make_constraint(m, d)
    self.assertTrue(d.island_order)
    self.assertEqual(d.nf.numpy()[0], 0)
    island_solver.solve(m, d)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-3, atol=5e-3)

  @parameterized.product(dense=(True, False), cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC))
  def test_no_iterations(self, dense, cone):
    """Without iterations, islands keep the warmstart; DOFs outside all islands take qacc_smooth.

    The constraint forces at the warmstart are the world solver's.
    """
    mjm, mjd, m, d = _fixture(dense=dense, cone=cone)
    mjd.qacc_warmstart[:] = np.linspace(-1.0, 1.0, mjm.nv)
    m.opt.iterations = 0
    # without iterations, qacc_smooth is not skipped
    m.opt.run_qacc_smooth = False
    self.assertTrue(island.island_rows(m))
    results = []
    for islands in (False, True):
      _islands(m, islands)
      d = mjw.put_data(mjm, mjd)
      for out in (d.qacc, d.qfrc_constraint, d.efc.force):
        out.fill_(wp.inf)
      with mock.patch.object(island, "_DENSE", dense):
        mjw.forward(m, d)
      nefc = d.nefc.numpy()[0]
      results.append((d.qfrc_constraint.numpy()[0], np.sort(d.efc.force.numpy()[0, :nefc])))
    free = d.dof_island.numpy()[0] < 0
    self.assertTrue(free.any() and not free.all())
    qacc = d.qacc.numpy()[0]
    np.testing.assert_allclose(qacc[~free], mjd.qacc_warmstart[~free], rtol=1e-6)
    np.testing.assert_allclose(qacc[free], d.qacc_smooth.numpy()[0, free], rtol=1e-6)
    self.assertEqual(d.solver_niter.numpy()[0], 0)
    self.assertGreater(np.abs(results[0][0]).max(), 0.0)
    for name, x0, x1 in zip(("qfrc_constraint", "efc_force"), results[0], results[1]):
      np.testing.assert_allclose(x1, x0, rtol=1e-4, atol=1e-5 * np.abs(x0).max(), err_msg=name)

  def test_wide_tree(self):
    """A group with a tree over two tiles wide (blocked) matches the world solver."""
    n = 65
    chain = "".join(
      f'<body pos="0 0 .05"><joint type="hinge" axis="0 1 0"/><geom type="capsule" size=".02 .025"/>' for _ in range(n)
    )
    xml = f"""
    <mujoco>
      <option jacobian="sparse"/>
      <worldbody>
        <body pos="0 0 1"><joint name="jd" type="hinge" axis="0 1 0"/><geom type="sphere" size=".05"/></body>
        <body name="c" pos="1 0 2">
          <joint name="jc" type="hinge" axis="0 1 0"/><geom type="capsule" size=".02 .025"/>{chain}{"</body>" * n}
        </body>
      </worldbody>
      <equality><joint joint1="jd" joint2="jc"/></equality>
    </mujoco>
    """
    qacc = []
    for island_solve in (False, True):
      _, _, m, d = test_data.fixture(xml=xml, qvel_noise=0.1)
      _islands(m, island_solve)
      d.qacc.fill_(wp.inf)
      mjw.forward(m, d)
      qacc.append(d.qacc.numpy()[0])
    self.assertEqual(m.nv, n + 2)
    self.assertTrue(island.rows_in_island_order(d))
    # a stiff chain: both solves stop at the tolerance
    np.testing.assert_allclose(qacc[1], qacc[0], rtol=1e-3, atol=1e-3 * np.abs(qacc[0]).max())

  def test_put_data_rows(self):
    """put_data loads MuJoCo's rows, in type order: the world solver solves them."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    _, mjd, m, d = test_data.fixture(xml=_ROWS_XML, keyframe=0)
    _islands(m, True)
    self.assertTrue(island.island_rows(m))
    d.qacc.fill_(wp.inf)
    mjw.solve(m, d)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-4, atol=1e-4)

  def test_equality_rows_consumers(self):
    """Consumers that find equality rows by type, and inverse dynamics, hold in island order."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <geom type="plane" size="10 10 .1"/>
          <body name="mocap" mocap="true" pos="0 3 1">
            <geom size=".05" contype="0" conaffinity="0"/>
          </body>
          <replicate count="5" offset="1 0 0">
            <body pos="0 0 .099">
              <freejoint/>
              <geom type="box" size=".1 .1 .1"/>
            </body>
          </replicate>
          <body name="w0" pos="0 2 1">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
          <body name="w1" pos=".3 2 1">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
            <site name="s"/>
          </body>
          <body pos="0 4 1">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03"/>
            <body name="c1" pos=".3 0 0">
              <joint axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03"/>
            </body>
          </body>
        </worldbody>
        <equality>
          <weld body1="w0" body2="w1"/>
          <connect body1="c1" body2="world" anchor=".3 0 0"/>
          <weld body1="mocap" body2="world"/>
        </equality>
        <sensor>
          <force site="s"/>
          <torque site="s"/>
        </sensor>
      </mujoco>
      """,
      qvel_noise=0.3,
      nworld=2,
    )
    # the forward results, before mj_inverse recomputes them
    qacc, cfrc_ext, sensordata = mjd.qacc.copy(), mjd.cfrc_ext.copy(), mjd.sensordata.copy()
    mujoco.mj_inverse(mjm, mjd)
    _islands(m, True)
    self.assertTrue(island.island_rows(m))
    for out in (d.qacc, d.cfrc_ext, d.sensordata, d.qfrc_inverse):
      out.fill_(wp.inf)
    mjw.forward(m, d)
    self.assertTrue(island.rows_in_island_order(d))
    mjw.rne_postconstraint(m, d)
    for w in range(d.nworld):
      # the weld of bodies without a tree makes no rows, as in MuJoCo
      self.assertEqual(d.nefc.numpy()[w], mjd.nefc)
      np.testing.assert_allclose(d.qacc.numpy()[w], qacc, rtol=1e-4, atol=1e-3)
      # forces to the solvers' tolerance
      np.testing.assert_allclose(d.cfrc_ext.numpy()[w], cfrc_ext, rtol=1e-3, atol=1e-2)
      np.testing.assert_allclose(d.sensordata.numpy()[w], sensordata, rtol=1e-3, atol=1e-2)
    mjw.inverse(m, d)
    for w in range(d.nworld):
      np.testing.assert_allclose(d.qfrc_inverse.numpy()[w], mjd.qfrc_inverse, atol=1e-2)

  def test_tendon_equality_second_tendon(self):
    """A tendon equality whose first tendon spans no DOF couples the second tendon's trees."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    _, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <site name="a" pos="0 0 1"/>
          <site name="b" pos="1 0 1"/>
          <body pos="0 0 .5">
            <joint name="j0" type="slide" axis="0 0 1"/>
            <geom size=".1"/>
          </body>
          <body pos="1 0 .5">
            <joint name="j1" type="slide" axis="0 0 1"/>
            <geom size=".1"/>
          </body>
          <body pos="2 0 .5">
            <joint type="slide" axis="0 0 1" range="0 1"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="fixed">
            <site site="a"/>
            <site site="b"/>
          </spatial>
          <fixed name="joints">
            <joint joint="j0" coef="1"/>
            <joint joint="j1" coef="-1"/>
          </fixed>
        </tendon>
        <equality>
          <tendon tendon1="fixed" tendon2="joints"/>
        </equality>
        <keyframe>
          <key qpos=".1 -.2 -.05" qvel="1 -2 .5"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )
    self.assertTrue(island.island_rows(m))
    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    np.testing.assert_array_equal(d.tree_island.numpy()[0], (0, 0, 1))
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-5, atol=1e-5)

  def test_no_trees(self):
    """A sleeping model without trees has no islands to solve."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom size=".1"/>
        </worldbody>
      </mujoco>
      """
    )
    self.assertFalse(island.island_rows(m))
    mjw.step(m, d)

  def test_buffers_allocated_with_data(self):
    """make_data and put_data allocate the island layout's buffers; a step keeps them."""
    mjm, mjd, m, d = _fixture()
    for data in (d, mjw.make_data(mjm)):
      groups = data.island_groups
      self.assertGreater(groups.ngroup.size, 0)
      mjw.step(m, data)
      self.assertTrue(data.island_order)
      self.assertIs(data.island_groups, groups)

  def test_uninitialized_context(self):
    """A solve reads nothing from its context that it has not written."""
    create = island_solver._create_context

    def poisoned(*args):
      ctx = create(*args)
      for f in dataclasses.fields(ctx):
        arr = getattr(ctx, f.name)
        if arr.size and arr.dtype == wp.float32:
          arr.fill_(wp.inf)
      return ctx

    for cone in (ConeType.PYRAMIDAL, ConeType.ELLIPTIC):
      mjm, mjd, m, d = _fixture(cone=cone)
      island_solver.solve(m, d)
      qacc = d.qacc.numpy()[0].copy()
      d.qacc_warmstart.zero_()
      with mock.patch.object(island_solver, "_create_context", side_effect=poisoned):
        island_solver.solve(m, d)
      np.testing.assert_allclose(d.qacc.numpy()[0], qacc, rtol=1e-4, atol=1e-4 * np.abs(qacc).max())

  @parameterized.parameters(True, False)
  def test_elliptic_condims(self, dense):
    """Contacts of dimension 3, 4 and 6 in the cone's middle zone add their curvature to H."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
    <mujoco>
      <option cone="elliptic" jacobian="sparse" iterations="50" ls_iterations="30" tolerance="1e-10" impratio="3"/>
      <worldbody>
        <geom type="plane" size="5 5 .1" friction="1 .01 .001" condim="1"/>
        <replicate count="4" offset=".5 0 0">
          <body pos="0 0 .029">
            <freejoint/>
            <geom type="box" size=".04 .05 .03" mass=".5"/>
          </body>
          <body pos="0 .5 .029">
            <freejoint/>
            <geom type="box" size=".04 .05 .03" mass=".5" condim="4"/>
          </body>
          <body pos="0 1 .029">
            <freejoint/>
            <geom type="box" size=".04 .05 .03" mass=".5" condim="6"/>
          </body>
        </replicate>
      </worldbody>
    </mujoco>
    """
    )
    # the boxes slide and spin
    mjd.qvel[0::6], mjd.qvel[3::6], mjd.qvel[5::6] = 1.5, 0.5, 3.0
    mujoco.mj_forward(mjm, mjd)
    d = mjw.put_data(mjm, mjd, njmax=1024)
    d.qacc_warmstart.zero_()
    _prefill(d)
    with mock.patch.object(island, "_DENSE", dense):
      mjw.forward(m, d)
    self.assertTrue(d.island_order)
    self.assertEqual((d.island_groups.group_dense.numpy()[0, :, 0] > 0).any(), dense)
    nefc = d.nefc.numpy()[0]
    cone = d.efc.state.numpy()[0, :nefc] == mujoco.mjtConstraintState.mjCNSTRSTATE_CONE
    self.assertEqual(set(d.contact.dim.numpy()[d.efc.id.numpy()[0, :nefc][cone]]), {3, 4, 6})
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-4, atol=1e-3)
    # without the curvature the solve takes several times the iterations
    self.assertLessEqual(d.solver_niter.numpy()[0], mjd.solver_niter[: max(1, mjd.nisland)].max() + 1)

  @parameterized.product(dense=(True, False), cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC))
  def test_megakernel(self, dense, cone):
    """Groups of every kind solve in their megakernels as the world solver solves their worlds.

    Elliptic cones: the megakernels add the cone contacts to what they factor.
    """
    mjm, mjd, m, _ = _fixture(dense=dense, cone=cone)
    qpos, qvel = _world_states(mjm, mjd)
    results = []
    for islands in (False, True):
      _islands(m, islands)
      d = mjw.put_data(mjm, mjd, nworld=4, njmax=1024)
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      d.qacc_warmstart.zero_()
      for out in (d.qacc, d.qfrc_constraint):
        out.fill_(wp.inf)
      create = island_solver._create_context
      contexts = []
      with (
        mock.patch.object(island, "_DENSE", dense),
        mock.patch.object(
          island_solver, "_create_context", side_effect=lambda *args: contexts.append(create(*args)) or contexts[-1]
        ),
      ):
        mjw.forward(m, d)
      results.append((d.qacc.numpy(), d.qfrc_constraint.numpy()))
    # groups of one tile, of one tile of up to 48 DOFs, and blocked ones
    group_count = contexts[-1].group_count.numpy()
    self.assertTrue((group_count[1:4] > 0).all())
    self.assertGreater(d.solver_niter.numpy().max(), 2)
    if cone == ConeType.ELLIPTIC:
      # contacts in the cone's middle zone in groups of every kind: (dense rows, list)
      g = island.group_buffers(m, d)
      group_nv, width = g.group_nv.numpy(), g.group_dense.numpy()[:, :, 0]
      state, nefc, efc_group = d.efc.state.numpy(), d.nefc.numpy(), g.efc_group.numpy()
      kinds = set()
      for w in range(4):
        in_cone = state[w, : nefc[w]] == mujoco.mjtConstraintState.mjCNSTRSTATE_CONE
        for group in np.unique(efc_group[w, : nefc[w]][in_cone]):
          nv = group_nv[w, group]
          kinds.add((bool(width[w, group] > 0), 1 + int(nv > island_solver._TILE) + int(nv > island_solver._ONE_TILE_NV)))
      self.assertEqual(kinds, {(dense, 1), (False, 2), (False, 3)})
    # the worlds are in different states
    for w in range(1, 4):
      self.assertFalse(np.allclose(results[1][0][w], results[1][0][0]))
    for name, x0, x1 in zip(("qacc", "qfrc_constraint"), results[0], results[1]):
      np.testing.assert_allclose(x1, x0, rtol=1e-3, atol=1e-4 * np.abs(x0).max(), err_msg=name)

  @parameterized.parameters(
    (True, None, False, ConeType.PYRAMIDAL, True),
    (True, 4096, True, ConeType.PYRAMIDAL, False),
    (False, None, True, ConeType.PYRAMIDAL, False),
    (False, 4096, False, ConeType.PYRAMIDAL, True),
    (True, None, True, ConeType.ELLIPTIC, False),
    (True, 2048, False, ConeType.ELLIPTIC, True),
  )
  @absltest.skipIf(not wp.get_device().is_cuda, "On-chip groups need CUDA")
  def test_onchip_groups(self, dense, shared_bytes, one_block, cone, graph):
    """Groups solved on-chip solve as in the island megakernel.

    Pyramidal cones: the groups of up to 48 DOFs; elliptic cones: those with dense rows.
    dense: single trees have dense rows; else every group has sparse rows.
    shared_bytes: a budget with which groups have rows whose Jacobian rows and values stay in
    global memory.
    one_block: one block solves every group of a kernel, one after the other, and the worlds'
    Jacobians start off a 16-byte boundary.
    graph: the solve on-chip is a captured graph, in which the megakernels and the on-chip
    kernels run beside each other, a stream each.
    """
    elliptic = cone == ConeType.ELLIPTIC
    mjm, mjd, m, _ = _fixture(dense=dense, cone=cone)
    qpos, qvel = _world_states(mjm, mjd)
    njmax_nnz = mjw.put_data(mjm, mjd, nworld=4, njmax=1024).njmax_nnz
    if one_block:
      njmax_nnz += 3 - njmax_nnz % 4
    results = []
    for onchip in (False, True):
      d = mjw.put_data(mjm, mjd, nworld=4, njmax=1024, njmax_nnz=njmax_nnz)
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      d.qacc_warmstart.zero_()

      def prefill(d=d):
        for out in (d.qacc, d.qfrc_constraint, d.efc.Ma, d.efc.force):
          out.fill_(wp.inf)
        d.solver_niter.fill_(-1)
        d.efc.state.fill_(-1)

      prefill()
      with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(island, "_DENSE", dense))
        if not onchip:
          stack.enter_context(_megakernel_groups())
        else:
          if shared_bytes is not None:
            stack.enter_context(mock.patch.object(solver, "_ONCHIP_SHARED_BYTES", shared_bytes))
            # (of the kernel with the fewest rows: the widest)
            size = island.dense_width(m) if elliptic else island_solver._TILE
            _, nrv = solver.onchip_row_budget(size, island_solver._TILE, d.njmax, elliptic)
          if one_block:
            stack.enter_context(mock.patch.object(island_solver, "_nblock", lambda d, per_sm=1: 1))
        kind = stack.enter_context(
          mock.patch.object(island_solver, "_launch_onchip_kind", wraps=island_solver._launch_onchip_kind)
        )
        mjw.forward(m, d)
        if graph and onchip:
          # (the first pass has loaded the kernels)
          prefill()
          kind.reset_mock()
          with wp.ScopedCapture() as capture:
            mjw.forward(m, d)
          wp.capture_launch(capture.graph)
      # a kernel for the dense rows, as wide as the chain, and with pyramidal cones one each for
      # the sparse rows of a tile and of more
      launched = [(island.dense_width(m), False)]
      if not elliptic:
        launched += [(island_solver._TILE, True), (island_solver._ONE_TILE_NV, True)]
      self.assertCountEqual([call.args[4:] for call in kind.call_args_list], launched if onchip else [])
      nefc = d.nefc.numpy()
      force, state = d.efc.force.numpy(), d.efc.state.numpy()
      for w in range(4):
        self.assertTrue(np.isfinite(force[w, : nefc[w]]).all())
        # (on-chip, a row's state is packed with its class)
        last = mujoco.mjtConstraintState.mjCNSTRSTATE_CONE if elliptic else mujoco.mjtConstraintState.mjCNSTRSTATE_LINEARPOS
        self.assertTrue(np.all((state[w, : nefc[w]] >= 0) & (state[w, : nefc[w]] <= int(last))))
      results.append((d.qacc.numpy(), d.qfrc_constraint.numpy(), d.efc.Ma.numpy(), d.solver_niter.numpy(), force, state))
    self.assertTrue(island_solver._onchip_groups(m, d))
    # groups of one tile and of 33 to 48 DOFs, and blocked ones, which stay on the megakernel; the
    # groups solved on-chip have rows of every class, some more rows than the budget, and with
    # elliptic cones contacts in the cone's middle zone
    g = island.group_buffers(m, d)
    width, group_nv, group_nefc = g.group_dense.numpy()[:, :, 0], g.group_nv.numpy(), g.group_nefc.numpy()
    efc_group, efc_type, efc_state = g.efc_group.numpy(), d.efc.type.numpy(), d.efc.state.numpy()
    classes, states, kinds, rows = set(), set(), set(), 0
    for w in range(4):
      for r in range(nefc[w]):
        group = efc_group[w, r]
        nv = group_nv[w, group]
        kinds.add((bool(width[w, group] > 0), 1 + int(nv > island_solver._TILE) + int(nv > island_solver._ONE_TILE_NV)))
        if width[w, group] > 0 if elliptic else nv <= island_solver._ONE_TILE_NV:
          classes.add(int(efc_type[w, r]))
          states.add(int(efc_state[w, r]))
          rows = max(rows, group_nefc[w, group])
    self.assertEqual(kinds, {(dense, 1), (False, 2), (False, 3)})
    self.assertIn(int(types.ConstraintType.EQUALITY), classes)
    self.assertIn(int(types.ConstraintType.FRICTION_DOF), classes)
    self.assertIn(int(types.ConstraintType.LIMIT_JOINT), classes)
    if elliptic:
      self.assertIn(int(types.ConstraintType.CONTACT_ELLIPTIC), classes)
      self.assertIn(int(mujoco.mjtConstraintState.mjCNSTRSTATE_CONE), states)
    if shared_bytes is not None:
      self.assertGreater(rows, nrv)
    self.assertGreater(results[1][3].max(), 2)
    np.testing.assert_array_equal(results[1][3], results[0][3])
    for name, x0, x1 in zip(("qacc", "qfrc_constraint", "efc.Ma"), results[0], results[1]):
      np.testing.assert_allclose(x1, x0, rtol=1e-4, atol=1e-5 * np.abs(x0).max(), err_msg=name)
    # the rows' forces and states with elliptic cones only (the pyramids of a resting box share its
    # load in more than one way), and sorted: the two runs order a world's contacts differently
    if elliptic:
      for w in range(4):
        force0, force1 = np.sort(results[0][4][w, : nefc[w]]), np.sort(results[1][4][w, : nefc[w]])
        np.testing.assert_allclose(force1, force0, rtol=1e-3, atol=1e-4 * np.abs(force0).max(), err_msg="efc.force")
        np.testing.assert_array_equal(np.bincount(results[1][5][w, : nefc[w]]), np.bincount(results[0][5][w, : nefc[w]]))

  @absltest.skipIf(not wp.get_device().is_cuda, "On-chip groups need CUDA")
  def test_onchip_groups_odd_size(self):
    """A two-warp group with an odd count of padding DOFs solves as in the island megakernel."""
    # a stack of five boxes under a box with a pendulum: 37 of the kernel's 48 DOFs
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="10 10 .1"/>
          <replicate count="5" offset="0 0 .099">
            <body pos="0 0 .049">
              <freejoint/>
              <geom type="box" size=".05 .05 .05"/>
            </body>
          </replicate>
          <body pos="0 0 .544">
            <freejoint/>
            <geom type="box" size=".05 .05 .05"/>
            <body pos=".1 0 0">
              <joint axis="0 1 0" damping=".01"/>
              <geom type="capsule" fromto="0 0 0 .1 0 0" size=".02"/>
            </body>
          </body>
          <replicate count="3" offset="1 0 0">
            <body pos="1 0 .049">
              <freejoint/>
              <geom type="box" size=".05 .05 .05"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.cone": ConeType.PYRAMIDAL},
    )
    _islands(m, True)
    nworld = 8
    qvel = np.tile(mjd.qvel, (nworld, 1)) + 0.5 * np.random.default_rng(0).standard_normal((nworld, mjm.nv))
    results = []
    for onchip in (False, True):
      d = mjw.put_data(mjm, mjd, nworld=nworld, njmax=512)
      d.qvel.assign(qvel)
      d.qacc_warmstart.zero_()
      _prefill(d)
      with contextlib.ExitStack() as stack:
        if not onchip:
          stack.enter_context(_megakernel_groups())
        mjw.forward(m, d)
      results.append((d.qacc.numpy(), d.qfrc_constraint.numpy(), d.solver_niter.numpy()))
    self.assertEqual(int(island.group_buffers(m, d).group_nv.numpy().max()), 37)
    self.assertGreater(results[1][2].max(), 2)
    np.testing.assert_array_equal(results[1][2], results[0][2])
    for name, x0, x1 in zip(("qacc", "qfrc_constraint"), results[0], results[1]):
      np.testing.assert_allclose(x1, x0, rtol=1e-4, atol=1e-5 * np.abs(x0).max(), err_msg=name)

  @absltest.skipIf(not wp.get_device().is_cuda, "On-chip groups need CUDA")
  def test_onchip_groups_elliptic_rows(self):
    """Elliptic groups past a world's first rows find the rows not held on-chip from their own."""
    # a box is a group of four contacts of six rows; the first box has another friction than the
    # rest and is at rest while they slide, so its rows are in other states
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <default>
          <geom condim="6"/>
        </default>
        <worldbody>
          <geom type="plane" size="10 10 .1" friction=".1"/>
          <body pos="-1 0 .049">
            <freejoint/>
            <geom type="box" size=".05 .05 .05" friction=".3"/>
          </body>
          <replicate count="8" offset="1 0 0">
            <body pos="0 0 .049">
              <freejoint/>
              <geom type="box" size=".05 .05 .05"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.cone": ConeType.ELLIPTIC},
    )
    _islands(m, True)
    nworld = 2
    qvel = np.zeros((nworld, mjm.nv))
    for dof in (0, 1, 5):
      qvel[:, 6 + dof :: 6] = np.random.default_rng(dof).standard_normal((nworld, 8))
    results = []
    for onchip in (False, True):
      d = mjw.put_data(mjm, mjd, nworld=nworld, njmax=512)
      d.qvel.assign(qvel)
      d.qacc_warmstart.zero_()
      _prefill(d)
      with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(island, "_MERGE", False))
        stack.enter_context(mock.patch.object(solver, "_ONCHIP_SHARED_BYTES", 1024))
        if not onchip:
          stack.enter_context(_megakernel_groups())
        _, nrv = solver.onchip_row_budget(island.dense_width(m), island_solver._TILE, d.njmax, True)
        kind = stack.enter_context(
          mock.patch.object(island_solver, "_launch_onchip_kind", wraps=island_solver._launch_onchip_kind)
        )
        mjw.forward(m, d)
      self.assertEqual([call.args[4:] for call in kind.call_args_list], [(island.dense_width(m), False)] if onchip else [])
      results.append((d.qacc.numpy(), d.qfrc_constraint.numpy(), d.solver_niter.numpy()))
    # groups past the first have contacts in the cone's middle zone among the rows not held
    nefc = d.nefc.numpy()[0]
    efc_group = island.group_buffers(m, d).efc_group.numpy()[0, :nefc]
    first = np.array([np.argmax(efc_group == group) for group in efc_group])
    past = (first > 0) & (np.arange(nefc) - first >= nrv)
    self.assertIn(int(mujoco.mjtConstraintState.mjCNSTRSTATE_CONE), d.efc.state.numpy()[0, :nefc][past])
    self.assertGreater(results[1][2].max(), 2)
    np.testing.assert_array_equal(results[1][2], results[0][2])
    for name, x0, x1 in zip(("qacc", "qfrc_constraint"), results[0], results[1]):
      np.testing.assert_allclose(x1, x0, rtol=1e-4, atol=1e-5 * np.abs(x0).max(), err_msg=name)

  @absltest.skipIf(not wp.get_device().is_cuda, "On-chip groups need CUDA")
  def test_onchip_groups_jacobian(self):
    """A Jacobian whose dense rows cannot be copied 16 bytes at a time is left to the megakernel."""
    mjm, mjd, m, _ = _fixture()
    d = mjw.put_data(mjm, mjd, nworld=4, njmax=1024)
    self.assertTrue(island_solver._onchip_groups(m, d))
    _prefill(d)
    mjw.forward(m, d)
    expected = d.qacc.numpy()
    # without storage
    self.assertFalse(island_solver._onchip_groups(m, mjw.make_data(mjm, nworld=4, njmax=1024, njmax_nnz=0)))
    J = d.efc.J
    # off a 16-byte boundary
    buffer = wp.zeros(J.size + 1, dtype=float)
    d.efc.J = wp.array(ptr=buffer.ptr + 4, shape=J.shape, dtype=float, device=J.device)
    self.assertFalse(island_solver._onchip_groups(m, d))
    # the worlds' rows are not a multiple of 16 bytes apart
    buffer = wp.zeros((J.shape[0], 1, J.shape[2] + 1), dtype=float)
    d.efc.J = buffer[:, :, : J.shape[2]]
    self.assertEqual(d.efc.J.ptr % 16, 0)
    self.assertFalse(island_solver._onchip_groups(m, d))
    _prefill(d)
    mjw.forward(m, d)
    np.testing.assert_allclose(d.qacc.numpy(), expected, rtol=1e-4, atol=1e-4 * np.abs(expected).max())

  # every pair of values
  @parameterized.parameters(
    (False, ConeType.PYRAMIDAL, False, False),
    (False, ConeType.ELLIPTIC, True, True),
    (True, ConeType.PYRAMIDAL, True, True),
    (True, ConeType.ELLIPTIC, False, True),
    (True, ConeType.ELLIPTIC, True, False),
  )
  def test_solve_hessian(self, dense, cone, run_qacc_smooth, sleep):
    """The solver's row functions and Hessian solve take rows in island order as the world's.

    Both hold sleeping DOFs at rest.
    """
    mjm, mjd, m, _ = _fixture(dense=dense, cone=cone)
    qpos, qvel = _world_states(mjm, mjd)
    # a box resting on the floor and the flying box
    asleep = [mjm.body_treeid[mjm.body(name).id] for name in ("s1", "fly")] if sleep else []
    if sleep:
      mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
      m = mjw.put_model(mjm)
      for tree in asleep:
        qvel[:, mjm.tree_dofadr[tree] : mjm.tree_dofadr[tree] + mjm.tree_dofnum[tree]] = 0.0
    m.opt.run_qacc_smooth = run_qacc_smooth
    rng = np.random.default_rng(0)
    rhs = rng.standard_normal((4, mjm.nv))
    qacc = None
    results = []
    for islands in (False, True):
      _islands(m, islands)
      # each a sleep cycle of its own (put_data's kinematics resets them)
      for tree in asleep:
        mjd.tree_asleep[tree] = tree
      d = mjw.put_data(mjm, mjd, nworld=4, njmax=1024)
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      with mock.patch.object(island, "_DENSE", dense):
        mjw.forward(m, d)
      self.assertEqual(d.island_order, islands)
      self.assertEqual(d.tree_awake.numpy().all(), not sleep)
      # the same point for both, off the solution so that rows change state
      if qacc is None:
        qacc = d.qacc.numpy() + 0.1 * rng.standard_normal(d.qacc.shape)
      d.qacc.assign(qacc)
      for out in (d.qfrc_constraint, d.efc.force):
        out.fill_(wp.inf)
      ctx = solver.create_solver_context(m, d)
      ctx.search.fill_(wp.inf)
      solver.init_context(m, d, ctx, grad=True)
      # copies: on CPU, numpy() shares the arrays the solve below overwrites
      result = [a.numpy()[:, : mjm.nv].copy() for a in (d.qfrc_constraint, ctx.grad, ctx.search)]
      # another right-hand side (an adjoint's), with a world skipped
      grad = np.zeros(ctx.grad.shape)
      grad[:, : mjm.nv] = rhs
      ctx.grad.assign(grad)
      ctx.done.assign([False, True, False, False])
      ctx.search.fill_(wp.inf)
      solver.solve_hessian(m, d, ctx)
      result.append(ctx.search.numpy().copy())
      results.append(result)
    # trees outside the islands: groups without qacc_smooth, else solved with M alone
    self.assertTrue((d.dof_island.numpy() < 0).any())
    if cone == ConeType.ELLIPTIC:
      self.assertIn(mujoco.mjtConstraintState.mjCNSTRSTATE_CONE, d.efc.state.numpy()[0, : d.nefc.numpy()[0]])
    self.assertTrue(np.isinf(results[1][3][1]).all())
    for name, x0, x1 in zip(("qfrc_constraint", "grad", "search", "search of rhs"), *results):
      finite = np.isfinite(x0)
      np.testing.assert_allclose(x1, x0, rtol=1e-3, atol=1e-3 * np.abs(x0[finite]).max(), err_msg=name)

  @parameterized.parameters(ConeType.PYRAMIDAL, ConeType.ELLIPTIC)
  def test_worlds(self, cone):
    """Worlds in different states solve as each does alone."""
    mjm, mjd, m, _ = _fixture(cone=cone)
    qpos, qvel = _world_states(mjm, mjd)

    def solve(worlds):
      d = mjw.put_data(mjm, mjd, nworld=len(worlds), njmax=1024)
      d.qpos.assign(qpos[worlds])
      d.qvel.assign(qvel[worlds])
      d.qacc_warmstart.zero_()
      for out in (d.qacc, d.qfrc_constraint, d.efc.force):
        out.fill_(wp.inf)
      d.solver_niter.fill_(-1)
      mjw.forward(m, d)
      return [a.numpy() for a in (d.nefc, d.solver_niter, d.qacc, d.qfrc_constraint)]

    nefc, niter, qacc, qfrc = solve([0, 1, 2, 3])
    # the worlds' rows differ (but for the two that differ in velocity)
    self.assertEqual(len(set(nefc)), 3)
    self.assertTrue((niter > 0).all())
    for w in range(1, 4):
      self.assertFalse(np.allclose(qacc[w], qacc[0]))
      self.assertFalse(np.allclose(qfrc[w], qfrc[0]))
    for w in range(4):
      nefc1, _, qacc1, qfrc1 = solve([w])
      self.assertEqual(nefc[w], nefc1[0])
      for name, a, b in (("qacc", qacc[w], qacc1[0]), ("qfrc_constraint", qfrc[w], qfrc1[0])):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4 * np.abs(b).max(), err_msg=f"{name}, world {w}")

  def test_run_qacc_smooth(self):
    """Without qacc_smooth, the trees outside all islands are groups without rows, solved alike."""
    mjm, mjd, m, _ = _fixture()
    qacc = []
    for run_qacc_smooth in (True, False):
      m.opt.run_qacc_smooth = run_qacc_smooth
      self.assertTrue(island.island_rows(m))
      d = mjw.put_data(mjm, mjd)
      d.qacc_smooth.fill_(wp.inf)
      mjw.forward(m, d)
      self.assertEqual(np.isinf(d.qacc_smooth.numpy()).all(), not run_qacc_smooth)
      qacc.append(d.qacc.numpy()[0])
    self.assertTrue((d.dof_island.numpy()[0] < 0).any())
    np.testing.assert_allclose(qacc[1], qacc[0], rtol=1e-5, atol=1e-5 * np.abs(qacc[0]).max())

  # small worlds (up to island.MIN_NV DOFs), a dense Jacobian, deterministic rows
  @parameterized.parameters((8, "sparse", 0), (9, "dense", 0), (9, "sparse", 1))
  def test_fallback(self, nbox, jacobian, deterministic):
    """Models the island solver does not apply to are solved by the world solver."""
    results = []
    for island_solve in (True, False):
      _, _, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <worldbody>
            <geom type="plane" size="10 10 .1"/>
            <replicate count="{nbox}" offset="1 0 0">
              <body pos="0 0 .099"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
            </replicate>
          </worldbody>
        </mujoco>
        """,
        overrides={"opt.jacobian": jacobian},
      )
      _islands(m, island_solve)
      if deterministic:
        self.assertEqual(island.island_rows(m), island_solve)
        m.opt.deterministic = int(mjw.DeterminismType.CONSTRAINT)
      self.assertFalse(island.island_rows(m))
      mjw.step(m, d)
      results.append(d.qacc.numpy()[0])
    # the same solve up to the order of atomic sums
    np.testing.assert_allclose(results[0], results[1], rtol=1e-5, atol=1e-6)

  @parameterized.parameters((53, False), (53, True), (54, False))
  def test_max_nv(self, max_nv, sleep):
    """Models of more than island.MAX_NV DOFs keep the world solver, sleeping or not."""
    self.enterContext(mock.patch.object(island, "MAX_NV", max_nv))
    option = '<option jacobian="sparse"><flag sleep="enable"/></option>' if sleep else '<option jacobian="sparse"/>'
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        {option}
        <worldbody>
          <geom type="plane" size="10 10 .1"/>
          <replicate count="9" offset="1 0 0">
            <body pos="0 0 .099"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
          </replicate>
        </worldbody>
      </mujoco>
      """
    )
    islands = m.nv <= max_nv
    self.assertEqual(island.island_rows(m), islands)
    # make_data and put_data allocate the island buffers only for models that take island rows
    self.assertEqual(d.island_groups.group_nv.shape[0] > 0, islands)
    mjw.forward(m, d)
    self.assertEqual(d.island_order, islands)

  def test_dense_rows_budget(self):
    """Dense rows leave room for the rows staying sparse: no overflow where all-sparse rows fit."""
    # pairs of 1-DOF trees in contact, groups of 16 DOFs: a dense row takes 16 nonzeros, a sparse
    # one two
    bodies = "".join(
      f'<body pos="{i // 2 * 0.5 + i % 2 * 0.1} 0 0"><joint type="slide"/><geom size=".06"/></body>' for i in range(128)
    )
    xml = f'<mujoco><option jacobian="sparse"/><worldbody>{bodies}</worldbody></mujoco>'
    mjm, mjd, _, _ = test_data.fixture(xml=xml)
    # exactly the nonzeros of the rows in world order
    _, _, m, d = test_data.fixture(xml=xml, njmax_nnz=int(mjd.efc_J_rownnz.sum()))
    self.assertTrue(island.island_rows(m))
    _prefill(d)
    mjw.forward(m, d)
    self.assertEqual(d.overflow.numpy()[0] & int(mjw.OverflowType.NJMAX_NNZ), 0)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-3, atol=1e-3 * np.abs(mjd.qacc).max())

  def test_dense_rows_budget_sleep(self):
    """The dense rows' budget counts the sleeping trees' columns of the rows staying sparse."""
    # the sphere's contact rows can be dense; the 27-DOF group of the two awake chains, welded to
    # the sleeping one, is wider than the dense rows and has nonzeros on the sleeping chain
    mjm = mujoco.MjModel.from_xml_string(
      _sleep_chains("""
          <weld body1="a1" body2="a2"/>
          <weld body1="a2" body2="b"/>
      """)
    )
    results = []
    njmax_nnz = None
    for islands in (False, True):
      mjd = mujoco.MjData(mjm)
      mujoco.mj_forward(mjm, mjd)
      mjd.tree_asleep[3] = 3
      m = mjw.put_model(mjm)
      _islands(m, islands)
      d = mjw.put_data(mjm, mjd, njmax=64, njmax_nnz=njmax_nnz)
      mjw.make_constraint(m, d)
      d.qacc_warmstart.zero_()
      with mock.patch.object(island_solver, "_launch_onchip_kind", wraps=island_solver._launch_onchip_kind) as kind:
        mjw.solve(m, d)
      # (on CUDA the awake groups are solved on-chip, without the sleeping tree's entries)
      self.assertEqual(kind.called, islands and wp.get_device().is_cuda)
      self.assertEqual(d.overflow.numpy()[0] & int(mjw.OverflowType.NJMAX_NNZ), 0)
      results.append(d.qacc.numpy()[0])
      # exactly the nonzeros of the rows in world order
      njmax_nnz = int(d.efc.J_rownnz.numpy()[0, : d.nefc.numpy()[0]].sum())
    self.assertTrue(d.island_order)
    self.assertEqual(d.tree_awake.numpy()[0, 3], 0)
    np.testing.assert_allclose(results[1], results[0], rtol=1e-4, atol=1e-4)

  @absltest.skipIf(not wp.get_device().is_cuda, "On-chip groups need CUDA")
  def test_onchip_groups_sleep_rows(self):
    """Rows with a sleeping tree's DOFs that are staged solve as on the megakernel."""
    # the two awake chains have 39 rows, 33 of them between their tips and the sleeping chain's: a
    # row lists the sleeping chain's 21 DOFs first, so the last entries of the awake chain are past
    # the block's 32 threads; at most 32 rows are held, the others pass through the staging buffers
    mjm = mujoco.MjModel.from_xml_string(
      _sleep_chains("""
          <weld body1="a1" body2="a2"/>
          <weld body1="a2" body2="b"/>
          <weld body1="a2" body2="b"/>
          <weld body1="a2" body2="b"/>
          <weld body1="a2" body2="b"/>
          <weld body1="a2" body2="b"/>
          <connect body1="a1" body2="b" anchor="0 0 0"/>
      """)
    )
    results = []
    for onchip in (False, True):
      mjd = mujoco.MjData(mjm)
      mujoco.mj_forward(mjm, mjd)
      mjd.tree_asleep[3] = 3
      m = mjw.put_model(mjm)
      _islands(m, True)
      d = mjw.put_data(mjm, mjd, njmax=64)
      mjw.make_constraint(m, d)
      d.qacc_warmstart.zero_()
      _prefill(d)
      with contextlib.ExitStack() as stack:
        if not onchip:
          stack.enter_context(_megakernel_groups())
        else:
          # (a budget of a tile's rows: the others pass through the staging buffers)
          stack.enter_context(mock.patch.object(solver, "_ONCHIP_SHARED_BYTES", 2048))
          nr, _ = solver.onchip_row_budget(island_solver._TILE, island_solver._TILE, d.njmax)
        kind = stack.enter_context(
          mock.patch.object(island_solver, "_launch_onchip_kind", wraps=island_solver._launch_onchip_kind)
        )
        mjw.solve(m, d)
      self.assertEqual(kind.called, onchip)
      results.append(d.qacc.numpy()[0])
    g = island.group_buffers(m, d)
    group_nv = g.group_nv.numpy()[0]
    group = int(np.argmax(group_nv))
    row0 = int(g.group_iefcadr.numpy()[0, group])
    nrow = int(g.group_nefc.numpy()[0, group])
    self.assertEqual(d.tree_awake.numpy()[0, 3], 0)
    self.assertEqual(int(group_nv[group]), 27)
    self.assertGreater(nrow, nr)
    # a staged row has more entries than the block's threads
    self.assertGreater(int(d.efc.J_rownnz.numpy()[0, row0 + nr : row0 + nrow].max()), island_solver._TILE)
    np.testing.assert_allclose(results[1], results[0], rtol=1e-4, atol=1e-4)

  def test_speculative_contacts(self):
    """Speculative contacts (before the bodies touch) are island rows, as in the world solver."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    xml = """
    <mujoco>
      <option timestep="0.01"><flag speculative="enable"/></option>
      <worldbody>
        <geom type="plane" size="10 10 .1"/>
        <replicate count="8" offset=".5 0 0">
          <body pos="0 0 .3"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
        </replicate>
      </worldbody>
    </mujoco>
    """
    out = []
    for on in (True, False):
      mjm, mjd, m, d = test_data.fixture(xml=xml)
      _islands(m, on)
      self.assertEqual(island.island_rows(m), on)
      qvel = d.qvel.numpy()
      qvel[0, 2::6] = -30.0
      d.qvel.assign(qvel)
      _prefill(d)
      mjw.forward(m, d)
      out.append((d.nefc.numpy()[0], d.qacc.numpy()[0]))
    self.assertGreater(out[0][0], 0)
    self.assertEqual(out[0][0], out[1][0])
    np.testing.assert_allclose(out[0][1], out[1][1], rtol=1e-3, atol=1e-3 * np.abs(out[1][1]).max())

  def test_njmax_nnz_overflow(self):
    """Island rows past their sparse storage stay empty: no stale layout, as rows in world order."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    self.enterContext(mock.patch.object(island, "_DENSE", False))
    xml = """
    <mujoco>
      <option jacobian="sparse"/>
      <worldbody>
        <geom type="plane" size="10 10 .01"/>
        <body pos="0 0 1"><joint range="-.1 .1"/><geom size=".05" contype="0" conaffinity="0"/></body>
        <replicate count="4" offset="1 0 0"><body pos="1 0 1"><freejoint/><geom size=".1"/></body></replicate>
      </worldbody>
      <keyframe><key qpos=".5  1 0 .09 1 0 0 0  2 0 .09 1 0 0 0  3 0 .09 1 0 0 0  4 0 .09 1 0 0 0"/></keyframe>
    </mujoco>
    """
    for cone, overflow in itertools.product((ConeType.PYRAMIDAL, ConeType.ELLIPTIC), (True, False)):
      mjm, mjd, m, d = test_data.fixture(xml=xml, overrides={"opt.cone": cone}, njmax_nnz=30 if overflow else None)
      self.assertTrue(island.island_rows(m))
      mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
      d.qpos.assign(mjd.qpos[None])
      # stale layout from a previous step: rows covering the whole storage
      d.efc.J_rowadr.fill_(0)
      d.efc.J_rownnz.fill_(mjm.nv)
      d.overflow.zero_()
      mjw.fwd_position(m, d)

      nrow = min(d.nefc.numpy()[0], d.njmax)
      adr, nnz = d.efc.J_rowadr.numpy()[0, :nrow], d.efc.J_rownnz.numpy()[0, :nrow]
      self.assertEqual(bool(d.overflow.numpy()[0] & int(mjw.OverflowType.NJMAX_NNZ)), overflow)
      np.testing.assert_array_less(-1, adr)
      np.testing.assert_array_less(adr + nnz, d.njmax_nnz + 1)
      kept = nnz > 0
      order = np.argsort(adr[kept])
      ends, starts = (adr + nnz)[kept][order], adr[kept][order]
      np.testing.assert_array_less(ends[:-1], starts[1:] + 1, err_msg="overlapping rows")
      contact = d.efc.type.numpy()[0, :nrow] >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
      # contacts keep all their rows: those without storage are empty
      self.assertEqual(set(nnz[contact]), {0, 6} if overflow else {6})
      colind = d.efc.J_colind.numpy()[0, 0]
      for a, n in zip(adr, nnz):
        self.assertTrue(np.all((colind[a : a + n] >= 0) & (colind[a : a + n] < mjm.nv)))

  def test_noslip_solves_worlds(self):
    """Noslip reads the Jacobian rows dense groups leave empty: it keeps the world solver."""
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    results = []
    for island_solve in (True, False):
      mjm, mjd, m, d = test_data.fixture(xml=_ROWS_XML, keyframe=0, overrides={"opt.noslip_iterations": 5})
      _islands(m, island_solve)
      self.assertFalse(island.island_rows(m))
      mjw.step(m, d)
      results.append(d.qacc.numpy()[0])
    np.testing.assert_allclose(results[0], results[1], rtol=1e-4, atol=1e-3)

  def test_island_groups(self):
    """Consecutive islands share a group up to MERGE_NV DOFs (dense ones up to the dense width)."""
    mjm, mjd, m, d = _fixture()
    g = island.group_buffers(m, d)
    nv, group = d.island_nv.numpy()[0], g.island_group.numpy()[0]
    nisland, ngroup = d.nisland.numpy()[0], g.ngroup.numpy()[0]
    self.assertLess(ngroup, nisland)
    group_nv = g.group_nv.numpy()[0, :ngroup]
    for k in range(ngroup):
      members = nv[:nisland][group[:nisland] == k]
      self.assertEqual(members.sum(), group_nv[k])
      if len(members) > 1:
        # islands that could have dense rows keep them
        wide = island.dense_width(m)
        self.assertLessEqual(group_nv[k], wide if members.max() <= wide else island.MERGE_NV)
    # islands with equality or friction rows join groups too (the arm, the welded pair)
    ne_nf = d.island_ne.numpy()[0, :nisland] + d.island_nf.numpy()[0, :nisland]
    first = np.r_[True, group[1:nisland] != group[: nisland - 1]]
    self.assertTrue(np.any((ne_nf > 0) & ~first))
    _prefill(d)
    island_solver.solve(m, d)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-3, atol=1e-3)

    # islands of up to the dense width merge only up to it: their groups keep dense rows
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="10 10 .1"/>
          <replicate count="3" offset="1 0 0">
            <body pos="0 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
          </replicate>
          <body pos="0 2 1"><joint type="hinge"/><geom size=".05"/>
            <body pos=".1 0 0"><joint type="hinge"/><geom size=".05"/></body>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE},
    )
    self.enterContext(mock.patch.object(island, "MIN_NV", 0))
    mjw.make_constraint(m, d)
    g = island.group_buffers(m, d)
    ngroup = g.ngroup.numpy()[0]
    # three resting boxes (6 DOFs each, dense width 16): a pair and a single, both with dense rows
    self.assertEqual(island.dense_width(m), 16)
    self.assertEqual(list(g.group_nv.numpy()[0, :ngroup]), [12, 6])
    self.assertEqual(list(g.group_dense.numpy()[0, :ngroup, 0]), [12, 6])

  @parameterized.product(dense=(True, False), nworld=(1, 2))
  def test_incremental_hessian_downdate_rebuild(self, dense, nworld):
    """Island megakernel rebuilds H after massive active-set drops instead of going NaN."""
    solimp = "0.9 0.98 0.001"
    geoms = []
    for k in range(80):
      z_off = -0.025 if k < 2 else -0.005 * (1 + (k % 3))
      x = -0.20 + 0.40 * ((k % 10) / 9.0)
      y = -0.15 + 0.30 * ((k // 10) / max(1, 79 // 10))
      geoms.append(
        f'<geom name="c_{k}" type="capsule" size="0.03" '
        f'fromto="{x:.4f} {y:.4f} {z_off:.4f} {x + 0.03:.4f} {y + 0.02:.4f} {z_off + 0.001:.4f}" '
        f'contype="1" conaffinity="2" condim="3" friction="0.30 0.005 0.0001" solimp="{solimp}"/>'
      )
    capsules = "\n".join(geoms)
    base_geoms = (
      f'<geom name="b_c0" type="capsule" size="0.03" fromto="-0.08 -0.06 -0.005 0.08 0.06 -0.005" '
      f'contype="1" conaffinity="2" condim="3" friction="0.30 0.005 0.0001" solimp="{solimp}"/>\n'
      f'<geom name="b_c1" type="capsule" size="0.03" fromto="-0.08 0.06 -0.005 0.08 -0.06 -0.005" '
      f'contype="1" conaffinity="2" condim="3" friction="0.30 0.005 0.0001" solimp="{solimp}"/>'
    )
    j1_geom = (
      f'<geom name="j1_c" type="capsule" size="0.03" fromto="-0.02 -0.04 -0.005 0.02 0.04 -0.005" '
      f'contype="1" conaffinity="2" condim="3" friction="0.30 0.005 0.0001" solimp="{solimp}"/>'
    )
    j2_geom = (
      f'<geom name="j2_c" type="capsule" size="0.03" fromto="-0.02 -0.04 -0.005 0.02 0.04 -0.005" '
      f'contype="1" conaffinity="2" condim="3" friction="0.30 0.005 0.0001" solimp="{solimp}"/>'
    )
    n_trees = (island.MIN_NV // 6) + 2
    extra = "\n".join(
      f'<body name="t_{t}" pos="{2.0 + 0.5 * t:.2f} 0 0.04"><freejoint/>'
      f'<geom type="sphere" size="0.05" mass="1.0" contype="1" conaffinity="2" '
      f'condim="3" friction="0.30 0.005 0.0001"/></body>'
      for t in range(n_trees)
    )
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.005" iterations="50" ls_iterations="50" integrator="implicitfast"
                cone="pyramidal" impratio="1" solver="Newton" jacobian="sparse">
          <flag eulerdamp="disable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="20 20 0.1" contype="2" conaffinity="1"
                condim="3" friction="0.30 0.005 0.0001"/>
          <body name="base" pos="0 0 0.02">
            <freejoint/>
            <inertial pos="0 0 0" mass="5.0" diaginertia="0.05 0.05 0.05"/>
            {base_geoms}
            <body name="j1" pos="0.1 0 0">
              <joint name="hinge_x" type="hinge" axis="1 0 0" armature="0.004"/>
              <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
              {j1_geom}
              <body name="j2" pos="0.1 0 0">
                <joint name="hinge_y" type="hinge" axis="0 1 0" armature="0.004"/>
                <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
                {j2_geom}
                <body name="heavy_limb" pos="0.2 0 0">
                  <joint name="hinge_z" type="hinge" axis="0 0 1" armature="0.004"/>
                  <inertial pos="0 0 0" mass="10.0" diaginertia="0.2 0.2 0.2"/>
                  {capsules}
                </body>
              </body>
            </body>
          </body>
          {extra}
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=2000,
      njmax=4000,
    )
    self.assertTrue(island.island_rows(m))

    ref_qacc = [mjd.qacc.copy()]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mjd1.qpos[:] = mjd.qpos
      mjd1.qpos[2] += 0.004
      mujoco.mj_forward(mjm, mjd1)
      ref_qacc.append(mjd1.qacc.copy())
      qpos = d.qpos.numpy()
      qpos[1] = mjd1.qpos
      d.qpos.assign(qpos)
    with mock.patch.object(island, "_DENSE", dense):
      mjw.fwd_position(m, d)
      mjw.fwd_velocity(m, d)
      mjw.fwd_actuation(m, d)
      mjw.fwd_acceleration(m, d)
    self.assertTrue(island.rows_in_island_order(d))

    d.qacc_warmstart.zero_()
    _prefill(d)
    with _megakernel_groups():
      island_solver.solve(m, d)

    qacc = d.qacc.numpy()
    self.assertTrue(np.isfinite(qacc).all())
    for w in range(nworld):
      scale = max(1.0, float(np.linalg.norm(ref_qacc[w])))
      rel_err = float(np.linalg.norm(qacc[w] - ref_qacc[w])) / scale
      self.assertLess(rel_err, 1e-3, f"world {w} qacc diverged from MuJoCo C: rel_err={rel_err:.2e}")
    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0], qacc[1]))


if __name__ == "__main__":
  absltest.main()
