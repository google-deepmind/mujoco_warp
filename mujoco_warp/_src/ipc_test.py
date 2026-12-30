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
"""Tests for barrier-free augmented-Lagrangian IPC contact (mj_ipc)."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import collision_continuous as cc
from mujoco_warp._src import ipc
from mujoco_warp._src import smooth
from mujoco_warp._src import util_pkg
from mujoco_warp._src.types import OverflowType


def _pt_tri_closest(p, a, b, c):
  ab = b - a
  ac = c - a
  ap = p - a
  d1 = float(np.dot(ab, ap))
  d2 = float(np.dot(ac, ap))
  if d1 <= 0.0 and d2 <= 0.0:
    return float(np.linalg.norm(p - a)), a
  bp = p - b
  d3 = float(np.dot(ab, bp))
  d4 = float(np.dot(ac, bp))
  if d3 >= 0.0 and d4 <= d3:
    return float(np.linalg.norm(p - b)), b
  vc = d1 * d4 - d3 * d2
  if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
    t = d1 / (d1 - d3)
    cp = a + ab * t
    return float(np.linalg.norm(p - cp)), cp
  cp_v = p - c
  d5 = float(np.dot(ab, cp_v))
  d6 = float(np.dot(ac, cp_v))
  if d6 >= 0.0 and d5 <= d6:
    return float(np.linalg.norm(p - c)), c
  vb = d5 * d2 - d1 * d6
  if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
    t = d2 / (d2 - d6)
    cp = a + ac * t
    return float(np.linalg.norm(p - cp)), cp
  va = d3 * d6 - d5 * d4
  if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
    t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    cp = b + (c - b) * t
    return float(np.linalg.norm(p - cp)), cp
  den = 1.0 / (va + vb + vc)
  t_b = vb * den
  u_c = vc * den
  cp = a * (1.0 - t_b - u_c) + b * t_b + c * u_c
  return float(np.linalg.norm(p - cp)), cp


def _canon_idx_ref(pt: int, idx: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
  i0, i1, i2, i3 = idx
  if pt in (int(cc.FlexPairType.FLEX_VERT_TRI), int(cc.FlexPairType.GEOM_CORNER_TRI)):
    t = sorted((i1, i2, i3))
    return (i0, t[0], t[1], t[2])
  if pt == int(cc.FlexPairType.FLEX_EDGE_EDGE):
    e1 = (min(i0, i1), max(i0, i1))
    e2 = (min(i2, i3), max(i2, i3))
    return (*e2, *e1) if e1 > e2 else (*e1, *e2)
  if pt == int(cc.FlexPairType.FLEX_VERT_GEOM):
    return (i0, 0, 0, 0)
  if pt == int(cc.FlexPairType.GEOM_EDGE_EDGE):
    return (i0, min(i1, i2), max(i1, i2), 0)
  return (i0, i1, i2, i3)


class IpcTest(parameterized.TestCase):
  @parameterized.parameters(1, 2)
  def test_free_fall(self, nworld):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.5"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.01
      d.qpos.assign(qpos)

    h = float(m.opt.timestep.numpy()[0])
    g = float(m.opt.gravity.numpy()[0][2])
    want_v = g * h

    mjw.step(m, d)

    qvel_np = d.qvel.numpy()
    qpos_np = d.qpos.numpy()
    for w in range(nworld):
      qvel = qvel_np[w]
      qpos = qpos_np[w]
      for i in range(2, m.nv, 3):
        np.testing.assert_allclose(qvel[i], want_v, atol=1e-5)
      self.assertFalse(np.isnan(qpos[0]))

    if nworld == 2:
      self.assertFalse(np.allclose(qpos_np[0], qpos_np[1]))

  @parameterized.parameters(1, 2)
  def test_contact_blocks_tunneling(self, nworld):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.05"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qpos0 = d.qpos.numpy().copy()
    if nworld == 2:
      qpos0[1] += 0.01

    # Drive vertices straight down at 50 m/s
    qvel0 = d.qvel.numpy().copy()
    qvel0[:, 2::3] = -50.0

    # Negative control: with contact disabled, cloth tunnels below z = 0 at step endpoint
    m.opt.disableflags |= mjw.DisableBit.CONTACT
    d.qpos.assign(qpos0)
    d.qvel.assign(qvel0)
    mjw.step(m, d)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      self.assertLess(float(np.min(fv_np[w, :, 2])), 0.0)

    # With IPC contact enabled, cloth is stopped above z = 0 at committed step endpoint
    m.opt.disableflags &= ~mjw.DisableBit.CONTACT
    d.qpos.assign(qpos0)
    d.qvel.assign(qvel0)
    mjw.step(m, d)
    mjw.kinematics(m, d)
    mjw.flex(m, d)

    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      minz = float(np.min(fv_np[w, :, 2]))
      self.assertGreater(minz, 0.0)
      self.assertFalse(np.isnan(minz))

    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_mesh_geom_blocks_tunneling(self, nworld):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <asset>
          <mesh name="box" vertex="-0.2 -0.2 -0.02  0.2 -0.2 -0.02  0.2 0.2 -0.02  -0.2 0.2 -0.02  -0.2 -0.2 0.02  0.2 -0.2 0.02  0.2 0.2 0.02  -0.2 0.2 0.02"/>
        </asset>
        <worldbody>
          <geom name="mesh_obs" type="mesh" mesh="box"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.07"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qpos0 = d.qpos.numpy().copy()
    if nworld == 2:
      qpos0[1] += 0.01

    qvel0 = d.qvel.numpy().copy()
    qvel0[:, 2::3] = -50.0

    # Negative control: with contact disabled, cloth tunnels below z = 0.02 at step endpoint
    m.opt.disableflags |= mjw.DisableBit.CONTACT
    d.qpos.assign(qpos0)
    d.qvel.assign(qvel0)
    mjw.step(m, d)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      self.assertLess(float(np.min(fv_np[w, :, 2])), 0.02)

    # With IPC contact enabled, cloth is stopped above z = 0.02 at committed step endpoint
    m.opt.disableflags &= ~mjw.DisableBit.CONTACT
    d.qpos.assign(qpos0)
    d.qvel.assign(qvel0)
    mjw.step(m, d)
    mjw.kinematics(m, d)
    mjw.flex(m, d)

    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      minz = float(np.min(fv_np[w, :, 2]))
      self.assertGreater(minz, 0.02)
      self.assertFalse(np.isnan(minz))

    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_flexvert_lambda_warmstart(self, nworld):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.0008">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.0001
      d.qpos.assign(qpos)

    d.flexvert_lambda.zero_()
    mjw.step(m, d)

    lam_np = d.flexvert_lambda.numpy()
    for w in range(nworld):
      lam = lam_np[w]
      self.assertTrue(np.all(np.isfinite(lam)))
      self.assertGreater(float(np.max(lam)), 0.0)

    if nworld == 2:
      self.assertFalse(np.allclose(lam_np[0], lam_np[1]))

  @parameterized.parameters(1, 2)
  def test_constraint_force_reported(self, nworld):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.004" iterations="400" integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.005">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.001
      d.qpos.assign(qpos)

    d.qfrc_constraint.fill_(wp.inf)
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      wp.capture_launch(capture.graph)

    expected_weight = 0.05 * 9.81
    qfrc_np = d.qfrc_constraint.numpy()
    for w in range(nworld):
      qfrc = qfrc_np[w]
      self.assertFalse(np.isinf(qfrc).any())
      total_z_force = float(np.sum(qfrc[2::3]))
      np.testing.assert_allclose(total_z_force, expected_weight, rtol=0.05)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_contact_recovers_from_penetration(self, nworld):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 -0.001"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.0005
      d.qpos.assign(qpos)

    mjw.step(m, d)

    qvel_np = d.qvel.numpy()
    for w in range(nworld):
      qvel = qvel_np[w]
      for i in range(2, m.nv, 3):
        self.assertGreater(qvel[i], 0.0)

    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  def _flex_momentum(self, m: mjw.Model, d: mjw.Data, world_id: int = 0):
    mass = 0.0
    P = np.zeros(3)
    body_dofadr = m.body_dofadr.numpy()
    body_dofnum = m.body_dofnum.numpy()
    body_mass = m.body_mass.numpy()[world_id % m.body_mass.shape[0]]
    qvel = d.qvel.numpy()[world_id]
    for b in range(1, m.nbody):
      adr = int(body_dofadr[b])
      if adr < 0 or int(body_dofnum[b]) != 3:
        continue
      mb = float(body_mass[b])
      mass += mb
      P += mb * qvel[adr : adr + 3]
    return mass, P

  @parameterized.parameters(1, 2)
  def test_self_contact_conserves_momentum(self, nworld):
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option iterations="400" integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <flexcomp name="lower" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.02" pos="0 0 0.5"/>
          <flexcomp name="upper" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.02" pos="0 0 0.54"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.01
      d.qpos.assign(qpos)

    upper = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "upper")
    flex_vertnum = mjm.flex_vertnum[upper]
    flex_vertadr = mjm.flex_vertadr[upper]
    qvel = d.qvel.numpy()
    for w in range(nworld):
      for i in range(flex_vertnum):
        bid = mjm.flex_vertbodyid[flex_vertadr + i]
        for j in range(mjm.body_jntnum[bid]):
          jid = mjm.body_jntadr[bid] + j
          if mjm.jnt_type[jid] == mujoco.mjtJoint.mjJNT_SLIDE and mjm.jnt_axis[jid, 2] > 0.5:
            qvel[w, mjm.jnt_dofadr[jid]] = -2.0
    d.qvel.assign(qvel)

    P0_list = []
    masses = []
    for w in range(nworld):
      mass_w, P0_w = self._flex_momentum(m, d, world_id=w)
      self.assertGreater(mass_w, 0.0)
      masses.append(mass_w)
      P0_list.append(P0_w)
    h = float(m.opt.timestep.numpy()[0])
    g = np.array([float(m.opt.gravity.numpy()[0][k]) for k in range(3)])

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      wp.capture_launch(capture.graph)
      for w in range(nworld):
        _, P1_w = self._flex_momentum(m, d, world_id=w)
        self.assertFalse(np.isnan(P1_w[2]))
        scale = masses[w] * float(np.linalg.norm(g)) * h
        for k in range(3):
          got = P1_w[k] - P0_list[w][k]
          want = h * masses[w] * g[k]
          np.testing.assert_allclose(got, want, atol=1e-2 * scale)
        P0_list[w] = P1_w

    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_native_collision_skips_the_modes_pairs(self, nworld):
    for ipc_enable in (False, True):
      _, _, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <option integrator="discrete" solver="CG">
            {'<flag ipc="enable"/>' if ipc_enable else ""}
          </option>
          <worldbody>
            <geom name="floor" type="plane" size="1 1 0.1"/>
            <flexcomp name="cloth" type="grid" count="5 5 1" spacing="0.04 0.04 1" radius="0.004" mass="0.1" pos="0 0 0.004">
              <edge equality="true"/>
              <contact selfcollide="none"/>
            </flexcomp>
            <body name="ball" pos="0 0 0.025">
              <freejoint/>
              <geom size="0.02" mass="0.05"/>
            </body>
          </worldbody>
        </mujoco>
        """,
        nworld=nworld,
      )
      if nworld == 2:
        qpos = d.qpos.numpy()
        qpos[1] += 0.002
        d.qpos.assign(qpos)

      d.nacon.fill_(-1)
      with wp.ScopedCapture() as capture:
        mjw.step(m, d)
      for _ in range(15):
        wp.capture_launch(capture.graph)

      ncon = int(d.nacon.numpy()[0])
      floor_contacts = 0
      ball_contacts = 0
      geom_bodyid = m.geom_bodyid.numpy()
      contact_geom = d.contact.geom.numpy()
      contact_flex = d.contact.flex.numpy()
      for c in range(ncon):
        f0 = int(contact_flex[c, 0])
        f1 = int(contact_flex[c, 1])
        if (f0 >= 0) == (f1 >= 0):
          continue
        g0 = int(contact_geom[c, 0])
        g1 = int(contact_geom[c, 1])
        g = g0 if g0 >= 0 else g1
        if g < 0:
          continue
        if int(geom_bodyid[g]) == 0:
          floor_contacts += 1
        else:
          ball_contacts += 1

      if ipc_enable:
        self.assertEqual(floor_contacts, 0)
      else:
        self.assertGreater(floor_contacts, 0)
      self.assertGreater(ball_contacts, 0)
      if nworld == 2:
        self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  def test_rejects_incompatible_options(self):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <body pos="0 0 1">
            <freejoint/>
            <geom size="0.1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    mjw.forward(m, d)

    m.opt.integrator = mjw.IntegratorType.EULER
    with self.assertRaises(ValueError):
      mjw.forward(m, d)
    m.opt.integrator = mjw.IntegratorType.DISCRETE

    # Both CG and Newton are supported with IPC; PGS is rejected.
    m.opt.solver = mjw.SolverType.NEWTON
    mjw.forward(m, d)
    m.opt.solver = int(mujoco.mjtSolver.mjSOL_PGS)
    with self.assertRaisesRegex(ValueError, "flag ipc requires solver='Newton' or 'CG'"):
      mjw.forward(m, d)
    m.opt.solver = mjw.SolverType.CG

    m.opt.enableflags |= mjw.EnableBit.SLEEP
    with self.assertRaises(ValueError):
      mjw.forward(m, d)
    m.opt.enableflags &= ~mjw.EnableBit.SLEEP

    with self.assertRaisesRegex(ValueError, "discrete inverse dynamics is not supported with flag ipc"):
      mjw.inverse(m, d)

    mjw.forward(m, d)

    # Toggling EnableBit.IPC after put_model validates 2D flex topology
    _, _, m_hinge, d_hinge = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG"/>
        <worldbody>
          <body name="carrier" pos="0 0 0.5">
            <joint type="slide" axis="1 0 0"/>
            <geom size="0.02" mass="0.1"/>
            <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05">
              <pin id="0"/>
              <elasticity young="1e3"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    m_hinge.opt.enableflags |= mjw.EnableBit.IPC
    with self.assertRaisesRegex(ValueError, "IPC mode: flex has free vertices under a jointed body"):
      mjw.forward(m_hinge, d_hinge)

    _, _, m_pin_hinge, d_pin_hinge = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG"/>
        <worldbody>
          <body name="carrier" pos="0 0 0.5">
            <joint axis="0 1 0"/>
            <geom size="0.02" mass="0.1"/>
            <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05">
              <pin id="0"/>
              <elasticity young="1e3"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    m_pin_hinge.opt.enableflags |= mjw.EnableBit.IPC
    with self.assertRaisesRegex(
      ValueError, "IPC mode: flex is pinned to a body whose chain moves on a joint that is not a slide"
    ):
      mjw.forward(m_pin_hinge, d_pin_hinge)

    # TODO(team): remove once mujoco >= 4.1.1 is required.
    if util_pkg.check_version("mujoco>=4.1.1"):
      # Interpolated 2D shell cages and flex adhesion are rejected at put_model and on toggle.
      for xml, msg in (
        (
          """
          <mujoco>
            <option integrator="discrete"/>
            <worldbody>
              <flexcomp name="shell" type="ellipsoid" count="5 5 5" cellcount="2 2 2"
                        spacing="0.04 0.04 0.04" dof="trilinear">
                <elasticity young="1e4" poisson="0.3" elastic2d="both" thickness="0.01"/>
                <contact selfcollide="auto"/>
              </flexcomp>
            </worldbody>
          </mujoco>
          """,
          "IPC mode: shell-cage and quadratic interpolated flexes are not supported",
        ),
        (
          """
          <mujoco>
            <option integrator="discrete"/>
            <worldbody>
              <flexcomp name="tape" count="2 2 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05">
                <elasticity young="1e3"/>
                <contact adhesion="100" gap="0.005"/>
              </flexcomp>
            </worldbody>
          </mujoco>
          """,
          "IPC mode: flex adhesion is not supported",
        ),
      ):
        mjm_u = mujoco.MjModel.from_xml_string(xml)
        m_u = mjw.put_model(mjm_u)
        d_u = mjw.make_data(mjm_u)
        m_u.opt.enableflags |= mjw.EnableBit.IPC
        with self.assertRaisesRegex(NotImplementedError, msg):
          mjw.forward(m_u, d_u)
        mjm_u.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_IPC
        with self.assertRaisesRegex(NotImplementedError, msg):
          mjw.put_model(mjm_u)

  @parameterized.parameters(1, 2)
  def test_native_rows_excluded_for_ipc_pairs(self, nworld):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="table" type="box" size="0.3 0.3 0.05" pos="0 0 0.05"/>
          <flexcomp name="sheet" type="grid" count="5 5 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.105">
            <edge equality="true"/>
            <contact selfcollide="none"/>
          </flexcomp>
          <body pos="0 0 0.135">
            <freejoint/>
            <geom size="0.03" mass="0.2"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.002
      d.qpos.assign(qpos)

    flex_static = 0
    flex_moving = 0
    body_weldid = m.body_weldid.numpy()
    geom_bodyid = m.geom_bodyid.numpy()
    d.nacon.fill_(-1)
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(15):
      wp.capture_launch(capture.graph)
      ncon = int(d.nacon.numpy()[0])
      contact_geom = d.contact.geom.numpy()
      contact_flex = d.contact.flex.numpy()
      for i in range(ncon):
        f0 = int(contact_flex[i, 0])
        f1 = int(contact_flex[i, 1])
        if (f0 >= 0) == (f1 >= 0):
          continue
        g0 = int(contact_geom[i, 0])
        g1 = int(contact_geom[i, 1])
        g = g0 if g0 >= 0 else g1
        if g >= 0:
          if int(body_weldid[int(geom_bodyid[g])]) == 0:
            flex_static += 1
          else:
            flex_moving += 1

    self.assertEqual(flex_static, 0)
    self.assertGreater(flex_moving, 0)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.product(
    nworld=(1, 2),
    geom=(
      ("cylinder", "0.2 0.1", True),
      ("ellipsoid", "0.2 0.2 0.1", True),
      ("box", "0.2 0.2 0.1", True),
      ("mesh", "", True),
      ("mocap_box", "0.2 0.2 0.1", False),
    ),
  )
  def test_native_rows_kept_for_unsupported_geoms(self, nworld, geom):
    gtype, gsize, supported = geom
    if gtype == "mesh":
      _, _, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" solver="CG">
            <flag ipc="enable"/>
          </option>
          <asset>
            <mesh name="drum_m" vertex="-.2 -.2 -.1  .2 -.2 -.1  .2 .2 -.1  -.2 .2 -.1  -.2 -.2 .1  .2 -.2 .1  .2 .2 .1  -.2 .2 .1"/>
          </asset>
          <worldbody>
            <geom name="drum" type="mesh" mesh="drum_m" pos="0 0 0.2"/>
            <flexcomp name="sheet" type="grid" count="5 5 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.305">
              <edge equality="true"/>
              <contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        nworld=nworld,
      )
    elif gtype == "mocap_box":
      _, _, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <option integrator="discrete" solver="CG">
            <flag ipc="enable"/>
          </option>
          <worldbody>
            <body mocap="true" pos="0 0 0.2">
              <geom name="drum" type="box" size="{gsize}"/>
            </body>
            <flexcomp name="sheet" type="grid" count="5 5 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.305">
              <edge equality="true"/>
              <contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        nworld=nworld,
      )
    else:
      _, _, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <option integrator="discrete" solver="CG">
            <flag ipc="enable"/>
          </option>
          <worldbody>
            <geom name="drum" type="{gtype}" size="{gsize}" pos="0 0 0.2"/>
            <flexcomp name="sheet" type="grid" count="5 5 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.305">
              <edge equality="true"/>
              <contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        nworld=nworld,
      )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.002
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    native = 0
    for _ in range(20):
      wp.capture_launch(capture.graph)
      native += int(d.nacon.numpy()[0])

    self.assertEqual(native > 0, not supported, f"{gtype}: native contacts only for unsupported types")
    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      zmin = float(np.min(fv_np[w, :, 2]))
      self.assertGreater(zmin, 0.2, f"{gtype}: sheet rests on top in world {w}")
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_graph_capture_without_warmup(self, nworld):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="CG" integrator="discrete">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="sheet" type="grid" count="4 4 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.1">
            <edge equality="true"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.01
      d.qpos.assign(qpos)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(5):
      wp.capture_launch(capture.graph)
    wp.synchronize()

    self.assertTrue(np.all(np.isfinite(d.qpos.numpy())))
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_pinned_flex_body_integrates(self, nworld):
    """A body carrying pinned flex vertices is integrated like any articulated body."""
    q = []
    for flag in ['<flag ipc="enable"/>', ""]:
      _, _, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <option integrator="discrete" solver="CG" iterations="400">
            {flag}
          </option>
          <worldbody>
            <geom name="floor" type="plane" size="1 1 0.1"/>
            <body name="arm" pos="0 0 0.2">
              <joint name="carrier" type="slide" stiffness="50" damping="2"/>
              <geom type="capsule" fromto="0 0 0  0.1 0 0" size="0.005" mass="0.02" contype="0" conaffinity="0"/>
              <flexcomp name="paddle" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0.06 0 0">
                <contact selfcollide="none"/>
                <pin id="0 1 2 3 4 5 6 7 8"/>
              </flexcomp>
            </body>
          </worldbody>
        </mujoco>
        """,
        nworld=nworld,
      )
      qpos = d.qpos.numpy()
      qpos[0, 0] = -0.05
      if nworld == 2:
        qpos[1, 0] = -0.02
      d.qpos.assign(qpos)

      with wp.ScopedCapture() as capture:
        mjw.step(m, d)
      for step_i in range(20):
        wp.capture_launch(capture.graph)
        if step_i == 10 and nworld == 2:
          self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))
      q.append(d.qpos.numpy()[:, 0].copy())

    for w in range(nworld):
      q0_init = -0.05 if w == 0 else -0.02
      self.assertGreater(abs(float(q[1][w]) - q0_init), 0.005)
      np.testing.assert_allclose(q[0][w], q[1][w], atol=1e-4)

  @parameterized.parameters(1, 2)
  def test_slide_carrier_moves_once(self, nworld):
    """A body carrying pinned flex vertices moves by h*v per step, not 9*h*v."""
    qx = []
    cx = []
    for flag in ['<flag ipc="enable"/>', ""]:
      _, _, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <option integrator="discrete" solver="CG" gravity="0 0 0">
            {flag}
          </option>
          <worldbody>
            <body name="carrier" pos="0 0 0.5">
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 1 0"/>
              <joint type="slide"/>
              <geom size="0.01" mass="0.1" contype="0" conaffinity="0"/>
              <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.03 0.03 1" radius="0.004" mass="0.05" pos="0.06 0 0">
                <pin id="0 1 2 3 4 5 6 7 8"/>
                <edge equality="true"/>
                <contact selfcollide="none"/>
              </flexcomp>
            </body>
          </worldbody>
        </mujoco>
        """,
        nworld=nworld,
      )
      qvel = np.zeros((nworld, m.nv), dtype=np.float32)
      qvel[:, 0] = 1.0
      if nworld == 2:
        qvel[1, 0] = 2.0
      d.qvel.assign(qvel)
      with wp.ScopedCapture() as capture:
        mjw.step(m, d)
      for _ in range(10):
        wp.capture_launch(capture.graph)
      qx.append(d.qpos.numpy()[:, 0].copy())
      cx.append(np.mean(d.flexvert_xpos.numpy()[:, :, 0], axis=1))
      qvel_np = d.qvel.numpy()
      for w in range(nworld):
        want_v = 1.0 if w == 0 else 2.0
        np.testing.assert_allclose(qvel_np[w, 0], want_v, atol=1e-5)

    for w in range(nworld):
      want_x = 0.02 if w == 0 else 0.04
      np.testing.assert_allclose(qx[0][w], want_x, atol=1e-5)
      np.testing.assert_allclose(qx[0][w], qx[1][w], atol=1e-5)
      np.testing.assert_allclose(cx[0][w], cx[1][w], atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_pinned_paddle_carries_cloth(self, nworld):
    """Free cloth dropped on pinned paddle loads arm: sag increases."""
    q = []
    for with_cloth in (False, True):
      _, _, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <option timestep="0.005" integrator="discrete" solver="CG" iterations="400">
            <flag ipc="enable"/>
          </option>
          <worldbody>
            <geom name="floor" type="plane" size="1 1 0.1"/>
            <body name="arm" pos="0 0 0.2">
              <joint name="carrier" type="slide" stiffness="50" damping="2"/>
              <geom type="capsule" fromto="0 0 0  0.1 0 0" size="0.005" mass="0.02" contype="0" conaffinity="0"/>
              <flexcomp name="paddle" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0.06 0 0">
                <contact selfcollide="none"/>
                <pin id="0 1 2 3 4 5 6 7 8"/>
              </flexcomp>
            </body>
            <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.03 0.03 1" radius="0.004" mass="0.05" pos="0.06 0 0.209">
              <edge equality="true"/>
              <contact selfcollide="none" contype="{1 if with_cloth else 0}" conaffinity="{1 if with_cloth else 0}"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        nworld=nworld,
      )
      if nworld == 2:
        qpos = d.qpos.numpy()
        qpos[1, 0] = -0.01
        d.qpos.assign(qpos)
      with wp.ScopedCapture() as capture:
        mjw.step(m, d)
      for _ in range(20):
        wp.capture_launch(capture.graph)
      q.append(d.qpos.numpy()[:, 0].copy())

    for w in range(nworld):
      self.assertGreater(abs(float(q[0][w])), 1e-3)
      self.assertGreater(abs(float(q[1][w])) - abs(float(q[0][w])), 3e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_rigid_no_contact_matches_discrete(self, nworld):
    """Rigid body without contact integrated by IPC matches the discrete integrator."""
    _, _, m1, d1 = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG"/>
        <worldbody>
          <body pos="0 0 1">
            <freejoint/>
            <geom size="0.1" mass="1"/>
          </body>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="3 0 1">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <pin id="0 2"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    _, _, m2, d2 = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <body pos="0 0 1">
            <freejoint/>
            <geom size="0.1" mass="1"/>
          </body>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="3 0 1">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <pin id="0 2"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertTrue(m2.has_2d_flex)

    qvel = d1.qvel.numpy()
    qvel[:, :6] = [0.3, -0.2, 0.5, 1.0, -2.0, 0.5]
    if nworld == 2:
      qvel[1, 0] += 0.5
    d1.qvel.assign(qvel)
    d2.qvel.assign(qvel)

    with wp.ScopedCapture() as cap1:
      mjw.step(m1, d1)
    with wp.ScopedCapture() as cap2:
      mjw.step(m2, d2)
    for _ in range(20):
      wp.capture_launch(cap1.graph)
      wp.capture_launch(cap2.graph)

    np.testing.assert_allclose(d1.qpos.numpy()[:, :7], d2.qpos.numpy()[:, :7], atol=1e-5)
    np.testing.assert_allclose(d1.qvel.numpy()[:, :6], d2.qvel.numpy()[:, :6], atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(d2.qpos.numpy()[0, :7], d2.qpos.numpy()[1, :7]))

  @parameterized.parameters(1, 2)
  def test_acceleration_sensors_see_contact(self, nworld):
    """Accelerometer on body contacting floor reads reaction force post-commit."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <body name="ball" pos="0 0 0.1">
            <freejoint/>
            <geom size="0.1" mass="1"/>
            <site name="imu"/>
          </body>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="1 0 0.5">
            <contact contype="0" conaffinity="0"/>
            <pin id="0 1 2 3 4 5 6 7 8"/>
          </flexcomp>
        </worldbody>
        <sensor>
          <accelerometer site="imu"/>
          <framelinacc objtype="body" objname="ball"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 0] += 0.05
      d.qpos.assign(qpos)

    d.cacc.fill_(wp.inf)
    d.sensordata.fill_(wp.inf)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      wp.capture_launch(capture.graph)

    acc = d.sensordata.numpy()
    self.assertFalse(np.isinf(acc).any())
    for w in range(nworld):
      self.assertAlmostEqual(float(acc[w, 2]), 9.81, delta=0.2)
      self.assertAlmostEqual(float(acc[w, 5]), 9.81, delta=0.2)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_smooth_geoms_cover_triangle_interior(self, nworld):
    """Small obstacle under cloth triangle interior tents the cloth upward."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG" iterations="400">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <geom name="obstacle" size="0.005" pos="0.021 0.019 0.02"/>
          <flexcomp name="cloth" type="grid" count="5 5 1" spacing="0.04 0.04 1" radius="0.004" mass="0.1" pos="0 0 0.03">
            <edge equality="true"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.002
      d.qpos.assign(qpos)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      wp.capture_launch(capture.graph)

    f_vertadr = int(mjm.flex_vertadr[0])
    f_vertnum = int(mjm.flex_vertnum[0])
    f_elemadr = int(mjm.flex_elemdataadr[0])
    f_elemnum = int(mjm.flex_elemnum[0])
    flex_elem = mjm.flex_elem[f_elemadr : f_elemadr + 3 * f_elemnum].reshape(-1, 3)

    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      xv = fv_np[w, f_vertadr : f_vertadr + f_vertnum]
      p = np.array([0.021, 0.019, 0.02])
      best_dist = 1e30
      best_cp = np.zeros(3)
      for e in range(f_elemnum):
        a = xv[flex_elem[e, 0]]
        b = xv[flex_elem[e, 1]]
        c = xv[flex_elem[e, 2]]
        dd, cp = _pt_tri_closest(p, a, b, c)
        if dd < best_dist:
          best_dist = dd
          best_cp = cp
      self.assertGreater(best_cp[2], p[2])
      self.assertGreater(best_dist, 0.9 * 0.005)
    if nworld == 2:
      self.assertFalse(np.allclose(fv_np[0], fv_np[1]))

  @parameterized.parameters(1, 2)
  def test_pinned_paddle_stops_on_plane(self, nworld):
    """Pinned paddle on vertical slide joint falls under gravity and stops on floor."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <body name="paddle_carrier" pos="0 0 0.05">
            <joint type="slide" damping="0.05"/>
            <geom size="0.02" mass="0.1"/>
            <flexcomp name="paddle" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05">
              <pin id="0 1 2 3 4 5 6 7 8"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qvel = d.qvel.numpy()
      qvel[1, 0] = -1.5
      d.qvel.assign(qvel)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      wp.capture_launch(capture.graph)

    f_vertadr = int(mjm.flex_vertadr[0])
    f_vertnum = int(mjm.flex_vertnum[0])
    verts = d.flexvert_xpos.numpy()[:, f_vertadr : f_vertadr + f_vertnum]
    qpos_np = d.qpos.numpy()
    for w in range(nworld):
      zmin = float(np.min(verts[w, :, 2]))
      carrier_z = float(qpos_np[w, 0])
      self.assertGreater(zmin, -0.005)
      self.assertLess(carrier_z, -0.03)
    if nworld == 2:
      self.assertFalse(np.allclose(qpos_np[0], qpos_np[1]))

  @parameterized.parameters(1, 2)
  def test_articulated_capsule_does_not_tunnel(self, nworld):
    """Articulated capsule on hinge swinging onto floor does not tunnel."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="3 3 0.1"/>
          <body pos="0 0 0.15">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.05" mass="1"/>
          </body>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="2 0 1">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <pin id="0 1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qvel = d.qvel.numpy()
      qvel[1, 0] = 2.0
      d.qvel.assign(qvel)

    worst = [1e9] * nworld
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      wp.capture_launch(capture.graph)
      geom_xpos_np = d.geom_xpos.numpy()
      geom_xquat_np = d.geom_xquat.numpy()
      qvel_np = d.qvel.numpy()
      for w in range(nworld):
        cz = float(geom_xpos_np[w, 1, 2])
        q = geom_xquat_np[w, 1]
        axz = float(1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]))
        lowest = cz - abs(0.2 * axz) - 0.05
        if lowest < worst[w]:
          worst[w] = lowest
        self.assertFalse(np.isnan(qvel_np[w, 0]))

    for w in range(nworld):
      self.assertGreater(worst[w], -0.05)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_articulated_kinetic_in_flex_matches_tree(self, nworld):
    """Articulated bodies in unified flex solver match the kinetics of tree alone."""
    _, _, m1, d1 = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <body pos="0 0 1">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    _, _, m2, d2 = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <body pos="0 0 1">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" mass="1"/>
          </body>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="3 0 1">
            <pin id="0 2 6 8"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qvel1 = d1.qvel.numpy()
      qvel1[1, 0] = 1.5
      d1.qvel.assign(qvel1)
      qvel2 = d2.qvel.numpy()
      qvel2[1, 0] = 1.5
      d2.qvel.assign(qvel2)

    with wp.ScopedCapture() as cap1:
      mjw.step(m1, d1)
    with wp.ScopedCapture() as cap2:
      mjw.step(m2, d2)
    for _ in range(20):
      wp.capture_launch(cap1.graph)
      wp.capture_launch(cap2.graph)

    self.assertFalse(np.isnan(d2.qpos.numpy()[0, 0]))
    np.testing.assert_allclose(d1.qpos.numpy()[:, 0], d2.qpos.numpy()[:, 0], atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(d1.qpos.numpy()[0], d1.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_rigid_contact_matches_euler(self, nworld):
    """Rigid contact under discrete + IPC matches Euler trajectory to tolerance."""
    _, _, m_ipc, d_ipc = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="3 3 0.1"/>
          <body pos="0 0 0.12">
            <freejoint/>
            <geom size="0.1" mass="1" condim="1"/>
          </body>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="2 0 1">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <pin id="0 2"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    _, _, m_euler, d_euler = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005"/>
        <worldbody>
          <geom type="plane" size="3 3 0.1"/>
          <body pos="0 0 0.12">
            <freejoint/>
            <geom size="0.1" mass="1" condim="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    self.assertTrue(m_ipc.has_2d_flex)

    if nworld == 2:
      qpos = d_ipc.qpos.numpy()
      qpos[1, 2] = 0.15
      d_ipc.qpos.assign(qpos)
      d_euler.qpos.assign(qpos[:, :7])

    with wp.ScopedCapture() as cap_ipc:
      mjw.step(m_ipc, d_ipc)
    with wp.ScopedCapture() as cap_euler:
      mjw.step(m_euler, d_euler)
    for _ in range(20):
      wp.capture_launch(cap_ipc.graph)
      wp.capture_launch(cap_euler.graph)

    np.testing.assert_allclose(d_ipc.qpos.numpy()[:, :3], d_euler.qpos.numpy()[:, :3], atol=1e-2)
    if nworld == 2:
      self.assertFalse(np.allclose(d_ipc.qpos.numpy()[0], d_ipc.qpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_contact_flag_and_masks_filter_geom_pairs(self, nworld):
    """Collision filtering via contype/conaffinity and disableflags applies to IPC pairs."""
    _, _, m_c, d_c = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG" iterations="400">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.01">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    _, _, m_f, d_f = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG" iterations="400">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.01">
            <contact selfcollide="none" contype="0" conaffinity="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qpos_c = d_c.qpos.numpy()
      qpos_c[1] += 0.002
      d_c.qpos.assign(qpos_c)
      qpos_f = d_f.qpos.numpy()
      qpos_f[1] += 0.002
      d_f.qpos.assign(qpos_f)

    with wp.ScopedCapture() as cap_c:
      mjw.step(m_c, d_c)
    with wp.ScopedCapture() as cap_f:
      mjw.step(m_f, d_f)
    for _ in range(20):
      wp.capture_launch(cap_c.graph)
      wp.capture_launch(cap_f.graph)

    fv_c = d_c.flexvert_xpos.numpy()
    fv_f = d_f.flexvert_xpos.numpy()
    for w in range(nworld):
      self.assertGreater(float(np.min(fv_c[w, :, 2])), 0.0)
      self.assertLess(float(np.min(fv_f[w, :, 2])), -0.01)
    if nworld == 2:
      self.assertFalse(np.allclose(fv_c[0], fv_c[1]))
      self.assertFalse(np.allclose(fv_f[0], fv_f[1]))

  @parameterized.parameters(1, 2)
  def test_cylinder_flex_no_duplicate_contacts(self, nworld):
    """Verifies static cylinder-flex contacts are owned by IPC without native duplication."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="cyl" type="cylinder" size="0.2 0.05" pos="0 0 0.1"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.16">
            <edge equality="true"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.002
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    self.assertEqual(mjd.ncon, 0)
    self.assertEqual(int(d.nacon.numpy()[0]), 0)
    np.testing.assert_allclose(d.qpos.numpy()[0], mjd.qpos, atol=2e-4)
    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      self.assertGreater(float(np.min(fv_np[w, :, 2])), 0.1)
    if nworld == 2:
      self.assertFalse(np.allclose(fv_np[0], fv_np[1]))

  @parameterized.parameters(1, 2)
  def test_ipc_omitted_pair_admission_at_proposal(self, nworld):
    """Verifies that omitted candidate pairs outside initial bounds are admitted at proposal."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="sheet" type="grid" count="4 4 1" spacing="0.03 0.03 1" radius="0.003" mass="0.04" pos="0 0 0.03">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qvel = d.qvel.numpy()
      qvel[1, 2] = -1.0
      d.qvel.assign(qvel)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      wp.capture_launch(capture.graph)

    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      zmin = float(np.min(fv_np[w, :, 2]))
      self.assertGreater(zmin, 0.0)
    if nworld == 2:
      self.assertFalse(np.allclose(fv_np[0], fv_np[1]))

  @parameterized.parameters(1, 2)
  def test_ipc_reach_filtering_simulation(self, nworld):
    """Verifies that IPC reach filtering prunes distant pairs while keeping contact integrity."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="sheet" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.02">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] += 0.01
      d.qpos.assign(qpos)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      wp.capture_launch(capture.graph)

    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      zmin_w = float(np.min(fv_np[w, :, 2]))
      self.assertGreater(zmin_w, 0.0)
    if nworld == 2:
      self.assertFalse(np.allclose(fv_np[0], fv_np[1]))

  @parameterized.parameters(1, 2)
  def test_ipc_flex_sphere_collision(self, nworld):
    """Verifies that a flex cloth falling onto a static sphere contacts without falling through."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="ball" size="0.1" pos="0 0 0.1"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.22">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.005
      d.qpos.assign(qpos)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      wp.capture_launch(capture.graph)

    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      verts = fv_np[w]
      zmin = float(np.min(verts[:, 2]))
      zmax = float(np.max(verts[:, 2]))
      self.assertGreaterEqual(zmax, 0.20)
      self.assertGreaterEqual(zmin, 0.15)
      dists = np.linalg.norm(verts - np.array([0.0, 0.0, 0.1]), axis=1)
      self.assertGreaterEqual(float(np.min(dists)), 0.098)
    if nworld == 2:
      self.assertFalse(np.allclose(fv_np[0], fv_np[1]))

  def test_ipc_multiple_static_spheres(self):
    """Verifies multiple static spheres do not overflow IPC corners or tunnel."""
    # Place spheres inside cloth triangle interiors so only GEOM_CORNER_TRI prevents tunneling.
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG" iterations="400">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="box" size="0.006 0.006 0.014" pos="-0.03 0.03 0.014" condim="1"/>
          <geom size="0.008" pos="-0.035 -0.02 0.02" condim="1"/>
          <geom size="0.008" pos="0.035 0.02 0.02" condim="1"/>
          <flexcomp name="cloth" count="3 3 1" spacing="0.06 0.06 1" radius="0.004" mass="0.05" pos="0 0 0.035">
            <edge equality="true"/>
            <contact selfcollide="none" condim="1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )

    d.overflow.zero_()
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      wp.capture_launch(capture.graph)
      mujoco.mj_step(mjm, mjd)

    # Refresh vertex positions at the committed final step endpoint.
    d.flexvert_xpos.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.flex(m, d)
    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_flex(mjm, mjd)

    f_elemadr = int(mjm.flex_elemdataadr[0])
    f_elemnum = int(mjm.flex_elemnum[0])
    flex_elem = mjm.flex_elem[f_elemadr : f_elemadr + 3 * f_elemnum].reshape(-1, 3)
    spheres = (np.array([-0.035, -0.02, 0.02]), np.array([0.035, 0.02, 0.02]))

    xv = d.flexvert_xpos.numpy()[0]
    for p in spheres:
      best_dist = 1e30
      best_cp = np.zeros(3)
      for tri in flex_elem:
        dd, cp = _pt_tri_closest(p, xv[tri[0]], xv[tri[1]], xv[tri[2]])
        if dd < best_dist:
          best_dist = dd
          best_cp = cp
      self.assertGreater(best_cp[2], p[2])
      self.assertGreater(best_dist, 0.008)
    np.testing.assert_allclose(xv, mjd.flexvert_xpos, atol=2e-3)
    np.testing.assert_array_equal(d.overflow.numpy(), 0)
    self.assertEqual(m.ipc_max_ngv, 10)

  @parameterized.parameters(1, 2)
  def test_ipc_multi_cloth_stacking(self, nworld):
    """Verifies that multiple flex cloths falling on each other stack without interpenetrating."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth1" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.02">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="cloth2" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.05">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.005
      d.qpos.assign(qpos)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      wp.capture_launch(capture.graph)

    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      verts = fv_np[w]
      v1 = verts[:4]
      v2 = verts[4:]
      self.assertGreaterEqual(float(np.min(v1[:, 2])), 0.0)
      self.assertGreater(float(np.min(v2[:, 2] - v1[:, 2])), 0.0)
    if nworld == 2:
      self.assertFalse(np.allclose(fv_np[0], fv_np[1]))

  @parameterized.parameters(1, 2)
  def test_ipc_pair_admit_enters_working_set(self, nworld):
    """Verifies that admitted pairs are linearized and residual-active pairs enter working set."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.005" integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="ball" size="0.1" pos="0 0 0.1"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.205">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2] += 0.001
      d.qpos.assign(qpos)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(5):
      wp.capture_launch(capture.graph)

    ws = ipc._get_ipc_workspace(m, d)
    ws.naset.fill_(-1)
    ws.aset_lam.fill_(wp.inf)
    mjw.forward(m, d)
    ipc.ipc(m, d, ws=ws)
    naset_np = ws.naset.numpy()
    aset_cnt_np = ws.aset_cnt.numpy()
    aset_lam_np = ws.aset_lam.numpy()
    for w in range(nworld):
      naset_w = int(naset_np[w])
      aset_cnt = aset_cnt_np[w, :naset_w]
      aset_lam = aset_lam_np[w, :naset_w]
      self.assertGreater(naset_w, 0)
      self.assertGreater(int(np.sum(aset_cnt < 0)), 0)
      self.assertGreater(float(np.max(aset_lam)), 0.0)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @absltest.skipIf(
    not (wp.get_device().is_cuda and wp.is_conditional_graph_supported()),
    "Conditional CUDA graph capture requires CUDA >= 12.4",
  )
  @parameterized.parameters(1, 2)
  def test_ipc_graph_capture(self, nworld):
    """Verifies that IPC simulation captures into CUDA graph with graph_conditional."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="sheet" type="grid" count="4 4 1" spacing="0.03 0.03 1" radius="0.003" mass="0.04" pos="0 0 0.15">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.graph_conditional": True},
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.01
      d.qpos.assign(qpos)

    mjw.step(m, d)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(10):
      wp.capture_launch(capture.graph)
    wp.synchronize()

    time_np = d.time.numpy()
    for w in range(nworld):
      self.assertGreater(float(time_np[w]), 0.02)
    if nworld == 2:
      self.assertFalse(np.allclose(d.qpos.numpy()[0], d.qpos.numpy()[1]))

  @absltest.skipIf(
    not (wp.get_device().is_cuda and wp.is_conditional_graph_supported()),
    "Conditional CUDA graph capture requires CUDA >= 12.4",
  )
  @parameterized.parameters(1, 2)
  def test_ipc_graph_conditional_parity(self, nworld):
    """Verifies numerical parity between eager execution and captured graph execution."""
    _, _, m_eager, d_eager = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="sheet" type="grid" count="4 4 1" spacing="0.03 0.03 1" radius="0.003" mass="0.04" pos="0 0 0.15">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.graph_conditional": False},
    )
    _, _, m_graph, d_graph = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="sheet" type="grid" count="4 4 1" spacing="0.03 0.03 1" radius="0.003" mass="0.04" pos="0 0 0.15">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      overrides={"opt.graph_conditional": True},
    )

    if nworld == 2:
      qpos = d_eager.qpos.numpy()
      qpos[1] += 0.01
      d_eager.qpos.assign(qpos)
      d_graph.qpos.assign(qpos)

    mjw.step(m_eager, d_eager)
    mjw.step(m_graph, d_graph)

    with wp.ScopedCapture() as capture:
      mjw.step(m_graph, d_graph)

    for _ in range(10):
      mjw.step(m_eager, d_eager)
      wp.capture_launch(capture.graph)
    wp.synchronize()

    np.testing.assert_allclose(d_graph.qpos.numpy(), d_eager.qpos.numpy(), atol=1e-5)
    np.testing.assert_allclose(d_graph.qvel.numpy(), d_eager.qvel.numpy(), atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(d_graph.qpos.numpy()[0], d_graph.qpos.numpy()[1]))

  @parameterized.product(
    nworld=(1, 2),
    geom=(("capsule", "0.04 0.02"), ("box", "0.1 0.1 0.04")),
  )
  def test_static_geom_primitives_parity(self, nworld, geom):
    """Verifies flex cloth colliding with static capsule and box geoms matches MuJoCo C."""
    gtype, gsize = geom
    m_c, d_c, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.004" integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="obs" type="{gtype}" size="{gsize}" pos="0 0 0.05"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.115">
            <edge equality="true"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.002
      d.qpos.assign(qpos)

    d.qacc.fill_(wp.inf)
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      mujoco.mj_step(m_c, d_c)
      wp.capture_launch(capture.graph)

    self.assertFalse(np.isinf(d.qacc.numpy()).any())
    np.testing.assert_allclose(d.flexvert_xpos.numpy()[0], d_c.flexvert_xpos, atol=2e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(d.flexvert_xpos.numpy()[0], d.flexvert_xpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_unhulled_mesh_owned_by_ipc(self, nworld):
    """Verifies static mesh without convex hull (mesh_polynum == 0) is owned by IPC corners."""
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
          <geom name="mesh_obs" type="mesh" mesh="box"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.025">
            <edge equality="true"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    # Mark mesh as unhulled (mesh_polynum = 0)
    m.mesh_polynum.zero_()
    ws = ipc._get_ipc_workspace(m, d)
    ws.ncand.fill_(-1)
    ipc._ipc_init_topology(m, d, ws)
    cc.ipc_update_geom_features(m, d, ws)
    cc.ipc_discover_candidates(m, d, ws, d.flexvert_xpos, d.flexvert_xpos, d.flexvert_xpos, 1e30, 1e30)
    for w in range(nworld):
      self.assertGreater(int(ws.ncand.numpy()[w]), 0)

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.002
      d.qpos.assign(qpos)

    d.nacon.fill_(-1)
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    native_contacts = 0
    for _ in range(20):
      wp.capture_launch(capture.graph)
      native_contacts += int(d.nacon.numpy()[0])

    self.assertEqual(native_contacts, 0)
    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      self.assertGreater(float(np.min(fv_np[w, :, 2])), 0.01)
    if nworld == 2:
      self.assertFalse(np.allclose(fv_np[0], fv_np[1]))

  @parameterized.parameters(1, 2)
  def test_per_world_geom_variation(self, nworld):
    """Verifies per-world static geom positions in nworld=2 produce distinct resting heights."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.004" integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="box" type="box" size="0.2 0.2 0.05" pos="0 0 0.05"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.125">
            <edge equality="true"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      gxpos = d.geom_xpos.numpy()
      gxpos[1, 0, 2] = 0.07
      d.geom_xpos.assign(gxpos)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(20):
      wp.capture_launch(capture.graph)

    z0 = float(np.mean(d.flexvert_xpos.numpy()[0, :, 2]))
    self.assertGreater(z0, 0.095)
    if nworld == 2:
      z1 = float(np.mean(d.flexvert_xpos.numpy()[1, :, 2]))
      self.assertGreater(z1 - z0, 0.015)

  @parameterized.parameters(1, 2)
  def test_ipc_workspace_and_overflow(self, nworld):
    """Verifies IPC workspace container sizing and overflow flag reporting."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" jacobian="sparse">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.0005">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    d_sized = mjw.make_data(mjm, nworld=nworld, nconmax=16, nccdmax=8)
    ws_sized = ipc._get_ipc_workspace(m, d_sized)
    self.assertEqual(ws_sized.max_aset, 16)
    self.assertEqual(ws_sized.max_cand, 8)

    # Test BROADPHASE overflow when nccdmax=2 (< nconmax=3 < 4 vertex-plane candidates in world 0)
    d_bp = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=3, nccdmax=2)
    if nworld == 2:
      qpos = d_bp.qpos.numpy()
      qpos[1, 2::3] += 1.0
      d_bp.qpos.assign(qpos)
    mjw.step(m, d_bp)
    self.assertTrue(bool(int(d_bp.overflow.numpy()[0]) & int(OverflowType.BROADPHASE)))
    self.assertFalse(bool(int(d_bp.overflow.numpy()[0]) & int(OverflowType.NARROWPHASE)))
    if nworld == 2:
      self.assertEqual(int(d_bp.overflow.numpy()[1]), 0)

    # Test NARROWPHASE overflow when active set capacity max_aset is exceeded
    d_np = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=4)
    if nworld == 2:
      fv = d_np.flexvert_xpos.numpy()
      fv[1, :, 2] += 1.0
      d_np.flexvert_xpos.assign(fv)
    d_np.naconmax = 2 * nworld
    ws_np = ipc._get_ipc_workspace(m, d_np)
    self.assertEqual(ws_np.max_aset, 2)
    self.assertEqual(ws_np.max_cand, 4)
    d_np.overflow.zero_()
    cc.ipc_update_geom_features(m, d_np, ws_np)
    cc.ipc_discover_candidates(m, d_np, ws_np, d_np.flexvert_xpos, d_np.flexvert_xpos, d_np.flexvert_xpos, 1e30, 1e30)
    ipc._ipc_seed_active_set(m, d_np, ws_np)
    self.assertTrue(bool(int(d_np.overflow.numpy()[0]) & int(OverflowType.NARROWPHASE)))
    if nworld == 2:
      self.assertEqual(int(d_np.overflow.numpy()[1]), 0)

    # Test NEFC overflow when njmax=1 (< 4 active contact rows in world 0)
    d_nefc = mjw.put_data(mjm, mjd, nworld=nworld, njmax=1)
    if nworld == 2:
      qpos = d_nefc.qpos.numpy()
      qpos[1, 2::3] += 1.0
      d_nefc.qpos.assign(qpos)
    mjw.step(m, d_nefc)
    self.assertTrue(bool(int(d_nefc.overflow.numpy()[0]) & int(OverflowType.NEFC)))
    if nworld == 2:
      self.assertEqual(int(d_nefc.overflow.numpy()[1]), 0)

    # Test NJMAX_NNZ overflow when njmax_nnz=2 (< 3 nonzeros per vertex-plane row in world 0)
    d_nnz = mjw.put_data(mjm, mjd, nworld=nworld, njmax=16, njmax_nnz=2)
    if nworld == 2:
      qpos = d_nnz.qpos.numpy()
      qpos[1, 2::3] += 1.0
      d_nnz.qpos.assign(qpos)
    mjw.step(m, d_nnz)
    self.assertTrue(bool(int(d_nnz.overflow.numpy()[0]) & int(OverflowType.NJMAX_NNZ)))
    if nworld == 2:
      self.assertEqual(int(d_nnz.overflow.numpy()[1]), 0)

  def test_ipc_sort_aset_canonical_order(self):
    """Tests active-set canonical radix sort and role-aware deduplication per world."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 0.05" pos="0 0 0.1" radius="0.002">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
    )
    ws = ipc._get_ipc_workspace(m, d)
    cap = ws.max_aset
    typ = np.zeros((2, cap), dtype=np.int32)
    geom = np.full((2, cap), -1, dtype=np.int32)
    idx = np.zeros((2, cap, 4), dtype=np.int32)
    lam = np.zeros((2, cap), dtype=np.float32)

    # World 0: role-aware duplicates (triangle winding permutations, edge endpoint/pair swaps)
    # and distinct roles that share the same vertex multiset ({0, 1, 2, 3}).
    entries_w0 = [
      (int(cc.FlexPairType.FLEX_VERT_TRI), -1, (0, 3, 1, 2), 0.25),
      (int(cc.FlexPairType.FLEX_VERT_TRI), -1, (0, 1, 2, 3), 0.50),  # duplicate of slot 0
      (int(cc.FlexPairType.FLEX_VERT_TRI), -1, (1, 0, 2, 3), 0.75),  # distinct role (v=1 vs v=0)
      (int(cc.FlexPairType.FLEX_EDGE_EDGE), -1, (4, 2, 7, 5), 0.10),
      (int(cc.FlexPairType.FLEX_EDGE_EDGE), -1, (5, 7, 2, 4), 0.20),  # duplicate of slot 3
      (int(cc.FlexPairType.GEOM_EDGE_EDGE), 0, (1, 6, 3, 0), 0.40),
      (int(cc.FlexPairType.GEOM_EDGE_EDGE), 0, (1, 3, 6, 0), 0.60),  # duplicate of slot 5
      (int(cc.FlexPairType.GEOM_EDGE_EDGE), 0, (2, 3, 6, 0), 0.80),  # distinct geom edge
      (int(cc.FlexPairType.FLEX_VERT_GEOM), 0, (2, 0, 0, 0), 0.90),
    ]
    entries_w1 = [
      (int(cc.FlexPairType.GEOM_CORNER_TRI), 0, (1, 5, 3, 4), 0.30),
      (int(cc.FlexPairType.GEOM_CORNER_TRI), 0, (1, 3, 4, 5), 0.35),  # duplicate of slot 0
      (int(cc.FlexPairType.FLEX_VERT_GEOM), 0, (0, 0, 0, 0), 0.15),
    ]
    nret = np.array([len(entries_w0), len(entries_w1)], dtype=np.int32)
    for w, entries in enumerate((entries_w0, entries_w1)):
      for s, (pt, gm, ix, lm) in enumerate(entries):
        typ[w, s] = pt
        geom[w, s] = gm
        idx[w, s] = ix
        lam[w, s] = lm

    ws.nret.assign(nret)
    ws.ret_type.assign(typ)
    ws.ret_geom.assign(geom)
    ws.ret_idx.assign(idx)
    ws.ret_lam.assign(lam)
    ws.world_done.zero_()
    ws.aset_lam.fill_(wp.inf)
    ipc._ipc_sort_aset(m, d, ws)

    naset_np = ws.naset.numpy()
    aset_type_np = ws.aset_type.numpy()
    aset_geom_np = ws.aset_geom.numpy()
    aset_idx_np = ws.aset_idx.numpy()
    aset_lam_np = ws.aset_lam.numpy()
    np.testing.assert_array_equal(naset_np, [6, 2])

    for w, entries in enumerate((entries_w0, entries_w1)):
      keyed = sorted(
        ((pt, gm, _canon_idx_ref(pt, ix), s, ix, lm) for s, (pt, gm, ix, lm) in enumerate(entries)),
        key=lambda r: (r[0], r[1], r[2], r[3]),
      )
      dedup = []
      seen = set()
      for pt, gm, cix, _, ix, lm in keyed:
        if (pt, gm, cix) not in seen:
          seen.add((pt, gm, cix))
          dedup.append((pt, gm, ix, lm))
      self.assertEqual(int(naset_np[w]), len(dedup))
      np.testing.assert_array_equal(aset_type_np[w, : len(dedup)], [r[0] for r in dedup])
      np.testing.assert_array_equal(aset_geom_np[w, : len(dedup)], [r[1] for r in dedup])
      # Raw orientation (ret_idx) of the first occurrence is preserved for distance evaluation.
      np.testing.assert_array_equal(aset_idx_np[w, : len(dedup)], [r[2] for r in dedup])
      np.testing.assert_allclose(aset_lam_np[w, : len(dedup)], [r[3] for r in dedup])

  def test_ipc_init_ws_sparse_nnz_offset(self):
    """Verifies IPC rows are appended after the largest native sparse row end."""
    rowadr = wp.array([[6, 0, 3], [0, 3, 6]], dtype=int)
    rownnz = wp.array([[3, 3, 3], [3, 3, 2]], dtype=int)
    saved_nefc = wp.array([3, 3], dtype=int)
    world_done = wp.zeros(2, dtype=int)
    qacc_warmstart = wp.zeros((2, 1), dtype=float)
    ws_entry = wp.empty((2, 1), dtype=float)
    ws_done = wp.full(2, -1, dtype=int)
    active_count = wp.full(2, -1, dtype=int)
    active_nnz = wp.full(2, -1, dtype=int)
    ws_cond = wp.full(1, -1, dtype=int)
    ws_iter = wp.full(1, -1, dtype=int)
    wp.launch(
      ipc._ipc_init_ws_kernel,
      dim=(2, 1),
      inputs=[True, qacc_warmstart, rownnz, rowadr, saved_nefc, world_done],
      outputs=[ws_entry, ws_done, active_count, active_nnz, ws_cond, ws_iter],
    )
    np.testing.assert_array_equal(active_nnz.numpy(), [9, 8])

  def test_ipc_working_set_rounds_overflow(self):
    """Verifies the working set round cap with pending additions sets OverflowType.ITERATIONS."""
    ws_nadd = wp.array([3, 0], dtype=int)
    overflow = wp.zeros(2, dtype=int)
    ws_done = wp.zeros(2, dtype=int)
    ws_iter = wp.array([ipc.IPC_WS_ROUNDS - 1], dtype=int)
    ws_cond = wp.full(1, -1, dtype=int)
    wp.launch(
      ipc._ipc_update_and_check_ws_done_kernel(0),
      dim=2,
      inputs=[ws_nadd],
      outputs=[overflow, ws_done, ws_iter, ws_cond],
    )
    np.testing.assert_array_equal(overflow.numpy(), [int(OverflowType.ITERATIONS), 0])
    np.testing.assert_array_equal(ws_done.numpy(), [0, 1])
    self.assertEqual(int(ws_iter.numpy()[0]), ipc.IPC_WS_ROUNDS)
    self.assertEqual(int(ws_cond.numpy()[0]), 0)

  @parameterized.parameters(1, 2)
  def test_ipc_pin_chain_csr_and_overflow(self, nworld):
    """Verifies CSR pinned vertex slide chains and their OverflowType.BROADPHASE capacity."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" gravity="0 0 0">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <body name="carrier" pos="0 0 0.5">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <geom size="0.01" mass="0.1" contype="0" conaffinity="0"/>
            <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.03 0.03 1" radius="0.004" mass="0.05" pos="0.06 0 0">
              <pin id="0 1 2 3"/>
              <contact selfcollide="none"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    ws = ipc._get_ipc_workspace(m, d)
    self.assertEqual(int(ws.npin_dofs.numpy()[0]), 12)
    np.testing.assert_array_equal(ws.pin_num_chain.numpy(), [3, 3, 3, 3])
    adr = ws.pin_chain_adr.numpy()
    dof = ws.pin_chain_dof.numpy()
    for v in range(4):
      self.assertEqual(sorted(dof[adr[v] : adr[v] + 3]), [0, 1, 2])
    self.assertEqual(sorted(adr), [0, 3, 6, 9])

    ws.pin_chain_dof = wp.empty(5, dtype=int, device=d.qpos.device)
    d.overflow.zero_()
    ipc._ipc_init_topology(m, d, ws)
    overflow_np = d.overflow.numpy()
    for w in range(nworld):
      self.assertTrue(int(overflow_np[w]) & int(OverflowType.BROADPHASE))
    self.assertEqual(int((ws.pin_has_chain.numpy()).sum()), 1)

  @parameterized.parameters(1, 2)
  def test_ipc_linesearch_final_trial_accept(self, nworld):
    """Verifies exhausted IPC line search unconditionally accepts 1/256 step."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" gravity="0 0 -100" integrator="discrete" solver="CG" iterations="0">
          <flag warmstart="disable" ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.0008">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2::3] = 1.0
      d.qpos.assign(qpos)

    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.fwd_actuation(m, d)
    mjw.fwd_acceleration(m, d)

    ws = ipc._get_ipc_workspace(m, d)
    ws.last_ls_alpha.fill_(wp.inf)
    d.overflow.zero_()
    ipc.ipc(m, d, ws)

    np.testing.assert_allclose(ws.last_ls_alpha.numpy()[0], 1.0 / 256.0, atol=1e-7)
    self.assertTrue(int(d.overflow.numpy()[0]) & int(OverflowType.LS_ITERATIONS))
    if nworld == 2:
      np.testing.assert_allclose(ws.last_ls_alpha.numpy()[1], 1.0, atol=1e-7)
      self.assertFalse(int(d.overflow.numpy()[1]) & int(OverflowType.LS_ITERATIONS))

  @parameterized.parameters(1, 2)
  def test_ipc_incomplete_step_overflow(self, nworld):
    """Verifies incomplete IPC outer loop sets OverflowType.ITERATIONS."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" gravity="0 0 0" integrator="discrete" solver="CG" iterations="0">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="1 1 0.1"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.005" mass="0.05" pos="0 0 0.0031">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qvel = d.qvel.numpy()
    qvel[0, 2::3] = -1000.0
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2::3] = 1.0
      d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.overflow.zero_()

    mjw.step(m, d)

    self.assertTrue(bool(int(d.overflow.numpy()[0]) & int(OverflowType.ITERATIONS)))
    if nworld == 2:
      self.assertEqual(int(d.overflow.numpy()[1]), 0)

  @parameterized.product(
    jacobian=("sparse", "dense"),
    nworld=(1, 2),
  )
  def test_newton_solver_parity_and_jtdaj_restore(self, jacobian, nworld):
    """Verifies Newton solver under IPC matches MuJoCo C and restores native jtdaj_nblock."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.004" integrator="discrete" solver="Newton" jacobian="{jacobian}">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="box" type="box" size="0.15 0.15 0.04" pos="0 0 0.04"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.04 0.04 1" radius="0.004" mass="0.05" pos="0 0 0.085">
            <edge equality="true"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1] += 0.002
      d.qpos.assign(qpos)

    mjw.forward(m, d)
    native_nblock = d.efc.jtdaj_nblock.numpy().copy()
    if m.is_sparse:
      self.assertTrue(np.all(native_nblock > 0))

    d.overflow.zero_()
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(10):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    np.testing.assert_array_equal(d.overflow.numpy(), 0)
    if m.is_sparse:
      np.testing.assert_array_equal(d.efc.jtdaj_nblock.numpy(), native_nblock)
    np.testing.assert_allclose(d.flexvert_xpos.numpy()[0], mjd.flexvert_xpos, atol=2e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(d.flexvert_xpos.numpy()[0], d.flexvert_xpos.numpy()[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(
    solver_name=("CG", "Newton"),
    nworld=(1, 2),
  )
  def test_ipc_friction_sliding_cloth_parity(self, solver_name, nworld):
    """Verifies lagged Coulomb friction on a sliding 2D cloth matches MuJoCo C."""
    xml_template = """
      <mujoco>
        <option timestep="0.004" gravity="4 0 -9.81" integrator="discrete" solver="{solver}" iterations="400">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" condim="{condim}" friction="0.8 0.005 0.0001"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.004" mass="0.09" pos="0 0 0.0045">
            <contact selfcollide="none" condim="{condim}" friction="0.8 0.005 0.0001"/>
            <elasticity young="1e3" poisson="0.3" thickness="1e-3" elastic2d="both"/>
          </flexcomp>
        </worldbody>
      </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml_template.format(solver=solver_name, condim=3), nworld=nworld)
    _, _, m_nf, d_nf = test_data.fixture(xml=xml_template.format(solver=solver_name, condim=1), nworld=nworld)
    if nworld == 2:
      qvel = d.qvel.numpy()
      qvel[1, 0::3] = 0.5
      d.qvel.assign(qvel)
      d_nf.qvel.assign(qvel)

    # Verify step-start capture and multi-step execution with active friction
    d.overflow.zero_()
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(25):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)
      mjw.step(m_nf, d_nf)

    np.testing.assert_array_equal(d.overflow.numpy(), 0)
    np.testing.assert_allclose(d.flexvert_xpos.numpy()[0], mjd.flexvert_xpos, atol=2e-3)
    np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, atol=5e-2)
    np.testing.assert_allclose(d.flexvert_lambda.numpy()[0], mjd.flexvert_lambda, rtol=5e-2, atol=1e-2)
    np.testing.assert_allclose(d.qfrc_constraint.numpy()[0], mjd.qfrc_constraint, rtol=5e-2, atol=5e-2)
    # Verify efm_c and qacc_smooth are restored to pre-friction values
    np.testing.assert_allclose(d.qacc_smooth.numpy()[0], mjd.qacc_smooth, rtol=1e-3, atol=5e-3)
    # Friction must substantially resist tangential sliding compared to condim=1
    x_fric = float(d.flexvert_xpos.numpy()[0, :, 0].mean())
    x_nofric = float(d_nf.flexvert_xpos.numpy()[0, :, 0].mean())
    self.assertLess(x_fric, 0.5 * x_nofric)
    if nworld == 2:
      self.assertFalse(np.allclose(d.flexvert_xpos.numpy()[0], d.flexvert_xpos.numpy()[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_ipc_friction_flex_flex_and_seed_lambda_parity(self, nworld):
    """Verifies flex-flex and flex-geom friction and seed_lambda partitioning match MuJoCo C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.004" integrator="discrete" solver="CG" iterations="400">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" condim="3" friction="0.9 0.005 0.0001"/>
          <flexcomp name="lower" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.004" mass="0.09" pos="0 0 0.0045">
            <contact condim="3" friction="0.9 0.005 0.0001"/>
            <elasticity young="1e3" poisson="0.3" thickness="1e-3" elastic2d="both"/>
          </flexcomp>
          <flexcomp name="upper" type="grid" count="2 2 1" spacing="0.05 0.05 1" radius="0.004" mass="0.04" pos="0 0 0.0135">
            <contact condim="3" friction="0.9 0.005 0.0001"/>
            <elasticity young="1e3" poisson="0.3" thickness="1e-3" elastic2d="both"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    # Give upper cloth tangential velocity so two-sided flex-flex friction engages
    upper_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "upper")
    v0 = int(mjm.flex_vertadr[upper_id])
    vn = int(mjm.flex_vertnum[upper_id])
    qvel_w = d.qvel.numpy()
    for i in range(v0, v0 + vn):
      da = int(mjm.body_dofadr[mjm.flex_vertbodyid[i]])
      mjd.qvel[da] = 0.6
      qvel_w[0, da] = 0.6
      if nworld == 2:
        qvel_w[1, da] = -0.4
    d.qvel.assign(qvel_w)

    d.overflow.zero_()
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(12):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)

    np.testing.assert_array_equal(d.overflow.numpy(), 0)
    np.testing.assert_allclose(d.flexvert_xpos.numpy()[0], mjd.flexvert_xpos, atol=3e-3)
    np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, atol=5e-2)
    np.testing.assert_allclose(d.flexvert_lambda.numpy()[0], mjd.flexvert_lambda, rtol=1e-1, atol=2e-2)
    self.assertGreater(float(d.flexvert_lambda.numpy()[0].sum()), 0.0)
    if nworld == 2:
      self.assertFalse(np.allclose(d.flexvert_xpos.numpy()[0], d.flexvert_xpos.numpy()[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_ipc_friction_priority_mixing(self, nworld):
    """Verifies priority-based condim and friction mixing in IPC matches MuJoCo C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.004" gravity="4 0 -9.81" integrator="discrete" solver="CG" iterations="400">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" priority="2" condim="1" friction="0 0 0"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.004" mass="0.09" pos="0 0 0.0045">
            <contact selfcollide="none" priority="0" condim="3" friction="0.9 0.005 0.0001"/>
            <elasticity young="1e3" poisson="0.3" thickness="1e-3" elastic2d="both"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qvel = d.qvel.numpy()
      qvel[1, 0::3] = 0.3
      d.qvel.assign(qvel)
    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(10):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture.graph)
    # Higher-priority condim=1 floor overrides cloth condim=3, leaving contact frictionless
    np.testing.assert_allclose(d.flexvert_xpos.numpy()[0], mjd.flexvert_xpos, atol=2e-3)
    np.testing.assert_allclose(d.qvel.numpy()[0], mjd.qvel, atol=2e-2)
    if nworld == 2:
      self.assertFalse(np.allclose(d.flexvert_xpos.numpy()[0], d.flexvert_xpos.numpy()[1]))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_ipc_dynamic_toggle(self, nworld):
    """Verifies toggling EnableBit.IPC switches cleanly between IPC and standard flex contact."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.004" integrator="discrete" solver="CG" iterations="400">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1"/>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1" radius="0.004" mass="0.09" pos="0 0 0.0045">
            <contact selfcollide="none"/>
            <elasticity young="1e3" poisson="0.3" thickness="1e-3" elastic2d="both"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2::3] += 0.005
      d.qpos.assign(qpos)
    with wp.ScopedCapture() as capture_on:
      mjw.step(m, d)
    for _ in range(3):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture_on.graph)
    np.testing.assert_allclose(d.flexvert_xpos.numpy()[0], mjd.flexvert_xpos, atol=2e-3)

    # Toggle IPC off: standard flex contact takes over
    mjm.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_IPC)
    m.opt.enableflags &= ~int(mjw.EnableBit.IPC)
    with wp.ScopedCapture() as capture_off:
      mjw.step(m, d)
    for _ in range(3):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture_off.graph)
    np.testing.assert_allclose(d.flexvert_xpos.numpy()[0], mjd.flexvert_xpos, atol=2e-3)

    # Toggle IPC back on
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_IPC
    m.opt.enableflags |= mjw.EnableBit.IPC
    with wp.ScopedCapture() as capture_on2:
      mjw.step(m, d)
    for _ in range(3):
      mujoco.mj_step(mjm, mjd)
      wp.capture_launch(capture_on2.graph)
    np.testing.assert_allclose(d.flexvert_xpos.numpy()[0], mjd.flexvert_xpos, atol=3e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(d.flexvert_xpos.numpy()[0], d.flexvert_xpos.numpy()[1]))

  def test_ipc_working_set_rounds_while_cap(self):
    """Verifies dynamic while-loop working-set round cap exceeds static unroll cap."""
    ws_nadd = wp.array([2, 0], dtype=int)
    overflow = wp.zeros(2, dtype=int)
    ws_done = wp.zeros(2, dtype=int)
    ws_iter = wp.array([ipc.IPC_WS_ROUNDS - 1], dtype=int)
    ws_cond = wp.full(1, -1, dtype=int)
    wp.launch(
      ipc._ipc_update_and_check_ws_done_kernel(0, ipc.IPC_WS_ROUNDS_WHILE),
      dim=2,
      inputs=[ws_nadd],
      outputs=[overflow, ws_done, ws_iter, ws_cond],
    )
    np.testing.assert_array_equal(overflow.numpy(), [0, 0])
    self.assertEqual(int(ws_cond.numpy()[0]), 1)

    ws_iter.fill_(ipc.IPC_WS_ROUNDS_WHILE - 1)
    wp.launch(
      ipc._ipc_update_and_check_ws_done_kernel(0, ipc.IPC_WS_ROUNDS_WHILE),
      dim=2,
      inputs=[ws_nadd],
      outputs=[overflow, ws_done, ws_iter, ws_cond],
    )
    np.testing.assert_array_equal(overflow.numpy(), [int(OverflowType.ITERATIONS), 0])
    self.assertEqual(int(ws_cond.numpy()[0]), 0)

  @parameterized.parameters(1, 2)
  def test_ipc_unstable_predictor_aborts_before_broadphase(self, nworld):
    """Verifies bad predictors abort before broadphase and preserve BADQACC."""
    boxes = "\n".join(
      f'<geom name="obs_{i}" type="box" pos="0 0 {0.08 + 0.025 * i:.3f}" size="0.05 0.05 0.005"/>' for i in range(10)
    )
    xml = (
      """
      <mujoco>
        <option timestep="0.01" gravity="0 0 0" integrator="discrete" solver="CG">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <flexcomp name="sheet" type="grid" count="3 3 1" spacing="0.02 0.02 1"
                    pos="0 0 0.05" radius="0.001" mass="0.02">
            <elasticity young="1e5" poisson="0.2" damping="0"/>
            <contact selfcollide="none"/>
          </flexcomp>
      """
      + boxes
      + """
        </worldbody>
      </mujoco>
      """
    )
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)
    m.opt.warn_overflow = 0
    qpos0 = d.qpos.numpy().copy()
    qvel = d.qvel.numpy()
    qvel[0, 2::3] = 9.95e9
    d.qvel.assign(qvel)
    qfrc = d.qfrc_applied.numpy()
    qfrc[0, 2::3] = 1e8  # uniform force pushing wtil[0] > MJ_MAXVAL while qvel < MJ_MAXVAL
    d.qfrc_applied.assign(qfrc)
    lam = d.flexvert_lambda.numpy()
    lam[0, :] = 1.0
    d.flexvert_lambda.assign(lam)

    mjw.step(m, d)

    ov = d.overflow.numpy()
    self.assertTrue(bool(int(ov[0]) & int(OverflowType.BADQACC)))
    self.assertFalse(bool(int(ov[0]) & int(OverflowType.BROADPHASE)))
    self.assertFalse(bool(int(ov[0]) & int(OverflowType.ITERATIONS)))
    np.testing.assert_array_equal(d.qpos.numpy()[0], qpos0[0])
    np.testing.assert_array_equal(d.flexvert_lambda.numpy()[0], 0.0)
    if nworld == 2:
      self.assertEqual(int(ov[1]), 0)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.product(solver_name=("CG", "Newton"), nworld=(1, 2))
  def test_ipc_deferred_friction_smooth_matches_eager(self, solver_name, nworld):
    """Verifies deferred post-friction smooth solve matches eager under sliding and liftoff."""
    xml = f"""
      <mujoco>
        <option timestep="0.002" integrator="discrete" solver="{solver_name}" iterations="1000"
                tolerance="1e-6" gravity="5 0 -9.81">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="5 5 .1" friction="0.6" condim="3"/>
          <flexcomp name="cloth" type="grid" dim="2" count="3 3 1"
                    spacing=".04 .04 1" radius=".004" mass=".09" pos="0 0 .001">
            <elasticity young="1e4" damping="0.01" thickness="0.005"/>
            <contact selfcollide="none" friction="0.6" condim="3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
    """
    _, _, m_def, d_def = test_data.fixture(xml=xml, nworld=nworld, overrides={"opt.run_qacc_smooth": False})
    _, _, m_eag, d_eag = test_data.fixture(xml=xml, nworld=nworld, overrides={"opt.run_qacc_smooth": True})
    self.assertFalse(smooth.skip_qacc_smooth(m_def, d_def))
    self.assertTrue(smooth.skip_qacc_smooth(m_def, d_def, allow_ipc=True))
    self.assertFalse(smooth.skip_qacc_smooth(m_eag, d_eag, allow_ipc=True))

    if nworld == 2:
      # Keep world 1 in free fall (fric_world_skip=True, nefc=0) alongside sliding world 0.
      qpos = d_def.qpos.numpy()
      qpos[1, 2::3] += 1.0
      d_def.qpos.assign(qpos)
      d_eag.qpos.assign(qpos)

    with wp.ScopedCapture() as cap_def:
      mjw.step(m_def, d_def)
    with wp.ScopedCapture() as cap_eag:
      mjw.step(m_eag, d_eag)
    for _ in range(25):
      wp.capture_launch(cap_def.graph)
      wp.capture_launch(cap_eag.graph)

    np.testing.assert_array_equal(d_def.overflow.numpy(), 0)
    self.assertGreater(float(d_def.flexvert_lambda.numpy()[0].max()), 0.0)
    np.testing.assert_allclose(d_def.qpos.numpy(), d_eag.qpos.numpy(), atol=1e-4)
    np.testing.assert_allclose(d_def.qvel.numpy(), d_eag.qvel.numpy(), atol=2e-2)
    np.testing.assert_allclose(d_def.qacc_smooth.numpy(), d_eag.qacc_smooth.numpy(), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(d_def.efm_c.numpy(), 0.0, atol=1e-6)

    # Sudden upward liftoff while seeded flexvert_lambda > 0 exercises nefc == 0 with friction
    # inside the captured CUDA graph (the main reason for per-world qacc_smooth_valid).
    m_def.opt.gravity.fill_(wp.vec3(5.0, 0.0, 1e4))
    m_eag.opt.gravity.fill_(wp.vec3(5.0, 0.0, 1e4))
    wp.capture_launch(cap_def.graph)
    wp.capture_launch(cap_eag.graph)
    np.testing.assert_array_equal(d_def.overflow.numpy(), 0)
    self.assertEqual(int(d_def.nefc.numpy()[0]), 0)
    np.testing.assert_allclose(d_def.qpos.numpy(), d_eag.qpos.numpy(), atol=1e-4)
    np.testing.assert_allclose(d_def.qvel.numpy(), d_eag.qvel.numpy(), atol=5e-2)
    np.testing.assert_allclose(d_def.qacc_smooth.numpy(), d_eag.qacc_smooth.numpy(), rtol=1e-4, atol=1e-3)
    self.assertLess(float(d_def.qfrc_constraint.numpy()[0, 0::3].sum()), -0.01)

  # TODO(team): remove skipIf once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_per_flex_ipc_matches_global_and_c(self, nworld):
    """Verifies per-flex <contact ipc='true'/> matches global EnableBit.IPC and MuJoCo C."""
    xml_per_flex = """
    <mujoco>
      <option timestep="0.004" integrator="discrete" solver="CG" iterations="400"/>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.1"/>
        <geom name="pedestal" type="box" pos="0 0 0.005" size="0.03 0.03 0.005"/>
        <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.05 0.05 1"
                  radius="0.004" mass="0.09" pos="0 0 0.018">
          <contact ipc="true" selfcollide="none"/>
          <elasticity young="1e3" poisson="0.3" thickness="1e-3" elastic2d="both"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    xml_global = xml_per_flex.replace(
      '<option timestep="0.004" integrator="discrete" solver="CG" iterations="400"/>',
      '<option timestep="0.004" integrator="discrete" solver="CG" iterations="400"><flag ipc="enable"/></option>',
    ).replace('ipc="true" ', "")

    mjm, mjd, m, d = test_data.fixture(xml=xml_per_flex, nworld=nworld)
    _, _, m_glob, d_glob = test_data.fixture(xml=xml_global, nworld=nworld)
    self.assertTrue(m.has_flex_ipc)
    self.assertFalse(m.has_non_ipc_flex)
    self.assertTrue(ipc.is_ipc(m))
    self.assertTrue(ipc.ipc_skip_constraint(m))

    mjd_list = [mujoco.MjData(mjm) for _ in range(nworld)]
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2::3] += 0.006
      d.qpos.assign(qpos)
      d_glob.qpos.assign(qpos)
      mjd_list[1].qpos[2::3] += 0.006

    with wp.ScopedCapture() as cap_pf:
      mjw.step(m, d)
    with wp.ScopedCapture() as cap_gl:
      mjw.step(m_glob, d_glob)

    for _ in range(8):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjd_list[w])
      wp.capture_launch(cap_pf.graph)
      wp.capture_launch(cap_gl.graph)

    np.testing.assert_array_equal(d.overflow.numpy(), 0)
    flexvert_xpos = d.flexvert_xpos.numpy()
    qvel = d.qvel.numpy()
    np.testing.assert_allclose(d.qpos.numpy(), d_glob.qpos.numpy(), atol=1e-5)
    np.testing.assert_allclose(qvel, d_glob.qvel.numpy(), atol=1e-4)
    for w in range(nworld):
      np.testing.assert_allclose(flexvert_xpos[w], mjd_list[w].flexvert_xpos, atol=2e-3)
      np.testing.assert_allclose(qvel[w], mjd_list[w].qvel, atol=5e-2)
    if nworld == 2:
      self.assertFalse(np.allclose(flexvert_xpos[0], flexvert_xpos[1]))

  # TODO(team): remove skipIf once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(1, 2)
  def test_per_flex_ipc_mixed_2d_parity(self, nworld):
    """Verifies mixed ipc='true' and ipc='false' 2D flexes match MuJoCo C in one scene."""
    xml = """
    <mujoco>
      <option timestep="0.002" integrator="discrete" solver="Newton" iterations="100" tolerance="1e-6"/>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 0.1"/>
        <flexcomp name="cloth_ipc" type="grid" count="2 2 1" spacing="0.06 0.06 1"
                  radius="0.005" mass="0.04" pos="0 0 0.007">
          <contact ipc="true" selfcollide="none"/>
          <elasticity young="1e3" poisson="0.2" thickness="2e-3" elastic2d="both"/>
        </flexcomp>
        <flexcomp name="cloth_efc" type="grid" count="2 2 1" spacing="0.06 0.06 1"
                  radius="0.005" mass="0.04" pos="0.03 0 0.015">
          <contact ipc="false" selfcollide="none"/>
          <elasticity young="1e3" poisson="0.2" thickness="2e-3" elastic2d="both"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld)
    self.assertTrue(m.has_flex_ipc)
    self.assertTrue(m.has_non_ipc_flex)
    np.testing.assert_array_equal(m.flex_ipc.numpy(), [True, False])

    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2::3] += 0.004
      d.qpos.assign(qpos)

    # Check contact ownership after forward(): lower both flexes into floor penetration so
    # (cloth_ipc, floor) is within native plane distance and must be suppressed by
    # ipc_owns_flex_geom, while (cloth_efc, floor) and (cloth_ipc, cloth_efc) are emitted.
    qpos_chk = d.qpos.numpy()
    v1_q0 = int(mjm.body_dofadr[mjm.flex_vertbodyid[mjm.flex_vertadr[1]]])
    qpos_chk[:, 2:v1_q0:3] -= 0.004  # cloth_ipc z: 0.007 -> 0.003 (< radius 0.005)
    qpos_chk[:, v1_q0 + 2 :: 3] -= 0.011  # cloth_efc z: 0.015 -> 0.004 (< radius 0.005)
    d.qpos.assign(qpos_chk)
    d.nacon.fill_(-1)
    mjw.forward(m, d)
    nacon = int(d.nacon.numpy()[0])
    c_geom = d.contact.geom.numpy()[:nacon]
    c_flex = d.contact.flex.numpy()[:nacon]
    c_wid = d.contact.worldid.numpy()[:nacon]
    efc_floor = 0
    cross_flex = 0
    for ci in range(nacon):
      if c_wid[ci] != 0:
        continue
      self.assertFalse(c_geom[ci, 0] == 0 and c_flex[ci, 1] == 0)
      if c_geom[ci, 0] == 0 and c_flex[ci, 1] == 1:
        efc_floor += 1
      elif c_flex[ci, 0] >= 0 and c_flex[ci, 1] >= 0 and (c_flex[ci, 0] == 1 or c_flex[ci, 1] == 1):
        cross_flex += 1
    self.assertGreater(efc_floor, 0)
    self.assertGreater(cross_flex, 0)

    # Reset and run multi-step parity against MuJoCo C (world 0 and world 1).
    _, _, m, d = test_data.fixture(xml=xml, nworld=nworld)
    mjd_list = [mujoco.MjData(mjm) for _ in range(nworld)]
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2::3] += 0.004
      d.qpos.assign(qpos)
      mjd_list[1].qpos[2::3] += 0.004
    for _ in range(10):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjd_list[w])
      mjw.step(m, d)

    np.testing.assert_array_equal(d.overflow.numpy(), 0)
    efc_v0 = int(mjm.flex_vertadr[1])
    efc_v1 = efc_v0 + int(mjm.flex_vertnum[1])
    flexvert_xpos = d.flexvert_xpos.numpy()
    qvel = d.qvel.numpy()
    flexvert_conage = d.flexvert_conage.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(flexvert_xpos[w], mjd_list[w].flexvert_xpos, atol=2e-3)
      np.testing.assert_allclose(qvel[w], mjd_list[w].qvel, atol=5e-2)
      np.testing.assert_array_equal(flexvert_conage[w], mjd_list[w].flexvert_conage)
      np.testing.assert_array_equal(flexvert_conage[w, efc_v0:efc_v1], 0)
    if nworld == 2:
      self.assertFalse(np.allclose(flexvert_xpos[0], flexvert_xpos[1]))

    # Verify native flex BVH broadphase skips IPC-owned self (folded overlap) and IPC-IPC pairs
    # in mixed 2D scenes.
    if nworld == 1:
      xml_bvh = """
      <mujoco>
        <option timestep="0.002" integrator="discrete" solver="Newton"/>
        <worldbody>
          <flexcomp name="ipc_a" type="grid" count="3 3 1" spacing="0.05 0.05 1"
                    radius="0.005" mass="0.09" pos="0 0 0.2">
            <contact ipc="true" selfcollide="bvh"/>
          </flexcomp>
          <flexcomp name="ipc_b" type="grid" count="2 2 1" spacing="0.05 0.05 1"
                    radius="0.005" mass="0.04" pos="0.01 0.01 0.205">
            <contact ipc="true" selfcollide="bvh"/>
          </flexcomp>
          <flexcomp name="efc_far" type="grid" count="2 2 1" spacing="0.05 0.05 1"
                    radius="0.005" mass="0.04" pos="2 0 0.2">
            <contact ipc="false" selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
      mjm_bvh, _, m_bvh, d_bvh = test_data.fixture(xml=xml_bvh, nworld=1)
      # Fold column 2 of ipc_a back over column 0 so non-adjacent triangles overlap for is_self.
      qpos_bvh = d_bvh.qpos.numpy()
      for row in range(3):
        v_col0 = int(mjm_bvh.flex_vertadr[0]) + row * 3
        v_col2 = v_col0 + 2
        q0 = int(mjm_bvh.body_dofadr[mjm_bvh.flex_vertbodyid[v_col0]])
        q2 = int(mjm_bvh.body_dofadr[mjm_bvh.flex_vertbodyid[v_col2]])
        qpos_bvh[0, q2 : q2 + 3] = qpos_bvh[0, q0 : q0 + 3] + np.array([0.0, 0.0, 0.002], dtype=np.float32)
      d_bvh.qpos.assign(qpos_bvh)
      d_bvh.ncollision.fill_(-1)
      d_bvh.nacon.fill_(-1)
      mjw.kinematics(m_bvh, d_bvh)
      mjw.collision(m_bvh, d_bvh)
      self.assertEqual(int(d_bvh.ncollision.numpy()[0]), 0)
      self.assertEqual(int(d_bvh.nacon.numpy()[0]), 0)

  # TODO(team): remove skipIf once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  def test_per_flex_ipc_validation(self):
    """Verifies runtime option checks for flex_ipc (discrete, solver, sleep, inverse)."""
    xml = """
    <mujoco>
      <option timestep="0.004" integrator="discrete" solver="Newton"/>
      <worldbody>
        <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1"
                  radius="0.004" mass="0.04" pos="0 0 0.1">
          <contact ipc="true" selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    _, _, m, d = test_data.fixture(xml=xml)

    m.opt.integrator = mjw.IntegratorType.EULER
    with self.assertRaisesRegex(ValueError, "integrator='discrete'"):
      mjw.forward(m, d)
    m.opt.integrator = mjw.IntegratorType.DISCRETE

    m.opt.solver = int(mujoco.mjtSolver.mjSOL_PGS)
    with self.assertRaisesRegex(ValueError, "solver='Newton' or 'CG'"):
      mjw.forward(m, d)
    m.opt.solver = mjw.SolverType.NEWTON

    m.opt.enableflags |= int(mjw.EnableBit.SLEEP)
    with self.assertRaisesRegex(ValueError, "sleep"):
      mjw.forward(m, d)
    m.opt.enableflags &= ~int(mjw.EnableBit.SLEEP)

    m.opt.enableflags |= int(mjw.EnableBit.INVDISCRETE)
    with self.assertRaisesRegex(ValueError, "discrete inverse dynamics"):
      mjw.inverse(m, d)

  # TODO(team): remove skipIf once mujoco >= 4.2.0 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.0"), "Requires MuJoCo >= 4.2.0")
  @parameterized.product(
    solver_name=("CG", "Newton"),
    nworld=(1, 2),
  )
  def test_trilinear_3d_drop_and_friction_parity(self, solver_name, nworld):
    """Verifies free 3D trilinear IPC drop and sliding friction match MuJoCo C."""
    jacobian = "sparse" if solver_name == "CG" else "dense"
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="discrete" solver="{solver_name}" jacobian="{jacobian}"
                iterations="200" tolerance="1e-6" gravity="3 0 -9.81">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" friction="0.6"/>
          <geom name="step" type="box" pos="0.04 0 0.01" size="0.03 0.08 0.01" friction="0.6"/>
          <flexcomp name="cube" type="grid" dim="3" dof="trilinear"
                    count="3 3 3" spacing="0.03 0.03 0.03"
                    pos="0 0 0.055" radius="0.003" mass="0.08">
            <contact selfcollide="none" friction="0.6"/>
            <elasticity young="5e4" poisson="0.3" damping="0.005"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertTrue(m.has_ipc_eligible_flex)
    self.assertTrue(m.has_ipc_interp_flex)
    self.assertEqual(m.is_sparse, jacobian == "sparse")

    mjd_list = [mujoco.MjData(mjm) for _ in range(nworld)]
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 2::3] += 0.008
      d.qpos.assign(qpos)
      mjd_list[1].qpos[2::3] += 0.008

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)
    for _ in range(25):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjd_list[w])
      wp.capture_launch(capture.graph)

    np.testing.assert_array_equal(d.overflow.numpy(), 0)
    qpos_np = d.qpos.numpy()
    qvel_np = d.qvel.numpy()
    fv_np = d.flexvert_xpos.numpy()
    lam_np = d.flexvert_lambda.numpy()
    self.assertGreater(float(lam_np[0].max()), 0.0)
    for w in range(nworld):
      np.testing.assert_allclose(qpos_np[w], mjd_list[w].qpos, atol=2e-3)
      np.testing.assert_allclose(fv_np[w], mjd_list[w].flexvert_xpos, atol=2e-3)
      np.testing.assert_allclose(qvel_np[w], mjd_list[w].qvel, atol=5e-2)
    if nworld == 2:
      self.assertFalse(np.allclose(fv_np[0], fv_np[1]))

  # TODO(team): remove skipIf once mujoco >= 4.2.0 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.0"), "Requires MuJoCo >= 4.2.0")
  @parameterized.parameters(1, 2)
  def test_trilinear_2d_volumetric_parity(self, nworld):
    """Verifies 2D volumetric trilinear IPC flex matches MuJoCo C."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" tolerance="1e-6">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1" friction="0.5"/>
          <geom name="bump" pos="0 0 0.01" size="0.02" friction="0.5"/>
          <flexcomp name="shell" type="box" dim="2" dof="trilinear"
                    count="3 3 3" spacing="0.03 0.03 0.03"
                    pos="0 0 0.063" radius="0.003" mass="0.08">
            <contact selfcollide="none" friction="0.5"/>
            <elasticity young="5e4" poisson="0.3" damping="0.005"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertTrue(m.has_ipc_interp_flex)

    mjd_list = [mujoco.MjData(mjm) for _ in range(nworld)]
    if nworld == 2:
      qpos = d.qpos.numpy()
      qpos[1, 0::3] += 0.01
      d.qpos.assign(qpos)
      mjd_list[1].qpos[0::3] += 0.01

    for _ in range(20):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjd_list[w])
      mjw.step(m, d)

    np.testing.assert_array_equal(d.overflow.numpy(), 0)
    self.assertGreater(float(d.flexvert_lambda.numpy()[0].max()), 0.0)
    fv_np = d.flexvert_xpos.numpy()
    qvel_np = d.qvel.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(fv_np[w], mjd_list[w].flexvert_xpos, atol=2e-3)
      np.testing.assert_allclose(qvel_np[w], mjd_list[w].qvel, atol=5e-2)
    if nworld == 2:
      self.assertFalse(np.allclose(fv_np[0], fv_np[1]))

  # TODO(team): remove skipIf once mujoco >= 4.2.0 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.0"), "Requires MuJoCo >= 4.2.0")
  @parameterized.product(
    solver_name=("CG", "Newton"),
    nworld=(1, 2),
  )
  def test_trilinear_pinned_gripper_pinch_parity(self, solver_name, nworld):
    """Verifies pinned 3D trilinear pads pinching 2D IPC cloth alongside an efc cloth."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option cone="elliptic" impratio="10" integrator="discrete" solver="{solver_name}" iterations="200" tolerance="1e-6"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1"/>
          <geom name="ridge_ipc" type="box" size="0.005 0.06 0.020" pos="0 0.25 0.020" condim="1"/>
          <body name="gripper" pos="0 0 0.14">
            <joint name="lift" type="slide" range="-0.06 0.30" damping="15"/>
            <geom name="gantry" type="box" size="0.02 0.28 0.01" pos="0 0 0.02" mass="0.3"
                  contype="0" conaffinity="0"/>
            <body name="left_ipc" pos="-0.055 0.25 -0.105">
              <joint name="left_slide" type="slide" axis="1 0 0" range="0 0.05" damping="2"/>
              <geom size="0.008" mass="0.04" contype="0" conaffinity="0"/>
              <flexcomp name="pad_left_ipc" type="grid" dim="3" dof="trilinear"
                        count="2 3 2" spacing="0.016 0.030 0.016"
                        radius="0.002" mass="0.04">
                <contact ipc="true" selfcollide="none"/>
                <elasticity young="2e5" poisson="0.3" damping="0.005"/>
                <pin gridrange="0 0 0 0 1 1"/>
              </flexcomp>
            </body>
            <body name="right_ipc" pos="0.055 0.25 -0.105">
              <joint name="right_slide" type="slide" axis="-1 0 0" range="0 0.05" damping="2"/>
              <geom size="0.008" mass="0.04" contype="0" conaffinity="0"/>
              <flexcomp name="pad_right_ipc" type="grid" dim="3" dof="trilinear"
                        count="2 3 2" spacing="0.016 0.030 0.016"
                        radius="0.002" mass="0.04">
                <contact ipc="true" selfcollide="none"/>
                <elasticity young="2e5" poisson="0.3" damping="0.005"/>
                <pin gridrange="1 0 0 1 1 1"/>
              </flexcomp>
            </body>
          </body>
          <flexcomp name="cloth_ipc" type="grid" dim="2" count="5 5 1" spacing="0.03 0.03 0.03"
                    pos="0 0.25 0.048" radius="0.005" mass="0.06">
            <contact ipc="true" selfcollide="none"/>
            <elasticity young="3e3" poisson="0.2" thickness="1.5e-3" elastic2d="both" damping="0.01"/>
          </flexcomp>
          <flexcomp name="cloth_efc" type="grid" dim="2" count="3 3 1" spacing="0.03 0.03 0.03"
                    pos="0 -0.25 0.020" radius="0.005" mass="0.04">
            <contact selfcollide="none" friction="0.8"/>
            <elasticity young="3e3" poisson="0.2" thickness="1.5e-3" elastic2d="both" damping="0.01"/>
          </flexcomp>
        </worldbody>
        <equality>
          <joint joint1="right_slide" joint2="left_slide"/>
        </equality>
        <tendon>
          <fixed name="grasp">
            <joint joint="left_slide" coef="0.5"/>
            <joint joint="right_slide" coef="0.5"/>
          </fixed>
        </tendon>
        <actuator>
          <position name="lift" joint="lift" kp="800" dampratio="1" ctrlrange="-0.06 0.30"/>
          <position name="grasp" tendon="grasp" kp="400" dampratio="1" ctrlrange="0 0.10"
                    forcerange="-16 16"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertTrue(m.has_flex_ipc)
    self.assertTrue(m.has_ipc_interp_flex)
    self.assertTrue(m.has_flex_ipc_interp)
    self.assertTrue(m.has_non_ipc_flex)
    self.assertLessEqual(m.ipc_fric_max_dof, 27)

    mjd_list = [mujoco.MjData(mjm) for _ in range(nworld)]
    ctrl_np = np.zeros((nworld, mjm.nu), dtype=np.float32)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    pad_v1 = int(mjm.flex_vertadr[2])
    max_pad_lam = 0.0
    for step_i in range(30):
      # Phase 1: drape & close jaws; Phase 2: squeeze & lift.
      lift_u = 0.0 if step_i < 15 else 0.04
      grasp_u = 0.045 if step_i >= 5 else 0.02
      ctrl_np[0] = [lift_u, grasp_u]
      if nworld == 2:
        ctrl_np[1] = [lift_u, grasp_u * 0.5]
      d.ctrl.assign(ctrl_np)
      for w in range(nworld):
        mjd_list[w].ctrl[:] = ctrl_np[w]
        mujoco.mj_step(mjm, mjd_list[w])
      wp.capture_launch(capture.graph)
      max_pad_lam = max(max_pad_lam, float(d.flexvert_lambda.numpy()[0, :pad_v1].max()))

    np.testing.assert_array_equal(d.overflow.numpy(), 0)
    self.assertGreater(max_pad_lam, 0.0)
    fv_np = d.flexvert_xpos.numpy()
    qpos_np = d.qpos.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(qpos_np[w], mjd_list[w].qpos, atol=3e-3)
      np.testing.assert_allclose(fv_np[w], mjd_list[w].flexvert_xpos, atol=3e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(qpos_np[0], qpos_np[1]))

  # TODO(team): remove skipIf once mujoco >= 4.2.0 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.0"), "Requires MuJoCo >= 4.2.0")
  @parameterized.parameters(1, 2)
  def test_trilinear_selfcollide_parity(self, nworld):
    """Verifies 3D trilinear IPC self-collision cell filtering engages and matches MuJoCo C."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" tolerance="1e-6" gravity="0 0 0">
          <flag ipc="enable"/>
        </option>
        <worldbody>
          <flexcomp name="bar" type="grid" dim="3" dof="trilinear"
                    count="5 2 2" cellcount="3 1 1" spacing="0.025 0.025 0.025"
                    pos="0 0 0.06" radius="0.003" mass="0.08">
            <contact friction="0.4"/>
            <elasticity young="1e3" poisson="0.2" damping="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    mjd_list = [mujoco.MjData(mjm) for _ in range(nworld)]

    # Pre-fold outer lattice planes (cells 0 and 2) into a tight U-shape and drive them together
    # with zero gravity and no geoms so any flexvert_lambda > 0 must come from self-collision.
    qpos = d.qpos.numpy()
    qvel = d.qvel.numpy()
    nnode = int(mjm.flex_nodenum[0])
    na = int(mjm.flex_nodeadr[0])
    for ni in range(nnode):
      nb = int(mjm.flex_nodebodyid[na + ni])
      dof = int(mjm.body_dofadr[nb])
      x0 = float(mjm.flex_node0[na + ni, 0])
      if x0 < -0.03:
        qpos[:, dof] = 0.041
        qpos[:, dof + 2] = 0.035
        qvel[0, dof] = 1.2
        if nworld == 2:
          qvel[1, dof] = 1.8
      elif x0 > 0.03:
        qpos[:, dof] = -0.041
        qpos[:, dof + 2] = 0.035
        qvel[0, dof] = -1.2
        if nworld == 2:
          qvel[1, dof] = -1.8
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    for w in range(nworld):
      mjd_list[w].qpos[:] = qpos[w]
      mjd_list[w].qvel[:] = qvel[w]

    max_lam_mjw = 0.0
    max_lam_c = 0.0
    for _ in range(15):
      for w in range(nworld):
        mujoco.mj_step(mjm, mjd_list[w])
      mjw.step(m, d)
      max_lam_mjw = max(max_lam_mjw, float(d.flexvert_lambda.numpy()[0].max()))
      max_lam_c = max(max_lam_c, float(mjd_list[0].flexvert_lambda.max()))

    np.testing.assert_array_equal(d.overflow.numpy(), 0)
    self.assertGreater(max_lam_c, 0.0)
    self.assertGreater(max_lam_mjw, 0.0)
    fv_np = d.flexvert_xpos.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(fv_np[w], mjd_list[w].flexvert_xpos, atol=2e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(fv_np[0], fv_np[1]))

    # A trilinear flex with cellcount <= (2, 2, 2) skips self-collision entirely (matching C).
    if nworld == 1:
      mjm_2c, mjd_2c, m_2c, d_2c = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" tolerance="1e-6" gravity="0 0 0">
            <flag ipc="enable"/>
          </option>
          <worldbody>
            <flexcomp name="bar2" type="grid" dim="3" dof="trilinear"
                      count="4 2 2" cellcount="2 1 1" spacing="0.025 0.025 0.025"
                      pos="0 0 0.06" radius="0.003" mass="0.08">
              <contact friction="0.4"/>
              <elasticity young="1e3" poisson="0.2" damping="0.01"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
      )
      qpos_2c = d_2c.qpos.numpy()
      qvel_2c = d_2c.qvel.numpy()
      for ni in range(int(mjm_2c.flex_nodenum[0])):
        dof = int(mjm_2c.body_dofadr[mjm_2c.flex_nodebodyid[ni]])
        x0 = float(mjm_2c.flex_node0[ni, 0])
        if x0 < -0.02:
          qpos_2c[0, dof] = 0.03
          qvel_2c[0, dof] = 1.0
        elif x0 > 0.02:
          qpos_2c[0, dof] = -0.03
          qvel_2c[0, dof] = -1.0
      d_2c.qpos.assign(qpos_2c)
      d_2c.qvel.assign(qvel_2c)
      mjd_2c.qpos[:] = qpos_2c[0]
      mjd_2c.qvel[:] = qvel_2c[0]
      for _ in range(5):
        mujoco.mj_step(mjm_2c, mjd_2c)
        mjw.step(m_2c, d_2c)
      self.assertEqual(float(mjd_2c.flexvert_lambda.max()), 0.0)
      self.assertEqual(float(d_2c.flexvert_lambda.numpy()[0].max()), 0.0)

  # TODO(team): remove skipIf once mujoco >= 4.2.0 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.0"), "Requires MuJoCo >= 4.2.0")
  def test_mixed_direct_ipc_and_non_ipc_trilinear(self):
    """Verifies direct 2D IPC + non-IPC trilinear scene keeps trilinear IPC path disabled."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" tolerance="1e-6"/>
        <worldbody>
          <geom name="floor" type="plane" size="2 2 0.1"/>
          <flexcomp name="cloth" type="grid" dim="2" count="2 2 1" spacing="0.05 0.05 1"
                    pos="0 0 0.008" radius="0.004" mass="0.04">
            <contact ipc="true" selfcollide="none"/>
            <elasticity young="1e3" poisson="0.2" thickness="2e-3" elastic2d="both"/>
          </flexcomp>
          <flexcomp name="cube" type="grid" dim="3" dof="trilinear"
                    count="2 2 2" spacing="0.03 0.03 0.03"
                    pos="0.2 0 0.02" radius="0.003" mass="0.06">
            <contact selfcollide="none"/>
            <elasticity young="5e4" poisson="0.3" damping="0.005"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
    )
    self.assertTrue(m.has_flex_ipc)
    self.assertTrue(m.has_ipc_interp_flex)
    self.assertFalse(m.has_flex_ipc_interp)
    self.assertFalse(ipc._has_active_ipc_interp(m))
    ws = ipc._get_ipc_workspace(m, d)
    self.assertEqual(ws.nx.shape[1], 1)

    for _ in range(10):
      mujoco.mj_step(mjm, mjd)
      mjw.step(m, d)
    np.testing.assert_array_equal(d.overflow.numpy(), 0)
    np.testing.assert_allclose(d.flexvert_xpos.numpy()[0], mjd.flexvert_xpos, atol=2e-3)

  # TODO(team): remove skipIf once mujoco >= 4.2.0 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.0"), "Requires MuJoCo >= 4.2.0")
  def test_trilinear_ipc_hinge_pin_rejected(self):
    """Verifies 3D trilinear flex pinned to a hinge joint raises ValueError under IPC."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <body name="arm" pos="0 0 0.2">
            <joint name="hinge" axis="0 1 0"/>
            <geom size="0.01" mass="0.1" contype="0" conaffinity="0"/>
            <flexcomp name="pad" type="grid" dim="3" dof="trilinear"
                      count="2 2 2" spacing="0.02 0.02 0.02"
                      pos="0.05 0 0" radius="0.002" mass="0.05">
              <contact selfcollide="none"/>
              <elasticity young="1e4" poisson="0.3"/>
              <pin gridrange="0 0 0 0 1 1"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
    )
    # Reject at put_model when per-flex flex_ipc is set.
    mjm.flex_ipc[0] = 1
    with self.assertRaisesRegex(ValueError, "joint that is not a slide"):
      mjw.put_model(mjm)
    mjm.flex_ipc[0] = 0

    # Reject on runtime EnableBit.IPC toggle via both forward() and direct ipc().
    m.opt.enableflags |= int(mjw.EnableBit.IPC)
    with self.assertRaisesRegex(ValueError, "joint that is not a slide"):
      mjw.forward(m, d)
    with self.assertRaisesRegex(ValueError, "joint that is not a slide"):
      mjw.ipc(m, d)

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  @parameterized.parameters(1, 2)
  def test_ipc_actuator_efficiency(self, nworld):
    """IPC step with an asymmetric-efficiency joint matches C and leaves fields unshifted."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.004" integrator="discrete" iterations="200" tolerance="1e-12">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 0.1"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.05 0.05 1"
                    radius="0.004" mass="0.04" pos="0 0 0.008">
            <contact ipc="true" selfcollide="none"/>
          </flexcomp>
          <body pos="1 0 1">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint name="j0"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="j0" kp="20" kv="5" efficiency="0.7 0.5"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )
    m.opt.tolerance.fill_(1e-10)
    jdof = int(mjm.jnt_dofadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, "j0")])
    qvel_np = d.qvel.numpy().copy()
    ctrl_np = np.array([[1.0], [-1.0]], dtype=np.float32)[:nworld]
    qvel_np[0, jdof] = -1.5
    if nworld == 2:
      qvel_np[1, jdof] = -1.5
    d.qvel.assign(qvel_np)
    d.ctrl.assign(ctrl_np)
    for arr in (d.qacc, d.qfrc_smooth, d.qacc_smooth, d.qfrc_constraint, d.efc.aref, d.efc.force):
      arr.fill_(wp.inf)
    mjw.step(m, d)

    qacc = d.qacc.numpy()
    qfrc_smooth = d.qfrc_smooth.numpy()
    qacc_smooth = d.qacc_smooth.numpy()
    qfrc_con = d.qfrc_constraint.numpy()
    nefc = d.nefc.numpy()
    efc_aref = d.efc.aref.numpy()
    efc_force = d.efc.force.numpy()
    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qvel[jdof] = qvel_np[w, jdof]
      mjd.ctrl[:] = ctrl_np[w]
      mujoco.mj_step(mjm, mjd)
      np.testing.assert_allclose(qacc[w, jdof], mjd.qacc[jdof], rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qfrc_smooth[w, jdof], mjd.qfrc_smooth[jdof], rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qacc_smooth[w, jdof], mjd.qacc_smooth[jdof], rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qfrc_con[w, jdof], mjd.qfrc_constraint[jdof], rtol=1e-4, atol=1e-4)
      self.assertEqual(int(nefc[w]), mjd.nefc)
      np.testing.assert_allclose(efc_aref[w, : mjd.nefc], mjd.efc_aref[: mjd.nefc], rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(efc_force[w, : mjd.nefc], mjd.efc_force[: mjd.nefc], rtol=1e-4, atol=1e-4)
    if nworld == 2:
      self.assertFalse(np.allclose(qacc[0, jdof], qacc[1, jdof]))

  @parameterized.parameters(1, 2)
  def test_ipc_outer0_cand_reuse(self, nworld):
    """Verifies outer == 0 candidate reuse matches C across reuse, fallback, and mixed worlds."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="Newton" iterations="100" tolerance="1e-10">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 0.1"/>
          <flexcomp name="c0" type="grid" count="2 2 1" spacing="0.04 0.04 1"
                    radius="0.005" mass="0.04" pos="0 0 0.006">
            <contact ipc="true" selfcollide="auto"/>
          </flexcomp>
          <flexcomp name="c1" type="grid" count="2 2 1" spacing="0.04 0.04 1"
                    radius="0.005" mass="0.04" pos="0 0 0.015">
            <contact ipc="true" selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    # World 0 moves slowly (within 0.79*(r+pb) -> reuses Call 1 on outer == 0);
    # world 1 moves fast (exceeds margin -> falls back to full discovery on outer == 0).
    qvel_init = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qvel_init[0, 2::3] = -0.1
    if nworld == 2:
      qvel_init[1, 2::3] = -5.0
    d.qvel.assign(qvel_init)

    # Direct ipc() call to inspect per-world outer == 0 reuse state (including mixed-world reuse/fallback).
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.fwd_actuation(m, d)
    mjw.fwd_acceleration(m, d)
    ws = ipc._get_ipc_workspace(m, d)
    d.qacc.fill_(wp.inf)
    ipc.ipc(m, d, ws)
    qacc_direct = d.qacc.numpy().copy()
    cand0_valid = ws.cand0_valid.numpy().copy()
    reuse_cand0 = ws.reuse_cand0.numpy().copy()
    outer_iter = int(ws.outer_iter.numpy()[0])

    self.assertEqual(int(cand0_valid[0]), 1)
    if outer_iter == 1:
      self.assertEqual(int(reuse_cand0[0]), 1)
    if nworld == 2:
      self.assertEqual(int(cand0_valid[1]), 1)
      self.assertEqual(int(reuse_cand0[1]), 0)

    # Full eager mjw.step vs. C mujoco.mj_step parity.
    mjw.reset_data(m, d)
    d.qvel.assign(qvel_init)
    mjw.step(m, d)
    qpos_eager = d.qpos.numpy().copy()
    qvel_eager = d.qvel.numpy().copy()
    np.testing.assert_allclose(d.qacc.numpy(), qacc_direct, rtol=1e-5, atol=1e-5)

    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qvel[:] = qvel_init[w]
      mujoco.mj_step(mjm, mjd)
      np.testing.assert_allclose(qpos_eager[w], mjd.qpos, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qvel_eager[w], mjd.qvel, rtol=1e-4, atol=1e-4)

    if nworld == 2:
      self.assertFalse(np.allclose(qpos_eager[0], qpos_eager[1]))

    # Graph-captured mjw.step matches eager execution (exercises wp.capture_if inside capture_while on GPU).
    mjw.reset_data(m, d)
    d.qvel.assign(qvel_init)
    with wp.ScopedCapture() as cap:
      mjw.step(m, d)
    mjw.reset_data(m, d)
    d.qvel.assign(qvel_init)
    wp.capture_launch(cap.graph)
    wp.synchronize()
    np.testing.assert_allclose(d.qpos.numpy(), qpos_eager, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d.qvel.numpy(), qvel_eager, rtol=1e-5, atol=1e-5)

  @parameterized.parameters(1, 2)
  def test_ipc_outer0_cand_reuse_free_flight_and_overflow(self, nworld):
    """Verifies free-flight reuse (naset == 0), BROADPHASE overflow invalidation, and non-finite fallback."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="Newton" iterations="100" tolerance="1e-10">
          <flag warmstart="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 0.1"/>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing="0.04 0.04 1"
                    radius="0.005" mass="0.04" pos="0 0 0.5">
            <contact ipc="true" selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qvel_init = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qvel_init[0, 2::3] = -0.05
    if nworld == 2:
      qvel_init[1, 2::3] = -0.15
    d.qvel.assign(qvel_init)

    # Pre-set BROADPHASE overflow on world 0 only: world 0 must disable reuse, world 1 must reuse.
    ov_init = np.zeros(nworld, dtype=np.int32)
    ov_init[0] = int(OverflowType.BROADPHASE)
    d.overflow.assign(ov_init)

    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.fwd_actuation(m, d)
    mjw.fwd_acceleration(m, d)
    ws = ipc._get_ipc_workspace(m, d)
    d.qacc.fill_(wp.inf)
    ipc.ipc(m, d, ws)

    cand0_valid = ws.cand0_valid.numpy()
    reuse_cand0 = ws.reuse_cand0.numpy()
    naset = ws.naset.numpy()
    ncand = ws.ncand.numpy()
    qacc = d.qacc.numpy()

    self.assertEqual(int(cand0_valid[0]), 0)
    self.assertEqual(int(reuse_cand0[0]), 0)
    self.assertEqual(int(naset[0]), 0)
    self.assertEqual(int(ncand[0]), 0)
    if nworld == 2:
      self.assertEqual(int(cand0_valid[1]), 1)
      self.assertEqual(int(reuse_cand0[1]), 1)
      self.assertEqual(int(naset[1]), 0)
      self.assertEqual(int(ncand[1]), 0)

    for w in range(nworld):
      mjd = mujoco.MjData(mjm)
      mjd.qvel[:] = qvel_init[w]
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(qacc[w], mjd.qacc, rtol=1e-5, atol=1e-5)

    # Non-finite x must disable reuse cleanly via cand0_bad.
    ws.outer_iter.zero_()
    ws.world_done.zero_()
    ws.cand0_valid.fill_(1)
    ws.cand0_bad.zero_()
    ws.fsweep.zero_()
    x_bad = ws.xfree.numpy().copy()
    x_bad[0, 0, 0] = np.nan
    ws.x.assign(x_bad)
    cc.ipc_discover_or_reuse_cand0(m, d, ws, 3.0 * ipc.IPC_GHAT, 3.0 * ipc.IPC_GHAT, ipc.IPC_GHAT)
    self.assertEqual(int(ws.cand0_bad.numpy()[0]), 1)
    self.assertEqual(int(ws.reuse_cand0.numpy()[0]), 0)
    if nworld == 2:
      self.assertEqual(int(ws.cand0_bad.numpy()[1]), 0)
      self.assertEqual(int(ws.reuse_cand0.numpy()[1]), 1)


if __name__ == "__main__":
  absltest.main()
