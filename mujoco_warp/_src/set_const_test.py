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

"""Tests for set_const functions."""

import contextlib
import copy
from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjwarp
from mujoco_warp import test_data
from mujoco_warp._src.set_const import set_length_range


@wp.kernel
def _workspace_set_condition(control: wp.array[int], condition: wp.array[int]):
  condition[0] = control[0]


def _assert_eq(a, b, name):
  tol = 5e-4
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


_GROUPS = (
  ("fixed", mjwarp.SetConstGroup.FIXED),
  ("kin0", mjwarp.SetConstGroup.KIN0),
  ("inert0", mjwarp.SetConstGroup.INERT0),
)


def _is_batched_model_field(name: str) -> bool:
  ann = mjwarp.Model.__annotations__.get(name)
  return isinstance(ann, wp.array) and ann.shape[0] in ("*", "nworld")


def _setconst_output_fields(*groups: str, pure_only: bool = False) -> frozenset[str]:
  if not groups:
    groups = ("fixed", "kin0", "inert0")
  indices = [mujoco.MjModel._setconst_groups.index(g) for g in groups]
  return frozenset(
    name
    for name, access in mujoco.MjModel._setconst_fields.items()
    if name != "tree_sleep_policy"
    and any(access[i] == mujoco.mjSC_OUT if pure_only else (access[i] & mujoco.mjSC_OUT) for i in indices)
    and _is_batched_model_field(name)
  )


def _workspace_fixture(sparse=False):
  branches = '<body pos=".15 0 .2"><joint axis="0 1 0"/><geom size=".02" mass=".1" contype="0" conaffinity="0"/></body>' * (
    59 if sparse else 0
  )
  batch_sizes = {name: 2 for name in mujoco.MjModel._setconst_fields if _is_batched_model_field(name)}
  _, _, m, d = test_data.fixture(
    xml=f"""
    <mujoco>
      <worldbody>
        <geom type="plane" size="2 2 .1"/>
        <body name="mocap" mocap="true" pos=".2 0 .5"><site name="a"/></body>
        <body name="root" pos="0 0 .09">
          <freejoint/>
          <geom name="wrap" type="sphere" size=".1" mass="1"/>
          <site name="side" pos=".2 0 0"/>
          <camera pos=".1 .2 .3"/>
          <light pos=".1 .2 .4"/>
          <body name="tip" pos="0 0 .25">
            <joint name="hinge" axis="0 1 0"/>
            <geom size=".04" mass=".5"/>
            <site name="b" pos=".1 0 .1"/>
          </body>
          {branches}
        </body>
      </worldbody>
      <tendon>
        <spatial name="rope">
          <site site="a"/><geom geom="wrap" sidesite="side"/><site site="b"/>
        </spatial>
        <spatial armature=".01"><site site="a"/><site site="b"/></spatial>
      </tendon>
      <equality><connect body1="root" body2="tip" anchor="0 0 .2"/></equality>
      <actuator><motor joint="hinge"/><motor tendon="rope"/><adhesion body="root" ctrlrange="0 1"/></actuator>
    </mujoco>
    """,
    nworld=2,
    batch_sizes=batch_sizes,
  )
  return m, d


def _workspace_set_inputs(m, d, phase):
  qpos0 = m.qpos0.numpy().copy()
  qpos0[:, 0] = [0.02 * phase, -0.03 * phase]
  qpos0[:, 7:] = np.array([0.1 * phase, -0.15 * phase], dtype=np.float32)[:, None]
  m.qpos0.assign(qpos0)
  m.dof_armature.assign(np.full(m.dof_armature.shape, 0.05 * phase, dtype=np.float32))
  mass = m.body_mass.numpy().copy()
  mass[:, 1:] *= np.array([1.1, 1.2], dtype=np.float32)[:, None]
  m.body_mass.assign(mass)
  inertia = m.body_inertia.numpy().copy()
  inertia[:, 1:] *= np.array([1.05, 1.08], dtype=np.float32)[:, None, None]
  m.body_inertia.assign(inertia)
  tendon_armature = m.tendon_armature.numpy().copy()
  tendon_armature[:, 1] = [0.01 * phase, 0.02 * phase]
  m.tendon_armature.assign(tendon_armature)
  gear = m.actuator_gear.numpy().copy()
  gear[:, 0, 0] = [1.0 + 0.1 * phase, 1.0 + 0.2 * phase]
  m.actuator_gear.assign(gear)
  size = m.geom_size.numpy().copy()
  size[:, 1:] *= np.array([1.02, 1.03], dtype=np.float32)[:, None, None]
  m.geom_size.assign(size)
  qpos = qpos0.copy()
  qpos[:, 0] += 0.04
  qpos[:, 7:] += 0.07
  d.qpos.assign(qpos)
  mocap = d.mocap_pos.numpy().copy()
  mocap[:, 0, 1] = [0.1 * phase, -0.1 * phase]
  d.mocap_pos.assign(mocap)


def _workspace_outputs(m):
  return {name: getattr(m, name).numpy().copy() for name in _setconst_output_fields() | {"flg_gravcomp"}}


def _workspace_state(d):
  names = ("qpos", "mocap_pos", "mocap_quat", "nacon", "xpos", "xquat", "subtree_com", "ten_length")
  return {name: getattr(d, name).numpy().copy() for name in names}


class SetConstTest(parameterized.TestCase):
  def test_set_const_qpos0_modification(self):
    """Test set_const recomputes fields after qpos0 modification."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="link1">
          <joint name="j1" type="hinge" axis="0 0 1"/>
          <geom name="g1" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>
          <site name="s1" pos="0.1 0 0"/>
          <body name="link2" pos="0.5 0 0">
            <joint name="j2" type="hinge" axis="0 0 1"/>
            <geom name="g2" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>
            <site name="s2" pos="0.4 0 0"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial name="tendon1">
          <site site="s1"/>
          <site site="s2"/>
        </spatial>
      </tendon>
    </mujoco>
    """
    )

    mjm.qpos0[:] = [0.3, 0.5]
    m.qpos0.numpy()[0, :] = [0.3, 0.5]

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, "dof_invweight0")
    _assert_eq(m.tendon_invweight0.numpy()[0], mjm.tendon_invweight0, "tendon_invweight0")
    _assert_eq(m.tendon_length0.numpy()[0], mjm.tendon_length0, "tendon_length0")

  def test_set_const_spool(self):
    """Test set_const refreshes the winding constant of a spool after its anchor moves."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="drum">
          <joint axis="0 1 0"/>
          <geom name="drum" type="cylinder" size=".04 .03" zaxis="0 1 0"/>
          <site name="anchor" pos="0 0 .04"/>
        </body>
        <site name="load" pos=".3 0 -.2"/>
      </worldbody>
      <tendon>
        <spatial>
          <site site="anchor"/>
          <geom geom="drum" turns="3"/>
          <site site="load"/>
        </spatial>
      </tendon>
    </mujoco>
    """
    )

    # rotate the anchor about the axis of the drum
    angle = 0.4
    pos = [0.04 * np.sin(angle), 0, 0.04 * np.cos(angle)]
    anchor = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, "anchor")
    mjm.site_pos[anchor] = pos
    site_pos = m.site_pos.numpy()
    site_pos[0, anchor] = pos
    m.site_pos.assign(site_pos)
    wrap_prm = mjm.wrap_prm.copy()

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    self.assertNotAlmostEqual(mjm.wrap_prm[1], wrap_prm[1])
    _assert_eq(m.wrap_prm.numpy()[0], mjm.wrap_prm, "wrap_prm")
    _assert_eq(m.tendon_length0.numpy()[0], mjm.tendon_length0, "tendon_length0")

  @parameterized.product(nworld=(1, 2), idler=(False, True), mode=("normal", "workspace", "graph"))
  def test_set_const_spool_batched(self, nworld, idler, mode):
    """Test set_const sets the winding constant of a spool in each world, from its anchor.

    With an idler after the drum, the winding is measured to the center of the idler.
    """
    if mode == "graph" and (not wp.get_device().is_cuda or not wp.is_conditional_graph_supported()):
      self.skipTest("CUDA conditional graphs are unavailable")
    idler_geom = '<geom geom="idler" sidesite="side"/>' if idler else ""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <worldbody>
        <body name="drum">
          <joint axis="0 1 0"/>
          <geom name="drum" type="cylinder" size=".04 .03" zaxis="0 1 0"/>
          <site name="anchor" pos="0 0 .04"/>
        </body>
        <geom name="idler" type="cylinder" size=".02 .02" pos=".15 0 .08" zaxis="0 1 0"/>
        <site name="side" pos=".15 0 .11"/>
        <site name="load" pos=".3 0 -.2"/>
      </worldbody>
      <tendon>
        <spatial>
          <site site="anchor"/>
          <geom geom="drum" turns="3"/>
          {idler_geom}
          <site site="load"/>
        </spatial>
      </tendon>
    </mujoco>
    """,
      nworld=nworld,
      batch_sizes={"site_pos": nworld, "wrap_prm": nworld, "tendon_length0": nworld},
    )
    workspace = mjwarp.SetConstWorkspace(m, d) if mode != "normal" else None
    if mode == "graph":
      control = wp.zeros(1, dtype=int)
      condition = wp.zeros(1, dtype=int)
      mjwarp.set_const(m, d, workspace=workspace)
      wp.launch(_workspace_set_condition, dim=1, inputs=[control], outputs=[condition])
      with wp.ScopedCapture() as capture:
        wp.launch(_workspace_set_condition, dim=1, inputs=[control], outputs=[condition])
        wp.capture_if(condition, lambda: mjwarp.set_const(m, d, workspace=workspace))

    # Rotate the anchor about the drum by different angles, then reuse the same scratch.
    anchor = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, "anchor")
    mjms = [copy.copy(mjm) for _ in range(nworld)]
    for angles in ((0.4, -1.1), (-0.6, 0.9)):
      site_pos = m.site_pos.numpy()
      for w in range(nworld):
        site_pos[w, anchor] = [0.04 * np.sin(angles[w]), 0, 0.04 * np.cos(angles[w])]
      m.site_pos.assign(site_pos)
      wrap_before = m.wrap_prm.numpy().copy()
      mjwarp.set_const(m, d, groups=mjwarp.SetConstGroup.INERT0, workspace=workspace)
      np.testing.assert_array_equal(m.wrap_prm.numpy(), wrap_before)
      if mode == "graph":
        control.zero_()
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(m.wrap_prm.numpy(), wrap_before)
        control.fill_(1)
        wp.capture_launch(capture.graph)
      elif mode == "workspace":
        with (
          mock.patch.object(wp, "empty", side_effect=AssertionError("unexpected empty")),
          mock.patch.object(wp, "empty_like", side_effect=AssertionError("unexpected empty_like")),
          mock.patch.object(wp, "zeros", side_effect=AssertionError("unexpected zeros")),
          mock.patch.object(wp, "clone", side_effect=AssertionError("unexpected clone")),
        ):
          mjwarp.set_const(m, d, workspace=workspace)
      else:
        mjwarp.set_const(m, d)

      wrap_prm = m.wrap_prm.numpy()
      tendon_length0 = m.tendon_length0.numpy()
      for w, mjm_w in enumerate(mjms):
        mjm_w.site_pos[anchor] = site_pos[w, anchor]
        mujoco.mj_setConst(mjm_w, mjd)
        _assert_eq(wrap_prm[w], mjm_w.wrap_prm, f"wrap_prm_world_{w}")
        _assert_eq(tendon_length0[w], mjm_w.tendon_length0, f"tendon_length0_world_{w}")

      if nworld == 2:
        self.assertFalse(np.allclose(wrap_prm[0], wrap_prm[1]))

  def test_set_const_body_mass_modification(self):
    """Test set_const recomputes fields after body_mass modification."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="link1">
          <joint name="j1" type="hinge" axis="0 0 1"/>
          <geom name="g1" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>
          <body name="link2" pos="0.5 0 0">
            <joint name="j2" type="hinge" axis="0 0 1"/>
            <geom name="g2" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="motor1" joint="j1" gear="1"/>
        <motor name="motor2" joint="j2" gear="1"/>
      </actuator>
    </mujoco>
    """
    )

    new_mass = 3.0
    mjm.body_mass[1] = new_mass
    body_mass_np = m.body_mass.numpy()
    body_mass_np[0, 1] = new_mass
    wp.copy(m.body_mass, wp.array(body_mass_np, dtype=m.body_mass.dtype))

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, "dof_invweight0")
    _assert_eq(m.body_subtreemass.numpy()[0], mjm.body_subtreemass, "body_subtreemass")
    _assert_eq(m.actuator_acc0.numpy()[0], mjm.actuator_acc0, "actuator_acc0")
    _assert_eq(m.body_invweight0.numpy()[0, 1, 0], mjm.body_invweight0[1, 0], "body_invweight0")

  def test_set_const_unbatched_model_multi_world(self):
    """Test set_const with unbatched model and nworld > 1."""
    mjm, mjd, m, d = test_data.fixture("pendula.xml", nworld=4)

    new_mass = 3.0
    mjm.body_mass[1] = new_mass
    body_mass_np = m.body_mass.numpy()
    body_mass_np[0, 1] = new_mass
    wp.copy(m.body_mass, wp.array(body_mass_np, dtype=m.body_mass.dtype))

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    _assert_eq(m.body_subtreemass.numpy()[0], mjm.body_subtreemass, "body_subtreemass")
    _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, "dof_invweight0")

  def test_set_const_eq_data_connect(self):
    """Test set_const recomputes eq_data for connect constraints."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <option gravity="0 0 0">
        <flag contact="disable"/>
      </option>
      <worldbody>
        <body name="b1" pos="1 0 0">
          <joint type="slide" axis="1 0 0" ref="1"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
        <body name="b2" pos="2 0 0">
          <joint type="slide" axis="1 0 0" ref="4"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </worldbody>
      <equality>
        <connect body1="b1" body2="b2" anchor="0.5 0 0"/>
      </equality>
    </mujoco>
    """
    )

    # move the anchor on body1 and clear the derived second anchor
    new_data = mjm.eq_data[0].copy()
    new_data[0:3] = [0.4, 0.1, 0.0]
    new_data[3:6] = 0.0
    mjm.eq_data[0] = new_data
    eq_data = m.eq_data.numpy()
    eq_data[0, 0, : len(new_data)] = new_data
    wp.copy(m.eq_data, wp.array(eq_data, dtype=m.eq_data.dtype))

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    _assert_eq(m.eq_data.numpy()[0, :, : mjm.eq_data.shape[1]], mjm.eq_data, "eq_data")

  @parameterized.parameters(1, 2)
  def test_set_const_eq_data_weld(self, nworld):
    """Test set_const recomputes eq_data for marked weld constraints."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="b1" pos="0.1 0 0">
          <joint ref="0.3"/>
          <geom size="0.05"/>
        </body>
        <body name="b2" pos="0.4 0 0" euler="0 0 20">
          <joint axis="0 1 0" ref="-0.2"/>
          <geom size="0.05"/>
        </body>
        <body name="mocap" mocap="true" pos="0 0.5 0"/>
      </worldbody>
      <equality>
        <weld body1="b1" body2="b2" anchor="0.1 0.2 0.3"/>
        <weld body1="mocap" body2="b2"/>
      </equality>
    </mujoco>
    """,
      nworld=nworld,
      batch_sizes={"eq_data": nworld},
    )

    # displaced mocap pose in Data must not affect set_const weld pose, and is restored
    mjd.mocap_pos[0] = [5.0, 6.0, 7.0]
    mocap_pos = d.mocap_pos.numpy()
    mocap_pos[:, 0] = [5.0, 6.0, 7.0]
    d.mocap_pos.assign(mocap_pos)

    # case 1: marked weld (data[11] != 0): set_const recomputes relpose and anchor offset
    anchors = np.array([[0.15, 0.1, 0.25], [0.25, -0.05, 0.1]])[:nworld]
    eq_data = m.eq_data.numpy()
    for w in range(nworld):
      eq_data[w, 0, 0:3] = anchors[w]
      eq_data[w, 0, 3:10] = 0.0
      eq_data[w, 1, 3:10] = 0.0
    wp.copy(m.eq_data, wp.array(eq_data, dtype=m.eq_data.dtype))

    mjwarp.set_const(m, d)
    _assert_eq(d.mocap_pos.numpy()[:, 0], mocap_pos[:, 0], "mocap_pos_restored")

    eq_data_np = m.eq_data.numpy()
    for w in range(nworld):
      mjm.eq_data[0, 0:3] = anchors[w]
      mjm.eq_data[0, 3:10] = 0.0
      mjm.eq_data[1, 3:10] = 0.0
      mujoco.mj_setConst(mjm, mjd)
      _assert_eq(eq_data_np[w], mjm.eq_data, f"eq_data_world_{w}")
      self.assertTrue(np.any(eq_data_np[w, 0, 3:10] != 0.0))

    if nworld == 2:
      self.assertFalse(np.allclose(eq_data_np[0, 0, 3:6], eq_data_np[1, 0, 3:6]))

    # case 2: unmarked weld (data[11] == 0): set_const leaves relpose unchanged
    new_data = mjm.eq_data[0].copy()
    new_data[3:10] = [0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    new_data[11] = 0.0
    mjm.eq_data[0] = new_data
    eq_data[:, 0] = new_data
    wp.copy(m.eq_data, wp.array(eq_data, dtype=m.eq_data.dtype))

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    eq_data_np = m.eq_data.numpy()
    for w in range(nworld):
      _assert_eq(eq_data_np[w], mjm.eq_data, f"unmarked_eq_data_world_{w}")
      _assert_eq(eq_data_np[w, 0, 3:10], new_data[3:10], f"unmarked_relpose_world_{w}")

  def test_set_const_eq_data_slider_crank_tracking(self):
    """Test connect anchor recompute on a slider-crank with nonzero joint ref."""
    r, ell = 0.075, 0.096
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <option gravity="0 0 0" timestep="0.002">
        <flag contact="disable"/>
      </option>
      <worldbody>
        <body name="crank">
          <joint name="phi" type="hinge" axis="0 0 1" ref="0.35" springref="0.55" stiffness="0.02" damping="0.002"/>
          <geom type="capsule" fromto="0 0 0 0.075 0 0" size="0.008" mass="0.06"/>
          <body name="conrod" pos="0.075 0 0">
            <joint name="psi" type="hinge" axis="0 0 1" ref="-0.2" damping="0.0005"/>
            <geom type="capsule" fromto="0 0 0 -0.1 0 0" size="0.006" mass="0.05"/>
          </body>
        </body>
        <body name="slider" pos="0.005 0 0">
          <joint name="s" type="slide" axis="1 0 0" ref="0.01" springref="0.02" stiffness="0.5" damping="0.01"/>
          <geom type="box" size="0.01 0.008 0.008" mass="0.08"/>
        </body>
      </worldbody>
      <equality>
        <connect body1="conrod" body2="slider" anchor="-0.1 0 0"/>
      </equality>
      <actuator>
        <motor joint="phi" gear="1"/>
      </actuator>
    </mujoco>
    """
    )

    def slider_crank_s(phi):
      # closed-form slide position vs crank angle, s(0) = 0 at top dead center
      return r * np.cos(phi) - np.sqrt(ell**2 - (r * np.sin(phi)) ** 2) - (r - ell)

    # re-anchor the conrod pin (effective conrod length 0.100 -> 0.096) and clear
    # the derived anchor; per set_const docs the offsets are recomputed if not set
    new_data = mjm.eq_data[0].copy()
    new_data[0:3] = [-ell, 0.0, 0.0]
    new_data[3:6] = 0.0
    mjm.eq_data[0] = new_data
    eq_data = m.eq_data.numpy()
    eq_data[0, 0, : len(new_data)] = new_data
    wp.copy(m.eq_data, wp.array(eq_data, dtype=m.eq_data.dtype))

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    _assert_eq(m.eq_data.numpy()[0, :, : mjm.eq_data.shape[1]], mjm.eq_data, "eq_data")

    # roll out the warp path from qpos0 under a constant crank torque and check
    # the loop against the closed form (joint ref values offset qpos readings)
    qpos0 = mjm.qpos0.copy()
    ctrl = 0.03

    mjwarp.reset_data(m, d)
    d.ctrl.fill_(ctrl)
    with wp.ScopedCapture() as capture:
      mjwarp.step(m, d)
    err_wp = 0.0
    for _ in range(10):
      wp.capture_launch(capture.graph)
      qpos = d.qpos.numpy()[0]
      err_wp = max(err_wp, abs(qpos[2] - qpos0[2] - slider_crank_s(qpos[0] - qpos0[0])))

    self.assertLess(err_wp, 1.0e-3, f"warp path loop error {err_wp:.2e}")

  def test_set_const_freejoint(self):
    """Test set_const with freejoint (6 DOFs with special averaging)."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="floating" pos="0 0 1">
          <freejoint/>
          <geom name="box" type="box" size="0.1 0.2 0.3" mass="2.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    )

    new_mass = 5.0
    mjm.body_mass[1] = new_mass
    body_mass_np = m.body_mass.numpy()
    body_mass_np[0, 1] = new_mass
    wp.copy(m.body_mass, wp.array(body_mass_np, dtype=m.body_mass.dtype))

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, "dof_invweight0")
    _assert_eq(m.body_invweight0.numpy()[0, 1], mjm.body_invweight0[1], "body_invweight0")

  def test_set_const_full_freejoint_per_world_com(self):
    """A full free-joint factor handles diagonal and coupled worlds."""
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="floating" pos="0 0 1">
          <freejoint/>
          <inertial pos="0 0 0" quat="0 1 0 0" mass="1" diaginertia="0.1 0.2 0.3"/>
        </body>
      </worldbody>
    </mujoco>
    """,
      nworld=2,
    )

    self.assertEqual(mjm.nC, 21)
    self.assertLen(m.M_tiles, 1)
    self.assertEqual(m.M_tiles[0].size, 6)
    self.assertEqual(m.M_tiles[0].elemid.size, 0)

    body_ipos = np.tile(mjm.body_ipos, (2, 1, 1))
    body_ipos[1, 1] = (0.05, 0.0, -0.02)
    m.body_ipos = wp.array(body_ipos, dtype=wp.vec3)
    m.body_invweight0 = wp.array(np.tile(mjm.body_invweight0, (2, 1, 1)), dtype=wp.vec2)
    m.dof_invweight0 = wp.array(np.tile(mjm.dof_invweight0, (2, 1)), dtype=float)

    mjwarp.set_const(m, d, groups=mjwarp.SetConstGroup.KIN0 | mjwarp.SetConstGroup.INERT0)

    dense = np.zeros((2, m.nv, m.nv))
    for worldid in range(2):
      mujoco.mju_sym2dense(dense[worldid], d.M.numpy()[worldid], mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    np.testing.assert_allclose(dense[0], np.diag(np.diag(dense[0])), atol=1e-6)
    self.assertGreater(np.max(np.abs(dense[1] - np.diag(np.diag(dense[1])))), 1e-6)
    self.assertGreaterEqual(m.qLD_block_adr.numpy()[0], 0)

    rhs = wp.ones((2, m.nv), dtype=float)
    result = wp.zeros_like(rhs)
    mjwarp.solve_m(m, d, result, rhs)
    expected = np.stack([np.linalg.solve(dense[worldid], np.ones(m.nv)) for worldid in range(2)])
    np.testing.assert_allclose(result.numpy(), expected, atol=1e-5)

  def test_set_const_balljoint(self):
    """Test set_const with ball joint (3 DOFs with averaging)."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="arm">
          <joint name="ball" type="ball"/>
          <geom name="box" type="box" size="0.1 0.2 0.3" mass="2.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    )

    new_inertia = np.array([0.1, 0.2, 0.3])
    mjm.body_inertia[1] = new_inertia
    body_inertia_np = m.body_inertia.numpy()
    body_inertia_np[0, 1] = new_inertia
    wp.copy(m.body_inertia, wp.array(body_inertia_np, dtype=m.body_inertia.dtype))

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, "dof_invweight0")

  def test_set_const_static_body(self):
    """Test set_const with static body (welded to world)."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="static_body" pos="1 0 0">
          <geom name="static_geom" type="box" size="0.1 0.1 0.1" mass="1.0"/>
        </body>
        <body name="dynamic_body">
          <joint name="slide" type="slide" axis="1 0 0"/>
          <geom name="dynamic_geom" type="sphere" size="0.1" mass="2.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    )

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    _assert_eq(m.body_invweight0.numpy()[0, 1], [0.0, 0.0], "body_invweight0")
    self.assertGreater(m.body_invweight0.numpy()[0, 2, 0], 0.0)
    _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, "dof_invweight0")

    # nv == 0: body_invweight0, tendon_invweight0, and actuator_acc0 are zeroed
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <site name="s1" pos="0 0 0"/>
        <body name="static_body" pos="1 0 0">
          <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
          <site name="s2" pos="0.1 0 0"/>
        </body>
      </worldbody>
      <tendon>
        <spatial>
          <site site="s1"/>
          <site site="s2"/>
        </spatial>
      </tendon>
      <actuator>
        <adhesion body="static_body" ctrlrange="0 1"/>
      </actuator>
    </mujoco>
    """
    )
    for f in ("body_invweight0", "tendon_invweight0", "actuator_acc0"):
      getattr(m, f).fill_(wp.inf)
    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)
    for f in ("body_invweight0", "tendon_invweight0", "actuator_acc0"):
      _assert_eq(getattr(m, f).numpy()[0], getattr(mjm, f), f"{f}_nv0")

  @parameterized.parameters(1, 2)
  def test_set_const_body_invweight0_components(self, nworld):
    """Test a zero translational or rotational body inverse weight stays zero, as in mj_setConst."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="hinge">
          <joint type="hinge"/>
          <inertial pos="0 0 0" mass="2" diaginertia="1 2 3"/>
        </body>
        <body name="ball">
          <joint type="ball"/>
          <inertial pos="0 0 0" mass="2" diaginertia="1 2 3"/>
        </body>
        <body name="slide">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="2" diaginertia="1 2 3"/>
        </body>
        <body name="free">
          <freejoint/>
          <inertial pos="0 0 0" mass="2" diaginertia="1 2 3"/>
        </body>
      </worldbody>
    </mujoco>
    """,
      nworld=nworld,
      batch_sizes={
        "body_mass": nworld,
        "body_subtreemass": nworld,
        "body_inertia": nworld,
        "body_invweight0": nworld,
      },
    )
    # centered hinge and ball: no translational weight; three slides: no rotational weight
    expected = np.array([[0, 0], [0, 1 / 9], [0, 11 / 18], [1 / 2, 0], [1 / 2, 11 / 18]])
    np.testing.assert_allclose(mjm.body_invweight0, expected, rtol=1e-6, atol=0)

    scales = np.arange(1, nworld + 1, dtype=float)
    body_mass = scales[:, None] * mjm.body_mass[None, :]
    body_inertia = scales[:, None, None] * mjm.body_inertia[None, :, :]
    m.body_mass.assign(body_mass)
    m.body_inertia.assign(body_inertia)
    m.body_invweight0.fill_(wp.inf)
    mjwarp.set_const(m, d)

    body_invweight0 = m.body_invweight0.numpy()
    for w in range(nworld):
      mjm.body_mass[:] = body_mass[w]
      mjm.body_inertia[:] = body_inertia[w]
      mujoco.mj_setConst(mjm, mjd)
      _assert_eq(body_invweight0[w], mjm.body_invweight0, f"body_invweight0_world_{w}")
      np.testing.assert_array_equal(body_invweight0[w] == 0.0, expected == 0.0)
    if nworld == 2:
      self.assertFalse(np.allclose(body_invweight0[0], body_invweight0[1]))

  def test_set_const_preserves_qpos(self):
    """Test that qpos is restored after set_const."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="mass">
          <joint name="slide" type="slide" axis="1 0 0"/>
          <geom name="mass_geom" type="sphere" size="0.1" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    )

    # Set qpos to a specific value
    mjd.qpos[0] = 0.5
    mujoco.mj_forward(mjm, mjd)
    d.qpos.numpy()[0, 0] = 0.5

    qpos_before = d.qpos.numpy().copy()
    mjwarp.set_const(m, d)

    _assert_eq(d.qpos.numpy(), qpos_before, "qpos")

  def test_set_fixed_body_subtreemass(self):
    """Test body_subtreemass accumulation for multi-level tree."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="root">
          <joint name="j1" type="hinge" axis="0 0 1"/>
          <geom name="g1" type="sphere" size="0.1" mass="1.0"/>
          <body name="child1" pos="0.5 0 0">
            <joint name="j2" type="hinge" axis="0 0 1"/>
            <geom name="g2" type="sphere" size="0.1" mass="2.0"/>
            <body name="grandchild1" pos="0.5 0 0">
              <joint name="j3" type="hinge" axis="0 0 1"/>
              <geom name="g3" type="sphere" size="0.1" mass="3.0"/>
            </body>
          </body>
          <body name="child2" pos="0 0.5 0">
            <joint name="j4" type="hinge" axis="0 0 1"/>
            <geom name="g4" type="sphere" size="0.1" mass="4.0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    )

    # Modify body masses and recompute
    mjm.body_mass[1] = 10.0  # root
    mjm.body_mass[2] = 20.0  # child1
    mjm.body_mass[3] = 30.0  # grandchild1
    mjm.body_mass[4] = 40.0  # child2

    body_mass_np = m.body_mass.numpy()
    body_mass_np[0, 1] = 10.0
    body_mass_np[0, 2] = 20.0
    body_mass_np[0, 3] = 30.0
    body_mass_np[0, 4] = 40.0
    wp.copy(m.body_mass, wp.array(body_mass_np, dtype=m.body_mass.dtype))

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    _assert_eq(m.body_subtreemass.numpy()[0], mjm.body_subtreemass, "body_subtreemass")

    # Verify: root=10+(20+30)+40=100, child1=20+30=50, grandchild1=30, child2=40
    np.testing.assert_allclose(m.body_subtreemass.numpy()[0, 1], 100.0, rtol=1e-6)
    np.testing.assert_allclose(m.body_subtreemass.numpy()[0, 2], 50.0, rtol=1e-6)
    np.testing.assert_allclose(m.body_subtreemass.numpy()[0, 3], 30.0, rtol=1e-6)
    np.testing.assert_allclose(m.body_subtreemass.numpy()[0, 4], 40.0, rtol=1e-6)

  def test_set_const_camera_light_positions(self):
    """Test camera and light reference position computations."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="body1" pos="1 2 3">
          <joint name="j1" type="hinge" axis="0 0 1"/>
          <geom name="g1" type="sphere" size="0.1" mass="1.0"/>
          <camera name="cam1" pos="0.1 0.2 0.3"/>
          <light name="light1" pos="0.4 0.5 0.6" dir="0 0 -1"/>
        </body>
        <body name="body2" pos="4 5 6">
          <joint name="j2" type="hinge" axis="0 0 1"/>
          <geom name="g2" type="sphere" size="0.1" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    )

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    _assert_eq(m.cam_pos0.numpy()[0, 0], mjm.cam_pos0[0], "cam_pos0")
    _assert_eq(m.cam_poscom0.numpy()[0, 0], mjm.cam_poscom0[0], "cam_poscom0")
    _assert_eq(m.cam_mat0.numpy()[0, 0].flatten(), mjm.cam_mat0[0], "cam_mat0")
    _assert_eq(m.light_pos0.numpy()[0, 0], mjm.light_pos0[0], "light_pos0")
    _assert_eq(m.light_poscom0.numpy()[0, 0], mjm.light_poscom0[0], "light_poscom0")
    _assert_eq(m.light_dir0.numpy()[0, 0], mjm.light_dir0[0], "light_dir0")

  def test_set_const_idempotent(self):
    """Test calling set_const twice gives same results."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="link1">
          <joint name="j1" type="hinge" axis="0 0 1"/>
          <geom name="g1" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>
          <body name="link2" pos="0.5 0 0">
            <joint name="j2" type="hinge" axis="0 0 1"/>
            <geom name="g2" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="motor1" joint="j1" gear="1"/>
      </actuator>
    </mujoco>
    """
    )

    mjwarp.set_const(m, d)
    output_fields = sorted(_setconst_output_fields())
    saved = {f: getattr(m, f).numpy().copy() for f in output_fields}

    mjwarp.set_const(m, d)
    for f in output_fields:
      _assert_eq(getattr(m, f).numpy(), saved[f], f)

  @parameterized.parameters(
    (mjwarp.SetConstGroup.ALL,),
    (mjwarp.SetConstGroup.FIXED,),
    (mjwarp.SetConstGroup.KIN0,),
    (mjwarp.SetConstGroup.INERT0,),
    (mjwarp.SetConstGroup.KIN0 | mjwarp.SetConstGroup.INERT0,),
  )
  def test_set_const_restore(self, groups):
    """Test set_const functions restore Data fields to correspond to d.qpos."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <site name="site1" pos="0.2 0 1"/>
        <body pos="0 0 1">
          <joint name="joint1" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.5" size="0.04" mass="1.0"/>
          <site name="site2" pos="0 0 0.5"/>
        </body>
      </worldbody>
      <tendon>
        <spatial armature="0.1">
          <site site="site1"/>
          <site site="site2"/>
        </spatial>
      </tendon>
      <actuator>
        <motor joint="joint1" ctrlrange="-10 10" ctrllimited="true"/>
      </actuator>
    </mujoco>
    """
    )

    qpos_custom = np.array([[1.23]], dtype=np.float32)
    wp.copy(d.qpos, wp.array(qpos_custom))
    mjwarp.forward(m, d)

    fields = [name for name, val in vars(d).items() if isinstance(val, wp.array) and not name.startswith("_")]
    saved_states = {f: getattr(d, f).numpy().copy() for f in fields}

    # Execute the target function
    mjwarp.set_const(m, d, groups=groups)

    # Verify matching with initial state
    for f in fields:
      _assert_eq(getattr(d, f).numpy(), saved_states[f], f"{f} after {groups}")

  def test_set_const_full_pipeline(self):
    """Test complete set_const matches MuJoCo for complex model."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="torso" pos="0 0 1">
          <freejoint/>
          <geom name="torso_geom" type="box" size="0.1 0.2 0.3" mass="10.0"/>
          <body name="arm" pos="0.2 0 0">
            <joint name="shoulder" type="ball"/>
            <geom name="arm_geom" type="capsule" fromto="0 0 0 0.3 0 0" size="0.05" mass="2.0"/>
            <site name="arm_site" pos="0.15 0 0"/>
            <body name="forearm" pos="0.3 0 0">
              <joint name="elbow" type="hinge" axis="0 1 0"/>
              <geom name="forearm_geom" type="capsule" fromto="0 0 0 0.25 0 0" size="0.04" mass="1.0"/>
              <site name="hand_site" pos="0.25 0 0"/>
            </body>
          </body>
          <body name="leg" pos="0 0 -0.3">
            <joint name="hip" type="hinge" axis="0 1 0"/>
            <geom name="leg_geom" type="capsule" fromto="0 0 0 0 0 -0.4" size="0.06" mass="3.0"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial name="arm_tendon">
          <site site="arm_site"/>
          <site site="hand_site"/>
        </spatial>
      </tendon>
      <actuator>
        <motor name="elbow_motor" joint="elbow" gear="1"/>
        <motor name="hip_motor" joint="hip" gear="1"/>
      </actuator>
    </mujoco>
    """
    )

    mjm.qpos0[7:11] = [0.9, 0.1, 0.1, 0.1]
    mjm.qpos0[11] = 0.5
    mjm.qpos0[12] = 0.3

    qpos0_np = m.qpos0.numpy()
    qpos0_np[0, 7:11] = [0.9, 0.1, 0.1, 0.1]
    qpos0_np[0, 11] = 0.5
    qpos0_np[0, 12] = 0.3
    wp.copy(m.qpos0, wp.array(qpos0_np, dtype=m.qpos0.dtype))

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    for f in sorted(_setconst_output_fields()):
      mjm_val = getattr(mjm, f)
      _assert_eq(getattr(m, f).numpy()[0].reshape(mjm_val.shape), mjm_val, f)
    _assert_eq(m.tendon_lengthspring.numpy()[0], mjm.tendon_lengthspring, "tendon_lengthspring")

  @parameterized.product(
    groups=(
      0,
      mjwarp.SetConstGroup.ALL,
      mjwarp.SetConstGroup.FIXED,
      mjwarp.SetConstGroup.KIN0,
      mjwarp.SetConstGroup.INERT0,
      mjwarp.SetConstGroup.FIXED | mjwarp.SetConstGroup.KIN0,
      mjwarp.SetConstGroup.FIXED | mjwarp.SetConstGroup.INERT0,
      mjwarp.SetConstGroup.KIN0 | mjwarp.SetConstGroup.INERT0,
    ),
    restore=(False, True),
  )
  def test_set_const_workspace_matches_allocating(self, groups, restore):
    reference_m, reference_d = _workspace_fixture()
    m, d = _workspace_fixture()
    workspace = mjwarp.SetConstWorkspace(m, d, groups=groups)
    self.assertGreater(d.nacon.numpy()[0], 0)
    mjwarp.set_const(m, d, groups=groups, restore=restore, workspace=workspace)
    mjwarp.set_const(reference_m, reference_d, groups=groups, restore=restore)
    selected_names = [name for name, flag in _GROUPS if groups & flag]
    selected = _setconst_output_fields(*selected_names) if selected_names else frozenset()
    untouched = _setconst_output_fields(pure_only=True) - selected

    for phase in (1, 2):
      before = _workspace_outputs(reference_m)
      _workspace_set_inputs(reference_m, reference_d, phase)
      _workspace_set_inputs(m, d, phase)
      saved = {
        name: value for name, value in _workspace_state(d).items() if name in ("qpos", "mocap_pos", "mocap_quat", "nacon")
      }
      mjwarp.set_const(reference_m, reference_d, groups=groups, restore=restore)
      expected = _workspace_outputs(reference_m)
      if groups & mjwarp.SetConstGroup.FIXED:
        for name in ("body_subtreemass", "geom_rbound"):
          self.assertFalse(np.array_equal(before[name], expected[name]), name)
      if groups & mjwarp.SetConstGroup.KIN0:
        self.assertFalse(np.array_equal(before["tendon_length0"], expected["tendon_length0"]))
      if groups & mjwarp.SetConstGroup.INERT0:
        for name in ("dof_invweight0", "body_invweight0", "tendon_invweight0", "actuator_acc0"):
          self.assertFalse(np.array_equal(before[name], expected[name]), name)
      for name in untouched:
        np.testing.assert_array_equal(expected[name], before[name], err_msg=f"unselected {name}")

      with (
        mock.patch.object(wp, "empty", side_effect=AssertionError("unexpected empty")),
        mock.patch.object(wp, "empty_like", side_effect=AssertionError("unexpected empty_like")),
        mock.patch.object(wp, "zeros", side_effect=AssertionError("unexpected zeros")),
        mock.patch.object(wp, "clone", side_effect=AssertionError("unexpected clone")),
      ):
        mjwarp.set_const(m, d, groups=groups, restore=restore, workspace=workspace)
      for name, value in expected.items():
        np.testing.assert_array_equal(getattr(m, name).numpy(), value, err_msg=name)
      for name, value in _workspace_state(reference_d).items():
        np.testing.assert_array_equal(getattr(d, name).numpy(), value, err_msg=name)
      for name, value in saved.items():
        np.testing.assert_array_equal(getattr(d, name).numpy(), value, err_msg=f"restored {name}")

  def test_set_const_workspace_rejects_unprepared_calls(self):
    m, d = _workspace_fixture()
    _, other_d = _workspace_fixture()
    workspace = mjwarp.SetConstWorkspace(m, d, groups=mjwarp.SetConstGroup.KIN0)
    before = _workspace_outputs(m)
    with self.assertRaisesRegex(ValueError, "requested groups"):
      mjwarp.set_const(m, d, groups=mjwarp.SetConstGroup.INERT0, workspace=workspace)
    with self.assertRaisesRegex(ValueError, "original model and data"):
      mjwarp.set_const(m, other_d, groups=mjwarp.SetConstGroup.KIN0, workspace=workspace)
    for name, value in before.items():
      np.testing.assert_array_equal(getattr(m, name).numpy(), value, err_msg=name)

  def test_set_const_workspace_without_tendons(self):
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco><worldbody><body><joint/><geom size=".1" mass="1"/></body></worldbody></mujoco>
      """
    )
    workspace = mjwarp.SetConstWorkspace(m, d, groups=mjwarp.SetConstGroup.INERT0)
    before = m.dof_invweight0.numpy().copy()
    m.dof_armature.fill_(0.1)
    mjwarp.set_const(m, d, groups=mjwarp.SetConstGroup.INERT0)
    expected = _workspace_outputs(m)
    self.assertFalse(np.array_equal(before, expected["dof_invweight0"]))
    m.dof_invweight0.fill_(wp.inf)
    with (
      mock.patch.object(wp, "empty", side_effect=AssertionError("unexpected empty")),
      mock.patch.object(wp, "empty_like", side_effect=AssertionError("unexpected empty_like")),
      mock.patch.object(wp, "zeros", side_effect=AssertionError("unexpected zeros")),
      mock.patch.object(wp, "clone", side_effect=AssertionError("unexpected clone")),
    ):
      mjwarp.set_const(m, d, groups=mjwarp.SetConstGroup.INERT0, workspace=workspace)
    for name, value in expected.items():
      np.testing.assert_array_equal(getattr(m, name).numpy(), value, err_msg=name)

  @parameterized.parameters(False, True)
  def test_set_const_workspace_without_dofs(self, with_tendon):
    tendon = (
      '<tendon><spatial><site site="a"/><site site="b"/></spatial></tendon>'
      '<actuator><adhesion body="static" ctrlrange="0 1"/></actuator>'
      if with_tendon
      else ""
    )
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco><worldbody>
        <site name="a"/>
        <body name="static" pos="1 0 0"><geom size=".1"/><site name="b" pos=".1 0 0"/></body>
      </worldbody>{tendon}</mujoco>
      """
    )
    self.assertEqual(m.nv, 0)
    workspace = mjwarp.SetConstWorkspace(m, d)
    size = m.geom_size.numpy().copy()
    size[:, 0] *= 1.5
    m.geom_size.assign(size)
    mjwarp.set_const(m, d)
    expected = _workspace_outputs(m)
    for name in ("geom_rbound", "body_invweight0", "tendon_invweight0", "actuator_acc0"):
      getattr(m, name).fill_(wp.inf)
    with (
      mock.patch.object(wp, "empty", side_effect=AssertionError("unexpected empty")),
      mock.patch.object(wp, "empty_like", side_effect=AssertionError("unexpected empty_like")),
      mock.patch.object(wp, "zeros", side_effect=AssertionError("unexpected zeros")),
      mock.patch.object(wp, "clone", side_effect=AssertionError("unexpected clone")),
    ):
      mjwarp.set_const(m, d, workspace=workspace)
    for name, value in expected.items():
      np.testing.assert_array_equal(getattr(m, name).numpy(), value, err_msg=name)

  def test_set_const_workspace_sparse_deterministic(self):
    m, d = _workspace_fixture(sparse=True)
    self.assertGreater(d.qLD.shape[1], m.qLD_block_total)
    m.opt.deterministic |= mjwarp.DeterminismType.ATOMICS
    workspace = mjwarp.SetConstWorkspace(m, d)
    for phase in (1, 2):
      _workspace_set_inputs(m, d, phase)
      mjwarp.set_const(m, d, groups=mjwarp.SetConstGroup.INERT0)
      expected = _workspace_outputs(m)
      with (
        mock.patch.object(wp, "empty", side_effect=AssertionError("unexpected empty")),
        mock.patch.object(wp, "empty_like", side_effect=AssertionError("unexpected empty_like")),
        mock.patch.object(wp, "zeros", side_effect=AssertionError("unexpected zeros")),
        mock.patch.object(wp, "clone", side_effect=AssertionError("unexpected clone")),
      ):
        mjwarp.set_const(m, d, groups=mjwarp.SetConstGroup.INERT0, workspace=workspace)
      for name, value in expected.items():
        np.testing.assert_array_equal(getattr(m, name).numpy(), value, err_msg=name)

  @parameterized.parameters(False, True)
  def test_set_const_workspace_conditional_graph(self, sparse):
    if not wp.is_cuda_available() or not wp.is_conditional_graph_supported():
      self.skipTest("CUDA conditional graphs are unavailable")
    with wp.ScopedDevice("cuda:0"):
      reference_m, reference_d = _workspace_fixture(sparse=sparse)
      m, d = _workspace_fixture(sparse=sparse)
      if sparse:
        self.assertGreater(d.qLD.shape[1], m.qLD_block_total)
        reference_m.opt.deterministic |= mjwarp.DeterminismType.ATOMICS
        m.opt.deterministic |= mjwarp.DeterminismType.ATOMICS
      workspace = mjwarp.SetConstWorkspace(m, d)
      control = wp.ones(1, dtype=int)
      condition = wp.zeros(1, dtype=int)
      mjwarp.set_const(reference_m, reference_d)
      mjwarp.set_const(m, d, workspace=workspace)
      wp.launch(_workspace_set_condition, dim=1, inputs=[control], outputs=[condition])
      with wp.ScopedCapture() as capture:
        wp.launch(_workspace_set_condition, dim=1, inputs=[control], outputs=[condition])
        wp.capture_if(condition, lambda: mjwarp.set_const(m, d, workspace=workspace))

      for phase in (1, 2):
        _workspace_set_inputs(reference_m, reference_d, phase)
        _workspace_set_inputs(m, d, phase)
        mjwarp.set_const(reference_m, reference_d)
        expected = _workspace_outputs(reference_m)
        before = _workspace_outputs(m)
        before_state = _workspace_state(d)
        control.zero_()
        wp.capture_launch(capture.graph)
        for name, value in before.items():
          np.testing.assert_array_equal(getattr(m, name).numpy(), value, err_msg=f"disabled {name}")
        for name, value in before_state.items():
          np.testing.assert_array_equal(getattr(d, name).numpy(), value, err_msg=f"disabled {name}")
        control.fill_(1)
        wp.capture_launch(capture.graph)
        for name, value in expected.items():
          np.testing.assert_allclose(getattr(m, name).numpy(), value, rtol=1e-6, atol=1e-6, err_msg=name)
        for name, value in _workspace_state(reference_d).items():
          np.testing.assert_allclose(getattr(d, name).numpy(), value, rtol=1e-6, atol=1e-6, err_msg=name)

  @parameterized.parameters(
    (mjwarp.SetConstGroup.ALL,),
    (mjwarp.SetConstGroup.FIXED,),
    (mjwarp.SetConstGroup.KIN0,),
    (mjwarp.SetConstGroup.INERT0,),
    (mjwarp.SetConstGroup.KIN0 | mjwarp.SetConstGroup.INERT0,),
  )
  def test_set_const_graph_capture(self, groups):
    """Test that a captured set_const replays the eager result for inputs changed after capture."""
    _, _, m, d = test_data.fixture("humanoid/humanoid.xml", keyframe=0)
    group_names = [name for name, flag in _GROUPS if groups & flag]
    outputs = _setconst_output_fields(*group_names)

    with wp.ScopedCapture() as capture:
      mjwarp.set_const(m, d, groups=groups)

    # change the inputs after capture, so a replay of capture-time values gives stale outputs
    before = {f: getattr(m, f).numpy().copy() for f in outputs}
    m.body_mass.assign(m.body_mass.numpy() * 1.5)
    qpos0 = m.qpos0.numpy()
    qpos0[:, 7:] += 0.1  # hinge joints only, the free joint quaternion stays normalized
    m.qpos0.assign(qpos0)

    mjwarp.set_const(m, d, groups=groups)
    expected = {f: getattr(m, f).numpy().copy() for f in outputs}
    self.assertFalse(all(np.allclose(before[f], expected[f]) for f in outputs))

    for f in _setconst_output_fields(*group_names, pure_only=True):
      getattr(m, f).fill_(wp.inf)

    wp.capture_launch(capture.graph)

    for f in sorted(outputs):
      _assert_eq(getattr(m, f).numpy(), expected[f], f)

  def test_set_const_actuator_acc0_per_world(self):
    """Test actuator_acc0 has 2D shape [nworld, nu] and values match MuJoCo."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="link1">
          <joint name="j1" type="hinge" axis="0 0 1"/>
          <geom name="g1" type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="motor1" joint="j1" gear="1"/>
      </actuator>
    </mujoco>
    """
    )

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d)

    acc0_np = m.actuator_acc0.numpy()
    self.assertEqual(acc0_np.ndim, 2)
    self.assertEqual(acc0_np.shape, (1, mjm.nu))
    _assert_eq(acc0_np[0], mjm.actuator_acc0, "actuator_acc0")

  @parameterized.parameters(1, 2)
  def test_set_const_compiled_constants(self, nworld):
    """Test set_const preserves compiled spec conventions, as mj_setConst."""
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <joint name="slider" type="slide" springref=".25"/>
          <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        </body>
      </worldbody>
      <tendon>
        <fixed stiffness="1">
          <joint joint="slider" coef="2"/>
        </fixed>
      </tendon>
      <actuator>
        <position joint="slider" kp="4" dampratio="1"/>
      </actuator>
    </mujoco>
    """,
      nworld=nworld,
      batch_sizes={
        "body_mass": nworld,
        "qpos_spring": nworld,
        "dof_invweight0": nworld,
        "actuator_biasprm": nworld,
        "tendon_lengthspring": nworld,
      },
    )

    # compiled: damping 2 * sqrt(kp * mass), length 2 * springref
    _assert_eq(mjm.actuator_biasprm[0, 2], -4, "compiled biasprm[2]")
    _assert_eq(mjm.tendon_lengthspring[0], [0.5, 0.5], "compiled lengthspring")

    # their inputs change: the values stay
    masses = [4.0, 16.0][:nworld]
    body_mass = m.body_mass.numpy()
    qpos_spring = m.qpos_spring.numpy()
    for w in range(nworld):
      body_mass[w, 1] = masses[w]
      qpos_spring[w, 0] = 0.5
    m.body_mass.assign(body_mass)
    m.qpos_spring.assign(qpos_spring)
    mjwarp.set_const(m, d)
    for w in range(nworld):
      _assert_eq(m.dof_invweight0.numpy()[w, 0], 1 / masses[w], f"dof_invweight0_world_{w}")
      _assert_eq(m.actuator_biasprm.numpy()[w, 0, 2], -4, f"biasprm[2]_world_{w}")
      _assert_eq(m.tendon_lengthspring.numpy()[w, 0], [0.5, 0.5], f"lengthspring_world_{w}")

    # the conventions are not resolved, as in mj_setConst
    biasprm = m.actuator_biasprm.numpy()
    biasprm[:, 0, 2] = 1
    m.actuator_biasprm.assign(biasprm)
    m.tendon_lengthspring.assign(np.full((nworld, 1, 2), -1.0))
    mjwarp.set_const(m, d)
    mjm.actuator_biasprm[0, 2] = 1
    mjm.tendon_lengthspring[0] = -1
    mujoco.mj_setConst(mjm, mujoco.MjData(mjm))
    for w in range(nworld):
      _assert_eq(m.actuator_biasprm.numpy()[w, 0], mjm.actuator_biasprm[0], f"biasprm_world_{w}")
      _assert_eq(m.tendon_lengthspring.numpy()[w, 0], mjm.tendon_lengthspring[0], f"lengthspring_world_{w}")
    _assert_eq(mjm.actuator_biasprm[0, 2], 1, "mj_setConst biasprm[2]")
    _assert_eq(mjm.tendon_lengthspring[0], [-1, -1], "mj_setConst lengthspring")

  @parameterized.product(nworld=(1, 2), sparse_blocks=(False, True))
  def test_set_const_invweight0_blocks(self, nworld, sparse_blocks):
    """Test inverse weights for compact, scalar, tile, and sparse inertia blocks vs mj_setConst."""
    # the 7-dof tree exceeds the patched dense block size and joins the sparse LDL region
    blocks = mock.patch.multiple("mujoco_warp._src.types", M_BLOCK_DENSE_MAX=6)
    with blocks if sparse_blocks else contextlib.nullcontext():
      mjm, _, m, d = test_data.fixture(
        xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="single"/>
            <geom pos=".2 0 0" size=".1" mass="1"/>
          </body>
          <body pos="1 0 0">
            <joint name="pair1" axis="1 0 0"/>
            <joint name="pair2" axis="0 1 0"/>
            <geom pos=".1 .1 .1" type="box" size=".1 .2 .1" mass=".7"/>
          </body>
          <body pos="2 0 0">
            <freejoint/>
            <geom type="box" size=".1 .2 .3" mass="2"/>
            <body pos=".2 0 0">
              <joint name="hinge" axis="0 1 0"/>
              <geom pos=".1 0 0" size=".05" mass=".5"/>
              <body pos=".2 .1 0">
                <geom size=".05" mass=".3"/>
              </body>
            </body>
          </body>
          <body pos="3 0 0">
            <geom size=".1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed name="tendon">
            <joint joint="hinge" coef="1"/>
            <joint joint="single" coef="-.5"/>
          </fixed>
        </tendon>
        <actuator>
          <motor joint="hinge" gear="2"/>
          <position joint="pair1" kp="10"/>
          <motor tendon="tendon"/>
        </actuator>
      </mujoco>
      """,
        nworld=nworld,
        batch_sizes={
          "body_mass": nworld,
          "dof_invweight0": nworld,
          "body_invweight0": nworld,
          "tendon_invweight0": nworld,
          "actuator_acc0": nworld,
        },
      )
    self.assertEqual(d.qLD.shape[1] > m.qLD_block_total, sparse_blocks)

    body_mass = m.body_mass.numpy()
    body_mass[nworld - 1] *= 1.0 + np.arange(mjm.nbody) / mjm.nbody
    m.body_mass.assign(body_mass)
    for arr in (m.dof_invweight0, m.body_invweight0, m.tendon_invweight0, m.actuator_acc0):
      arr.fill_(wp.inf)
    mjwarp.set_const(m, d)

    dof_invweight0 = m.dof_invweight0.numpy()
    body_invweight0 = m.body_invweight0.numpy()
    tendon_invweight0 = m.tendon_invweight0.numpy()
    actuator_acc0 = m.actuator_acc0.numpy()
    for w in range(nworld):
      mjm.body_mass[:] = body_mass[w]
      mujoco.mj_setConst(mjm, mujoco.MjData(mjm))
      _assert_eq(dof_invweight0[w], mjm.dof_invweight0, f"dof_invweight0_world_{w}")
      _assert_eq(body_invweight0[w], mjm.body_invweight0, f"body_invweight0_world_{w}")
      _assert_eq(tendon_invweight0[w], mjm.tendon_invweight0, f"tendon_invweight0_world_{w}")
      _assert_eq(actuator_acc0[w], mjm.actuator_acc0, f"actuator_acc0_world_{w}")
    if nworld == 2:
      for actual in (dof_invweight0, body_invweight0, tendon_invweight0, actuator_acc0):
        self.assertFalse(np.allclose(actual[0], actual[1]))

  def test_set_length_range_joint_limited(self):
    """Test set_length_range for joint-limited actuator matches joint range."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <joint name="j1" type="hinge" axis="0 0 1" limited="true" range="-90 90"/>
          <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="j1" gear="2"/>
      </actuator>
    </mujoco>
    """
    )

    set_length_range(m, d)

    lr_np = m.actuator_lengthrange.numpy()
    # range stored in radians: [-pi/2, pi/2], gear=2 => [-pi, pi]
    expected_lo = mjm.jnt_range[0, 0] * 2.0
    expected_hi = mjm.jnt_range[0, 1] * 2.0
    np.testing.assert_allclose(lr_np[0, 0, 0], expected_lo, atol=1e-5)
    np.testing.assert_allclose(lr_np[0, 0, 1], expected_hi, atol=1e-5)

  def test_set_length_range_tendon_limited(self):
    """Test set_length_range for tendon-limited actuator matches tendon range."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <joint type="hinge" axis="0 0 1"/>
          <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>
          <site name="s1" pos="0.1 0 0"/>
          <body pos="0.5 0 0">
            <joint type="hinge" axis="0 0 1"/>
            <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>
            <site name="s2" pos="0.4 0 0"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial name="t1" limited="true" range="0.1 0.5">
          <site site="s1"/>
          <site site="s2"/>
        </spatial>
      </tendon>
      <actuator>
        <motor tendon="t1" gear="1"/>
      </actuator>
    </mujoco>
    """
    )

    set_length_range(m, d)

    lr_np = m.actuator_lengthrange.numpy()
    # tendon range is not in degrees, so [0.1, 0.5] stays as-is with gear=1
    expected_lo = mjm.tendon_range[0, 0]
    expected_hi = mjm.tendon_range[0, 1]
    np.testing.assert_allclose(lr_np[0, 0, 0], expected_lo, atol=1e-5)
    np.testing.assert_allclose(lr_np[0, 0, 1], expected_hi, atol=1e-5)

  @parameterized.parameters(
    '<dcmotor joint="j1" gear="2" motorconst="1" resistance="1" input="none"/>',
    '<pid joint="j1" gear="2" input="pos vel ff" kp="10"/>',
  )
  def test_set_length_range_nu_mismatch(self, actuator):
    """Test set_length_range when nu != nactuator."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body>
            <joint name="j1" limited="true" range="-90 90"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
        <actuator>
          {actuator}
        </actuator>
      </mujoco>
      """
    )
    self.assertNotEqual(m.nu, m.nactuator)

    m.actuator_lengthrange.fill_(wp.inf)
    set_length_range(m, d)

    lr_np = m.actuator_lengthrange.numpy()
    np.testing.assert_allclose(lr_np[0, 0], mjm.jnt_range[0] * 2.0, rtol=1e-5, atol=1e-5)

  @parameterized.parameters(1, 2)
  def test_set_const_geom_bound(self, nworld):
    """Test geom bounds follow geom_size and hfield_size as in mj_setConst."""
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <hfield name="terrain" nrow="2" ncol="2" size="1 1 .5 .1"/>
      </asset>
      <worldbody>
        <geom type="plane" size="5 5 .1"/>
        <geom type="hfield" hfield="terrain"/>
        <body>
          <freejoint/>
          <geom size=".1"/>
          <geom type="capsule" size=".1 .2"/>
          <geom type="cylinder" size=".1 .3"/>
          <geom type="ellipsoid" size=".1 .2 .3"/>
          <geom type="box" size=".1 .2 .3" pos=".5 0 0"/>
        </body>
      </worldbody>
    </mujoco>
    """,
      nworld=nworld,
      batch_sizes={"geom_size": nworld, "geom_aabb": nworld, "geom_rbound": nworld},
    )

    scales = [1.5, 0.5][:nworld]
    size = m.geom_size.numpy()
    for w in range(nworld):
      size[w, 2:] *= scales[w]
    m.geom_size.assign(size)
    hfield_size = m.hfield_size.numpy() * 2.0
    m.hfield_size.assign(hfield_size)

    mjwarp.set_const(m, d)

    aabb = m.geom_aabb.numpy().reshape(nworld, -1, 6)
    rbound = m.geom_rbound.numpy()
    for w in range(nworld):
      mjm_w = copy.copy(mjm)
      mjm_w.geom_size[2:] *= scales[w]
      mjm_w.hfield_size[:] = hfield_size
      mujoco.mj_setConst(mjm_w, mujoco.MjData(mjm_w))
      _assert_eq(m.geom_size.numpy()[w], mjm_w.geom_size, f"geom_size_world_{w}")
      _assert_eq(aabb[w, 0] / mujoco.mjMAXVAL, mjm_w.geom_aabb[0] / mujoco.mjMAXVAL, f"geom_aabb_plane_world_{w}")
      _assert_eq(aabb[w, 1:], mjm_w.geom_aabb[1:], f"geom_aabb_world_{w}")
      _assert_eq(rbound[w], mjm_w.geom_rbound, f"geom_rbound_world_{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(rbound[0], rbound[1]))

  def test_set_const_ignores_contacts(self):
    """Test actuator_acc0 of an adhesion actuator does not depend on the contacts in d."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <body name="box" pos="0 0 .1">
          <freejoint/>
          <geom type="box" size=".1 .1 .1"/>
        </body>
      </worldbody>
      <actuator>
        <adhesion body="box" ctrlrange="0 1"/>
      </actuator>
    </mujoco>
    """
    )
    nacon = d.nacon.numpy()[0]
    self.assertGreater(nacon, 0)  # the box rests on the plane

    mujoco.mj_setConst(mjm, mjd)
    mjwarp.set_const(m, d, groups=mjwarp.SetConstGroup.KIN0 | mjwarp.SetConstGroup.INERT0)

    _assert_eq(m.actuator_acc0.numpy()[0], mjm.actuator_acc0, "actuator_acc0")
    self.assertEqual(d.nacon.numpy()[0], nacon)  # the contacts are restored

  @parameterized.parameters(1, 2)
  def test_set_const_groups(self, nworld):
    """Test set_const with FIXED, KIN0, and INERT0 groups recomputes only their group outputs."""
    # Batch all batched setconst fields except cam_quat and light_pos to also test mixed batching
    batch_sizes = {
      name: nworld
      for name in mujoco.MjModel._setconst_fields
      if _is_batched_model_field(name) and name not in ("cam_quat", "light_pos")
    }
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <hfield name="terrain" nrow="2" ncol="2" size="1 1 .5 .1"/>
      </asset>
      <worldbody>
        <geom type="hfield" hfield="terrain"/>
        <camera pos="0.1 0.1 1.0" euler="5 10 15"/>
        <light pos="0.0 0.0 2.0" dir="0.1 -0.2 -1"/>
        <body name="body1" pos="1 2 3">
          <joint name="j1" axis="0 1 0"/>
          <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0"/>
          <geom name="wrap_cyl" type="cylinder" pos="0.25 0.02 0" size="0.08 0.1"/>
          <site name="s1" pos="0.1 0 0"/>
          <site name="sidesite" pos="0.25 0.15 0"/>
          <camera pos="0.1 0.2 0.3" euler="10 20 30" mode="trackcom" target="body2"/>
          <light pos="0.4 0.5 0.6" dir="1 2 -3" mode="targetbodycom" target="body2"/>
          <body name="body2" pos="0.5 0 0">
            <joint name="j2"/>
            <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="2.0"/>
            <site name="s2" pos="0.4 0.2 0"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial armature="0.1">
          <site site="s1"/>
          <site site="s2"/>
        </spatial>
        <spatial name="t_wrap">
          <site site="s1"/>
          <geom geom="wrap_cyl" sidesite="sidesite"/>
          <site site="s2"/>
        </spatial>
      </tendon>
      <equality>
        <connect body1="body1" body2="body2" anchor="0.2 0 0"/>
      </equality>
      <actuator>
        <motor joint="j1"/>
        <motor joint="j2"/>
        <motor tendon="t_wrap"/>
      </actuator>
    </mujoco>
    """,
      nworld=nworld,
      batch_sizes=batch_sizes,
    )

    mjms = []
    for w in range(nworld):
      mjm_w = copy.copy(mjm)
      mjm_w.body_mass[1:] *= 1.5 + w
      mjm_w.geom_size[1:] *= 1.2 - 0.4 * w
      mjm_w.hfield_size[:] *= 1.5
      mjm_w.qpos0[:] = [0.25 - 0.65 * w, -0.35 + 0.55 * w]
      mjm_w.body_quat[1] = [1.0, 0.0, 0.0, 0.0] if w == 0 else [0.96, 0.28, 0.0, 0.0]
      mjm_w.body_pos[2, 0] = 0.5 + 0.2 * w
      mjm_w.cam_pos[:] += 0.05 - 0.13 * w
      mjm_w.light_dir[:] += [0.2 + 0.1 * w, -0.1 * w, 0.0]
      mjm_w.eq_data[0, :3] = [0.25 - 0.1 * w, 0.05, 0.0]
      mjm_w.eq_data[0, 3:6] = 0.0
      mjm_w.dof_armature[:] = [0.1 + 0.2 * w, 0.2 + 0.3 * w]
      mjm_w.tendon_armature[0] = 0.1 + 0.2 * w
      mjms.append(mjm_w)

    m.hfield_size.assign(mjms[0].hfield_size)
    for f in (
      "body_mass",
      "geom_size",
      "qpos0",
      "body_quat",
      "body_pos",
      "cam_pos",
      "light_dir",
      "eq_data",
      "dof_armature",
      "tendon_armature",
    ):
      getattr(m, f).assign(np.stack([getattr(mjm_w, f) for mjm_w in mjms]))

    for mjm_w in mjms:
      mujoco.mj_setConst(mjm_w, mujoco.MjData(mjm_w))

    all_pure_outputs = _setconst_output_fields(pure_only=True)

    # Verify each group's outputs match mj_setConstGroups while other outputs stay inf
    for group_name, group_flag in _GROUPS:
      idx = mujoco.MjModel._setconst_groups.index(group_name)
      self.assertEqual(group_flag, 1 << idx)
      group_outputs = _setconst_output_fields(group_name)
      group_pure_outputs = _setconst_output_fields(group_name, pure_only=True)
      poisoned_other_outputs = {
        f for f in (all_pure_outputs - group_pure_outputs) if not (mujoco.MjModel._setconst_fields[f][idx] & mujoco.mjSC_IN)
      }

      for f in group_pure_outputs | poisoned_other_outputs:
        arr = getattr(m, f)
        arr.assign(np.full(arr.numpy().shape, np.inf, dtype=np.float32))

      mjwarp.set_const(m, d, groups=group_flag)

      for f in sorted(group_outputs):
        m_val = getattr(m, f).numpy()
        for w in range(nworld):
          mjm_val = getattr(mjms[w], f)
          _assert_eq(m_val[w].reshape(mjm_val.shape), mjm_val, f"{group_name}:{f}_w{w}")
        # wrap_prm only changes for spools, which this model does not have
        if nworld == 2 and f != "wrap_prm":
          self.assertFalse(np.allclose(m_val[0], m_val[1]), f"{group_name}:{f} should differ across worlds")

      for f in sorted(poisoned_other_outputs):
        self.assertTrue(np.isinf(getattr(m, f).numpy()).all(), f"{group_name} modified unrelated output {f}")

  def test_set_const_group_inputs(self):
    """Test observed set_const group inputs are a subset of MjModel._setconst_fields."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <asset>
        <hfield name="terrain" nrow="2" ncol="2" size="1 1 .5 .1"/>
      </asset>
      <worldbody>
        <geom type="hfield" hfield="terrain"/>
        <camera pos="0.1 0.1 1.0" euler="5 10 15"/>
        <light pos="0.0 0.0 2.0" dir="0.1 -0.2 -1"/>
        <body name="body1" pos="1 2 3">
          <joint name="j1" axis="0 1 0"/>
          <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0"/>
          <geom name="wrap_cyl" type="cylinder" pos="0.25 0.02 0" size="0.08 0.1"/>
          <site name="s1" pos="0.1 0 0"/>
          <site name="sidesite" pos="0.25 0.15 0"/>
          <camera pos="0.1 0.2 0.3" euler="10 20 30" mode="trackcom" target="body2"/>
          <light pos="0.4 0.5 0.6" dir="1 2 -3" mode="targetbodycom" target="body2"/>
          <body name="body2" pos="0.5 0 0">
            <joint name="j2"/>
            <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="2.0"/>
            <site name="s2" pos="0.4 0.2 0"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial armature="0.1">
          <site site="s1"/>
          <site site="s2"/>
        </spatial>
        <spatial name="t_wrap">
          <site site="s1"/>
          <geom geom="wrap_cyl" sidesite="sidesite"/>
          <site site="s2"/>
        </spatial>
      </tendon>
      <equality>
        <connect body1="body1" body2="body2" anchor="0.2 0 0"/>
      </equality>
      <actuator>
        <motor joint="j1"/>
        <motor joint="j2"/>
        <motor tendon="t_wrap"/>
      </actuator>
    </mujoco>
    """
    )

    mjwarp.set_const(m, d)
    all_outputs = _setconst_output_fields()
    all_pure_outputs = _setconst_output_fields(pure_only=True)
    baseline = {
      f: arr.numpy().copy()
      for f, arr in vars(m).items()
      if f in mujoco.MjModel._setconst_fields
      and isinstance(arr, wp.array)
      and arr.size > 0
      and np.issubdtype(arr.numpy().dtype, np.floating)
    }

    def _observed_groups(field_name: str) -> set[str]:
      orig = baseline[field_name]
      if "quat" in field_name:
        perturbed = orig + np.array([0.0, 0.2, -0.15, 0.1], dtype=np.float32)
        perturbed /= np.linalg.norm(perturbed, axis=-1, keepdims=True)
      else:
        perturbed = orig * np.float32(1.3) + np.float32(0.17)

      observed: set[str] = set()
      for group_name, group_flag in _GROUPS:
        for out in all_outputs | {field_name}:
          getattr(m, out).assign(baseline[out])
        getattr(m, field_name).assign(perturbed)
        group_outputs = _setconst_output_fields(group_name)
        pre = {out: getattr(m, out).numpy().copy() for out in group_outputs}
        mjwarp.set_const(m, d, groups=group_flag)
        if any(not np.allclose(getattr(m, out).numpy(), pre[out], atol=1e-6, rtol=1e-6) for out in group_outputs):
          observed.add(group_name)

      for out in all_outputs | {field_name}:
        getattr(m, out).assign(baseline[out])
      return observed

    observed_by_field: dict[str, set[str]] = {}
    for f in sorted(baseline.keys() - all_pure_outputs):
      observed = _observed_groups(f)
      observed_by_field[f] = observed
      access = mujoco.MjModel._setconst_fields.get(f)
      declared = {
        group_name
        for group_name, _ in _GROUPS
        if access is not None and (access[mujoco.MjModel._setconst_groups.index(group_name)] & mujoco.mjSC_IN)
      }
      self.assertLessEqual(observed, declared, f"Field {f} affected undeclared groups: {observed - declared}")

    # With cylinder tendon wrapping, geom_size affects FIXED, KIN0, and INERT0
    self.assertEqual(observed_by_field["geom_size"], {"fixed", "kin0", "inert0"})

    # Without sphere/cylinder tendon wrapping, geom_size only affects FIXED
    m.wrap_geom_adr = wp.zeros((0,), dtype=int)
    mjwarp.set_const(m, d)
    for out in all_outputs:
      baseline[out] = getattr(m, out).numpy().copy()
    self.assertEqual(_observed_groups("geom_size"), {"fixed"})

  # TODO(team): remove in future version
  def test_set_const_deprecated_aliases(self):
    """Test deprecated set_const_fixed and set_const_0 emit DeprecationWarning."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="body1">
          <joint name="j1" type="hinge" axis="0 0 1"/>
          <geom name="g1" size="0.1" mass="2.0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    )
    mjm.body_mass[1] = 4.0
    m.body_mass.assign(np.array([[0.0, 4.0]], dtype=np.float32))
    mujoco.mj_setConst(mjm, mjd)

    m.body_subtreemass.fill_(wp.inf)
    with self.assertWarns(DeprecationWarning):
      mjwarp.set_const_fixed(m, d)
    _assert_eq(m.body_subtreemass.numpy()[0], mjm.body_subtreemass, "body_subtreemass")

    m.dof_invweight0.fill_(wp.inf)
    with self.assertWarns(DeprecationWarning):
      mjwarp.set_const_0(m, d)
    _assert_eq(m.dof_invweight0.numpy()[0], mjm.dof_invweight0, "dof_invweight0")

  @parameterized.parameters(1, 2)
  def test_set_const_sparse(self, nworld):
    """Test set_const with sparse jacobian and sparse LDL inertia factorization."""
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <option jacobian="sparse"/>
      <worldbody>
        <body name="root" pos="0 0 1">
          <freejoint/>
          <geom size="0.1" mass="2.0"/>
          <site name="s0" pos="0.1 0 0"/>
          <replicate count="60" offset="0.02 0 0">
            <body pos="0.1 0 0">
              <joint axis="0 1 0"/>
              <geom size="0.1" mass="0.5"/>
            </body>
          </replicate>
          <body name="tip" pos="0 0.2 0">
            <joint name="tip_joint" axis="0 0 1"/>
            <geom size="0.1" mass="0.5"/>
            <site name="s1" pos="0 0.1 0"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <spatial>
          <site site="s0"/>
          <site site="s1"/>
        </spatial>
      </tendon>
      <actuator>
        <motor joint="tip_joint"/>
      </actuator>
    </mujoco>
    """,
      nworld=nworld,
      batch_sizes={
        "body_mass": nworld,
        "body_pos": nworld,
        "body_subtreemass": nworld,
        "dof_invweight0": nworld,
        "body_invweight0": nworld,
        "tendon_length0": nworld,
        "tendon_invweight0": nworld,
        "actuator_acc0": nworld,
      },
    )

    self.assertTrue(m.is_sparse)
    self.assertGreater(d.qLD.shape[1], m.qLD_block_total)

    mjms = []
    for w in range(nworld):
      mjm_w = copy.copy(mjm)
      mjm_w.body_mass[1:] *= 1.5 + w
      mjm_w.body_pos[-1, 0] = 0.2 + 0.3 * w
      mjms.append(mjm_w)

    for f in ("body_mass", "body_pos"):
      getattr(m, f).assign(np.stack([getattr(mjm_w, f) for mjm_w in mjms]))

    for mjm_w in mjms:
      mujoco.mj_setConst(mjm_w, mujoco.MjData(mjm_w))

    output_fields = (
      "body_subtreemass",
      "dof_invweight0",
      "body_invweight0",
      "tendon_length0",
      "tendon_invweight0",
      "actuator_acc0",
    )
    for f in output_fields:
      getattr(m, f).fill_(wp.inf)

    mjwarp.set_const(m, d)

    for f in output_fields:
      m_val = getattr(m, f).numpy()
      for w in range(nworld):
        mjm_val = getattr(mjms[w], f)
        _assert_eq(m_val[w].reshape(mjm_val.shape), mjm_val, f"{f}_w{w}")
      if nworld == 2:
        self.assertFalse(np.allclose(m_val[0], m_val[1]), f"{f} should differ across worlds")

  @parameterized.parameters(1, 2)
  def test_set_const_gravcomp_graph_capture(self, nworld):
    """Test toggling body_gravcomp via set_const(FIXED) stays compatible with CUDA graph capture."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 -9.81">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body pos="0 0 1" gravcomp="0">
            <joint name="j0" type="hinge" axis="0 1 0"/>
            <geom type="sphere" size="0.1" pos="0.3 0 0" mass="2"/>
            <body pos="0.5 0 0" gravcomp="0">
              <joint name="j1" type="hinge" axis="0 1 0" actuatorgravcomp="true"/>
              <geom type="sphere" size="0.1" pos="0.2 0 0" mass="1.5"/>
            </body>
          </body>
        </worldbody>
        <actuator>
          <motor joint="j0"/>
          <motor joint="j1"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      batch_sizes={"body_gravcomp": nworld},
    )

    qpos_np = np.array([[0.3, -0.4], [-0.2, 0.5]][:nworld], dtype=np.float32)
    d.qpos.assign(qpos_np)

    # Warmup and capture forward() while body_gravcomp is all zero (flg_gravcomp == 0)
    self.assertEqual(m.flg_gravcomp.numpy()[0], 0)
    mjwarp.forward(m, d)
    with wp.ScopedCapture() as capture:
      mjwarp.forward(m, d)

    # Replay with all-zero gravcomp
    wp.capture_launch(capture.graph)
    for field in ("qfrc_gravcomp", "qfrc_passive", "qfrc_actuator"):
      np.testing.assert_allclose(getattr(d, field).numpy(), 0.0, atol=1e-6)

    # Enable body_gravcomp with distinct per-world values and update via set_const(FIXED)
    gc_on = np.array([[0.0, 1.0, 1.5], [0.0, 0.0, 2.0]][:nworld], dtype=np.float32)
    m.body_gravcomp.assign(gc_on)
    mjwarp.set_const(m, d, groups=mjwarp.SetConstGroup.FIXED, restore=False)
    self.assertEqual(m.flg_gravcomp.numpy()[0], 1)

    # Replay same captured graph with non-zero gravcomp
    wp.capture_launch(capture.graph)
    for w in range(nworld):
      mjm_w = copy.copy(mjm)
      mjm_w.body_gravcomp[:] = gc_on[w]
      mjd_w = mujoco.MjData(mjm_w)
      mujoco.mj_setConst(mjm_w, mjd_w)
      mjd_w.qpos[:] = qpos_np[w]
      mujoco.mj_forward(mjm_w, mjd_w)
      _assert_eq(d.qfrc_gravcomp.numpy()[w], mjd_w.qfrc_gravcomp, f"qfrc_gravcomp_on_w{w}")
      _assert_eq(d.qfrc_passive.numpy()[w], mjd_w.qfrc_passive, f"qfrc_passive_on_w{w}")
      _assert_eq(d.qfrc_actuator.numpy()[w], mjd_w.qfrc_actuator, f"qfrc_actuator_on_w{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(d.qfrc_gravcomp.numpy()[0], d.qfrc_gravcomp.numpy()[1]))
      self.assertFalse(np.allclose(d.qfrc_passive.numpy()[0], d.qfrc_passive.numpy()[1]))
      self.assertFalse(np.allclose(d.qfrc_actuator.numpy()[0], d.qfrc_actuator.numpy()[1]))

    # Clear non-world body_gravcomp (leaving world body 0 non-zero) and update via set_const(FIXED)
    gc_world_only = np.zeros((nworld, mjm.nbody), dtype=np.float32)
    gc_world_only[:, 0] = 1.0
    m.body_gravcomp.assign(gc_world_only)
    mjwarp.set_const(m, d, groups=mjwarp.SetConstGroup.FIXED, restore=False)
    self.assertEqual(m.flg_gravcomp.numpy()[0], 0)

    # Replay same captured graph with zero gravcomp forces and no stale data
    wp.capture_launch(capture.graph)
    for field in ("qfrc_gravcomp", "qfrc_passive", "qfrc_actuator"):
      np.testing.assert_allclose(getattr(d, field).numpy(), 0.0, atol=1e-6)


if __name__ == "__main__":
  wp.init()
  absltest.main()
