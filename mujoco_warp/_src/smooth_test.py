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

"""Tests for smooth dynamics functions."""

import contextlib
import copy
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
from mujoco_warp._src import smooth
from mujoco_warp._src import solver
from mujoco_warp._src import types
from mujoco_warp._src import util_pkg

# tolerance for difference between MuJoCo and MJWarp smooth calculations - mostly
# due to float precision
_TOLERANCE = 5e-5


def _assert_eq(a, b, name):
  tol = _TOLERANCE * 10  # avoid test noise
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


# branching trees, a static subtree and a massless body, placed at an offset from the origin
_TREE_XML = """
<mujoco>
  <worldbody>
    <body pos="{offset} {offset} 1">
      <freejoint/>
      <geom size=".1"/>
      <body pos=".2 0 0">
        <joint axis="1 0 0"/>
        <geom size=".05"/>
        <body pos="0 0 -.3">
          <joint axis="0 1 0"/>
          <geom size=".05"/>
          <body pos="0 0 -.3">
            <joint type="ball"/>
            <geom size=".05"/>
          </body>
        </body>
      </body>
      <body pos="-.2 0 0">
        <body pos="0 0 .1">
          <joint axis="0 0 1"/>
          <geom size=".05"/>
          <body pos=".3 0 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size=".05"/>
          </body>
        </body>
        <body pos="0 0 -.1">
          <joint axis="0 1 0"/>
          <geom size=".05"/>
        </body>
      </body>
    </body>
    <body pos="{offset} 0 0">
      <geom size=".1"/>
      <body pos="0 0 .5">
        <joint axis="0 1 0"/>
        <geom size=".05"/>
        <body pos="0 0 .4">
          <joint axis="1 0 0"/>
          <geom size=".05"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

_TREE_MODELS = ("pendula", "tree", "tree_far")


def _tree_cases(*params):
  """Named cases for each model in _TREE_MODELS, crossed with (name, value) params."""
  if not params:
    return [(f"_{model}", model) for model in _TREE_MODELS]
  return [(f"_{model}_{name}", value, model) for model in _TREE_MODELS for name, value in params]


def _tree_fixture(model, **kwargs):
  if model == "pendula":
    return test_data.fixture("pendula.xml", **kwargs)
  offset = 100.0 if model == "tree_far" else 0.0
  return test_data.fixture(xml=_TREE_XML.format(offset=offset), qpos_noise=0.3, qvel_noise=1.0, **kwargs)


def _sidesite_wrap_xml(geomtype: str) -> str:
  """Returns a model with sidesite wrapping tendons, with and without sidesites."""
  # wrap geom in a rotated frame with radius 0.5, and unrotated geoms with radius 0.5 and 1
  pos = np.array([0.1, -0.2, 0.3])
  quat = np.array([0.8, 0.2, -0.3, 0.4]) / np.linalg.norm([0.8, 0.2, -0.3, 0.4])
  mat = np.zeros(9)
  mujoco.mju_quat2Mat(mat, quat)
  mat = mat.reshape(3, 3)

  # local endpoints and sidesite, geom name, tendon name
  cases = []

  # wraps constructed from their arcs (start angle a, wrap angle th, direction), including arcs
  # longer than pi, with the sidesite at the arc midpoint and the segment cutting the circle
  r = 0.5
  for a in (0.1, 1.3, 2.9, 4.4, 5.8):
    for th in (0.4, 1.5, 2.8, 3.5, 4.5, 5.5):
      for direction in (1, -1):
        for len0, len1 in ((0.1, 0.15), (0.6, 0.8), (2.0, 1.7), (0.6, 1.7)):
          b = a + direction * th
          p0 = r * np.array([np.cos(a), np.sin(a)]) + len0 * direction * np.array([np.sin(a), -np.cos(a)])
          p1 = r * np.array([np.cos(b), np.sin(b)]) - len1 * direction * np.array([np.sin(b), -np.cos(b)])

          # keep segments that cut the circle with a margin
          dif = p1 - p0
          s = np.clip(-np.dot(dif, p0) / np.dot(dif, dif), 0, 1)
          if np.linalg.norm(p0 + s * dif) > 0.9 * r:
            continue

          m = a + direction * th / 2
          cases.append(([*p0, 0], [*p1, 0], [2 * r * np.cos(m), 2 * r * np.sin(m), 0], "rotated", ""))

  # sidesite more than 90 degrees from the segment: no wrap
  cases.append(([-4.17, -0.44, 0], [-1.13, -1.53, 0], [-0.79 * 1.5, 0.61 * 1.5, 0], "r1", "nowrap"))

  # segment through the center wraps on the side of the sidesite
  cases.append(([0, 2, 0], [0, -1, 0], [1.5, 0, 0], "r05", ""))
  cases.append(([0, 2, 0], [0, -1, 0], [-1.5, 0, 0], "r05", ""))

  # wraps close to 2 * pi
  cases.append(([1.001, -1e-2, 0], [1.001, 1e-2, 0], [-2, 0, 0], "r1", ""))
  cases.append(([1, -1e-7, 0], [1, 1e-7, 0], [-2, 0, 0], "r1", "fullwrap"))

  sites, tendons = [], []
  for i, (p0, p1, side, geom, name) in enumerate(cases):
    p0, p1, side = np.array(p0, dtype=float), np.array(p1, dtype=float), np.array(side, dtype=float)

    # cylinder: endpoints at different heights
    if geomtype == "cylinder":
      p0[2], p1[2] = 0.3, -0.2

    if geom == "rotated":
      p0, p1, side = (mat @ p for p in (p0, p1, side))
      p0, p1, side = p0 + pos, p1 + pos, side + pos

    for site, p in (("a", p0), ("b", p1), ("side", side)):
      sites.append(f'<site name="{site}{i}" pos="{p[0]:.17g} {p[1]:.17g} {p[2]:.17g}"/>')
    # no sidesite: skip endpoints on the circle, whose wrap is below float32 resolution
    sidesites = [f'sidesite="side{i}"'] + ([] if name == "fullwrap" else [""])
    for sidesite in sidesites:
      tendon_name = f'name="{name}"' if name and sidesite else ""
      path = f'<site site="a{i}"/><geom geom="{geom}" {sidesite}/><site site="b{i}"/>'
      tendons.append(f"<spatial {tendon_name}>{path}</spatial>")

  pos_str = " ".join(f"{x:.17g}" for x in pos)
  quat_str = " ".join(f"{x:.17g}" for x in quat)
  sites_str = "\n".join(sites)
  tendons_str = "\n".join(tendons)
  return f"""
    <mujoco>
      <worldbody>
        <geom name="rotated" type="{geomtype}" size="0.5 1" pos="{pos_str}" quat="{quat_str}"/>
        <geom name="r05" type="{geomtype}" size="0.5 1"/>
        <geom name="r1" type="{geomtype}" size="1 1"/>
        {sites_str}
        <body>
          <joint type="slide"/>
          <geom size="0.1" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
      <tendon>
        {tendons_str}
      </tendon>
    </mujoco>
  """


def _assert_tendon_parity(mjm, m, d, qpos):
  """Sets qpos per world, runs MJWarp and MuJoCo tendons, asserts parity, returns MjDatas."""
  d.qpos.assign(qpos)
  mjw.kinematics(m, d)
  mjw.com_pos(m, d)

  for arr in (d.ten_length, d.ten_J, d.wrap_xpos):
    arr.fill_(wp.inf)
  for arr in (d.wrap_obj, d.ten_wrapnum, d.ten_wrapadr):
    arr.fill_(-1)

  mjw.tendon(m, d)

  ten_length = d.ten_length.numpy()
  ten_J = d.ten_J.numpy()
  wrap_xpos = d.wrap_xpos.numpy()
  wrap_obj = d.wrap_obj.numpy()
  ten_wrapnum = d.ten_wrapnum.numpy()
  ten_wrapadr = d.ten_wrapadr.numpy()

  mjds = []
  for w in range(qpos.shape[0]):
    mjd = mujoco.MjData(mjm)
    mjd.qpos[:] = qpos[w]
    mujoco.mj_kinematics(mjm, mjd)
    mujoco.mj_comPos(mjm, mjd)
    mujoco.mj_tendon(mjm, mjd)
    mjds.append(mjd)

    np.testing.assert_array_equal(ten_wrapnum[w], mjd.ten_wrapnum, f"ten_wrapnum (world {w})")
    np.testing.assert_array_equal(ten_wrapadr[w], mjd.ten_wrapadr, f"ten_wrapadr (world {w})")
    np.testing.assert_array_equal(wrap_obj[w], mjd.wrap_obj, f"wrap_obj (world {w})")
    _assert_eq(ten_length[w], mjd.ten_length, f"ten_length (world {w})")
    _assert_eq(ten_J[w], mjd.ten_J, f"ten_J (world {w})")
    _assert_eq(wrap_xpos[w], mjd.wrap_xpos, f"wrap_xpos (world {w})")

  return mjds


class SmoothTest(parameterized.TestCase):
  def test_mocap_kinematics(self):
    """Tests that mocap bodies and child bodies are correctly updated after mocap_pos changes.

    This is a regression test for a bug where mocap positions were updated after kinematics,
    causing child bodies of mocap bodies to have incorrect positions based on stale mocap data.
    """
    # Create a simple scene with a mocap body that has a child body attached
    xml = """
    <mujoco>
      <worldbody>
        <body name="mocap_parent" mocap="true">
          <geom type="sphere" size="0.1"/>
          <body name="child" pos="1 0 0">
            <geom type="box" size="0.1 0.1 0.1"/>
            <site name="child_site" pos="0.5 0 0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """

    mjm, mjd, m, d = test_data.fixture(xml=xml)

    self.assertEqual(m.nmocap, 1)

    # Find mocap body and child body IDs
    mocap_body_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "mocap_parent")
    child_body_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "child")
    child_site_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, "child_site")

    # Initial kinematics
    mjw.kinematics(m, d)
    initial_mocap_xpos = d.xpos.numpy()[0, mocap_body_id]
    initial_child_xpos = d.xpos.numpy()[0, child_body_id]
    initial_site_xpos = d.site_xpos.numpy()[0, child_site_id].copy()

    # Verify initial positions match MuJoCo
    _assert_eq(d.xpos.numpy()[0], mjd.xpos, "initial xpos")

    # Expected: child should be at mocap_pos + (1, 0, 0) relative offset
    _assert_eq(initial_child_xpos, [1.0, 0.0, 0.0], "initial child xpos")
    _assert_eq(initial_site_xpos, [1.5, 0.0, 0.0], "initial site xpos")

    # Update mocap_pos to a new position
    new_mocap_pos = np.array([[2.0, 3.0, 4.0]], dtype=np.float32)
    d.mocap_pos.assign(new_mocap_pos)
    mjd.mocap_pos[:] = new_mocap_pos

    # Run kinematics again - this is the critical test
    # Before the fix, this would compute child positions based on the OLD mocap position
    mjw.kinematics(m, d)
    mujoco.mj_kinematics(mjm, mjd)

    # Check positions after update
    updated_mocap_xpos = d.xpos.numpy()[0, mocap_body_id]
    updated_child_xpos = d.xpos.numpy()[0, child_body_id]
    updated_site_xpos = d.site_xpos.numpy()[0, child_site_id]

    # Verify mocap body moved to new position
    _assert_eq(updated_mocap_xpos, new_mocap_pos[0], "Mocap body should be at new position")

    # KEY TEST: Child body should be at new_mocap_pos + (1, 0, 0)
    expected_child_pos = new_mocap_pos[0] + np.array([1.0, 0.0, 0.0])
    _assert_eq(updated_child_xpos, expected_child_pos, "Child body should be offset from NEW mocap position")

    # Site should also be correctly positioned relative to new mocap position
    expected_site_pos = new_mocap_pos[0] + np.array([1.5, 0.0, 0.0])
    _assert_eq(updated_site_xpos, expected_site_pos, "Site should be offset from NEW mocap position")

    # Verify matches MuJoCo reference
    _assert_eq(d.xpos.numpy()[0], mjd.xpos, "updated xpos")
    _assert_eq(d.site_xpos.numpy()[0], mjd.site_xpos, "updated site_xpos")

  @parameterized.parameters(True, False)
  def test_kinematics(self, make_data):
    """Tests kinematics."""
    # TODO(team): improve batched Model field testing (eg, body_pos, body_quat, jnt_axis)
    nworld = 2
    mjm, mjd, m, d = test_data.fixture("pendula.xml", nworld=nworld, keyframe=0)
    if make_data:
      mjd = mujoco.MjData(mjm)
      d = mjw.make_data(mjm, nworld=nworld)

    for arr in (d.xpos, d.xipos, d.xquat, d.xiquat, d.xanchor, d.xaxis, d.site_xpos, d.site_xquat):
      arr_view = arr[:, 1:]  # skip world body
      arr_view.fill_(wp.inf)

    qpos = mjm.key_qpos[0]
    mocap_pos = mjm.key_mpos[0]
    mocap_quat = mjm.key_mquat[0]

    mjd.qpos[:] = qpos
    mjd.mocap_pos[:] = mocap_pos.reshape((mjm.nmocap, 3))
    mjd.mocap_quat[:] = mocap_quat.reshape((mjm.nmocap, 4))

    wp.copy(d.qpos, wp.array(np.tile(qpos, (nworld, 1)), shape=(nworld, mjm.nq), dtype=float))
    wp.copy(d.mocap_pos, wp.array(np.tile(mocap_pos, (nworld, 1)), shape=(nworld, mjm.nmocap), dtype=wp.vec3))
    wp.copy(d.mocap_quat, wp.array(np.tile(mocap_quat, (nworld, 1)), shape=(nworld, mjm.nmocap), dtype=wp.quat))

    mujoco.mj_kinematics(mjm, mjd)
    mjw.kinematics(m, d)

    for i in range(nworld):
      _assert_eq(d.xanchor.numpy()[i], mjd.xanchor, "xanchor")
      _assert_eq(d.xaxis.numpy()[i], mjd.xaxis, "xaxis")
      _assert_eq(d.xpos.numpy()[i], mjd.xpos, "xpos")
      _assert_eq(d.xquat.numpy()[i], mjd.xquat, "xquat")
      _assert_eq(test_data.quat_to_mat(d.xquat.numpy()[i]), mjd.xmat.reshape((-1, 3, 3)), "xmat")
      _assert_eq(d.xipos.numpy()[i], mjd.xipos, "xipos")
      _assert_eq(test_data.quat_to_mat(d.xiquat.numpy()[i]), mjd.ximat.reshape((-1, 3, 3)), "ximat")
      _assert_eq(d.geom_xpos.numpy()[i], mjd.geom_xpos, "geom_xpos")
      _assert_eq(test_data.quat_to_mat(d.geom_xquat.numpy()[i]), mjd.geom_xmat.reshape((-1, 3, 3)), "geom_xmat")
      _assert_eq(d.site_xpos.numpy()[i], mjd.site_xpos, "site_xpos")
      _assert_eq(test_data.quat_to_mat(d.site_xquat.numpy()[i]), mjd.site_xmat.reshape((-1, 3, 3)), "site_xmat")
      _assert_eq(d.mocap_pos.numpy()[i], mjd.mocap_pos, "mocap_pos")
      _assert_eq(d.mocap_quat.numpy()[i], mjd.mocap_quat, "mocap_quat")

  @parameterized.parameters(1, 2)
  def test_kinematics_phases(self, nworld):
    """Tests kinematics1 and kinematics2 phases."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body pos=".2 -.3 .4" euler="10 20 -15">
            <joint pos=".03 .02 .01" axis=".2 .7 .5"/>
            <inertial pos=".1 .03 -.02" euler="20 -10 30" mass="1" diaginertia=".02 .03 .04"/>
            <geom type="box" size=".05 .1 .15" pos=".1 -.1 .2" euler="5 10 15"/>
            <site pos=".2 .1 -.1" euler="-10 20 5"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qpos = np.array([[0.35], [-0.45]], dtype=np.float32)[:nworld]
    d.qpos.assign(qpos)

    refs = []
    for world in range(nworld):
      ref = mujoco.MjData(mjm)
      ref.qpos[:] = qpos[world]
      mujoco.mj_kinematics(mjm, ref)
      refs.append(ref)

    # Skip constant worldbody frames initialized by make_data.
    for arr in (d.xpos, d.xquat, d.xipos, d.xiquat):
      arr[:, 1:].fill_(wp.inf)
    for arr in (d.xanchor, d.xaxis, d.geom_xpos, d.geom_xquat, d.site_xpos, d.site_xquat):
      arr.fill_(wp.inf)

    # Phase 1 computes body poses and joint anchors/axes without touching the other frames.
    smooth.kinematics1(m, d)
    for arr in (d.xipos[:, 1:], d.xiquat[:, 1:], d.geom_xpos, d.geom_xquat, d.site_xpos, d.site_xquat):
      self.assertTrue(np.isinf(arr.numpy()).all())

    # Copy the snapshots because numpy() can return a view of CPU arrays.
    xpos, xquat = d.xpos.numpy().copy(), d.xquat.numpy().copy()
    xanchor, xaxis = d.xanchor.numpy().copy(), d.xaxis.numpy().copy()
    np.testing.assert_allclose(xpos, [ref.xpos for ref in refs], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(xquat, [ref.xquat for ref in refs], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(xanchor, [ref.xanchor for ref in refs], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(xaxis, [ref.xaxis for ref in refs], rtol=1e-5, atol=1e-5)

    # Phase 2 computes inertial, geom, and site frames from body poses without reading qpos.
    d.qpos.fill_(wp.inf)
    smooth.kinematics2(m, d)
    for arr, before in ((d.xpos, xpos), (d.xquat, xquat), (d.xanchor, xanchor), (d.xaxis, xaxis)):
      np.testing.assert_array_equal(arr.numpy(), before)

    xipos, xiquat = d.xipos.numpy(), d.xiquat.numpy()
    geom_xpos, geom_xquat = d.geom_xpos.numpy(), d.geom_xquat.numpy()
    site_xpos, site_xquat = d.site_xpos.numpy(), d.site_xquat.numpy()
    np.testing.assert_allclose(xipos, [ref.xipos for ref in refs], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(xiquat, [ref.xiquat for ref in refs], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(geom_xpos, [ref.geom_xpos for ref in refs], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(geom_xquat, [ref.geom_xquat for ref in refs], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(site_xpos, [ref.site_xpos for ref in refs], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(site_xquat, [ref.site_xquat for ref in refs], rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(xquat[0], xquat[1]))
      self.assertFalse(np.allclose(site_xpos[0], site_xpos[1]))

  @parameterized.parameters(1, 2)
  def test_kinematics_lanes(self, nworld):
    """Tests kinematics with lanes; on the CPU, lanes only cooperate with blocks enabled."""
    with mock.patch.object(wp.config, "enable_cpu_blocks", True):
      mjm, _, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option>
            <flag sleep="enable"/>
          </option>
          <worldbody>
            <body mocap="true" pos=".1 .2 .3">
              <body pos=".1 0 0">
                <joint axis="0 1 0"/>
                <geom size=".05"/>
              </body>
            </body>
            <body pos="0 0 1">
              <freejoint/>
              <geom size=".1"/>
              <body pos=".2 0 0" euler="10 20 30">
                <joint type="slide" axis="1 0 0"/>
                <joint pos=".01 .02 .03" axis="0 1 0"/>
                <joint/>
                <geom size=".05" pos=".1 0 0"/>
                <body pos="0 .2 0">
                  <joint type="ball" pos=".03 0 0"/>
                  <geom size=".05"/>
                </body>
                <body pos="0 -.2 0">
                  <geom size=".05"/>
                  <replicate count="260" offset="0 0 .01">
                    <body pos=".1 0 0">
                      <joint axis="1 0 0"/>
                      <geom size=".01"/>
                    </body>
                  </replicate>
                </body>
              </body>
            </body>
            <replicate count="16" offset="0 .1 0">
              <body>
                <joint type="slide"/>
                <joint/>
                <geom size=".01"/>
              </body>
            </replicate>
            <body pos="1 0 1">
              <freejoint/>
              <geom size=".1"/>
            </body>
          </worldbody>
        </mujoco>
        """,
        nworld=nworld,
      )
      # the 260 replicated bodies overflow a chunk of lanes, which then overflows its parent's chunk
      self.assertLen(m.kinematics_lanes, 3)
      # the root bodies need two groups, which share a thread block and are padded
      lanes = m.kinematics_lanes[0]
      self.assertEqual(lanes.lane.shape[0], 2 * lanes.group)
      self.assertTrue((lanes.lane.numpy()[:, 0] == -1).any())

      rng = np.random.default_rng(0)
      qpos = (mjm.qpos0 + 0.3 * rng.standard_normal((nworld, mjm.nq))).astype(np.float32)
      d.qpos.assign(qpos)
      # a mocap quat is normalized before the bodies below it use it
      mocap_quat = np.tile(np.array([[1.4, 0.2, -0.6, 0.8]], dtype=np.float32), (nworld, 1, 1))
      d.mocap_quat.assign(mocap_quat)

      # the last tree is asleep and keeps its frames
      tree_awake = np.ones((nworld, mjm.ntree), dtype=np.int32)
      tree_awake[:, -1] = 0
      d.tree_awake.assign(tree_awake)
      body_awake = mjm.body_treeid != mjm.ntree - 1
      jnt_awake = body_awake[mjm.jnt_bodyid]

      for arr in (d.xpos, d.xquat):
        arr[:, 1:].fill_(wp.inf)
      for arr in (d.xanchor, d.xaxis):
        arr.fill_(wp.inf)

      smooth._kinematics_lanes_launch(m, d)

      xpos, xquat, xanchor, xaxis = d.xpos.numpy(), d.xquat.numpy(), d.xanchor.numpy(), d.xaxis.numpy()
      for world in range(nworld):
        ref = mujoco.MjData(mjm)
        ref.qpos[:] = qpos[world]
        ref.mocap_quat[:] = mocap_quat[world]
        mujoco.mj_kinematics(mjm, ref)
        for arr, expected in ((xpos, ref.xpos), (xquat, ref.xquat)):
          np.testing.assert_allclose(arr[world][body_awake], expected[body_awake], rtol=1e-5, atol=1e-5)
          self.assertTrue(np.isinf(arr[world][~body_awake]).all())
        for arr, expected in ((xanchor, ref.xanchor), (xaxis, ref.xaxis)):
          np.testing.assert_allclose(arr[world][jnt_awake], expected[jnt_awake], rtol=1e-5, atol=1e-5)
          self.assertTrue(np.isinf(arr[world][~jnt_awake]).all())
      if nworld == 2:
        self.assertFalse(np.allclose(xquat[0][body_awake], xquat[1][body_awake]))

  @parameterized.parameters(False, True)
  def test_kinematics_quat_normalization(self, use_lanes):
    """Tests that kinematics snaps zero and sub-MJ_MINVAL quaternions to (1, 0, 0, 0)."""
    # Batch degenerate, near-threshold, and unnormalized quaternions across worlds.
    quats = (
      (0.0, 0.0, 0.0, 0.0),
      (0.0, 1e-20, 0.0, 0.0),
      (0.0, 1e-16, 0.0, 0.0),
      (1e-14, 0.0, 1e-14, 0.0),
      (1.0, 2.0, -3.0, 4.0),
    )
    ctx = mock.patch.object(wp.config, "enable_cpu_blocks", True) if use_lanes else contextlib.nullcontext()
    with ctx:
      mjm, _, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <worldbody>
            <body mocap="true">
              <geom size="0.1"/>
              <body pos="1 0 0">
                <geom size="0.05"/>
              </body>
            </body>
            <body pos="0 0 1">
              <freejoint/>
              <geom size="0.1"/>
              <body pos="0.2 0 0">
                <joint type="ball" pos="0.05 0 0"/>
                <geom size="0.05"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """,
        nworld=len(quats),
      )

      qpos = d.qpos.numpy().copy()
      mocap_quat = d.mocap_quat.numpy().copy()
      qpos[:, 3:7] = quats
      qpos[:, 7:11] = quats
      mocap_quat[:, 0] = quats
      d.qpos.assign(qpos)
      d.mocap_quat.assign(mocap_quat)

      # Skip constant worldbody frames initialized by make_data.
      for arr in (d.xpos, d.xquat):
        arr[:, 1:].fill_(wp.inf)
      for arr in (d.xanchor, d.xaxis):
        arr.fill_(wp.inf)

      if use_lanes:
        self.assertTrue(m.kinematics_lanes)
        self.assertGreater(m.kinematics_lanes[0].ancestorid.shape[0], 0)
        smooth._kinematics_lanes_launch(m, d)
      else:
        # Force the branch traversal on CUDA as well as CPU.
        m.kinematics_lanes = ()
        mjw.kinematics(m, d)

      xpos, xquat, xanchor, xaxis = d.xpos.numpy(), d.xquat.numpy(), d.xanchor.numpy(), d.xaxis.numpy()
      expected_identity = np.broadcast_to([1.0, 0.0, 0.0, 0.0], (mjm.nbody - 1, 4))
      for w, quat in enumerate(quats):
        if np.linalg.norm(quat) < types.MJ_MINVAL:
          np.testing.assert_array_equal(xquat[w, 1:], expected_identity)
        ref = mujoco.MjData(mjm)
        ref.qpos[:] = qpos[w]
        ref.mocap_quat[:] = mocap_quat[w]
        mujoco.mj_kinematics(mjm, ref)
        np.testing.assert_allclose(xpos[w], ref.xpos, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xquat[w], ref.xquat, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xanchor[w], ref.xanchor, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xaxis[w], ref.xaxis, rtol=1e-5, atol=1e-5)

      self.assertFalse(np.allclose(xquat[0], xquat[3]))
      self.assertFalse(np.allclose(xquat[0], xquat[4]))

  @parameterized.named_parameters(_tree_cases())
  def test_com_pos(self, model):
    """Tests com_pos."""
    _, mjd, m, d = _tree_fixture(model)

    for arr in (d.subtree_com, d.cinert, d.cdof):
      arr.fill_(wp.inf)

    mjw.com_pos(m, d)
    _assert_eq(d.subtree_com.numpy()[0], mjd.subtree_com, "subtree_com")
    _assert_eq(d.cinert.numpy()[0], mjd.cinert, "cinert")
    _assert_eq(d.cdof.numpy()[0], mjd.cdof, "cdof")

  @parameterized.parameters(1, 2)
  def test_com_pos_massless_subtree(self, nworld):
    """Tests com_pos for a subtree without mass."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body pos="0 0 1">
            <joint type="hinge" axis="0 1 0"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .5 0 0"/>
            <body name="massless" pos=".5 0 0">
              <site name="site"/>
            </body>
          </body>
        </worldbody>
        <keyframe>
          <key qpos=".5"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mujoco.mj_resetDataKeyframe(mjm, mjd1, 0)
      qpos = d.qpos.numpy()
      qpos[1] += 0.5
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mjds.append(mjd1)
      mjw.kinematics(m, d)
      for w in range(nworld):
        mujoco.mj_kinematics(mjm, mjds[w])

    d.subtree_com.fill_(wp.inf)
    mjw.com_pos(m, d)

    subtree_com = d.subtree_com.numpy()
    for w in range(nworld):
      mujoco.mj_comPos(mjm, mjds[w])
      _assert_eq(subtree_com[w], mjds[w].subtree_com, f"subtree_com_world_{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(subtree_com[0], subtree_com[1]))

  def test_camlight(self):
    """Tests camlight."""
    _, mjd, m, d = test_data.fixture("pendula.xml")

    d.cam_xpos.fill_(wp.inf)
    d.cam_xmat.fill_(wp.inf)
    d.light_xpos.fill_(wp.inf)
    d.light_xdir.fill_(wp.inf)

    mjw.camlight(m, d)
    _assert_eq(d.cam_xpos.numpy()[0], mjd.cam_xpos, "cam_xpos")
    _assert_eq(d.cam_xmat.numpy()[0], mjd.cam_xmat.reshape((-1, 3, 3)), "cam_xmat")
    _assert_eq(d.light_xpos.numpy()[0], mjd.light_xpos, "light_xpos")
    _assert_eq(d.light_xdir.numpy()[0], mjd.light_xdir, "light_xdir")

  @parameterized.parameters(1, 2)
  def test_camlight_normalization_fallback(self, nworld):
    """Tests target camera and light normalization fallbacks."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="target">
            <joint type="slide" axis="0 1 0"/>
            <geom size=".1"/>
          </body>
          <camera mode="targetbody" target="target" pos="0 0 1"/>
          <camera mode="targetbody" target="target"/>
          <light mode="targetbody" target="target"/>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1, 0] = 0.25
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mujoco.mj_kinematics(mjm, mjd1)
      mujoco.mj_comPos(mjm, mjd1)
      mujoco.mj_camlight(mjm, mjd1)
      mjds.append(mjd1)
      mjw.kinematics(m, d)
      mjw.com_pos(m, d)

    d.cam_xpos.fill_(wp.inf)
    d.cam_xmat.fill_(wp.inf)
    d.light_xpos.fill_(wp.inf)
    d.light_xdir.fill_(wp.inf)
    mjw.camlight(m, d)

    cam_xpos = d.cam_xpos.numpy()
    cam_xmat = d.cam_xmat.numpy()
    light_xpos = d.light_xpos.numpy()
    light_xdir = d.light_xdir.numpy()
    for w in range(nworld):
      _assert_eq(cam_xpos[w], mjds[w].cam_xpos, f"cam_xpos_world_{w}")
      _assert_eq(cam_xmat[w], mjds[w].cam_xmat.reshape((-1, 3, 3)), f"cam_xmat_world_{w}")
      _assert_eq(light_xpos[w], mjds[w].light_xpos, f"light_xpos_world_{w}")
      _assert_eq(light_xdir[w], mjds[w].light_xdir, f"light_xdir_world_{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(cam_xmat[0], cam_xmat[1]))
      self.assertFalse(np.allclose(light_xdir[0], light_xdir[1]))

  @parameterized.named_parameters(
    _tree_cases(("sparse", mujoco.mjtJacobian.mjJAC_SPARSE), ("dense", mujoco.mjtJacobian.mjJAC_DENSE))
  )
  def test_crb(self, jacobian, model):
    """Tests crb."""
    mjm, mjd, m, d = _tree_fixture(model, overrides={"opt.jacobian": jacobian})

    d.crb.fill_(wp.inf)
    d.M.fill_(wp.inf)

    mjw.crb(m, d)
    _assert_eq(d.crb.numpy()[0], mjd.crb, "crb")

    _assert_eq(d.M.numpy()[0], mjd.M, "M")

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  def test_factor_m(self, jacobian):
    """Tests factor_m."""
    mjm, mjd, m, d = test_data.fixture("pendula.xml", overrides={"opt.jacobian": jacobian})

    d.qLDiagInv.fill_(wp.inf)
    d.qLD.fill_(wp.inf)

    mjw.factor_m(m, d)

    # qLD layout is per-block, independent of is_sparse (which selects only the constraint
    # Jacobian/Hessian layout). A packed dense region is not MuJoCo's LDL, so verify via solve;
    # a pure sparse model can compare the LDL factor directly.
    if m.M_tiles:
      # packed block Cholesky: factor layout differs from LDL, so verify it solves correctly
      ref = np.zeros((1, mjm.nv))
      mujoco.mj_solveM(mjm, mjd, ref, np.tile(mjd.qfrc_smooth, (1, 1)))
      res = wp.zeros((1, mjm.nv), dtype=float)
      mjw.solve_m(m, d, res, d.qfrc_smooth)
      _assert_eq(res.numpy()[0], ref[0], "M \\ qfrc_smooth (block-dense)")
    else:
      _assert_eq(d.qLD.numpy()[0], mjd.qLD, "qLD (sparse)")
      _assert_eq(d.qLDiagInv.numpy()[0], mjd.qLDiagInv, "qLDiagInv")

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  def test_solve_m(self, jacobian):
    """Tests solve_m."""
    mjm, mjd, m, d = test_data.fixture("pendula.xml", overrides={"opt.jacobian": jacobian})

    qfrc_smooth = np.tile(mjd.qfrc_smooth, (1, 1))
    qacc_smooth = np.zeros(shape=(1, mjm.nv), dtype=float)
    mujoco.mj_solveM(mjm, mjd, qacc_smooth, qfrc_smooth)

    d.qacc_smooth.fill_(wp.inf)

    mjw.solve_m(m, d, d.qacc_smooth, d.qfrc_smooth)
    _assert_eq(d.qacc_smooth.numpy()[0], qacc_smooth[0], "qacc_smooth")

  @parameterized.parameters(1, 2)
  def test_world_sums_many_trees(self, nworld):
    """Tests ordered world sums across chunk boundaries and nontrivial mass-matrix rows."""
    bodies = "".join(
      f'<body pos="{i % 23 * 0.1} {i // 23 * 0.1} 0"><joint type="slide"/><geom size=".0{1 + i % 9}"/></body>'
      for i in range(519)
    )
    chain = (
      '<body pos="0 0 5"><joint/><geom size=".1"/>'
      '<body pos="1 0 0"><joint axis="1 0 0"/><geom size=".1"/>'
      '<body pos="0 1 0"><joint/><geom size=".5"/></body></body></body>'
    )
    mjm, mjd, m, d = test_data.fixture(
      xml=f"<mujoco><worldbody>{chain}{bodies}</worldbody></mujoco>",
      qpos_noise=0.3,
      qvel_noise=1.0,
      nworld=nworld,
    )
    mjds = [mjd]
    if nworld == 2:
      qpos, qvel = d.qpos.numpy(), d.qvel.numpy()
      qpos[1] += 0.8
      qvel[1] += 0.5
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjd1 = mujoco.MjData(mjm)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = qvel[1]
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)
      mjw.forward(m, d)

    for mjd_w in mjds:
      mujoco.mj_rnePostConstraint(mjm, mjd_w)
    inertia_scale = wp.full(d.nworld, wp.inf, dtype=float)
    for arr in (d.subtree_com, d.M, d.cfrc_int):
      arr.fill_(wp.inf)

    mjw.com_pos(m, d)
    mjw.crb(m, d)
    mjw.rne_postconstraint(m, d)
    solver.launch_inertia_scale(m, d.M, inertia_scale)

    subtree_com = d.subtree_com.numpy()[:, 0]
    cfrc_int = d.cfrc_int.numpy()[:, 0]
    iscale = inertia_scale.numpy()
    for w, mjd_w in enumerate(mjds):
      _assert_eq(subtree_com[w], mjd_w.subtree_com[0], f"subtree_com_world_{w}")
      _assert_eq(cfrc_int[w], mjd_w.cfrc_int[0], f"cfrc_int_world_{w}")
      _assert_eq(iscale[w], 1.0 / mjd_w.M[mjm.M_rowadr + mjm.M_rownnz - 1].sum(), f"inertia_scale_world_{w}")
    if nworld == 2:
      self.assertFalse(np.allclose(subtree_com[0], subtree_com[1]))
      self.assertFalse(np.allclose(cfrc_int[0], cfrc_int[1]))
      self.assertFalse(np.allclose(iscale[0], iscale[1]))

  @parameterized.named_parameters(_tree_cases(("gravity", 0), ("nogravity", DisableBit.GRAVITY)))
  def test_rne(self, gravity, model):
    """Tests rne."""
    _, mjd, m, d = _tree_fixture(model, overrides={"opt.disableflags": DisableBit.CONTACT | gravity})

    d.qfrc_bias.fill_(wp.inf)

    mjw.rne(m, d)
    _assert_eq(d.qfrc_bias.numpy()[0], mjd.qfrc_bias, "qfrc_bias")

  @parameterized.parameters(1, 2)
  def test_rne_sleep_multi_tree_static_base(self, nworld):
    """Tests rne skips sleeping descendants under a static body parenting multiple trees."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag contact="disable" sleep="enable"/>
        </option>
        <worldbody>
          <body name="base" pos="0.2 -0.1 0.5">
            <geom size="0.05" mass="0.5"/>
            <body name="link0" pos="0 0 0.2">
              <joint axis="0 1 0"/>
              <geom pos="0.15 0 0" size="0.05" mass="1.2"/>
            </body>
            <body name="sub_base" pos="0.4 0 0">
              <geom size="0.05" mass="0.7"/>
              <body name="link1" pos="0 0 0.2">
                <joint axis="0 1 0"/>
                <geom pos="0.2 0 0" size="0.05" mass="1.5"/>
                <body name="link1_child" pos="0.2 0 0">
                  <joint axis="1 0 0"/>
                  <geom pos="0 0.1 0" size="0.04" mass="0.8"/>
                </body>
              </body>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    base = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "base")
    link0 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "link0")
    sub_base = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "sub_base")
    link1 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "link1")
    link1_child = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "link1_child")
    subtree_treeid = m.body_subtree_treeid.numpy()
    self.assertEqual(subtree_treeid[base], -1)
    self.assertEqual(subtree_treeid[sub_base], 1)

    # Populate pre-sleep static body cacc (-gravity) before putting trees to sleep.
    mjw.rne(m, d)

    # Sleep tree 1 in world 0 and tree 0 in world 1 with distinct awake states.
    tree_awake = np.array([[1, 0], [0, 1]][:nworld], dtype=np.int32)
    qpos = np.zeros((nworld, mjm.nq), dtype=np.float32)
    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qpos[0, 0] = 0.3
    qvel[0, 0] = 1.5
    if nworld == 2:
      qpos[1, 1:] = [-0.4, 0.5]
      qvel[1, 1:] = [-1.2, 0.8]
    d.tree_awake.assign(tree_awake)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.com_vel(m, d)

    scratch = wp.empty((nworld, m.nbody), dtype=wp.spatial_vector)

    def _run_rne_with_nan_scratch():
      d.cfrc_int.fill_(wp.inf)
      d.qfrc_bias.fill_(wp.inf)
      scratch.fill_(wp.nan)
      mjw.rne(m, d, cfrc_int_in=scratch)

    # Compute MuJoCo C reference via mj_rnePostConstraint with zero qacc and no external forces.
    mjds = []
    for w in range(nworld):
      mjd_ref = mujoco.MjData(mjm)
      mjd_ref.qpos[:] = qpos[w]
      mjd_ref.qvel[:] = qvel[w]
      mujoco.mj_forward(mjm, mjd_ref)
      mjd_ref.qacc[:] = 0.0
      mujoco.mj_rnePostConstraint(mjm, mjd_ref)
      mjds.append(mjd_ref)

    _run_rne_with_nan_scratch()
    cfrc_int = d.cfrc_int.numpy()
    qfrc_bias = d.qfrc_bias.numpy()
    for w, mjd_ref in enumerate(mjds):
      # mj_rne accumulates only awake and static bodies (body_awake_ind), omitting sleeping trees.
      sleeping_root = link1 if tree_awake[w, 0] else link0
      expected_base = mjd_ref.cfrc_int[base] - mjd_ref.cfrc_int[sleeping_root]
      np.testing.assert_allclose(cfrc_int[w, base], expected_base, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(cfrc_int[w, 0], expected_base, rtol=1e-5, atol=1e-5)
      awake_bodies = (link0,) if tree_awake[w, 0] else (sub_base, link1, link1_child)
      skipped_bodies = (sub_base, link1, link1_child) if tree_awake[w, 0] else (link0,)
      for b in awake_bodies:
        np.testing.assert_allclose(cfrc_int[w, b], mjd_ref.cfrc_int[b], rtol=1e-5, atol=1e-5)
      for b in skipped_bodies:
        self.assertTrue(np.all(np.isinf(cfrc_int[w, b])))
      awake_dofs = tree_awake[w, mjm.dof_treeid] == 1
      np.testing.assert_allclose(qfrc_bias[w, awake_dofs], mjd_ref.qfrc_bias[awake_dofs], rtol=1e-5, atol=1e-5)
      self.assertTrue(np.all(np.isinf(qfrc_bias[w, ~awake_dofs])))

    if nworld == 2:
      self.assertFalse(np.allclose(cfrc_int[0, base], cfrc_int[1, base]))

    # With all child trees asleep, only static bodies remain in the base subtree sum.
    d.tree_awake.zero_()
    _run_rne_with_nan_scratch()
    cfrc_int_asleep = d.cfrc_int.numpy()
    for w, mjd_ref in enumerate(mjds):
      expected_static = mjd_ref.cfrc_int[base] - mjd_ref.cfrc_int[link0] - mjd_ref.cfrc_int[link1]
      np.testing.assert_allclose(cfrc_int_asleep[w, base], expected_static, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(cfrc_int_asleep[w, 0], expected_static, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(_tree_cases(("gravity", 0), ("nogravity", DisableBit.GRAVITY)))
  def test_rne_postconstraint(self, gravity, model):
    """Tests rne_postconstraint."""
    mjm, mjd, m, d = _tree_fixture(model, overrides={"opt.disableflags": DisableBit.CONTACT | gravity})

    mjd.xfrc_applied = np.random.uniform(low=-0.01, high=0.01, size=mjd.xfrc_applied.shape)
    d.xfrc_applied = wp.array(np.expand_dims(mjd.xfrc_applied, axis=0), dtype=wp.spatial_vector)

    mujoco.mj_rnePostConstraint(mjm, mjd)

    for arr in (d.cacc, d.cfrc_int, d.cfrc_ext):
      arr.fill_(wp.inf)

    mjw.rne_postconstraint(m, d)

    _assert_eq(d.cacc.numpy()[0], mjd.cacc, "cacc")
    _assert_eq(d.cfrc_int.numpy()[0], mjd.cfrc_int, "cfrc_int")
    _assert_eq(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, "cfrc_ext")

    _EQUALITY = """
      <mujoco>
        <option gravity="1 1 -1">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <site name="siteworld"/>
          <body name="body0">
            <geom type="sphere" size=".1"/>
            <freejoint/>
          </body>
          <body name="body1">
            <geom type="sphere" size=".1"/>
            <site name="site1"/>
            <freejoint/>
          </body>
          <body name="body2">
            <geom type="sphere" size=".1"/>
            <freejoint/>
          </body>
          <body name="body3">
            <geom type="sphere" size=".1"/>
            <site name="site3" quat="0 1 0 0"/>
            <freejoint/>
          </body>
        </worldbody>
        <equality>
          <connect body1="body0" anchor="1 1 1"/>
          <connect site1="siteworld" site2="site1"/>
          <weld body1="body2" relpose="1 1 1 0 1 0 0"/>
          <weld site1="siteworld" site2="site3"/>
        </equality>
        <keyframe>
          <key qpos="0 0 0 1 0 0 0 1 1 1 1 0 0 0 0 0 0 1 0 0 0 1 1 1 1 0 0 0"/>
        </keyframe>
      </mujoco>
      """
    mjm, mjd, m, d = test_data.fixture(xml=_EQUALITY, qvel_noise=0.01, ctrl_noise=0.1, keyframe=0)

    mujoco.mj_rnePostConstraint(mjm, mjd)

    d.cfrc_ext.zero_()
    mjw.rne_postconstraint(m, d)

    _assert_eq(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, "cfrc_ext (equality)")

    mjm, mjd, m, d = test_data.fixture("constraints.xml", keyframe=1, overrides={"opt.disableflags": DisableBit.EQUALITY})

    mujoco.mj_rnePostConstraint(mjm, mjd)

    d.cfrc_ext.zero_()

    mjw.rne_postconstraint(m, d)

    _assert_eq(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, "cfrc_ext (contact)")

  @parameterized.parameters(1, 2)
  def test_rne_postconstraint_flex_contact(self, nworld):
    """Tests rne_postconstraint skips flex-geom and excluded contacts."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="2 2 0.1"/>
          <body name="ball" pos="0 0 0.09">
            <freejoint/>
            <geom size="0.1"/>
          </body>
          <flexcomp name="cloth" count="2 2 1" pos="0 0 0.192">
            <contact selfcollide="none"/>
          </flexcomp>
          <body name="gapped" pos="1 0 0.15">
            <freejoint/>
            <geom size="0.1" gap="0.1"/>
          </body>
          <body name="other" pos="-1 0 1">
            <freejoint/>
            <geom size="0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    ball_id = mjm.body("ball").id
    gapped_id = mjm.body("gapped").id
    other_id = mjm.body("other").id
    # Ensure the unrelated body owns the last geom so negative-index wrapping hits it.
    self.assertEqual(mjm.geom_bodyid[-1], other_id)

    con_geom = mjd.contact.geom[: mjd.ncon]
    con_efc = mjd.contact.efc_address[: mjd.ncon]
    flex_active = [i for i in range(mjd.ncon) if con_efc[i] >= 0 and con_geom[i, 0] >= 0 and con_geom[i, 1] < 0]
    self.assertNotEmpty(flex_active)
    flex_frc = np.zeros(6)
    has_flex_force = False
    for i in flex_active:
      mujoco.mj_contactForce(mjm, mjd, i, flex_frc)
      has_flex_force = has_flex_force or bool(np.any(flex_frc != 0.0))
    self.assertTrue(has_flex_force)

    # Poison excluded-contact frames to verify early exit before reading contact data.
    nacon = int(d.nacon.numpy()[0])
    excluded = np.flatnonzero(d.contact.efc_address.numpy()[:nacon, 0] < 0)
    self.assertGreater(len(excluded), 0)
    frame = d.contact.frame.numpy()
    frame[excluded] = np.nan
    d.contact.frame.assign(frame)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      mujoco.mj_forward(mjm, mjd1)
      mjd1.efc_force[: mjd1.nefc] *= 2.0
      efc_force = d.efc.force.numpy()
      efc_force[1] *= 2.0
      d.efc.force.assign(efc_force)
      mjds.append(mjd1)

    for arr in (d.cacc, d.cfrc_int, d.cfrc_ext):
      arr.fill_(wp.inf)

    mjw.rne_postconstraint(m, d)

    cacc = d.cacc.numpy()
    cfrc_ext = d.cfrc_ext.numpy()
    cfrc_int = d.cfrc_int.numpy()
    for w, mjd_w in enumerate(mjds):
      mujoco.mj_rnePostConstraint(mjm, mjd_w)
      np.testing.assert_array_equal(cfrc_ext[w, other_id], 0.0)
      np.testing.assert_array_equal(cfrc_ext[w, gapped_id], 0.0)
      self.assertTrue(np.any(cfrc_ext[w, ball_id] != 0.0))
      np.testing.assert_allclose(cacc[w], mjd_w.cacc, rtol=1e-5, atol=1e-5, err_msg=f"cacc world {w}")
      np.testing.assert_allclose(cfrc_ext[w], mjd_w.cfrc_ext, rtol=1e-5, atol=1e-5, err_msg=f"cfrc_ext world {w}")
      np.testing.assert_allclose(cfrc_int[w], mjd_w.cfrc_int, rtol=1e-5, atol=1e-5, err_msg=f"cfrc_int world {w}")

    if nworld == 2:
      self.assertFalse(np.allclose(cfrc_ext[0], cfrc_ext[1]))

  def test_rne_postconstraint_flex_only_contact(self):
    """Tests rne_postconstraint skips flex-flex contacts when ngeom is zero."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="a" count="2 2 1">
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="b" count="2 2 1" pos="0 0 0.005">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )

    self.assertEqual(mjm.ngeom, 0)
    self.assertGreater(mjd.ncon, 0)
    np.testing.assert_array_equal(mjd.contact.geom[: mjd.ncon], -1)
    self.assertTrue(np.any(mjd.contact.efc_address[: mjd.ncon] >= 0))
    self.assertTrue(np.any(mjd.efc_force[: mjd.nefc] != 0.0))

    mujoco.mj_rnePostConstraint(mjm, mjd)

    for arr in (d.cacc, d.cfrc_int, d.cfrc_ext):
      arr.fill_(wp.inf)

    mjw.rne_postconstraint(m, d)

    np.testing.assert_allclose(d.cacc.numpy()[0], mjd.cacc, rtol=1e-5, atol=1e-5, err_msg="cacc")
    np.testing.assert_allclose(d.cfrc_ext.numpy()[0], mjd.cfrc_ext, rtol=1e-5, atol=1e-5, err_msg="cfrc_ext")
    np.testing.assert_allclose(d.cfrc_int.numpy()[0], mjd.cfrc_int, rtol=1e-5, atol=1e-5, err_msg="cfrc_int")

  @parameterized.parameters(
    (
      """
      <mujoco>
        <option gravity="0 0 -1"/>
        <worldbody>
          <body name="body1">
            <geom type="box" size="0.05 0.05 0.05"/>
            <site name="sensor"/>
          </body>
          <body name="body2" pos="0 1 0">
            <joint type="free"/>
            <inertial pos="1 0 0" mass="1" diaginertia="1 1 1"/>
            <geom type="box" size="0.05 0.05 0.05" pos="1 0 0"/>
          </body>
        </worldbody>
        <equality>
          <weld body1="body1" body2="body2" solimp="0.999 0.999 0.001" solref="0.005 1"/>
        </equality>
        <sensor>
          <force site="sensor" user="0 0 2"/>
          <torque site="sensor" user="1 -1 0"/>
        </sensor>
      </mujoco>
      """,
    ),
    (
      """
      <mujoco>
        <option gravity="0 0 -1"/>
        <worldbody>
          <body name="body1" euler="0 45 0">
            <geom type="box" size="0.05 0.05 0.05"/>
            <site name="sensor" euler="0 0 90"/>
          </body>
          <body name="body2" pos="0 1 0" euler="30 30 30">
            <joint type="free"/>
            <inertial pos="1 0 0" mass="1" diaginertia="1 1 1"/>
            <geom type="box" size="0.05 0.05 0.05" pos="1 0 0"/>
          </body>
        </worldbody>
        <equality>
          <weld body1="body1" body2="body2" torquescale="4" solimp="0.999 0.999 0.001" solref="0.005 1"/>
        </equality>
        <sensor>
          <force site="sensor" user="0 1.41421356237 1.41421356237"/>
          <torque site="sensor" user="-0.75 -1.166386108 1.166386108"/>
        </sensor>
      </mujoco>
      """,
    ),
  )
  def test_rne_post_weld_force_torque_lever(self, xml):
    """Tests force and torque sensor readings on weld lever models."""
    mjm, _, m, d = test_data.fixture(xml=xml)

    with wp.ScopedCapture() as capture:
      mjw.step(m, d)

    for _ in range(20):
      wp.capture_launch(capture.graph)

    _assert_eq(d.sensordata.numpy()[0], mjm.sensor_user.flatten(), "weld force/torque sensor readings")

  @parameterized.parameters(
    "spring",
    "limit",
    "limit_lower",
    "actuator",
    "frictionloss",
    "equality",
    "pulley",
    "wrap",
    "fixed_slide",
  )
  def test_rne_postconstraint_tendon(self, name):
    """Tests rne_postconstraint on models with spatial and fixed tendons."""
    tendon_xmls = {
      "spring": """
        <mujoco>
          <option gravity="0 0 -1"/>
          <worldbody>
            <body name="fixed">
              <body name="fixedend"><site name="fixedend"/></body>
            </body>
            <body name="mass" pos="0 0 -0.5">
              <freejoint/>
              <geom type="box" size="0.05 0.05 0.05" mass="1"/>
              <site name="mass"/>
              <body name="massend"><site name="massend"/></body>
            </body>
          </worldbody>
          <tendon>
            <spatial name="rope" springlength="0.5" stiffness="100" damping="20">
              <site site="fixedend"/>
              <site site="massend"/>
            </spatial>
          </tendon>
          <sensor>
            <force site="fixedend" user="0 0 1"/>
            <force site="massend" user="0 0 -1"/>
            <force site="mass" user="0 0 0"/>
          </sensor>
        </mujoco>
      """,
      "limit": """
        <mujoco>
          <option gravity="0 0 -1"/>
          <worldbody>
            <body name="fixed">
              <body name="fixedend"><site name="fixedend"/></body>
            </body>
            <body name="mass" pos="0 0 -0.5">
              <freejoint/>
              <geom type="box" size="0.05 0.05 0.05" mass="1"/>
              <site name="mass"/>
              <body name="massend"><site name="massend"/></body>
            </body>
          </worldbody>
          <tendon>
            <spatial name="rope" limited="true" range="0 0.5">
              <site site="fixedend"/>
              <site site="massend"/>
            </spatial>
          </tendon>
          <sensor>
            <force site="fixedend" user="0 0 1"/>
            <force site="massend" user="0 0 -1"/>
            <force site="mass" user="0 0 0"/>
          </sensor>
        </mujoco>
      """,
      "limit_lower": """
        <mujoco>
          <option gravity="0 0 1"/>
          <worldbody>
            <body name="fixed">
              <body name="fixedend"><site name="fixedend"/></body>
            </body>
            <body name="mass" pos="0 0 -0.5">
              <freejoint/>
              <geom type="box" size="0.05 0.05 0.05" mass="1"/>
              <site name="mass"/>
              <body name="massend"><site name="massend"/></body>
            </body>
          </worldbody>
          <tendon>
            <spatial name="rope" limited="true" range="0.6 1.0">
              <site site="fixedend"/>
              <site site="massend"/>
            </spatial>
          </tendon>
          <sensor>
            <force site="fixedend" user="0 0 -1"/>
            <force site="massend" user="0 0 1"/>
            <force site="mass" user="0 0 0"/>
          </sensor>
        </mujoco>
      """,
      "actuator": """
        <mujoco>
          <option gravity="0 0 -1"/>
          <worldbody>
            <body name="fixed">
              <body name="fixedend"><site name="fixedend"/></body>
            </body>
            <body name="mass" pos="0 0 -0.5">
              <freejoint/>
              <geom type="box" size="0.05 0.05 0.05" mass="1"/>
              <site name="mass"/>
              <body name="massend"><site name="massend"/></body>
            </body>
          </worldbody>
          <tendon>
            <spatial name="rope">
              <site site="fixedend"/>
              <site site="massend"/>
            </spatial>
          </tendon>
          <actuator>
            <general tendon="rope" biastype="affine" biasprm="-1"/>
          </actuator>
          <sensor>
            <force site="fixedend" user="0 0 1"/>
            <force site="massend" user="0 0 -1"/>
            <force site="mass" user="0 0 0"/>
          </sensor>
        </mujoco>
      """,
      "frictionloss": """
        <mujoco>
          <option gravity="0 0 -1"/>
          <worldbody>
            <body name="fixed">
              <body name="fixedend"><site name="fixedend"/></body>
            </body>
            <body name="mass" pos="0 0 -0.5">
              <freejoint/>
              <geom type="box" size="0.05 0.05 0.05" mass="1"/>
              <site name="mass"/>
              <body name="massend"><site name="massend"/></body>
            </body>
          </worldbody>
          <tendon>
            <spatial name="rope" frictionloss="2">
              <site site="fixedend"/>
              <site site="massend"/>
            </spatial>
          </tendon>
          <sensor>
            <force site="fixedend" user="0 0 1"/>
            <force site="massend" user="0 0 -1"/>
            <force site="mass" user="0 0 0"/>
          </sensor>
        </mujoco>
      """,
      "equality": """
        <mujoco>
          <option gravity="0 0 -1"/>
          <worldbody>
            <body name="fixed">
              <body name="fixedend"><site name="fixedend"/></body>
            </body>
            <body name="mass" pos="0 0 -0.5">
              <freejoint/>
              <geom type="box" size="0.05 0.05 0.05" mass="1"/>
              <site name="mass"/>
              <body name="massend"><site name="massend"/></body>
            </body>
          </worldbody>
          <tendon>
            <spatial name="rope">
              <site site="fixedend"/>
              <site site="massend"/>
            </spatial>
          </tendon>
          <equality>
            <tendon tendon1="rope"/>
          </equality>
          <sensor>
            <force site="fixedend" user="0 0 1"/>
            <force site="massend" user="0 0 -1"/>
            <force site="mass" user="0 0 0"/>
          </sensor>
        </mujoco>
      """,
      "pulley": """
        <mujoco>
          <option gravity="0 0 -1"/>
          <worldbody>
            <body name="fixed">
              <body name="fixedend1"><site name="fixedend1"/></body>
              <body name="fixedend2" pos="1 0 0"><site name="fixedend2"/></body>
            </body>
            <body name="mass1" pos="0 0 -0.5">
              <freejoint/>
              <geom type="box" size="0.05 0.05 0.05" mass="1"/>
              <body name="massend1"><site name="massend1"/></body>
            </body>
            <body name="mass2" pos="1 0 -0.5">
              <freejoint/>
              <geom type="box" size="0.05 0.05 0.05" mass="0.5"/>
              <body name="massend2"><site name="massend2"/></body>
            </body>
          </worldbody>
          <tendon>
            <spatial name="rope">
              <site site="massend1"/>
              <site site="fixedend1"/>
              <pulley divisor="2"/>
              <site site="fixedend2"/>
              <site site="massend2"/>
            </spatial>
          </tendon>
          <equality>
            <tendon tendon1="rope"/>
          </equality>
          <sensor>
            <force site="fixedend1" user="0 0 1"/>
            <force site="fixedend2" user="0 0 0.5"/>
            <force site="massend1" user="0 0 -1"/>
            <force site="massend2" user="0 0 -0.5"/>
          </sensor>
        </mujoco>
      """,
      "wrap": """
        <mujoco>
          <option gravity="0 0 -1"/>
          <worldbody>
            <body name="pulley">
              <geom name="cylinder" type="cylinder" size="0.1 0.05" euler="90 0 0" mass="0"/>
              <site name="pulley"/>
              <site name="side" pos="0 0 0.2"/>
            </body>
            <body name="mass1" pos="-0.1 0 -0.5">
              <joint type="free" damping="1"/>
              <geom type="box" size="0.05 0.05 0.05" mass="1"/>
              <body name="massend1"><site name="massend1"/></body>
            </body>
            <body name="mass2" pos="0.1 0 -0.5">
              <joint type="free" damping="1"/>
              <geom type="box" size="0.05 0.05 0.05" mass="1"/>
              <body name="massend2"><site name="massend2"/></body>
            </body>
          </worldbody>
          <tendon>
            <spatial name="rope">
              <site site="massend1"/>
              <geom geom="cylinder" sidesite="side"/>
              <site site="massend2"/>
            </spatial>
          </tendon>
          <equality>
            <tendon tendon1="rope"/>
          </equality>
          <sensor>
            <force site="pulley" user="0 0 2"/>
            <torque site="pulley" user="0 0 0"/>
            <force site="massend1" user="0 0 -1"/>
            <force site="massend2" user="0 0 -1"/>
          </sensor>
        </mujoco>
      """,
      "fixed_slide": """
        <mujoco>
          <option gravity="0 0 -1"/>
          <worldbody>
            <body name="fixed">
              <body name="slider">
                <joint name="slide" type="slide" axis="0 0 1"/>
                <geom type="box" size="0.05 0.05 0.05" mass="1"/>
                <site name="sensor"/>
              </body>
            </body>
          </worldbody>
          <tendon>
            <fixed name="spring" stiffness="100" damping="20">
              <joint joint="slide" coef="1"/>
            </fixed>
          </tendon>
          <sensor>
            <force site="sensor" user="0 0 1"/>
          </sensor>
        </mujoco>
      """,
    }

    xml = tendon_xmls[name]
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=2)
    while mjd.time < 10.0:
      mujoco.mj_step(mjm, mjd)

    d = mjw.put_data(mjm, mjd, nworld=2)
    mjw.rne_postconstraint(m, d)
    mjw.sensor_acc(m, d)

    sdata = d.sensordata.numpy()
    for w in range(d.nworld):
      for i in range(mjm.nsensor):
        adr = mjm.sensor_adr[i]
        dim = mjm.sensor_dim[i]
        expected = mjm.sensor_user[i, :dim]
        actual = sdata[w, adr : adr + dim]
        tol = 2e-3 if name == "wrap" else 1e-3
        np.testing.assert_allclose(actual, expected, atol=tol, err_msg=f"{name} sensor {i} mismatch (world {w})")

  @parameterized.parameters(DisableBit.SPRING, DisableBit.DAMPER)
  def test_rne_postconstraint_tendon_disable(self, disablebit):
    """Tests rne_postconstraint disables tendon spring or damper forces."""
    xml = """
    <mujoco>
      <worldbody>
        <body name="fixed"><site name="s1"/></body>
        <body name="mass" pos="0 0 -0.6">
          <freejoint/>
          <geom type="sphere" size="0.1" mass="1"/>
          <site name="s2"/>
        </body>
      </worldbody>
      <tendon>
        <spatial name="rope" springlength="0.5" stiffness="100" damping="20">
          <site site="s1"/>
          <site site="s2"/>
        </spatial>
      </tendon>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=2)
    mjd.qvel[2] = -1.0
    mujoco.mj_forward(mjm, mjd)
    d = mjw.put_data(mjm, mjd, nworld=2)

    # Base force with both spring (10 N) and damper (20 N) active = 30 N in +z
    mjw.rne_postconstraint(m, d)
    frc_all = d.cfrc_ext.numpy()[0, 2, 5]
    np.testing.assert_allclose(frc_all, 30.0, atol=1e-4)

    # Setting the disable flag eliminates the corresponding component
    m.opt.disableflags = int(disablebit)
    d.cfrc_ext.zero_()
    mjw.rne_postconstraint(m, d)
    frc_disabled = d.cfrc_ext.numpy()[0, 2, 5]
    expected = 20.0 if disablebit == DisableBit.SPRING else 10.0
    np.testing.assert_allclose(frc_disabled, expected, atol=1e-4)

  def test_rne_postconstraint_external_forces(self):
    """Tests that forces not transmitted through joints are external."""
    xml = """
    <mujoco>
      <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <site name="anchor" pos="-.3 0 1"/>
        <site name="anchor2" pos=".3 .5 1"/>
        <site name="anchor3" pos="-.5 .5 1"/>
        <body pos="0 0 .5">
          <joint type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03"/>
          <site name="link" pos=".1 0 0"/>
          <body name="tip" pos=".3 0 0">
            <joint type="ball"/>
            <geom type="capsule" fromto="0 0 0 .2 0 0" size=".03"/>
            <site name="tip" pos=".2 0 0"/>
          </body>
        </body>
        <body name="box" pos=".5 0 .5" euler="0 0 20">
          <freejoint/>
          <geom type="box" size=".05 .05 .05"/>
          <site name="box" pos="0 0 .05"/>
        </body>
        <body name="ball" pos="0 .3 .09">
          <freejoint/>
          <geom type="sphere" size=".1"/>
          <site name="ball" pos="0 .1 0"/>
          <site name="ballweld" pos=".1 -.3 .41"/>
        </body>
        <body name="post" pos=".25 .2 .32">
          <geom name="wrap" type="sphere" size=".12" contype="0" conaffinity="0"/>
          <site name="side" pos="0 0 .3"/>
        </body>
      </worldbody>
      <tendon>
        <spatial name="spring" stiffness="20" damping=".5" armature=".05" springlength="0 .2">
          <site site="anchor"/>
          <site site="box"/>
        </spatial>
        <spatial name="wrapped" stiffness="5" springlength="0 .3">
          <site site="ball"/>
          <geom geom="wrap" sidesite="side"/>
          <site site="box"/>
        </spatial>
        <spatial name="pulley" limited="true" range="1.3 2" frictionloss=".2">
          <site site="tip"/>
          <site site="anchor2"/>
          <pulley divisor="2"/>
          <site site="anchor3"/>
          <site site="ball"/>
        </spatial>
      </tendon>
      <equality>
        <connect body1="ball" body2="box" anchor="0 0 .1"/>
        <tendon tendon1="spring" tendon2="pulley" polycoef="0 .5 .3 0 0"/>
      </equality>
      <actuator>
        <motor tendon="wrapped" gear="2"/>
        <general tendon="pulley" biastype="affine" biasprm="-.5"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=2)

    box = mjm.body("box").id
    for v in range(mjm.nv):
      mjd.qvel[v] = (-1 if v % 2 else 1) * 0.1 * (v + 1)
    for i in range(6):
      mjd.xfrc_applied[box, i] = i + 1
    mjd.ctrl[0] = 0.8
    for _ in range(50):
      mujoco.mj_step(mjm, mjd)
    mujoco.mj_forward(mjm, mjd)

    # Solve M * qacc = qfrc exactly
    qfrc = np.zeros((1, mjm.nv))
    mujoco.mju_add(qfrc[0], mjd.qfrc_smooth, mjd.qfrc_constraint)
    qacc = np.zeros((1, mjm.nv))
    mujoco.mj_solveM(mjm, mjd, qacc, qfrc)
    mjd.qacc[:] = qacc[0]

    d = mjw.put_data(mjm, mjd, nworld=2)
    mjw.rne_postconstraint(m, d)

    cfrc_int = d.cfrc_int.numpy()
    cdof = d.cdof.numpy()
    for w in range(d.nworld):
      for v in range(mjm.nv):
        b = mjm.dof_bodyid[v]
        joint_frc = np.dot(cdof[w, v], cfrc_int[w, b])
        np.testing.assert_allclose(joint_frc, 0.0, atol=2e-3, err_msg=f"world {w}, dof {v}")

  def test_rne_postconstraint_internal_forces(self):
    """Tests that forces transmitted through joints are internal."""
    xml = """
    <mujoco>
      <worldbody>
        <body pos="0 0 .5">
          <joint name="hinge" type="hinge" axis="0 1 0" damping=".1" stiffness="2"
                 armature=".3" range="-.5 .5"/>
          <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03"/>
          <body pos=".3 0 0">
            <joint name="slide" type="slide" axis="1 0 0" damping=".2" frictionloss=".1"/>
            <geom type="box" size=".05 .05 .05"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <fixed stiffness="3" damping=".1">
          <joint joint="hinge" coef="1"/>
          <joint joint="slide" coef="-.5"/>
        </fixed>
      </tendon>
      <equality>
        <joint joint1="hinge" joint2="slide" polycoef="0 .5 0 0 0"/>
      </equality>
      <actuator>
        <motor joint="hinge"/>
      </actuator>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=2)

    mjd.qpos[0] = 0.6
    mjd.qpos[1] = 0.1
    mjd.qvel[0] = 0.3
    mjd.qvel[1] = -0.2
    mjd.ctrl[0] = 0.7
    mjd.qfrc_applied[0] = 0.4
    mjd.qfrc_applied[1] = -0.5
    mujoco.mj_forward(mjm, mjd)

    qfrc = np.zeros((1, mjm.nv))
    mujoco.mju_add(qfrc[0], mjd.qfrc_smooth, mjd.qfrc_constraint)
    qacc = np.zeros((1, mjm.nv))
    mujoco.mj_solveM(mjm, mjd, qacc, qfrc)
    mjd.qacc[:] = qacc[0]

    d = mjw.put_data(mjm, mjd, nworld=2)
    mjw.rne_postconstraint(m, d)

    cfrc_int = d.cfrc_int.numpy()
    cdof = d.cdof.numpy()
    for w in range(d.nworld):
      for v in range(mjm.nv):
        b = mjm.dof_bodyid[v]
        joint_frc = np.dot(cdof[w, v], cfrc_int[w, b])
        expected = (
          mjd.qfrc_passive[v]
          + mjd.qfrc_actuator[v]
          + mjd.qfrc_applied[v]
          + mjd.qfrc_constraint[v]
          - mjm.dof_armature[v] * mjd.qacc[v]
        )
        np.testing.assert_allclose(joint_frc, expected, atol=3e-4, err_msg=f"world {w}, dof {v}")

  def test_com_vel(self):
    """Tests com_vel."""
    _, mjd, m, d = test_data.fixture("pendula.xml")

    for arr in (d.cvel, d.cdof_dot):
      arr.fill_(wp.inf)

    mjw.com_vel(m, d)
    _assert_eq(d.cvel.numpy()[0], mjd.cvel, "cvel")
    _assert_eq(d.cdof_dot.numpy()[0], mjd.cdof_dot, "cdof_dot")

  @parameterized.parameters("pendula.xml", "actuation/site.xml", "actuation/slidercrank.xml")
  def test_transmission(self, xml):
    """Tests transmission."""
    mjm, mjd, m, d = test_data.fixture(xml)

    for arr in (d.actuator_length, d.actuator_moment):
      arr.fill_(wp.inf)

    mj_actuator_moment = np.zeros((mjm.nu, mjm.nv))
    mujoco.mju_sparse2dense(
      mj_actuator_moment,
      mjd.actuator_moment,
      mjd.moment_rownnz,
      mjd.moment_rowadr,
      mjd.moment_colind,
    )

    mjw.transmission(m, d)

    actuator_moment = np.zeros((mjm.nu, mjm.nv))
    mujoco.mju_sparse2dense(
      actuator_moment,
      d.actuator_moment.numpy()[0],
      d.moment_rownnz.numpy()[0],
      d.moment_rowadr.numpy()[0],
      d.moment_colind.numpy()[0],
    )

    _assert_eq(d.actuator_length.numpy()[0], mjd.actuator_length, "actuator_length")
    _assert_eq(actuator_moment, mj_actuator_moment, "actuator_moment")

  @parameterized.parameters(1, 2)
  def test_transmission_refsite_quat(self, nworld):
    """Tests refsite rotational transmission with non-identity body and site quaternions."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body quat="1 1 0 0">
            <site name="reference" quat="1 0 1 0"/>
          </body>
          <body name="box">
            <freejoint/>
            <geom type="box" size=".05 .07 .03"/>
            <site name="end_effector" quat="1 1 1 1"/>
          </body>
        </worldbody>
        <actuator>
          <position name="rx" site="end_effector" refsite="reference" gear="0 0 0 1 0 0"/>
          <position name="ry" site="end_effector" refsite="reference" gear="0 0 0 0 1 0"/>
          <position name="rz" site="end_effector" refsite="reference" gear="0 0 0 0 0 1"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1, 3:7] = [0.5, 0.5, -0.5, 0.5]
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)
      mjw.kinematics(m, d)
      mjw.com_pos(m, d)

    for arr in (d.actuator_length, d.actuator_moment):
      arr.fill_(wp.inf)
    for arr in (d.moment_rownnz, d.moment_rowadr, d.moment_colind):
      arr.fill_(-1)

    mjw.transmission(m, d)

    _assert_eq(d.actuator_length.numpy()[0], np.zeros(3), "actuator_length_world_0_zero")

    for w in range(nworld):
      ref_quat = np.zeros(4)
      site_quat = np.zeros(4)
      expected_length = np.zeros(3)
      mujoco.mju_mat2Quat(ref_quat, mjds[w].site_xmat[0])
      mujoco.mju_mat2Quat(site_quat, mjds[w].site_xmat[1])
      mujoco.mju_subQuat(expected_length, site_quat, ref_quat)
      _assert_eq(d.actuator_length.numpy()[w], expected_length, f"actuator_length_world_{w}")

      mj_actuator_moment = np.zeros((mjm.nu, mjm.nv))
      mujoco.mju_sparse2dense(
        mj_actuator_moment,
        mjds[w].actuator_moment,
        mjds[w].moment_rownnz,
        mjds[w].moment_rowadr,
        mjds[w].moment_colind,
      )
      actuator_moment = np.zeros((mjm.nu, mjm.nv))
      mujoco.mju_sparse2dense(
        actuator_moment,
        d.actuator_moment.numpy()[w],
        d.moment_rownnz.numpy()[w],
        d.moment_rowadr.numpy()[w],
        d.moment_colind.numpy()[w],
      )
      _assert_eq(actuator_moment, mj_actuator_moment, f"actuator_moment_world_{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(d.actuator_length.numpy()[0], d.actuator_length.numpy()[1]))

  def test_transmission_quat_normalization(self):
    """Tests that free and ball transmissions normalize degenerate quaternions like MuJoCo."""
    # Batch degenerate, near-threshold, and unnormalized quaternions across worlds.
    quats = (
      (0.0, 0.0, 0.0, 0.0),
      (0.0, 1e-20, 0.0, 0.0),
      (0.0, 1e-16, 0.0, 0.0),
      (1e-14, 0.0, 1e-14, 0.0),
      (1.0, 2.0, -3.0, 4.0),
    )
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <freejoint name="free"/>
            <geom size="0.1"/>
          </body>
          <body pos="1 0 0">
            <joint name="ball" type="ball"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
        <actuator>
          <motor jointinparent="free" gear="0 0 0 1 2 3"/>
          <motor joint="ball" gear="1 2 3"/>
          <motor jointinparent="ball" gear="1 2 3"/>
        </actuator>
      </mujoco>
      """,
      nworld=len(quats),
    )

    qpos = d.qpos.numpy().copy()
    qpos[:, 3:7] = quats
    qpos[:, 7:11] = quats
    d.qpos.assign(qpos)

    for arr in (d.actuator_length, d.actuator_moment):
      arr.fill_(wp.inf)
    for arr in (d.moment_rownnz, d.moment_rowadr, d.moment_colind):
      arr.fill_(-1)

    mjw.transmission(m, d)

    actuator_length = d.actuator_length.numpy()
    actuator_moment_sparse = d.actuator_moment.numpy()
    moment_rownnz = d.moment_rownnz.numpy()
    moment_rowadr = d.moment_rowadr.numpy()
    moment_colind = d.moment_colind.numpy()

    for w in range(len(quats)):
      ref = mujoco.MjData(mjm)
      ref.qpos[:] = qpos[w]
      mujoco.mj_transmission(mjm, ref)
      np.testing.assert_allclose(actuator_length[w], ref.actuator_length, rtol=1e-5, atol=1e-5)

      mj_moment = np.zeros((mjm.nu, mjm.nv), dtype=ref.actuator_moment.dtype)
      mujoco.mju_sparse2dense(mj_moment, ref.actuator_moment, ref.moment_rownnz, ref.moment_rowadr, ref.moment_colind)
      moment = np.zeros((mjm.nu, mjm.nv), dtype=ref.actuator_moment.dtype)
      mujoco.mju_sparse2dense(moment, actuator_moment_sparse[w], moment_rownnz[w], moment_rowadr[w], moment_colind[w])
      np.testing.assert_allclose(moment, mj_moment, rtol=1e-5, atol=1e-5)

    self.assertFalse(np.allclose(actuator_length[0], actuator_length[3]))
    self.assertFalse(np.allclose(actuator_length[0], actuator_length[4]))

  @parameterized.product(
    keyframe=list(range(4)), cone=list(ConeType), jacobian=[mujoco.mjtJacobian.mjJAC_DENSE, mujoco.mjtJacobian.mjJAC_SPARSE]
  )
  def test_actuator_adhesion(self, keyframe, cone, jacobian):
    """Tests adhesion actuator."""
    mjm, mjd, m, d = test_data.fixture(
      "actuation/adhesion.xml", keyframe=keyframe, overrides={"opt.cone": cone, "opt.jacobian": jacobian}
    )

    for arr in (d.actuator_length, d.actuator_moment):
      arr.fill_(wp.inf)

    mjw._src.collision_driver.collision(m, d)  # compute contact.includemargin
    mjw._src.constraint.make_constraint(m, d)  # compute contact.efc_address
    mjw._src.smooth.transmission(m, d)

    actuator_moment = np.zeros((mjm.nu, mjm.nv))
    mujoco.mju_sparse2dense(actuator_moment, mjd.actuator_moment, mjd.moment_rownnz, mjd.moment_rowadr, mjd.moment_colind)

    _assert_eq(d.actuator_length.numpy()[0], mjd.actuator_length, "actuator_length")
    wp_actuator_moment = np.zeros((mjm.nu, mjm.nv))
    mujoco.mju_sparse2dense(
      wp_actuator_moment,
      d.actuator_moment.numpy()[0],
      d.moment_rownnz.numpy()[0],
      d.moment_rowadr.numpy()[0],
      d.moment_colind.numpy()[0],
    )
    _assert_eq(wp_actuator_moment, actuator_moment, "actuator_moment")

  @parameterized.named_parameters(_tree_cases())
  def test_subtree_vel(self, model):
    """Tests subtree_vel."""
    mjm, mjd, m, d = _tree_fixture(model)

    for arr in (d.subtree_linvel, d.subtree_angmom):
      arr.fill_(wp.inf)

    mujoco.mj_subtreeVel(mjm, mjd)
    mjw.subtree_vel(m, d)

    _assert_eq(d.subtree_linvel.numpy()[0], mjd.subtree_linvel, "subtree_linvel")
    _assert_eq(d.subtree_angmom.numpy()[0], mjd.subtree_angmom, "subtree_angmom")

  @parameterized.product(
    xml=[
      "tendon/fixed.xml",
      "tendon/site.xml",
      "tendon/pulley_site.xml",
      "tendon/fixed_site.xml",
      "tendon/pulley_fixed_site.xml",
      "tendon/site_fixed.xml",
      "tendon/pulley_site_fixed.xml",
      "tendon/wrap.xml",
      "tendon/pulley_wrap.xml",
    ],
    jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE),
  )
  def test_tendon(self, xml, jacobian):
    """Tests tendon."""
    mjm, mjd, m, d = test_data.fixture(xml, keyframe=0, overrides={"opt.jacobian": jacobian})

    for arr in (d.ten_length, d.ten_J, d.actuator_length, d.actuator_moment):
      arr.fill_(wp.inf)

    mjw.tendon(m, d)
    mjw.transmission(m, d)

    _assert_eq(d.ten_length.numpy()[0], mjd.ten_length, "ten_length")
    ten_J = np.zeros((mjm.ntendon, mjm.nv))
    mujoco.mju_sparse2dense(ten_J, mjd.ten_J.reshape(-1), mjm.ten_J_rownnz, mjm.ten_J_rowadr, mjm.ten_J_colind.reshape(-1))
    _assert_eq(d.wrap_xpos.numpy()[0], mjd.wrap_xpos, "wrap_xpos")
    _assert_eq(d.wrap_obj.numpy()[0], mjd.wrap_obj, "wrap_obj")
    _assert_eq(d.ten_wrapnum.numpy()[0], mjd.ten_wrapnum, "ten_wrapnum")
    _assert_eq(d.ten_wrapadr.numpy()[0], mjd.ten_wrapadr, "ten_wrapadr")
    _assert_eq(d.actuator_length.numpy()[0], mjd.actuator_length, "actuator_length")
    if mjm.nu:
      mj_actuator_moment = np.zeros((mjm.nu, mjm.nv))
      mujoco.mju_sparse2dense(
        mj_actuator_moment,
        mjd.actuator_moment,
        mjd.moment_rownnz,
        mjd.moment_rowadr,
        mjd.moment_colind,
      )
      wp_actuator_moment = np.zeros((mjm.nu, mjm.nv))
      mujoco.mju_sparse2dense(
        wp_actuator_moment,
        d.actuator_moment.numpy()[0],
        d.moment_rownnz.numpy()[0],
        d.moment_rowadr.numpy()[0],
        d.moment_colind.numpy()[0],
      )
      _assert_eq(wp_actuator_moment, mj_actuator_moment, "actuator_moment")

  @parameterized.parameters(1, 2)
  def test_tendon_wrap_inside(self, nworld):
    """Tests inside wrap convergence for asymmetric cylinder and sphere geoms."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="wrap_sphere" type="sphere" size="0.5"/>
          <geom name="wrap_cylinder" type="cylinder" size="0.5 0.5"/>
          <site name="side_inside" pos="0 0 0"/>
          <body>
            <joint name="j0" type="slide" axis="1 0 0"/>
            <geom size="0.05"/>
            <site name="s0" pos="2.0 0.0 0.0"/>
          </body>
          <body>
            <joint name="j1" type="slide" axis="-1 1 0"/>
            <geom size="0.05"/>
            <site name="s1" pos="-0.7 0.7 0.0"/>
          </body>
        </worldbody>
        <tendon>
          <spatial>
            <site site="s0"/>
            <geom geom="wrap_sphere" sidesite="side_inside"/>
            <site site="s1"/>
          </spatial>
          <spatial>
            <site site="s0"/>
            <geom geom="wrap_cylinder" sidesite="side_inside"/>
            <site site="s1"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1] = [-1.0, np.sqrt(2.0) * 0.7]
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mujoco.mj_kinematics(mjm, mjd1)
      mujoco.mj_comPos(mjm, mjd1)
      mujoco.mj_tendon(mjm, mjd1)
      mjds.append(mjd1)
      mjw.kinematics(m, d)
      mjw.com_pos(m, d)

    for arr in (d.ten_length, d.ten_J, d.wrap_xpos):
      arr.fill_(wp.inf)
    for arr in (d.wrap_obj, d.ten_wrapnum, d.ten_wrapadr):
      arr.fill_(-1)

    mjw.tendon(m, d)

    for w in range(nworld):
      _assert_eq(d.ten_length.numpy()[w], mjds[w].ten_length, f"ten_length (world {w})")
      _assert_eq(d.ten_J.numpy()[w], mjds[w].ten_J, f"ten_J (world {w})")
      _assert_eq(d.wrap_xpos.numpy()[w], mjds[w].wrap_xpos, f"wrap_xpos (world {w})")
      _assert_eq(d.wrap_obj.numpy()[w], mjds[w].wrap_obj, f"wrap_obj (world {w})")
      _assert_eq(d.ten_wrapnum.numpy()[w], mjds[w].ten_wrapnum, f"ten_wrapnum (world {w})")
      _assert_eq(d.ten_wrapadr.numpy()[w], mjds[w].ten_wrapadr, f"ten_wrapadr (world {w})")

    if nworld == 2:
      self.assertFalse(np.allclose(d.ten_length.numpy()[0], d.ten_length.numpy()[1]))
      self.assertFalse(np.allclose(d.ten_J.numpy()[0], d.ten_J.numpy()[1]))
      self.assertFalse(np.allclose(d.wrap_xpos.numpy()[0], d.wrap_xpos.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_tendon_wrap_onset(self, nworld):
    """Tests circle wrap onset precision for cylinder and sphere geoms."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <site name="s0" pos="0.158835 -0.02149 0"/>
          <geom name="cyl" type="cylinder" size="0.015 0.05"/>
          <geom name="sph" type="sphere" size="0.015"/>
          <body pos="-0.190895 0.059719 0">
            <joint name="slide" type="slide" axis="0 1 0"/>
            <geom type="sphere" size="0.005"/>
            <site name="s1"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="t_cyl">
            <site site="s0"/>
            <geom geom="cyl"/>
            <site site="s1"/>
          </spatial>
          <spatial name="t_sph">
            <site site="s0"/>
            <geom geom="sph"/>
            <site site="s1"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1] = [-0.05]
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mujoco.mj_kinematics(mjm, mjd1)
      mujoco.mj_comPos(mjm, mjd1)
      mujoco.mj_tendon(mjm, mjd1)
      mjds.append(mjd1)
      mjw.kinematics(m, d)
      mjw.com_pos(m, d)

    for arr in (d.ten_length, d.ten_J, d.wrap_xpos):
      arr.fill_(wp.inf)
    for arr in (d.wrap_obj, d.ten_wrapnum, d.ten_wrapadr):
      arr.fill_(-1)

    mjw.tendon(m, d)

    for w in range(nworld):
      _assert_eq(d.ten_length.numpy()[w], mjds[w].ten_length, f"ten_length (world {w})")
      _assert_eq(d.ten_J.numpy()[w], mjds[w].ten_J, f"ten_J (world {w})")
      _assert_eq(d.wrap_xpos.numpy()[w], mjds[w].wrap_xpos, f"wrap_xpos (world {w})")
      _assert_eq(d.wrap_obj.numpy()[w], mjds[w].wrap_obj, f"wrap_obj (world {w})")
      _assert_eq(d.ten_wrapnum.numpy()[w], mjds[w].ten_wrapnum, f"ten_wrapnum (world {w})")
      _assert_eq(d.ten_wrapadr.numpy()[w], mjds[w].ten_wrapadr, f"ten_wrapadr (world {w})")

    if nworld == 2:
      self.assertFalse(np.allclose(d.ten_length.numpy()[0], d.ten_length.numpy()[1]))
      self.assertFalse(np.allclose(d.ten_J.numpy()[0], d.ten_J.numpy()[1]))
      self.assertFalse(np.allclose(d.wrap_xpos.numpy()[0], d.wrap_xpos.numpy()[1]))

  @parameterized.parameters("sphere", "cylinder")
  def test_tendon_wrap_sidesite(self, geomtype):
    """Tests that the sidesite selects the wrap homotopy class as in MuJoCo."""
    mjm, mjd, m, d = test_data.fixture(xml=_sidesite_wrap_xml(geomtype))

    for arr in (d.ten_length, d.ten_J, d.wrap_xpos):
      arr.fill_(wp.inf)
    for arr in (d.wrap_obj, d.ten_wrapnum, d.ten_wrapadr):
      arr.fill_(-1)

    mjw.tendon(m, d)

    _assert_eq(d.ten_length.numpy()[0], mjd.ten_length, "ten_length")
    _assert_eq(d.ten_J.numpy()[0], mjd.ten_J, "ten_J")
    _assert_eq(d.wrap_xpos.numpy()[0], mjd.wrap_xpos, "wrap_xpos")
    _assert_eq(d.wrap_obj.numpy()[0], mjd.wrap_obj, "wrap_obj")
    _assert_eq(d.ten_wrapnum.numpy()[0], mjd.ten_wrapnum, "ten_wrapnum")
    _assert_eq(d.ten_wrapadr.numpy()[0], mjd.ten_wrapadr, "ten_wrapadr")

    # most tendons wrap, including wraps longer than pi
    self.assertGreater(np.sum(mjd.ten_wrapnum == 4), mjm.ntendon // 2)

    # sidesite more than 90 degrees from the segment: no wrap
    self.assertEqual(mjd.ten_wrapnum[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TENDON, "nowrap")], 2)

    # sidesite on the far side: wrap close to 2 * pi
    tendon = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TENDON, "fullwrap")
    self.assertGreater(d.ten_length.numpy()[0, tendon], 2 * np.pi - 1e-3)

  @parameterized.product(nworld=(1, 2), floating=(False, True))
  def test_tendon_spool_idler(self, nworld, floating):
    """Tests a spool followed by two idlers: wound, paid out, reversed, with idlers lifted off."""
    # floating: the housing of the drum and the idlers is on a free joint, and the anchor is off the
    # plane of the idlers, so the path is a helix
    housing = '<freejoint name="housing"/>' if floating else ""
    anchor = ".02 .01 .06" if floating else "0 0 .04"
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body name="housing" pos=".1 .2 .3">
            {housing}
            <geom type="box" size=".05 .02 .05" pos="0 .1 0"/>
            <body name="drum">
              <joint name="drum" axis="0 1 0"/>
              <geom name="drum" type="cylinder" size=".04 .03" zaxis="0 1 0"/>
              <site name="anchor" pos="{anchor}"/>
            </body>
            <body name="idler1" pos=".15 0 .08">
              <joint name="idler1" type="slide" axis="0 0 1"/>
              <geom name="idler1" type="cylinder" size=".02 .02" zaxis="0 1 0"/>
              <site name="side1" pos="0 0 .03"/>
            </body>
            <geom name="idler2" type="cylinder" size=".025 .02" pos=".3 0 .12" zaxis="0 1 0"/>
            <site name="side2" pos=".33 0 .15"/>
          </body>
          <body name="load" pos=".55 .2 .2">
            <joint name="x" type="slide" axis="1 0 0"/>
            <joint name="y" type="slide" axis="0 1 0"/>
            <joint name="z" type="slide"/>
            <geom size=".02"/>
            <site name="load"/>
          </body>
        </worldbody>
        <tendon>
          <spatial>
            <site site="anchor"/>
            <geom geom="drum" turns="2"/>
            <geom geom="idler1" sidesite="side1"/>
            <geom geom="idler2" sidesite="side2"/>
            <site site="load"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )

    # drum angle, idler slide and load position: wound with both, one and no idlers touched, an
    # axial offset, paid out with both, the second and no idler touched, wound the other way
    poses = np.array(
      [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.3],
        [0.0, 0.0, -0.2, 0.0, 0.8],
        [0.0, 0.0, 0.1, 0.05, -0.1],
        [-12.3, 0.0, 0.0, 0.0, 0.0],
        [-12.4, -0.01, 0.05, 0.03, 0.0],
        [-12.4, 0.01, 0.0, 0.0, 0.6],
        [-15.0, 0.0, 0.0, 0.0, 0.0],
        [-16.0, 0.0, 0.0, 0.0, 0.6],
      ]
    )
    qpos = np.tile(mjm.qpos0, (len(poses), 1))
    qpos[:, [mjm.joint(name).qposadr[0] for name in ("drum", "idler1", "x", "y", "z")]] = poses
    if floating:
      quat = np.zeros(4)
      mujoco.mju_axisAngle2Quat(quat, np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8]), 0.7)
      qpos[:, 0] += 0.05
      qpos[:, 3:7] = quat

    # each regime is hit: drum wound in both senses or paid out, each idler touched or lifted off
    drum, idler1, idler2 = (mjm.geom(name).id for name in ("drum", "idler1", "idler2"))
    rowadr, rownnz = mjm.ten_J_rowadr[0], mjm.ten_J_rownnz[0]
    dofadr = list(mjm.ten_J_colind[rowadr : rowadr + rownnz]).index(mjm.joint("drum").dofadr[0])
    seen = set()
    for i in range(len(poses)):
      mjds = _assert_tendon_parity(mjm, m, d, qpos[[(i + w) % len(poses) for w in range(nworld)]])
      for mjd in mjds:
        obj = mjd.wrap_obj[mjd.ten_wrapadr[0] : mjd.ten_wrapadr[0] + mjd.ten_wrapnum[0]]
        moment = np.sign(mjd.ten_J[rowadr + dofadr]) if drum in obj else 0
        seen.add((moment, idler1 in obj, idler2 in obj))
      if nworld == 2:
        self.assertFalse(np.allclose(d.ten_length.numpy()[0], d.ten_length.numpy()[1]))

    regimes = {(1, True, True), (1, False, False), (0, True, True), (0, False, True), (0, False, False), (-1, True, True)}
    self.assertEqual(regimes - seen, set())

  def test_tendon_spool_inside_drum(self):
    """Tests spool+idler when end site enters the drum cylinder: skip only if no idler wraps."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="drum">
            <joint name="drum" axis="0 0 1"/>
            <geom name="drum" type="cylinder" size=".1 .05"/>
            <site name="anchor" pos=".1 0 0"/>
          </body>
          <geom name="idler" type="cylinder" pos=".3 .2 0" size=".05 .05"/>
          <site name="side" pos=".3 .28 0"/>
          <body name="end" pos=".5 0 0">
            <joint name="sx" type="slide" axis="1 0 0"/>
            <joint name="sy" type="slide" axis="0 1 0"/>
            <joint name="sz" type="slide"/>
            <geom size=".01" contype="0" conaffinity="0"/>
            <site name="end"/>
          </body>

          <body pos="0 2 0">
            <body name="drum2">
              <joint name="drum2" axis="0 0 1"/>
              <geom name="drum2" type="cylinder" size=".1 .05"/>
              <site name="anchor2" pos=".1 0 0"/>
            </body>
            <geom name="idler1" type="cylinder" pos=".25 .12 0" size=".04 .05"/>
            <site name="side1" pos=".30 .20 0"/>
            <geom name="idler2" type="cylinder" pos=".25 -.12 0" size=".04 .05"/>
            <site name="side2" pos=".30 -.20 0"/>
            <body name="end2" pos=".04 0 .1">
              <joint name="sx2" type="slide" axis="1 0 0"/>
              <joint name="sy2" type="slide" axis="0 1 0"/>
              <joint name="sz2" type="slide"/>
              <geom size=".01" contype="0" conaffinity="0"/>
              <site name="end2"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <spatial name="rope">
            <site site="anchor"/>
            <geom geom="drum" turns="2"/>
            <geom geom="idler" sidesite="side"/>
            <site site="end"/>
          </spatial>
          <spatial name="direct">
            <site site="anchor"/>
            <geom geom="drum" turns="2"/>
            <site site="end"/>
          </spatial>
          <spatial name="u_turn">
            <site site="anchor2"/>
            <geom geom="drum2" turns="2"/>
            <geom geom="idler1" sidesite="side1"/>
            <geom geom="idler2" sidesite="side2"/>
            <site site="end2"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=7,
    )

    qpos = np.zeros((7, mjm.nq))
    # idler touched outside, lifted outside, inside (planar, off-axis, rotated, helical, on-axis)
    qpos[:, :4] = [
      [0.0, 0.00, 0.00, 0.0],
      [0.0, -0.35, 0.00, 0.0],
      [0.0, -0.45, 0.00, 0.0],
      [0.0, -0.47, 0.04, 0.0],
      [0.7, -0.45, 0.02, 0.0],
      [0.0, -0.45, 0.00, 0.2],
      [0.0, -0.50, 0.00, 0.0],
    ]
    mjds = _assert_tendon_parity(mjm, m, d, qpos)

    expected = [6, 4, 2, 2, 2, 2, 2]
    for w, (mjd, exp_num) in enumerate(zip(mjds, expected)):
      self.assertEqual(mjd.ten_wrapnum[0], exp_num, f"world {w}")
      if exp_num < 6:
        self.assertAlmostEqual(mjd.ten_length[0], mjd.ten_length[1], places=5)
      self.assertEqual(mjd.ten_wrapnum[2], 8, f"world {w}")

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  def test_tendon_spool_collinear_sidesite(self):
    """Tests spool + idler parity and spin invariance with a collinear side site."""

    def _spool_idler_fixture(nworld, *, body_pos, axis, drum_size, orient, anc, idler_pos, idler_size, side, eye, turns):
      return test_data.fixture(
        xml=f"""
        <mujoco>
          <worldbody>
            <body name="shaft" pos="{body_pos}">
              <joint axis="{axis}"/>
              <geom name="drum" type="cylinder" size="{drum_size}" {orient}/>
              <site name="anc" pos="{anc}"/>
            </body>
            <geom name="idler" type="cylinder" pos="{idler_pos}" size="{idler_size}" {orient}/>
            <site name="side" pos="{side}"/>
            <site name="eye" pos="{eye}"/>
          </worldbody>
          <tendon>
            <spatial>
              <site site="anc"/>
              <geom geom="drum" turns="{turns}"/>
              <geom geom="idler" sidesite="side"/>
              <site site="eye"/>
            </spatial>
          </tendon>
        </mujoco>""",
        nworld=nworld,
      )

    planar = dict(
      body_pos="-.25 0 .50",
      axis="0 -1 0",
      drum_size=".08 .02",
      anc="0 0 .08",
      idler_pos=".25 0 .50",
      idler_size=".08 .02",
      side=".42 0 .50",
      eye="0 0 .42",
    )
    tilted = dict(
      body_pos="1.5 -0.8 0.6",
      axis="1 1 1",
      drum_size=".10 .05",
      orient='zaxis="1 1 1"',
      anc="-.1 .1 0",
      idler_pos="1.85 -1.15 0.6",
      idler_size=".08 .05",
      side="2.00 -1.30 0.6",
      eye="1.58 -0.72 0.44",
    )
    cases = (
      # planar collinear (side_z = .50): tie broken by winding sense o0
      (planar | dict(orient='zaxis="0 1 0"', turns=20), 6),
      (planar | dict(orient='zaxis="0 -1 0"', turns=20), 6),
      (planar | dict(orient='zaxis="0 1 0"', turns=-20), 4),
      (planar | dict(orient='zaxis="0 -1 0"', turns=-20), 4),
      # planar outside tie-break tolerance opposing o0: geometric offset wins
      (planar | dict(orient='zaxis="0 1 0"', side=".42 0 .499", turns=20), 4),
      (planar | dict(orient='zaxis="0 -1 0"', side=".42 0 .499", turns=20), 4),
      (planar | dict(orient='zaxis="0 1 0"', side=".42 0 .501", turns=-20), 6),
      (planar | dict(orient='zaxis="0 -1 0"', side=".42 0 .501", turns=-20), 6),
      # helical offset along cylinder axis (y = 0.1), euler="90 0 0"
      (
        dict(
          body_pos="0 0 0",
          axis="0 1 0",
          drum_size=".10 .05",
          orient='euler="90 0 0"',
          anc="-.15 0 0",
          idler_pos=".50 .10 0",
          idler_size=".08 .05",
          side=".62 .10 0",
          eye="0 0 -.15",
          turns=5,
        ),
        4,
      ),
      # tilted axis (1, 1, 1) with far-from-origin offset
      (tilted | dict(turns=5), 4),
      (tilted | dict(turns=-5), 6),
    )
    angles = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)[:, None]
    for cfg, exp_wn in cases:
      mjm, _, m, d = _spool_idler_fixture(len(angles), **cfg)
      mjds = _assert_tendon_parity(mjm, m, d, angles)
      self.assertEqual([w.ten_wrapnum[0] for w in mjds], [exp_wn] * len(angles))

    # payout continuity through darc = 0 (skip exact q=0 boundary)
    q_pay = np.linspace(0.2, -0.6, 16)[:, None]
    mjm, _, m, d = _spool_idler_fixture(len(q_pay), **(planar | dict(orient='zaxis="0 1 0"', turns=0.25)))
    mjds = _assert_tendon_parity(mjm, m, d, q_pay)
    wns = [w.ten_wrapnum[0] for w in mjds]
    self.assertIn(6, wns)
    self.assertIn(4, wns)
    np.testing.assert_array_less(np.abs(np.diff(d.ten_length.numpy()[:, 0])), 0.02)

    # axis-frame reference seam at |z_y| = 0.5
    q_seam = np.array([[0.49], [0.5235], [0.5237], [0.56], [-0.5237]])
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="rig">
            <joint name="tilt" type="hinge" axis="1 0 0"/>
            <geom name="c1" type="cylinder" pos="0 0 0" size=".08 .04"/>
            <geom name="c2" type="cylinder" pos=".5 0 0" size=".05 .04"/>
            <site name="s0" pos="-.2 -.1 -.05"/>
            <site name="ss1" pos="0 .15 0"/>
            <site name="ss2" pos=".5 .12 0"/>
            <site name="s1" pos=".7 -.1 .05"/>
          </body>
        </worldbody>
        <tendon>
          <spatial>
            <site site="s0"/>
            <geom geom="c1" sidesite="ss1"/>
            <geom geom="c2" sidesite="ss2"/>
            <site site="s1"/>
          </spatial>
        </tendon>
      </mujoco>""",
      nworld=len(q_seam),
    )
    _assert_tendon_parity(mjm, m, d, q_seam)
    lens = d.ten_length.numpy()[:, 0]
    np.testing.assert_allclose(lens, lens[0], atol=1e-5)

  def test_tendon_spool(self):
    """Tests tendons wound around spools: many turns in both directions and through payout."""
    # drum1 has the hinge pointing against the cylinder axis and off its center, the anchor of rope2
    # is outside its cylinder, rope3 is wound on drum0 the other way, ordinary wraps are in between
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="post" type="cylinder" size=".03 .1" pos=".6 1 .1" zaxis="0 1 0"/>
          <site name="side" pos=".6 1 .3"/>
          <site name="end" pos=".9 1 .1"/>
          <site name="fixed" pos="-.3 0 -.1"/>
          <body name="drum0">
            <joint axis="0 1 0"/>
            <geom name="drum0" type="cylinder" size=".04 .03" zaxis="0 1 0"/>
            <site name="anchor0" pos="0 0 .04"/>
            <site name="anchor3" pos="0 .01 -.04"/>
          </body>
          <body name="drum1" pos="0 1 0">
            <joint axis="0 -1 0"/>
            <geom name="drum1" type="cylinder" size=".04 .03" pos=".01 0 .005" zaxis="0 1 0"/>
            <site name="anchor1" pos=".01 0 .045"/>
          </body>
          <body name="drum2" pos="0 2 0">
            <joint axis="0 1 0"/>
            <geom name="drum2" type="cylinder" size=".04 .03" zaxis="0 1 0"/>
            <site name="anchor2" pos=".02 .01 .06"/>
          </body>
          <body pos=".3 0 .1">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide"/>
            <geom size=".02"/>
            <site name="load0"/>
          </body>
          <body pos=".3 1 .1">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide"/>
            <geom size=".02"/>
            <site name="load1"/>
          </body>
          <body pos=".3 2 .1">
            <joint type="slide" axis="0 1 0"/>
            <geom size=".02"/>
            <site name="load2"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="rope0">
            <site site="anchor0"/>
            <geom geom="drum0" turns="0"/>
            <site site="load0"/>
          </spatial>
          <spatial name="wrap">
            <site site="load1"/>
            <geom geom="post" sidesite="side"/>
            <site site="end"/>
          </spatial>
          <spatial name="rope1">
            <site site="anchor1"/>
            <geom geom="drum1" turns="2"/>
            <site site="load1"/>
            <geom geom="post" sidesite="side"/>
            <site site="end"/>
          </spatial>
          <spatial name="rope2">
            <site site="anchor2"/>
            <geom geom="drum2" turns="-3"/>
            <site site="load2"/>
          </spatial>
          <spatial name="rope3">
            <site site="anchor3"/>
            <geom geom="drum0" turns="-1.5"/>
            <site site="fixed"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=9,
    )

    # the three drum angles, and the positions of the loads
    qpos = np.array(
      [
        [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 3.0, -4.0, 0.05, 0.02, -0.03, 0.04, 0.02, 0.03],
        [2.2, -5.0, 6.0, -0.04, -0.03, 0.05, -0.05, 0.04, -0.02],
        [5.0, -13.8, 19.8, 0.03, 0.01, 0.02, 0.02, -0.03, 0.01],
        [-5.0, -20.0, 26.0, -0.02, 0.03, -0.04, 0.03, 0.05, -0.03],
        [30.0, 25.0, -25.0, 0.05, -0.02, 0.04, -0.04, -0.02, 0.02],
        [-30.0, -30.0, 35.0, 0.01, 0.04, -0.01, 0.05, 0.01, -0.01],
        [12.0, 8.0, 15.0, -0.05, -0.01, 0.03, -0.02, 0.03, 0.03],
        [7.5, 1.0, 3.0, 0.02, 0.02, -0.05, 0.01, -0.05, -0.02],
      ]
    )
    d.qpos.assign(qpos)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)

    for arr in (d.ten_length, d.ten_J, d.wrap_xpos):
      arr.fill_(wp.inf)
    for arr in (d.wrap_obj, d.ten_wrapnum, d.ten_wrapadr):
      arr.fill_(-1)

    mjw.tendon(m, d)

    ten_length = d.ten_length.numpy()
    ten_J = d.ten_J.numpy()
    wrap_xpos = d.wrap_xpos.numpy()
    wrap_obj = d.wrap_obj.numpy()
    ten_wrapnum = d.ten_wrapnum.numpy()
    ten_wrapadr = d.ten_wrapadr.numpy()

    for w in range(qpos.shape[0]):
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[:] = qpos[w]
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_comPos(mjm, mjd)
      mujoco.mj_tendon(mjm, mjd)
      _assert_eq(ten_length[w], mjd.ten_length, f"ten_length (world {w})")
      _assert_eq(ten_J[w], mjd.ten_J, f"ten_J (world {w})")
      _assert_eq(wrap_xpos[w], mjd.wrap_xpos, f"wrap_xpos (world {w})")
      _assert_eq(wrap_obj[w], mjd.wrap_obj, f"wrap_obj (world {w})")
      _assert_eq(ten_wrapnum[w], mjd.ten_wrapnum, f"ten_wrapnum (world {w})")
      _assert_eq(ten_wrapadr[w], mjd.ten_wrapadr, f"ten_wrapadr (world {w})")

    # every spool is wound in some worlds and paid out in others; a wound spool adds two points
    for name, straight in (("rope0", 2), ("rope1", 5), ("rope2", 2), ("rope3", 2)):
      num = ten_wrapnum[:, mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TENDON, name)]
      self.assertGreater(np.sum(num == straight), 0, name)
      self.assertGreater(np.sum(num == straight + 2), 2, name)

    # more than 4 turns in either direction
    self.assertGreater(ten_length[5, 0], 4 * 2 * np.pi * 0.04)
    self.assertGreater(ten_length[6, 0], 4 * 2 * np.pi * 0.04)

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  def test_factor_solve_i(self, jacobian):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <geom type="sphere" size=".1"/>
          <freejoint/>
        </body>
      </worldbody>
    </mujoco>
    """,
      overrides={"opt.jacobian": jacobian},
    )

    qM = np.zeros((mjm.nv, mjm.nv))
    mujoco.mju_sym2dense(qM, mjd.M, mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)

    d.qLD.fill_(wp.inf)
    d.qLDiagInv.fill_(wp.inf)

    res = wp.zeros((1, mjm.nv), dtype=float)
    vec = wp.ones((1, mjm.nv), dtype=float)

    mjw._src.smooth.factor_solve_i(m, d, d.M, d.qLD, d.qLDiagInv, res, vec)

    _assert_eq(res.numpy()[0], np.linalg.solve(qM, vec.numpy()[0]), "M \\ 1")

    # The M \ 1 check above verifies the solve regardless of layout. The raw factor matches MuJoCo's
    # only in specific cases: a pure sparse-LDL model stores the L'DL factor in qLD, while a
    # compact diagonal model stores nothing in qLD and just 1/diag in qLDiagInv.
    if d.qLD.shape[1] > m.qLD_block_total and not m.M_tiles:
      _assert_eq(d.qLD.numpy()[0].reshape(-1), mjd.qLD, "qLD")
      _assert_eq(d.qLDiagInv.numpy()[0], mjd.qLDiagInv, "qLDiagInv")
    elif m.M_tiles and d.qLD.shape[1] == 0:
      _assert_eq(d.qLDiagInv.numpy()[0], mjd.qLDiagInv, "qLDiagInv")

  @parameterized.parameters(1, 2)
  def test_factor_solve_i_store_factor(self, nworld):
    """Without the factor stored, a dense block solves the same and leaves L untouched."""
    mjm, _, m, d = test_data.fixture("humanoid/humanoid.xml", nworld=nworld)
    self.assertTrue(any(tile.elemid.size for tile in m.M_tiles))

    # distinct right-hand side per world
    rhs = np.linspace(-1.0, 1.0, mjm.nv) * np.arange(1, nworld + 1)[:, None]
    vec = wp.array(rhs, dtype=float)
    res = {}
    for store_factor in (True, False):
      L = wp.full(d.qLD.shape, wp.inf, dtype=float)
      D = wp.full(d.qLDiagInv.shape, wp.inf, dtype=float)
      x = wp.full((nworld, mjm.nv), wp.inf, dtype=float)
      mjw._src.smooth.factor_solve_i(m, d, d.M, L, D, x, vec, store_factor=store_factor)
      dense = L.numpy()[:, : m.qLD_block_total]
      self.assertEqual(np.isinf(dense).all(), not store_factor)
      res[store_factor] = x.numpy()
    self.assertTrue(np.isfinite(res[True]).all())
    np.testing.assert_array_equal(res[True], res[False])
    if nworld == 2:
      self.assertFalse(np.allclose(res[True][0], res[True][1]))

  def test_factor_solve_i_coupled_small_block(self):
    """A full small block handles coupling introduced outside rigid-body inertia."""
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <option integrator="implicitfast" gravity="0 0 0"/>
      <worldbody>
        <site name="anchor" pos="0 0 0"/>
        <body pos="0.4 0.2 0.1">
          <freejoint/>
          <inertial pos="0 0 0" quat="0 1 0 0" mass="1" diaginertia="0.1 0.2 0.3"/>
          <site name="tip" pos="0.2 0.3 0.4"/>
        </body>
      </worldbody>
      <tendon>
        <spatial damping="10">
          <site site="anchor"/>
          <site site="tip"/>
        </spatial>
      </tendon>
    </mujoco>
    """
    )

    self.assertEqual(mjm.nC, 21)
    # full triangular block -> scalar path
    self.assertEqual(len(m.M_tiles), 1)
    self.assertEqual(m.M_tiles[0].elemid.size, 0)
    qH = wp.empty((d.nworld, m.nC), dtype=float)
    mjw.deriv_smooth_vel(m, d, qH)
    qH_dense = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(qH_dense, qH.numpy()[0].astype(np.float64), mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    self.assertGreater(np.max(np.abs(qH_dense - np.diag(np.diag(qH_dense)))), 1e-4)

    rhs = wp.ones((d.nworld, m.nv), dtype=float)
    result = wp.zeros_like(rhs)
    qLD = wp.empty_like(d.qLD)
    qLDiagInv = wp.empty_like(d.qLDiagInv)
    mjw._src.smooth.factor_solve_i(m, d, qH, qLD, qLDiagInv, result, rhs)

    _assert_eq(result.numpy()[0], np.linalg.solve(qH_dense, np.ones(m.nv)), "coupled small-block solve")

  def test_factor_solve_i_partial_small_block(self):
    """A branched small tree densifies its partial native CSR block."""
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <joint axis="0 0 1"/>
          <geom size="0.1" mass="1"/>
          <body pos="0.2 0 0">
            <joint axis="0 1 0"/>
            <geom size="0.1" mass="1"/>
          </body>
          <body pos="0 0.2 0">
            <joint axis="1 0 0"/>
            <geom size="0.1" mass="1"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    )

    self.assertEqual(mjm.nC, 5)
    # partial block (neither diagonal nor full triangle) -> gather-tile path
    self.assertEqual(len(m.M_tiles), 1)
    self.assertGreater(m.M_tiles[0].elemid.size, 0)
    matrix = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(matrix, d.M.numpy()[0], mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    rhs = wp.ones((1, m.nv), dtype=float)
    result = wp.zeros_like(rhs)
    mjw._src.smooth.factor_solve_i(m, d, d.M, d.qLD, d.qLDiagInv, result, rhs)
    _assert_eq(result.numpy()[0], np.linalg.solve(matrix, np.ones(m.nv)), "partial small-block solve")

  def test_factor_solve_i_heterogeneous_scalar_blocks(self):
    """Compact and triangular blocks of the same size share one scalar launch."""
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <freejoint/>
          <geom type="sphere" size=".1" pos=".2 .3 .4"/>
        </body>
        <body pos="1 0 0">
          <freejoint/>
          <geom type="sphere" size=".1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    )

    # one size-6 scalar tile holding both blocks: the offset-geom body factors (triangular), the
    # centered body stores only reciprocal diagonals (compact) and sorts first in the launch
    self.assertEqual(len(m.M_tiles), 1)
    self.assertEqual(m.M_tiles[0].size, 6)
    self.assertEqual(m.M_tiles[0].elemid.size, 0)
    block_adr = m.qLD_block_adr.numpy()
    self.assertTrue((block_adr[:6] >= 0).all())
    self.assertTrue((block_adr[6:] == types.Q_LD_BLOCK_COMPACT).all())
    np.testing.assert_array_equal(m.M_tiles[0].adr.numpy(), [6, 0])

    matrix = np.zeros((m.nv, m.nv))
    mujoco.mju_sym2dense(matrix, d.M.numpy()[0], mjm.M_rownnz, mjm.M_rowadr, mjm.M_colind)
    expected = np.linalg.solve(matrix, np.ones(m.nv))
    rhs = wp.ones((1, m.nv), dtype=float)
    result = wp.zeros_like(rhs)
    mjw._src.smooth.factor_solve_i(m, d, d.M, d.qLD, d.qLDiagInv, result, rhs)
    _assert_eq(result.numpy()[0], expected, "heterogeneous fused factor/solve")

    mjw.factor_m(m, d)
    result.zero_()
    mjw.solve_m(m, d, result, rhs)
    _assert_eq(result.numpy()[0], expected, "heterogeneous factor + solve")

  @parameterized.product(nworld=(1, 2), sparse_blocks=(False, True))
  def test_inv_m(self, nworld, sparse_blocks):
    """Tests inv_m for compact, scalar, tile, and sparse blocks with per-world masses."""
    # the 7-dof tree exceeds the patched dense block size and joins the sparse LDL region
    blocks = mock.patch.multiple("mujoco_warp._src.types", M_BLOCK_DENSE_MAX=6)
    with blocks if sparse_blocks else contextlib.nullcontext():
      mjm, mjd, m, d = test_data.fixture(
        xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint/>
            <geom pos=".2 0 0" size=".1" mass="1"/>
          </body>
          <body pos="1 0 0">
            <joint axis="1 0 0"/>
            <joint axis="0 1 0"/>
            <geom pos=".1 .1 .1" type="box" size=".1 .2 .1" mass=".7"/>
          </body>
          <body pos="2 0 0">
            <freejoint/>
            <geom type="box" size=".1 .2 .3" mass="2"/>
            <body pos=".2 0 0">
              <joint axis="0 1 0"/>
              <geom pos=".1 0 0" size=".05" mass=".5"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
        qpos_noise=0.3,
        nworld=nworld,
        batch_sizes={"body_mass": nworld},
      )
    block_adr = m.qLD_block_adr.numpy()[mjm.tree_dofadr]
    # the 2-dof scalar block takes the first 4 entries of qLD, ahead of the 7-dof tile block
    expected_blocks = [types.Q_LD_BLOCK_COMPACT, 0, types.Q_LD_BLOCK_SPARSE if sparse_blocks else 4]
    self.assertEqual(sorted(block_adr), sorted(expected_blocks))

    body_mass = m.body_mass.numpy()
    body_mass[nworld - 1] *= 1.0 + np.arange(mjm.nbody) / mjm.nbody
    m.body_mass.assign(body_mass)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.crb(m, d)
    mjw.factor_m(m, d)
    Minv = wp.full((nworld, m.Minv_block_total), wp.inf, dtype=float)
    mjw._src.smooth.inv_m(m, d, Minv)

    Minv, Minv_block_adr = Minv.numpy(), m.Minv_block_adr.numpy()
    for w in range(nworld):
      mjm.body_mass[:] = body_mass[w]
      mujoco.mj_forward(mjm, mjd)
      M = np.zeros((mjm.nv, mjm.nv))
      mujoco.mj_fullM(mjm, mjd, M)
      expected = np.linalg.inv(M)
      for start, size in zip(mjm.tree_dofadr, mjm.tree_dofnum):
        dofs = slice(start, start + size)
        adr = Minv_block_adr[start]
        _assert_eq(Minv[w, adr : adr + size * size], expected[dofs, dofs].reshape(-1), f"block {start} world {w}")
    if nworld == 2:
      self.assertFalse(np.allclose(Minv[0], Minv[1]))

  def test_factor_solve_mixed_blocks(self):
    """Per-block factor/solve: sparse LDL, scalar, and tile blocks all share one qLD."""

    # A 70-dof hinge chain (one block > M_BLOCK_DENSE_MAX -> sparse LDL), a 6-dof hinge chain
    # (scalar Cholesky), and a 7-dof hinge chain (tile Cholesky): factor_m/solve_m must run all
    # three passes into one qLD. (Coupled blocks, not free joints: a free joint on a sphere has
    # diagonal M and would take the compact path, which stores no factor.)
    def _hinge_chain(k):
      return (
        "".join(
          '<body pos="0 0 .05"><joint type="hinge" axis="0 1 0"/><geom type="capsule" size=".02 .025"/>' for _ in range(k)
        )
        + "</body>" * k
      )

    n = 70
    chain = (
      "".join('<body pos="0 0 .05"><joint type="hinge" axis="1 0 0"/><geom type="capsule" size=".02 .025"/>' for _ in range(n))
      + "</body>" * n
    )
    small = "".join(f'<body pos="{i} 0 1">{_hinge_chain(k)}</body>' for i, k in enumerate((6, 7)))
    xml = f"<mujoco><worldbody><body pos='0 0 2'>{chain}</body>{small}</worldbody></mujoco>"

    mjm, mjd, m, d = test_data.fixture(xml=xml)
    # genuinely mixed: all three factor paths active in one model
    self.assertTrue(any(tile.elemid.size == 0 for tile in m.M_tiles))
    self.assertTrue(any(tile.elemid.size > 0 for tile in m.M_tiles))
    self.assertGreater(d.qLD.shape[1], m.qLD_block_total)

    # M^{-1} @ qfrc_smooth parity against MuJoCo exercises both the packed and the LDL solve.
    ref = np.zeros((1, mjm.nv))
    mujoco.mj_solveM(mjm, mjd, ref, np.tile(mjd.qfrc_smooth, (1, 1)))

    mjw.crb(m, d)
    mjw.factor_m(m, d)
    res = wp.zeros((1, mjm.nv), dtype=float)
    mjw.solve_m(m, d, res, d.qfrc_smooth)
    _assert_eq(res.numpy()[0], ref[0], "M \\ qfrc_smooth (mixed blocks)")

  @parameterized.product(nworld=(1, 2), mode=("separate", "combined", "deterministic", "all_sparse", "wide"))
  def test_sparse_factor_sleep(self, nworld, mode):
    def chain(n):
      return '<body pos="0 0 .05"><joint axis="0 1 0"/><geom size=".02"/>' * n + "</body>" * n

    small = "" if mode == "all_sparse" else chain(4) + chain(7) + '<body><freejoint/><geom size=".1"/></body>'
    branches = chain(15) * 40 if mode == "wide" else chain(8) * 8
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option><flag contact="disable"/></option>
        <default><joint armature="1"/></default>
        <worldbody>
          <body><freejoint/><geom size=".1"/>{branches}</body>
          <body><freejoint/><geom size=".1"/>{chain(15) * 5}</body>
          {small}
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      qpos_noise=0.1,
    )
    matrices, expected = [], []
    rhs = np.random.default_rng(42).normal(size=(nworld, m.nv)).astype(np.float32)
    for world in range(nworld):
      if world:
        mujoco.mj_integratePos(mjm, mjd.qpos, np.ones(m.nv), 0.2)
        mujoco.mj_forward(mjm, mjd)
      matrices.append(mjd.M.copy())
      result = np.empty((1, m.nv))
      mujoco.mj_solveM(mjm, mjd, result, rhs[world : world + 1])
      expected.append(result[0])
    matrices = np.asarray(matrices, dtype=np.float32)
    expected = np.asarray(expected)
    d.M.assign(matrices)
    d.qLD.fill_(wp.inf)
    d.qLDiagInv.fill_(wp.inf)
    mjw.factor_m(m, d)
    block_adr = m.qLD_block_adr.numpy()
    m.opt.enableflags |= types.EnableBit.SLEEP
    if mode == "deterministic":
      m.opt.deterministic |= types.DeterminismType.ATOMICS
    b = wp.array(rhs)
    x = wp.full_like(b, wp.inf)
    scratch = wp.empty_like(x) if mode == "deterministic" else None
    with wp.ScopedCapture() as capture:
      if mode in ("combined", "all_sparse", "wide"):
        mjw._src.smooth.factor_solve_i(m, d, d.M, d.qLD, d.qLDiagInv, x, b)
      else:
        mjw.factor_m(m, d)
        mjw.solve_m(m, d, x, b, x_scratch=scratch)
    for phase in (0, 1):
      saved_factor, saved_diagonal = d.qLD.numpy(), d.qLDiagInv.numpy()
      awake = ((np.indices(d.tree_awake.shape).sum(axis=0) + phase) % 2).astype(np.int32)
      d.tree_awake.assign(awake)
      scale = 0.5 if phase == 0 else 2.0
      values = matrices * scale
      reference = expected / scale
      asleep_factor = np.zeros(d.qLD.shape, dtype=bool)
      for world in range(nworld):
        for i in range(m.nv):
          if not awake[world, mjm.dof_treeid[i]]:
            adr, end = mjm.M_rowadr[i], mjm.M_rowadr[i] + mjm.M_rownnz[i]
            values[world, adr:end] = np.nan
            asleep_factor[world, m.qLD_block_total + adr : m.qLD_block_total + end] = True
            reference[world, i] = 0
        for start, size in zip(mjm.tree_dofadr, mjm.tree_dofnum):
          if block_adr[start] >= 0 and not awake[world, mjm.dof_treeid[start]]:
            asleep_factor[world, block_adr[start] : block_adr[start] + size * size] = True
      d.M.assign(values)
      x.fill_(wp.inf)
      wp.capture_launch(capture.graph)
      np.testing.assert_allclose(x.numpy(), reference, atol=1e-5, rtol=1e-5)
      np.testing.assert_array_equal(d.qLD.numpy()[asleep_factor], saved_factor[asleep_factor])
      asleep_dof = awake[:, mjm.dof_treeid] == 0
      np.testing.assert_array_equal(d.qLDiagInv.numpy()[asleep_dof], saved_diagonal[asleep_dof])
      if nworld == 2:
        self.assertFalse(np.allclose(x.numpy()[0], x.numpy()[1]))

  def test_sparse_factor_strided(self):
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco><default><joint armature="1"/></default><worldbody>
        {'<body pos="0 0 .05"><joint/><geom size=".02"/>' * 70}{"</body>" * 70}
      </worldbody></mujoco>
      """,
    )
    storage = wp.full((1, 2 * d.qLD.shape[1]), -123.0, dtype=float)
    d.qLD = storage[:, ::2]
    mjw.factor_m(m, d)
    rhs = wp.ones((1, m.nv), dtype=float)
    out = wp.full_like(rhs, wp.inf)
    mjw.solve_m(m, d, out, rhs)
    expected = np.empty((1, m.nv))
    mujoco.mj_solveM(mjm, mjd, expected, rhs.numpy())
    np.testing.assert_allclose(out.numpy(), expected, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(storage.numpy()[:, 1::2], -123.0)

  def test_factor_solve_lu(self):
    """Tests factor_solve_lu with a sparse matrix representing a tree."""
    xml = """
    <mujoco>
      <option>
        <flag constraint="disable"/>
      </option>
      <worldbody>
        <body>
          <joint type="slide" axis="0 0 1"/>
          <geom size=".03"/>
          <body>
            <joint axis="0 1 0"/>
            <geom type="capsule" size=".01" fromto="0 0 0 .1 0 0"/>
          </body>
        </body>
        <body pos="0 0.1 0">
          <joint name="slide" type="slide" axis="0 0 1"/>
          <geom size=".03"/>
          <body>
            <joint name="hinge" axis="0 1 0"/>
            <geom type="capsule" size=".01" fromto="0 0 0 .1 0 0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, mjd, m, d = test_data.fixture(xml=xml)

    nv = m.nv
    nD = m.nD

    # Create a random non-symmetric diagonally dominant matrix
    np.random.seed(42)
    A = np.random.rand(nv, nv)
    A += np.diag(np.sum(np.abs(A), axis=1) + 1.0)

    # Zero out elements not in D-structure to enforce sparsity
    D_rowadr = m.D_rowadr.numpy()
    D_rownnz = m.D_rownnz.numpy()
    D_colind = m.D_colind.numpy()

    A_sparse = np.zeros((nv, nv))
    qLU_np = np.zeros((1, 1, nD), dtype=np.float32)

    for i in range(nv):
      row_start = D_rowadr[i]
      row_nnz = D_rownnz[i]
      for k in range(row_nnz):
        j = D_colind[row_start + k]
        A_sparse[i, j] = A[i, j]
        qLU_np[0, 0, row_start + k] = A[i, j]

    wp.copy(d.qLU, wp.array(qLU_np, dtype=float))

    vec = wp.ones((1, nv), dtype=float)
    res = wp.zeros((1, nv), dtype=float)

    mjw._src.smooth.factor_solve_lu(m, d, d.qLU, res, vec)

    expected_res = np.linalg.solve(A_sparse, vec.numpy()[0])
    _assert_eq(res.numpy()[0], expected_res, "qLU \\ 1 (sparse)")

  @parameterized.named_parameters(
    (
      "lift_pinch_moving",
      """
      <mujoco>
        <worldbody>
          <site name="p0" pos="-1 .3 0"/>
          <geom name="cyl1" type="cylinder" size=".2 .05"/>
          <site name="s1" pos="0 -1 0"/>
          <body pos="1 0 0">
            <joint name="lift_slide" type="slide" axis="0 1 0"/>
            <geom name="cyl2" type="cylinder" size=".2 .05"/>
            <site name="s2" pos="0 -1 0"/>
          </body>
          <site name="p1" pos="2 .3 0"/>

          <body name="pinch" pos="0 5 0">
            <site name="pinch_p0" pos="-1 0 0"/>
            <geom name="pinch_cyl1" type="cylinder" size=".2 .05"/>
            <site name="pinch_s1" pos="0 -1 0"/>
            <body pos=".3 .05 0">
              <joint name="pinch_slide" type="slide" axis="1 0 0"/>
              <geom name="pinch_cyl2" type="cylinder" size=".15 .05"/>
              <site name="pinch_s2" pos="0 1 0"/>
              <site name="pinch_p1" pos="1 0 .1"/>
            </body>
          </body>

          <body name="moving" pos="0 10 0">
            <site name="a" pos="-.8 .3 -.1"/>
            <body>
              <joint name="h1"/>
              <geom name="c1" type="cylinder" pos=".1 0 0" size=".15 .1"/>
              <site name="side1" pos=".1 -.5 0"/>
              <body pos=".6 0 0">
                <joint name="slide2" type="slide" axis="0 1 0"/>
                <geom name="c2" type="cylinder" size=".1 .1"/>
                <site name="side2" pos="0 .5 0"/>
              </body>
            </body>
            <body pos="1.2 0 0">
              <joint name="slide3" type="slide" axis="1 0 0"/>
              <joint name="h3"/>
              <geom name="c3" type="cylinder" pos=".1 0 0" size=".12 .1"/>
              <site name="side3" pos=".1 -.5 0"/>
              <site name="b" pos=".7 .2 .2"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <spatial>
            <site site="p0"/>
            <geom geom="cyl1" sidesite="s1"/>
            <site site="p1"/>
          </spatial>
          <spatial>
            <site site="p0"/>
            <geom geom="cyl1" sidesite="s1"/>
            <geom geom="cyl2" sidesite="s2"/>
            <site site="p1"/>
          </spatial>
          <spatial>
            <site site="pinch_p0"/>
            <geom geom="pinch_cyl1" sidesite="pinch_s1"/>
            <geom geom="pinch_cyl2" sidesite="pinch_s2"/>
            <site site="pinch_p1"/>
          </spatial>
          <spatial>
            <site site="a"/>
            <site site="side1"/>
          </spatial>
          <spatial>
            <site site="a"/>
            <geom geom="c1" sidesite="side1"/>
            <geom geom="c2" sidesite="side2"/>
            <geom geom="c3" sidesite="side3"/>
            <site site="b"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      np.array([[-0.3, 0.0, 0.2, -0.05, 0.1, -0.3], [0.5, 0.02, -0.3, 0.1, -0.1, 0.4]]),
      None,
    ),
    (
      "idlers",
      """
      <mujoco>
        <worldbody>
          <site name="p0" pos=".2 .05 0"/>
          <geom name="idler1" type="cylinder" pos="1 0 0" size=".15 .05"/>
          <site name="s1" pos="1 1 0"/>
          <body name="link2" pos="1 0 0">
            <joint name="elbow"/>
            <geom name="idler2" type="cylinder" pos=".45 0 0" size=".15 .05"/>
            <site name="s2" pos=".45 1 0"/>
            <site name="p1" pos=".9 -.1 0"/>
          </body>
        </worldbody>
        <tendon>
          <spatial>
            <site site="p0"/>
            <geom geom="idler1" sidesite="s1"/>
            <geom geom="idler2" sidesite="s2"/>
            <site site="p1"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      np.deg2rad(np.array([-80, -60, -30, 0, 5, 10, 30, 50, 65, 70, 80]))[:, None],
      None,
    ),
    (
      "out_of_order",
      """
      <mujoco>
        <option>
          <flag gravity="disable" contact="disable"/>
        </option>
        <worldbody>
          <body name="frame" pos="0.131747 0.533146 0.264571" quat="-0.770477 0.247464 -0.222424 -0.543740">
            <freejoint name="root"/>
            <geom type="sphere" size=".01" mass="1"/>
            <body name="b0" pos="0.512794 -0.112931 0">
              <joint name="x0" type="slide" axis="1 0 0"/>
              <joint name="y0" type="slide" axis="0 1 0"/>
              <geom name="g0" type="cylinder" size="0.063056 .05" mass=".1"/>
              <site name="side0" pos="0.089217 -0.072144 0"/>
            </body>
            <body name="b1" pos="0.939215 -0.189728 0">
              <joint name="x1" type="slide" axis="1 0 0"/>
              <joint name="y1" type="slide" axis="0 1 0"/>
              <geom name="g1" type="cylinder" size="0.075788 .05" mass=".1"/>
              <site name="side1" pos="-0.073000 0.104690 0"/>
            </body>
            <body name="ob" pos="-0.612987 -0.097088 0">
              <joint name="ox" type="slide" axis="1 0 0"/>
              <joint name="oy" type="slide" axis="0 1 0"/>
              <geom type="sphere" size=".01" mass=".1"/>
              <site name="origin"/>
            </body>
            <body name="ib" pos="1.267398 -0.005036 0">
              <joint name="ix" type="slide" axis="1 0 0"/>
              <joint name="iy" type="slide" axis="0 1 0"/>
              <geom type="sphere" size=".01" mass=".1"/>
              <site name="insertion"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <spatial name="t">
            <site site="origin"/>
            <geom geom="g0" sidesite="side0"/>
            <geom geom="g1" sidesite="side1"/>
            <site site="insertion"/>
          </spatial>
        </tendon>
        <keyframe>
          <key
            qpos="0.864391 0.371005 -0.759842 0.024081 0.525930 -0.383882 0.758585 0.364836
                  0.285669 -0.326605 0.400209 0.300055 0.509420 0.111499 0.010231"
          />
        </keyframe>
      </mujoco>
      """,
      None,
      0,
    ),
  )
  def test_tendon_chain(self, xml, qpos, keyframe):
    """Tests wrapping chains: lift-off, pinch, moving bodies, idlers, and out-of-order cases."""
    nworld = 1 if qpos is None else qpos.shape[0]
    mjm, mjd, m, d = test_data.fixture(xml=xml, nworld=nworld, keyframe=keyframe)
    mjds = _assert_tendon_parity(mjm, m, d, mjd.qpos[None] if qpos is None else qpos)

    if self._testMethodName.endswith("_lift_pinch_moving"):
      # lift_chain: touched in world 0, lifted off in world 1
      self.assertEqual([mjd.ten_wrapnum[1] for mjd in mjds], [6, 4])
      self.assertFalse(np.allclose(d.ten_length.numpy()[0, 1], d.ten_length.numpy()[1, 1]))

      # pinch_chain: both cylinders touched, pinched segment has zero length
      for w_mjd in mjds:
        self.assertEqual(w_mjd.ten_wrapnum[2], 6)
        adr = w_mjd.ten_wrapadr[2]
        wrap_xpos = w_mjd.wrap_xpos.reshape(-1, 3)
        np.testing.assert_allclose(wrap_xpos[adr + 2], wrap_xpos[adr + 3])
      self.assertFalse(np.allclose(d.ten_J.numpy()[0, 2], d.ten_J.numpy()[1, 2]))

      # moving_chain: all three cylinders touched, states differ across worlds
      for w_mjd in mjds:
        self.assertEqual(w_mjd.ten_wrapnum[4], 8)
      self.assertFalse(np.allclose(d.ten_length.numpy()[0, 4], d.ten_length.numpy()[1, 4]))
      self.assertFalse(np.allclose(d.ten_J.numpy()[0, 4], d.ten_J.numpy()[1, 4]))
    elif self._testMethodName.endswith("_idlers"):
      # both idlers touched, then idler1 lifted off (~7.5 deg), then idler2 (~57 deg)
      self.assertEqual([w_mjd.ten_wrapnum[0] for w_mjd in mjds], [6, 6, 6, 6, 6, 4, 4, 4, 2, 2, 2])
      angles = np.rad2deg(qpos[:, 0])
      ten_length = d.ten_length.numpy()[:, 0]
      for angle, length in ((-60, 1.93175905828621), (0, 1.77467942560672), (30, 1.67365293528029), (70, 1.42274653093137)):
        np.testing.assert_allclose(ten_length[np.argmin(np.abs(angles - angle))], length, atol=1e-5)

  @parameterized.parameters(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE)
  def test_tendon_armature(self, jacobian):
    mjm, mjd, m, d = test_data.fixture("tendon/armature.xml", keyframe=0, overrides={"opt.jacobian": jacobian})

    # M
    d.M.fill_(wp.inf)

    mjw._src.smooth.crb(m, d)
    mjw._src.smooth.tendon_armature(m, d)

    _assert_eq(d.M.numpy()[0], mjd.M, "M")

    # qfrc_bias
    d.qfrc_bias.fill_(wp.inf)

    mjw._src.smooth.rne(m, d)
    mjw._src.smooth.tendon_bias(m, d, d.qfrc_bias)
    _assert_eq(d.qfrc_bias.numpy()[0], mjd.qfrc_bias, "qfrc_bias")

  def test_tendon_dot_zero_length_segment(self):
    """Tests tendon_bias matches MuJoCo sparse when a spatial segment has zero length."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <site name="s0" pos="0.1 0.2 1.0"/>
          <body name="c1" pos="0 0 0.5">
            <joint name="h1"/>
            <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.02" mass="0.3" contype="0" conaffinity="0"/>
            <site name="s1" pos="0.25 0.125 0"/>
            <body name="c2" pos="0.5 0 0">
              <joint name="h2" axis="0 1 1"/>
              <geom type="capsule" fromto="0 0 0 -0.25 0 0" size="0.02" mass="0.3" contype="0" conaffinity="0"/>
              <site name="s2" pos="-0.25 0.125 0"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <spatial name="t" armature="5">
            <site site="s0"/>
            <site site="s1"/>
            <site site="s2"/>
          </spatial>
          <spatial name="t_rev" armature="5">
            <site site="s2"/>
            <site site="s1"/>
            <site site="s0"/>
          </spatial>
        </tendon>
        <keyframe>
          <key qpos="0.3 0" qvel="0.7 -0.5"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )

    for h2 in (0.0, 1e-3, -1e-3, 0.4):
      if h2 != 0.0:
        mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
        mjd.qpos[1] = h2
        mujoco.mj_forward(mjm, mjd)
        d = mjw.put_data(mjm, mjd)
      d.qfrc_bias.fill_(wp.inf)
      mjw._src.smooth.rne(m, d)
      mjw._src.smooth.tendon_bias(m, d, d.qfrc_bias)
      _assert_eq(d.qfrc_bias.numpy()[0], mjd.qfrc_bias, f"qfrc_bias (h2={h2})")

  @parameterized.product(jacobian=(mujoco.mjtJacobian.mjJAC_SPARSE, mujoco.mjtJacobian.mjJAC_DENSE), nworld=(1, 2))
  def test_actuator_armature(self, jacobian, nworld):
    """Tests actuator armature contribution to joint and tendon armature."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 -10"/>
        <worldbody>
          <site name="s0" pos="0 0 .5"/>
          <body>
            <joint name="j0" axis="0 1 0"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
            <site name="s1" pos=".2 0 .05"/>
            <body pos=".3 0 0">
              <joint name="j1" axis="0 1 0"/>
              <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
              <site name="s2" pos=".2 0 .05"/>
              <body pos=".3 0 0">
                <joint name="j2" type="slide" axis="1 0 0"/>
                <geom size=".05"/>
              </body>
            </body>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t0">
            <joint joint="j1" coef="1"/>
            <joint joint="j2" coef="-.5"/>
          </fixed>
          <spatial name="t1">
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
          <spatial name="t2" damping=".2">
            <site site="s0"/>
            <site site="s2"/>
          </spatial>
        </tendon>
        <actuator>
          <motor joint="j0" gear="2" armature=".3"/>
          <motor joint="j0" gear="-3" armature=".1"/>
          <general jointinparent="j1" gear="1.5" armature=".2"/>
          <motor tendon="t0" gear="2" armature=".4"/>
          <motor tendon="t1" gear="2" armature=".4" damping=".3 .1 0"/>
          <motor tendon="t2" gear="1.5" armature=".2"/>
          <motor tendon="t2" gear="-3" armature=".1" damping=".2"/>
        </actuator>
        <keyframe>
          <key qpos=".3 -.4 .05" qvel="1.5 -2 .5"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      overrides={"opt.jacobian": jacobian},
      batch_sizes={"actuator_armature": nworld, "actuator_gear": nworld},
    )

    # actuator armature is not folded into joint and tendon armature
    _assert_eq(m.dof_armature.numpy()[0], mjm.dof_armature, "dof_armature")
    _assert_eq(m.tendon_armature.numpy()[0], mjm.tendon_armature, "tendon_armature")

    armature = np.tile(mjm.actuator_armature, (nworld, 1))
    gear = np.tile(mjm.actuator_gear, (nworld, 1, 1))
    if nworld == 2:
      armature[1] *= 2.0
      gear[1] *= 0.5
    m.actuator_armature.assign(armature)
    m.actuator_gear.assign(gear)

    d.M.fill_(wp.inf)
    mjw._src.smooth.crb(m, d)
    mjw._src.smooth.tendon_armature(m, d)
    M = d.M.numpy()

    d.qfrc_bias.fill_(wp.inf)
    mjw._src.smooth.rne(m, d)
    mjw._src.smooth.tendon_bias(m, d, d.qfrc_bias)
    qfrc_bias = d.qfrc_bias.numpy()

    d.qacc.fill_(wp.inf)
    mjw.forward(m, d)
    for arr in (d.cacc, d.cfrc_int, d.cfrc_ext):
      arr.fill_(wp.inf)
    mjw.rne_postconstraint(m, d)

    for world in range(nworld):
      mjm.actuator_armature[:] = armature[world]
      mjm.actuator_gear[:] = gear[world]
      mujoco.mj_forward(mjm, mjd)
      mujoco.mj_rnePostConstraint(mjm, mjd)
      _assert_eq(M[world], mjd.M, f"M_world_{world}")
      _assert_eq(qfrc_bias[world], mjd.qfrc_bias, f"qfrc_bias_world_{world}")
      _assert_eq(d.qacc.numpy()[world], mjd.qacc, f"qacc_world_{world}")
      _assert_eq(d.cacc.numpy()[world], mjd.cacc, f"cacc_world_{world}")
      _assert_eq(d.cfrc_int.numpy()[world], mjd.cfrc_int, f"cfrc_int_world_{world}")
      _assert_eq(d.cfrc_ext.numpy()[world], mjd.cfrc_ext, f"cfrc_ext_world_{world}")
    if nworld == 2:
      self.assertFalse(np.allclose(M[0], M[1]))
      self.assertFalse(np.allclose(qfrc_bias[0], qfrc_bias[1]))

  @parameterized.parameters(1, 2)
  def test_spatial_tendon_wrap_parallel(self, nworld):
    """Tests parallel spatial tendon wrap path across mixed tendon types and worlds."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="wrap_sphere" size="0.3"/>
          <site name="s_left" pos="-0.6 0.1 0"/>
          <site name="s_mid" pos="0 0.5 0"/>
          <body>
            <joint name="j0" type="slide" axis="0 1 0"/>
            <geom size="0.05"/>
            <site name="s_right" pos="0.6 0.1 0"/>
          </body>
        </worldbody>
        <tendon>
          <fixed>
            <joint joint="j0" coef="1"/>
          </fixed>
          <spatial>
            <pulley divisor="2"/>
            <site site="s_left"/>
            <site site="s_mid"/>
          </spatial>
          <spatial>
            <site site="s_left"/>
            <geom geom="wrap_sphere"/>
            <site site="s_right"/>
          </spatial>
          <spatial>
            <site site="s_mid"/>
            <site site="s_right"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1, 0] = 0.8
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mujoco.mj_kinematics(mjm, mjd1)
      mujoco.mj_comPos(mjm, mjd1)
      mujoco.mj_tendon(mjm, mjd1)
      mjds.append(mjd1)
      mjw.kinematics(m, d)
      mjw.com_pos(m, d)

    for arr in (d.ten_length, d.ten_J, d.wrap_xpos):
      arr.fill_(wp.inf)
    for arr in (d.wrap_obj, d.ten_wrapnum, d.ten_wrapadr):
      arr.fill_(-1)

    mjw.tendon(m, d)

    ten_length = d.ten_length.numpy()
    ten_J = d.ten_J.numpy()
    wrap_xpos = d.wrap_xpos.numpy()
    wrap_obj = d.wrap_obj.numpy()
    ten_wrapnum = d.ten_wrapnum.numpy()
    ten_wrapadr = d.ten_wrapadr.numpy()
    for w in range(nworld):
      _assert_eq(ten_length[w], mjds[w].ten_length, f"ten_length_world_{w}")
      _assert_eq(ten_J[w], mjds[w].ten_J, f"ten_J_world_{w}")
      _assert_eq(wrap_xpos[w], mjds[w].wrap_xpos, f"wrap_xpos_world_{w}")
      _assert_eq(wrap_obj[w], mjds[w].wrap_obj, f"wrap_obj_world_{w}")
      _assert_eq(ten_wrapnum[w], mjds[w].ten_wrapnum, f"ten_wrapnum_world_{w}")
      _assert_eq(ten_wrapadr[w], mjds[w].ten_wrapadr, f"ten_wrapadr_world_{w}")

    if nworld == 2:
      self.assertFalse(np.array_equal(ten_wrapnum[0], ten_wrapnum[1]))
      self.assertFalse(np.array_equal(ten_wrapadr[0], ten_wrapadr[1]))

  @parameterized.parameters(1, 2)
  def test_spatial_tendon_shared_ancestors(self, nworld):
    """Tests tendon Jacobians with shared ancestor dofs; catches walks that stop early."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="base" pos="0 0 1">
            <freejoint/>
            <geom size="0.1"/>
            <body name="upper">
              <joint type="hinge" axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03"/>
              <site name="s_upper" pos="0.05 0 0"/>
              <body name="lower" pos="0 0 -0.3">
                <joint type="hinge" axis="1 0 0"/>
                <geom name="wrap_cylinder" type="cylinder" size="0.08 0.05" zaxis="0 1 0"/>
                <site name="side" pos="0.15 0 0"/>
                <body name="hand" pos="0 0 -0.3">
                  <joint type="ball"/>
                  <geom size="0.03"/>
                  <site name="s_hand" pos="0.05 0 0"/>
                </body>
              </body>
            </body>
            <body name="other" pos="0.2 0 0">
              <joint type="hinge" axis="0 0 1"/>
              <geom name="wrap_far" size="0.01" pos="0 0.5 0"/>
              <site name="s_other" pos="0 0.1 0"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <spatial>
            <site site="s_upper"/>
            <site site="s_hand"/>
          </spatial>
          <spatial>
            <site site="s_hand"/>
            <site site="s_other"/>
          </spatial>
          <spatial>
            <site site="s_upper"/>
            <geom geom="wrap_cylinder" sidesite="side"/>
            <site site="s_hand"/>
          </spatial>
          <spatial>
            <site site="s_upper"/>
            <geom geom="wrap_far"/>
            <site site="s_hand"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      qpos_noise=0.3,
      nworld=nworld,
    )

    # the third tendon wraps its cylinder and the fourth misses its sphere
    self.assertGreater(mjd.ten_wrapnum[2], 2)
    self.assertEqual(mjd.ten_wrapnum[3], 2)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      # move the base and bend the elbow so world 1's Jacobians differ from world 0's
      qpos[1, 3:7] = np.array([0.9, 0.3, -0.2, 0.25]) / np.linalg.norm([0.9, 0.3, -0.2, 0.25])
      qpos[1, 8] += 0.4
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mujoco.mj_kinematics(mjm, mjd1)
      mujoco.mj_comPos(mjm, mjd1)
      mujoco.mj_tendon(mjm, mjd1)
      mjds.append(mjd1)
      mjw.kinematics(m, d)
      mjw.com_pos(m, d)

    d.ten_length.fill_(wp.inf)
    d.ten_J.fill_(wp.inf)

    mjw.tendon(m, d)

    ten_length = d.ten_length.numpy()
    ten_J = d.ten_J.numpy()
    for w in range(nworld):
      _assert_eq(ten_length[w], mjds[w].ten_length, f"ten_length_world_{w}")
      _assert_eq(ten_J[w], mjds[w].ten_J, f"ten_J_world_{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(ten_J[0], ten_J[1]))

  @parameterized.parameters(1, 2)
  def test_tendon_armature_runtime_update(self, nworld):
    """Tests runtime updates to tendon_armature and actuator_armature inside a captured graph."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 -10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <site name="s0" pos="0 0 .5"/>
          <body>
            <joint name="j0" axis="0 1 0"/>
            <geom type="capsule" size=".05" fromto="0 0 0 .3 0 0"/>
            <site name="s1" pos=".2 0 .05"/>
            <body pos=".3 0 0">
              <joint type="ball"/>
              <joint name="j2" type="slide" axis="1 0 0"/>
              <geom size=".05"/>
              <site name="s2" pos=".1 .05 0"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <fixed name="t0">
            <joint joint="j0" coef="1"/>
            <joint joint="j2" coef="-.5"/>
          </fixed>
          <spatial name="t1">
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
          <spatial name="t2">
            <pulley divisor="2"/>
            <site site="s0"/>
            <site site="s2"/>
          </spatial>
        </tendon>
        <actuator>
          <motor tendon="t1" gear="2" damping=".1"/>
        </actuator>
        <keyframe>
          <key qpos=".3 1 .1 -.2 0 .05" qvel="1.2 -.8 .5 -.4 .6"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      batch_sizes={
        "tendon_armature": nworld,
        "actuator_armature": nworld,
        "dof_invweight0": nworld,
        "body_invweight0": nworld,
        "tendon_invweight0": nworld,
        "actuator_acc0": nworld,
      },
    )

    with wp.ScopedCapture() as capture:
      mjw.set_const(m, d)
      mjw.forward(m, d)
      mjw.rne_postconstraint(m, d)

    for arr in (d.M, d.qfrc_bias, d.qacc, d.cacc, d.cfrc_int, d.cfrc_ext):
      arr.fill_(wp.inf)
    wp.capture_launch(capture.graph)
    M_zero = d.M.numpy().copy()
    bias_zero = d.qfrc_bias.numpy().copy()
    _assert_eq(M_zero[0], mjd.M, "M_zero")
    _assert_eq(bias_zero[0], mjd.qfrc_bias, "qfrc_bias_zero")

    ten_arm = np.tile(np.array([0.2, 0.0, 0.3], dtype=np.float32), (nworld, 1))
    act_arm = np.tile(np.array([0.15], dtype=np.float32), (nworld, 1))
    if nworld == 2:
      ten_arm[1] = [0.4, 0.1, 0.5]
      act_arm[1] = [0.35]
    m.tendon_armature.assign(ten_arm)
    m.actuator_armature.assign(act_arm)

    for arr in (d.M, d.qfrc_bias, d.qacc, d.cacc, d.cfrc_int, d.cfrc_ext):
      arr.fill_(wp.inf)
    wp.capture_launch(capture.graph)

    M = d.M.numpy()
    qfrc_bias = d.qfrc_bias.numpy()
    qacc = d.qacc.numpy()
    cacc = d.cacc.numpy()
    cfrc_int = d.cfrc_int.numpy()
    cfrc_ext = d.cfrc_ext.numpy()
    dof_invweight0 = m.dof_invweight0.numpy()
    body_invweight0 = m.body_invweight0.numpy()
    tendon_invweight0 = m.tendon_invweight0.numpy()
    actuator_acc0 = m.actuator_acc0.numpy()
    self.assertFalse(np.allclose(M[0], M_zero[0]))
    self.assertFalse(np.allclose(qfrc_bias[0], bias_zero[0]))

    for w in range(nworld):
      mjm.tendon_armature[:] = ten_arm[w]
      mjm.actuator_armature[:] = act_arm[w]
      mujoco.mj_setConst(mjm, mjd)
      mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
      mujoco.mj_forward(mjm, mjd)
      mujoco.mj_rnePostConstraint(mjm, mjd)
      _assert_eq(dof_invweight0[w], mjm.dof_invweight0, f"dof_invweight0_world_{w}")
      _assert_eq(body_invweight0[w], mjm.body_invweight0, f"body_invweight0_world_{w}")
      _assert_eq(tendon_invweight0[w], mjm.tendon_invweight0, f"tendon_invweight0_world_{w}")
      _assert_eq(actuator_acc0[w], mjm.actuator_acc0, f"actuator_acc0_world_{w}")
      _assert_eq(M[w], mjd.M, f"M_world_{w}")
      _assert_eq(qfrc_bias[w], mjd.qfrc_bias, f"qfrc_bias_world_{w}")
      _assert_eq(qacc[w], mjd.qacc, f"qacc_world_{w}")
      _assert_eq(cacc[w], mjd.cacc, f"cacc_world_{w}")
      _assert_eq(cfrc_int[w], mjd.cfrc_int, f"cfrc_int_world_{w}")
      _assert_eq(cfrc_ext[w], mjd.cfrc_ext, f"cfrc_ext_world_{w}")

    if nworld == 2:
      self.assertFalse(np.allclose(M[0], M[1]))
      self.assertFalse(np.allclose(qfrc_bias[0], qfrc_bias[1]))

  @parameterized.product(
    nworld=(1, 2),
    actuator=(
      '<dcmotor tendon="t0" gear="3" motorconst="2" resistance="1" input="none"/>',
      '<pid tendon="t0" gear="3" input="pos vel ff" kp="10" kv="2"/>',
    ),
  )
  def test_rne_postconstraint_tendon_actuator_nu_mismatch(self, nworld, actuator):
    """Tests rne_postconstraint tendon actuator forces when nu != nactuator."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <site name="s0"/>
          <body pos="0.3 0 0">
            <joint name="j0" type="slide" axis="1 0 0"/>
            <geom size="0.1"/>
            <site name="s1" pos="0.1 0 0"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="t0">
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
        </tendon>
        <actuator>
          {actuator}
        </actuator>
        <keyframe>
          <key qvel="1.5"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
    )
    self.assertNotEqual(m.nu, m.nactuator)

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qvel = d.qvel.numpy()
      qvel[1] = -2.0
      d.qvel.assign(qvel)
      mjd1.qvel[:] = qvel[1]
      mjds.append(mjd1)

    mjw.forward(m, d)
    d.cfrc_ext.fill_(wp.inf)
    mjw.rne_postconstraint(m, d)

    cfrc_ext = d.cfrc_ext.numpy()
    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      mujoco.mj_rnePostConstraint(mjm, mjds[w])
      _assert_eq(cfrc_ext[w], mjds[w].cfrc_ext, f"cfrc_ext_world_{w}")
    if nworld == 2:
      self.assertFalse(np.allclose(cfrc_ext[0], cfrc_ext[1]))

  @parameterized.product(
    nworld=(1, 2),
    cone=(ConeType.PYRAMIDAL, ConeType.ELLIPTIC),
  )
  def test_transmission_body_moment_njmax_overflow(self, nworld, cone):
    """Tests body adhesion transmission when a contact overflows njmax."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="5 5 0.1"/>
          <body name="b1" pos="0 0 1">
            <freejoint/>
            <geom size="0.1" pos="-0.1 0 0"/>
            <geom size="0.1" pos="0.1 0 0"/>
          </body>
        </worldbody>
        <actuator>
          <adhesion name="adhere" body="b1" ctrlrange="0 1"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      njmax=5,
      overrides={"opt.cone": cone},
    )

    qpos = d.qpos.numpy()
    qpos[:, 2] = 0.05
    if nworld == 2:
      qpos[1, 2] = 0.04
      qpos[1, 4] = 0.1
    d.qpos.assign(qpos)

    d.actuator_length.fill_(wp.inf)
    d.actuator_moment.fill_(wp.inf)
    mjw.fwd_position(m, d)

    moment = d.actuator_moment.numpy()
    moment_rownnz = d.moment_rownnz.numpy()
    moment_rowadr = d.moment_rowadr.numpy()
    moment_colind = d.moment_colind.numpy()
    self.assertTrue(np.all(np.isfinite(moment)))

    # Compare against MuJoCo C where the same contact has efc_address == -1.
    efc_addr = d.contact.efc_address.numpy()[: 2 * nworld, 0]
    worldids = d.contact.worldid.numpy()[: 2 * nworld]
    geoms = d.contact.geom.numpy()[: 2 * nworld]
    dense_moments = []
    for w in range(nworld):
      mjd_ref = mujoco.MjData(mjm)
      mjd_ref.qpos[:] = qpos[w]
      mujoco.mj_fwdPosition(mjm, mjd_ref)
      dropped = geoms[(worldids == w) & (efc_addr < 0)]
      self.assertEqual(len(dropped), 1)
      for ci in range(mjd_ref.ncon):
        if np.array_equal(mjd_ref.contact.geom[ci], dropped[0]):
          mjd_ref.contact.efc_address[ci] = -1
      mujoco.mj_transmission(mjm, mjd_ref)
      ref_dense = np.zeros((mjm.nu, mjm.nv))
      wp_dense = np.zeros((mjm.nu, mjm.nv))
      mujoco.mju_sparse2dense(
        ref_dense, mjd_ref.actuator_moment, mjd_ref.moment_rownnz, mjd_ref.moment_rowadr, mjd_ref.moment_colind
      )
      mujoco.mju_sparse2dense(wp_dense, moment[w], moment_rownnz[w], moment_rowadr[w], moment_colind[w])
      _assert_eq(wp_dense, ref_dense, f"actuator_moment_world_{w}")
      dense_moments.append(wp_dense)

    if nworld == 2:
      self.assertFalse(np.allclose(dense_moments[0], dense_moments[1]))

  @parameterized.product(nworld=(1, 2), disableflags=(0, DisableBit.SPRING, DisableBit.DAMPER))
  def test_rne_postconstraint_tendon_cable(self, nworld, disableflags):
    """Tests rne_postconstraint spring-damper forces of cables, incl. actuator damping only."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <site name="a0"/>
          <site name="a1" pos="0 1 0"/>
          <site name="a2" pos="0 2 0"/>
          <body pos="1 0 0">
            <joint type="slide" axis="1 0 0" stiffness="10" springyield="0.05"/>
            <geom size=".05"/>
            <site name="s0"/>
          </body>
          <body pos="1 1 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size=".05"/>
            <site name="s1"/>
          </body>
          <body pos="1 2 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size=".05"/>
            <site name="s2"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="100" damping="20" springlength="0 .9" springyield="0.05">
            <site site="a0"/>
            <site site="s0"/>
          </spatial>
          <spatial name="actuated" stiffness="50" springlength="0 .9">
            <site site="a1"/>
            <site site="s1"/>
          </spatial>
          <spatial name="damper_only" springlength="0 .9">
            <site site="a2"/>
            <site site="s2"/>
          </spatial>
          <spatial stiffness="30" damping="4" springlength=".1 .9">
            <site site="a2"/>
            <site site="s2"/>
          </spatial>
        </tendon>
        <actuator>
          <general tendon="actuated" damping="5"/>
          <general tendon="damper_only" damping="3"/>
        </actuator>
        <keyframe>
          <key qpos=".02 .05 .1" qvel="-1 2 .5"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      overrides={"opt.disableflags": disableflags},
    )

    padr = mjm.tendon_plasticadr[0]
    self.assertGreater(padr, 0)
    plastic = np.tile(mjd.plastic, (nworld, 1))
    plastic[:, 0] = 0.2
    plastic[0, padr + 1] = 0.94
    mjd.plastic[:] = plastic[0]
    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qvel = d.qvel.numpy()
      qpos[1] = [0.3, -0.2, 0.2]
      qvel[1] = [0.4, -3.0, -1.0]
      plastic[1, padr + 1] = 1.05
      d.qpos.assign(qpos)
      d.qvel.assign(qvel)
      mjd1.qpos[:] = qpos[1]
      mjd1.qvel[:] = qvel[1]
      mjd1.plastic[:] = plastic[1]
      mjds.append(mjd1)
    d.plastic.assign(plastic)

    mjw.forward(m, d)
    d.cfrc_ext.fill_(wp.inf)
    mjw.rne_postconstraint(m, d)

    cfrc_ext = d.cfrc_ext.numpy()
    for w in range(nworld):
      mujoco.mj_forward(mjm, mjds[w])
      mujoco.mj_rnePostConstraint(mjm, mjds[w])
      _assert_eq(cfrc_ext[w], mjds[w].cfrc_ext, f"cfrc_ext_world_{w}")
    if nworld == 2:
      self.assertFalse(np.allclose(cfrc_ext[0], cfrc_ext[1]))

  def test_solve_ld_diag_sleeping_dofs(self):
    """smooth.solve_LD_diag zeros sleeping DOFs and matches diagonal solve on awake DOFs."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body pos="0 0 0.5">
            <joint type="slide" axis="0 0 1"/>
            <geom size="0.1" mass="2.0"/>
          </body>
          <body pos="0.5 0 0.5">
            <joint type="slide" axis="1 0 0"/>
            <geom size="0.1" mass="4.0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
    )
    self.assertEqual(d.qLD.shape[1], 0)
    mjw.forward(m, d)

    # Sleep tree 0 in world 0 and tree 1 in world 1; keep the other tree awake.
    d.tree_awake.assign(np.array([[0, 1], [1, 0]], dtype=np.int32))
    y = wp.array(np.array([[3.0, -5.0], [7.0, 11.0]], dtype=np.float32))
    x = wp.full((2, m.nv), wp.inf, dtype=float)
    smooth.solve_LD(m, d, d.qLD, d.qLDiagInv, x, y)

    x_np = x.numpy()
    expected = d.qLDiagInv.numpy() * y.numpy()
    self.assertEqual(x_np[0, 0], 0.0)
    np.testing.assert_allclose(x_np[0, 1], expected[0, 1], atol=1e-6)
    np.testing.assert_allclose(x_np[1, 0], expected[1, 0], atol=1e-6)
    self.assertEqual(x_np[1, 1], 0.0)

  @parameterized.parameters(1, 2)
  def test_spatial_tendon_pulley_wrap_prm(self, nworld):
    """Tests batched wrap_prm scaling for spatial site, geom, and chain tendons with pulleys."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <site name="sw0"/>
          <site name="sw1" pos="0.5 0.2 0"/>
          <site name="sw2" pos="0.25 0.2 0"/>
          <geom name="sph" size="0.08" pos="0.15 0.02 0.04"/>
          <geom name="cyl" type="cylinder" size="0.08 0.3" pos="0.5 0 0.1"/>
          <geom name="cyl2" type="cylinder" size="0.08 0.3" pos="0.25 0 0.1"/>
          <body pos="0.3 0 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size="0.05"/>
            <site name="s0" pos="0 0 0.1"/>
            <body pos="0.4 0 0">
              <joint axis="0 1 0"/>
              <geom size="0.05"/>
              <site name="s1" pos="0 0 0.2"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <spatial name="t_site">
            <site site="sw0"/>
            <site site="s0"/>
            <pulley divisor="2"/>
            <site site="sw0"/>
            <site site="s1"/>
            <pulley divisor="3"/>
            <site site="s0"/>
            <site site="s1"/>
          </spatial>
          <spatial name="t_geom">
            <site site="sw0"/>
            <geom geom="sph"/>
            <site site="s0"/>
            <pulley divisor="2.5"/>
            <site site="sw0"/>
            <geom geom="cyl" sidesite="sw1"/>
            <site site="s1"/>
          </spatial>
          <spatial name="t_chain">
            <site site="sw0"/>
            <site site="s0"/>
            <pulley divisor="1.5"/>
            <site site="sw0"/>
            <geom geom="cyl2" sidesite="sw2"/>
            <geom geom="cyl" sidesite="sw1"/>
            <site site="s1"/>
          </spatial>
        </tendon>
        <keyframe>
          <key qpos="0.2 0.4" qvel="0.5 -0.3"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
      nworld=nworld,
      batch_sizes={"wrap_prm": nworld, "tendon_length0": nworld, "tendon_invweight0": nworld},
    )
    self.assertGreater(m.wrap_chain_adr.shape[0], 0)

    # Scale pulley divisors in world 1 while leaving sidesite index entries unchanged.
    wrap_prm = np.tile(mjm.wrap_prm, (nworld, 1))
    pulley_mask = mjm.wrap_type == mujoco.mjtWrap.mjWRAP_PULLEY
    if nworld == 2:
      wrap_prm[1, pulley_mask] *= 1.5
    m.wrap_prm.assign(wrap_prm)

    d.ten_length.fill_(wp.inf)
    d.ten_J.fill_(wp.inf)
    mjw.tendon(m, d)
    ten_length = d.ten_length.numpy()
    ten_J = d.ten_J.numpy()

    m.tendon_length0.fill_(wp.inf)
    m.tendon_invweight0.fill_(wp.inf)
    mjw.set_const(m, d)
    tendon_length0 = m.tendon_length0.numpy()
    tendon_invweight0 = m.tendon_invweight0.numpy()

    for w in range(nworld):
      mjm.wrap_prm[:] = wrap_prm[w]
      mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
      mujoco.mj_kinematics(mjm, mjd)
      mujoco.mj_comPos(mjm, mjd)
      mujoco.mj_tendon(mjm, mjd)
      _assert_eq(ten_length[w], mjd.ten_length, f"ten_length_world_{w}")
      _assert_eq(ten_J[w], mjd.ten_J, f"ten_J_world_{w}")
      mujoco.mj_setConst(mjm, mjd)
      _assert_eq(tendon_length0[w], mjm.tendon_length0, f"tendon_length0_world_{w}")
      _assert_eq(tendon_invweight0[w], mjm.tendon_invweight0, f"tendon_invweight0_world_{w}")

    if nworld == 2:
      self.assertTrue(np.all(np.abs(ten_length[0] - ten_length[1]) > 0))
      self.assertTrue(np.all(np.any(np.abs(ten_J[0] - ten_J[1]) > 0, axis=-1)))
      self.assertTrue(np.all(np.abs(tendon_length0[0] - tendon_length0[1]) > 0))
      self.assertTrue(np.all(np.abs(tendon_invweight0[0] - tendon_invweight0[1]) > 0))

  @parameterized.named_parameters(
    ("all_asleep", False, None),
    ("partial_sleep", True, None),
    ("spatial_tendon", True, "one_tree"),
    ("spatial_tendon_two_tree", True, "two_tree"),
  )
  def test_rne_postconstraint_sleep(self, with_awake, tendon_mode):
    """Tests rne_postconstraint parity with MuJoCo C for sleeping trees and spatial tendons."""
    extra_bodies = ""
    if tendon_mode == "two_tree":
      extra_bodies += """
          <body name="b_sleep2" pos="0 1 0.1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
            <site name="s_sleep2"/>
          </body>
      """
    if with_awake:
      extra_bodies += """
          <body name="b_awake" pos="2 0 1.5">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
            <site name="s_awake"/>
          </body>
      """
    tendon_xml = ""
    if tendon_mode == "one_tree":
      tendon_xml = """
        <tendon>
          <spatial stiffness="10" springlength="0.5">
            <site site="sw"/>
            <site site="s_sleep"/>
          </spatial>
          <spatial stiffness="10" springlength="0.5">
            <site site="sw_awake"/>
            <site site="s_awake"/>
          </spatial>
        </tendon>
      """
    elif tendon_mode == "two_tree":
      tendon_xml = """
        <tendon>
          <spatial springlength="0.5">
            <site site="s_sleep"/>
            <site site="s_sleep2"/>
          </spatial>
          <spatial springlength="0.5">
            <site site="s_sleep"/>
            <site site="s_awake"/>
          </spatial>
        </tendon>
      """
    mjm, mjd, m, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep="0.0078125" sleep_tolerance="0.05">
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <site name="sw" pos="0 0 1"/>
          <site name="sw_awake" pos="2 0 2.5"/>
          <geom type="plane" size="5 5 0.01"/>
          <body name="b_sleep" pos="0 0 0.1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" mass="1"/>
            <site name="s_sleep"/>
          </body>
          {extra_bodies}
        </worldbody>
        {tendon_xml}
      </mujoco>
      """
    )
    for _ in range(40):
      mujoco.mj_step(mjm, mjd)

    expected_awake = [0] + ([0] if tendon_mode == "two_tree" else []) + ([1] if with_awake else [])
    np.testing.assert_array_equal(mjd.tree_awake, expected_awake)
    mjd.xfrc_applied[1] = [0.1, -0.2, 0.3, 0.4, -0.5, 0.6]
    if tendon_mode == "two_tree":
      np.testing.assert_array_equal(mjm.tendon_treenum, [2, 2])
      # Enable stiffness only after sleeping since stiff 2-tree tendons disable auto-sleep.
      mjm.tendon_stiffness[:] = 10.0
      m = mjw.put_model(mjm)

    # Build an awake sibling world at the same kinematics to test per-world sleep indexing.
    mjd_awake = copy.copy(mjd)
    mjd_awake.tree_asleep[:] = -1
    mjd_awake.tree_awake[:] = 1
    mjd_awake.ntree_awake = mjm.ntree
    if tendon_mode is not None:
      mujoco.mj_tendon(mjm, mjd_awake)

    # Run reference before put_data, since mj_kinematics can wake sleeping trees on mjd.
    mujoco.mj_rnePostConstraint(mjm, mjd)
    mujoco.mj_rnePostConstraint(mjm, mjd_awake)
    d = mjw.put_data(mjm, mjd, nworld=2)
    d_awake = mjw.put_data(mjm, mjd_awake)
    d.ntree_awake[1:2].assign([mjm.ntree])
    wp.copy(d.tree_awake[1], d_awake.tree_awake[0])
    if tendon_mode is not None:
      for dst, src in (
        (d.ten_wrapadr, d_awake.ten_wrapadr),
        (d.ten_wrapnum, d_awake.ten_wrapnum),
        (d.ten_J, d_awake.ten_J),
        (d.ten_length, d_awake.ten_length),
        (d.wrap_obj, d_awake.wrap_obj),
        (d.wrap_xpos, d_awake.wrap_xpos),
      ):
        wp.copy(dst[1], src[0])

    # Poison outputs to ensure sleeping bodies are recomputed rather than left stale.
    for arr in (d.cacc, d.cfrc_ext, d.cfrc_int):
      arr.fill_(wp.inf)

    mjw.rne_postconstraint(m, d)

    cacc = d.cacc.numpy()
    cfrc_ext = d.cfrc_ext.numpy()
    cfrc_int = d.cfrc_int.numpy()
    for w, ref in enumerate((mjd, mjd_awake)):
      _assert_eq(cacc[w], ref.cacc, f"cacc_w{w}")
      _assert_eq(cfrc_ext[w], ref.cfrc_ext, f"cfrc_ext_w{w}")
      _assert_eq(cfrc_int[w], ref.cfrc_int, f"cfrc_int_w{w}")
    if tendon_mode is not None:
      self.assertFalse(np.allclose(cfrc_ext[0], cfrc_ext[1]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.parameters(1, 2)
  def test_capstan_tendon(self, nworld):
    """Tests bend angles, tail weights and slip Jacobians of frictional tendons."""
    mjm, mjds, m, d = _capstan_fixture(nworld)

    for arr in (d.ten_J, d.ten_Jslip, d.cap_beta, d.cap_weight):
      arr.fill_(wp.inf)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.tendon(m, d)

    ten_J = d.ten_J.numpy()
    ten_Jslip = d.ten_Jslip.numpy()
    cap_beta = d.cap_beta.numpy()
    cap_weight = d.cap_weight.numpy()
    for w, mjd in enumerate(mjds):
      _assert_eq(ten_J[w], mjd.ten_J, f"ten_J (world {w})")
      _assert_eq(ten_Jslip[w], mjd.ten_Jslip, f"ten_Jslip (world {w})")
      _assert_eq(cap_beta[w], mjd.cap_beta, f"cap_beta (world {w})")
      _assert_eq(cap_weight[w], mjd.cap_weight, f"cap_weight (world {w})")

      # zero-slip bend: exactly zero slip Jacobian, as in MuJoCo
      t = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TENDON, "zero_slip")
      slip = ten_Jslip[w, mjm.tendon_slipadr[t] : mjm.tendon_slipadr[t] + mjm.ten_J_rownnz[t]]
      self.assertGreater(slip.size, 0)
      np.testing.assert_array_equal(slip, 0.0)

    # all reference rules, a geom wrap, zero and nonzero bend angles are exercised
    self.assertEqual(set(mjm.tendon_tensionref[mjm.tendon_capnum > 0]), {0, 1, 2})
    self.assertTrue((mjds[0].cap_beta == 0).any())
    self.assertTrue((mjds[0].cap_beta > 0).any())
    if nworld == 2:
      self.assertFalse(np.allclose(ten_Jslip[0], ten_Jslip[1]))
      self.assertFalse(np.allclose(cap_beta[0], cap_beta[1]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_tendon_lca_cancellation(self):
    """Tests that common-ancestor DOFs cancel exactly to zero in _capstan_jac_chain."""
    cases = (
      ("hinge", "1000 1 0", "0 0 0", "<joint/>", "1000 0 0", "1000 0.3 0", np.array([0.3])),
      (
        "free",
        "10000 0 0",
        "10000 0 0",
        "<freejoint/>",
        "0 0 0",
        "0.3 0.2 0",
        np.array([10000.0, 5000.0, 2000.0, 0.9, 0.2, -0.3, 0.24]),
      ),
    )
    for label, anchor, root, jnt, pa, pb, qpos in cases:
      mjm, mjd, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <worldbody>
            <site name="anchor" pos="{anchor}"/>
            <body pos="{root}">
              {jnt}
              <geom size="0.05" mass="1"/>
              <body pos="{pa}"><geom size="0.05" mass="1"/><site name="s0" pos="-0.2 0.1 0"/></body>
              <body pos="{pb}"><geom size="0.05" mass="1"/><site name="peg" pos="0.1 -0.1 0.05"/></body>
            </body>
          </worldbody>
          <tendon>
            <spatial stiffness="100" springlength="0 0.1" tensionref="last">
              <site site="s0"/><site site="peg" capstan="0.4"/><site site="anchor"/>
            </spatial>
          </tendon>
        </mujoco>
        """,
      )
      q = qpos.copy()
      if label == "free":
        q[3:7] /= np.linalg.norm(q[3:7])
      mjd.qpos[:] = q
      mujoco.mj_forward(mjm, mjd)
      d.qpos.assign(q.astype(np.float32)[None])
      d.ten_Jslip.fill_(wp.inf)
      d.capblock_beta.fill_(wp.inf)
      mjw.fwd_position(m, d)
      self.assertGreater(mjm.ten_J_rownnz[0], 0, label)
      np.testing.assert_array_equal(mjd.ten_Jslip, 0.0, err_msg=label)
      np.testing.assert_array_equal(d.ten_Jslip.numpy()[0], 0.0, err_msg=label)
      self.assertEqual(d.capblock_beta.numpy()[0, 0, 0], 0.0, label)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_spool_mean_excludes_turns(self):
    """Tests that tensionref='mean' excludes spool drum turns across Warp and C."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <default><geom contype="0" conaffinity="0"/></default>
        <worldbody>
          <body><joint/><geom name="drum1" type="cylinder" size="0.1 0.5"/><site name="a1" pos="0 -0.1 0"/></body>
          <site name="p1" pos="0.4 -0.1 0"/><site name="e1" pos="0.7 0.2 0"/>
          <body pos="0 1.5 0"><joint/><geom name="drum2" type="cylinder" size="0.1 0.5"/><site name="a2" pos="0 -0.1 0"/></body>
          <geom name="idl2" type="cylinder" pos="0.4 1.5 0" size="0.1 0.5"/><site name="sd2" pos="0.4 1.3 0"/>
          <site name="p2" pos="0.7 1.7 0"/><site name="e2" pos="1.0 2.0 0"/>
          <body pos="0 3.0 0"><joint/><geom name="drum3" type="cylinder" size="0.1 0.5"/><site name="a3" pos="0 -0.1 0"/></body>
          <body pos="0.5 3.0 0"><joint/><geom name="idl3" type="cylinder" size="0.1 0.5"/></body>
          <site name="sd3" pos="0.5 2.8 0"/><site name="e3" pos="0.7 3.2 0"/>
          <body><joint/><geom name="drumz" type="cylinder" size="0.5 0.2"/><site name="az" pos="0.5 0 0"/></body>
          <site name="bz" pos="0.5 0 0"/><site name="cz" pos="0.5 0 0"/>
        </worldbody>
        <tendon>
          <spatial stiffness="100" tensionref="mean">
            <site site="a1"/><geom geom="drum1" turns="1"/><site site="p1" capstan="0.3"/><site site="e1"/>
          </spatial>
          <spatial stiffness="100" tensionref="mean">
            <site site="a1"/><geom geom="drum1" turns="20"/><site site="p1" capstan="0.3"/><site site="e1"/>
          </spatial>
          <spatial stiffness="100" tensionref="mean">
            <site site="a2"/><geom geom="drum2" turns="1"/><geom geom="idl2" sidesite="sd2"/>
            <site site="p2" capstan="0.3"/><site site="e2"/>
          </spatial>
          <spatial stiffness="100" tensionref="mean">
            <site site="a2"/><geom geom="drum2" turns="20"/><geom geom="idl2" sidesite="sd2"/>
            <site site="p2" capstan="0.3"/><site site="e2"/>
          </spatial>
          <spatial stiffness="100" tensionref="mean">
            <site site="a3"/><geom geom="drum3" turns="1"/><geom geom="idl3" sidesite="sd3" capstan="0.3"/>
            <site site="e3"/>
          </spatial>
          <spatial stiffness="100" tensionref="mean">
            <site site="a3"/><geom geom="drum3" turns="20"/><geom geom="idl3" sidesite="sd3" capstan="0.3"/>
            <site site="e3"/>
          </spatial>
          <spatial stiffness="100" tensionref="mean">
            <site site="az"/><geom geom="drumz" turns="2"/><site site="bz" capstan="0.3"/><site site="cz"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=2,
    )
    for arr in (d.ten_length, d.cap_weight, d.cap_beta, d.ten_Jslip):
      arr.fill_(wp.inf)
    mjw.fwd_position(m, d)
    _assert_eq(d.ten_length.numpy()[0], mjd.ten_length, "ten_length")
    _assert_eq(d.cap_weight.numpy()[0], mjd.cap_weight, "cap_weight")
    _assert_eq(d.cap_beta.numpy()[0], mjd.cap_beta, "cap_beta")
    _assert_eq(d.ten_Jslip.numpy()[0, :8], mjd.ten_Jslip[:8], "ten_Jslip")
    cw = d.cap_weight.numpy()[0]
    for a, b in ((0, 1), (2, 3), (4, 5)):
      self.assertAlmostEqual(float(cw[a]), float(cw[b]), places=5)

    # Continuity through payout (wound -> unwound at turns=1 -> 0).
    q = np.zeros((2, mjm.nq), dtype=np.float32)
    q[0, :3] = -(1.0 - 1e-3) * 2.0 * np.pi
    q[1, :3] = -(1.0 + 1e-3) * 2.0 * np.pi
    d.qpos.assign(q)
    mjw.fwd_position(m, d)
    cw_pay = d.cap_weight.numpy()
    for b in (0, 2, 4):
      self.assertAlmostEqual(float(cw_pay[0, b]), float(cw_pay[1, b]), delta=2e-3)

  def _assert_capstan_rne(self, mjm, mjds, m, d, seed, include_tendon_fri=False, prefix=""):
    mjw.fwd_position(m, d)
    mjw.fwd_velocity(m, d)
    mjw.fwd_actuation(m, d)
    rng = np.random.default_rng(seed)
    efc_type, efc_id, nefc = d.efc.type.numpy(), d.efc.id.numpy(), d.nefc.numpy()
    cap_beta_w = d.cap_beta.numpy()
    efc_force = np.zeros((len(mjds), d.njmax))
    for w, mjd in enumerate(mjds):
      fcap = rng.uniform(-2.0, 2.0, mjm.ncap)
      ften = rng.uniform(-0.1, 0.1, mjm.ntendon) if include_tendon_fri else None
      is_cap_c = mjd.efc_type[: mjd.nefc] == types.ConstraintType.FRICTION_CAPSTAN
      is_cap_w = efc_type[w, : nefc[w]] == types.ConstraintType.FRICTION_CAPSTAN
      present_c = set(mjd.efc_id[: mjd.nefc][is_cap_c].tolist())
      present_w = set(efc_id[w, : nefc[w]][is_cap_w].tolist())
      # skip bends where C keeps f64 rounding noise (e.g. 5.55e-17) that rounds to 0 in f32
      for cid in present_c - present_w:
        self.assertLessEqual(mjd.cap_beta[cid], 1e-12)
        self.assertEqual(float(cap_beta_w[w, cid]), 0.0)
      self.assertEqual(present_w - present_c, set())
      present = np.zeros(mjm.ncap, dtype=bool)
      for cid in present_c & present_w:
        present[cid] = True
      fcap[~present] = 0.0
      for r in range(mjd.nefc):
        tp, idx = mjd.efc_type[r], mjd.efc_id[r]
        mjd.efc_force[r] = (
          fcap[idx]
          if tp == types.ConstraintType.FRICTION_CAPSTAN
          else (ften[idx] if include_tendon_fri and tp == types.ConstraintType.FRICTION_TENDON else 0.0)
        )
      for r in range(nefc[w]):
        tp, idx = efc_type[w, r], efc_id[w, r]
        if tp == types.ConstraintType.FRICTION_CAPSTAN:
          efc_force[w, r] = fcap[idx]
        elif include_tendon_fri and tp == types.ConstraintType.FRICTION_TENDON:
          efc_force[w, r] = ften[idx]
      mujoco.mj_rnePostConstraint(mjm, mjd)
    d.efc.force.assign(efc_force.astype(np.float32))
    d.qacc.assign(np.stack([mjd.qacc for mjd in mjds]).astype(np.float32))
    for arr in (d.cacc, d.cfrc_int, d.cfrc_ext):
      arr.fill_(wp.inf)
    mjw.rne_postconstraint(m, d)
    cacc, cfrc_int, cfrc_ext = d.cacc.numpy(), d.cfrc_int.numpy(), d.cfrc_ext.numpy()
    for w, mjd in enumerate(mjds):
      _assert_eq(cacc[w], mjd.cacc, f"{prefix}cacc (world {w})")
      _assert_eq(cfrc_int[w], mjd.cfrc_int, f"{prefix}cfrc_int (world {w})")
      _assert_eq(cfrc_ext[w], mjd.cfrc_ext, f"{prefix}cfrc_ext (world {w})")
    return cfrc_ext

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.parameters(1, 2)
  def test_capstan_rne_postconstraint(self, nworld):
    """Tests cfrc_ext with given capstan and tendon friction row forces."""
    mjm, mjds, m, d = _capstan_fixture(nworld)
    cfrc_ext = self._assert_capstan_rne(mjm, mjds, m, d, seed=1, include_tendon_fri=True)
    if nworld == 2:
      self.assertFalse(np.allclose(cfrc_ext[0], cfrc_ext[1]))

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.parameters(
    (16.0, "", "0.2 0.2 0", "0 1 0", "0.3", "", 1e11, 4),
    (9.0, '<site name="p1" pos="0.2 0.2 0"/>', "0.4 0.2 0", "1 0 0", "0.5", '<site site="p1" capstan="{mu:.17g}"/>', 1e12, 3),
  )
  def test_capstan_rne_postconstraint_no_cancellation(self, beta, p1_site, b_pos, axis, slen, p1_ref, qfrc, comp):
    """Tests cfrc_ext on tensionref='last' downstream segment without cancellation."""
    mu = beta / (0.5 * np.pi)
    _, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <body><joint type="slide" axis="-1 0 0"/><geom size="0.02" mass="1"/><site name="s0"/></body>
          <site name="p0" pos="0.2 0 0"/>
          {p1_site}
          <body pos="{b_pos}"><joint type="slide" axis="{axis}"/><geom size="0.02" mass="1"/><site name="s1"/></body>
        </worldbody>
        <tendon>
          <spatial stiffness="1000" springlength="{slen}" tensionref="last">
            <site site="s0"/><site site="p0" capstan="{mu:.17g}"/>{p1_ref.format(mu=mu)}<site site="s1"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
    )
    d.qfrc_applied.assign(np.array([[qfrc, 0.0]], dtype=np.float32))
    d.qacc_warmstart.zero_()
    mjw.forward(m, d)
    d.cfrc_ext.fill_(wp.inf)
    mjw.rne_postconstraint(m, d)
    self.assertAlmostEqual(float(d.cfrc_ext.numpy()[0, 2, comp]), -100.0, delta=1e-3)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_geom_tendon(self):
    """Tests geom/chain capstan bend angles, tail weights, and slip Jacobians against MuJoCo."""
    for label, xml, qposes, post_fn in _capstan_geom_models():
      mjm = mujoco.MjModel.from_xml_string(xml)
      if post_fn is not None:
        post_fn(mjm)
      m = mjw.put_model(mjm)
      d = mjw.make_data(mjm, nworld=len(qposes))
      mjds = []
      for qp in qposes:
        mjd = mujoco.MjData(mjm)
        mjd.qpos[:] = qp
        mujoco.mj_forward(mjm, mjd)
        mjds.append(mjd)
      d.qpos.assign(np.stack([mjd.qpos for mjd in mjds]).astype(np.float32))
      for arr in (d.ten_length, d.ten_J, d.ten_Jslip, d.cap_beta, d.cap_weight):
        arr.fill_(wp.inf)
      mjw.kinematics(m, d)
      mjw.com_pos(m, d)
      mjw.tendon(m, d)

      ten_length, ten_J, ten_Jslip = d.ten_length.numpy(), d.ten_J.numpy(), d.ten_Jslip.numpy()
      cap_beta, cap_weight = d.cap_beta.numpy(), d.cap_weight.numpy()
      for w, mjd in enumerate(mjds):
        _assert_eq(ten_length[w], mjd.ten_length, f"{label}: ten_length (world {w})")
        _assert_eq(ten_J[w], mjd.ten_J, f"{label}: ten_J (world {w})")
        _assert_eq(ten_Jslip[w], mjd.ten_Jslip, f"{label}: ten_Jslip (world {w})")
        _assert_eq(cap_beta[w], mjd.cap_beta, f"{label}: cap_beta (world {w})")
        _assert_eq(cap_weight[w], mjd.cap_weight, f"{label}: cap_weight (world {w})")
      if label == "cyl_helical_planar":
        self.assertTrue((cap_beta == 0).any() and (cap_beta > 0).any())
      elif label in ("tilted_idler", "degenerate_segment"):
        self.assertTrue((mjds[0].cap_beta > 0.0).all(), label)
      elif label == "path_reversal_mean":
        np.testing.assert_allclose(1.0 - cap_weight[:, 2::-1], cap_weight[:, 3:], atol=1e-5)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.parameters(1, 2)
  def test_capstan_geom_rne_postconstraint(self, nworld):
    """Tests cfrc_ext wrench transfer across wrapped geoms, idlers, spools, and floating sheaves."""
    for label, xml, qposes, post_fn in _capstan_geom_models():
      mjm = mujoco.MjModel.from_xml_string(xml)
      if post_fn is not None:
        post_fn(mjm)
      m = mjw.put_model(mjm)
      d = mjw.make_data(mjm, nworld=nworld)
      mjds = []
      for w in range(nworld):
        mjd = mujoco.MjData(mjm)
        mjd.qpos[:] = qposes[w % len(qposes)]
        mujoco.mj_forward(mjm, mjd)
        mjds.append(mjd)
      d.qpos.assign(np.stack([mjd.qpos for mjd in mjds]).astype(np.float32))
      cfrc_ext = self._assert_capstan_rne(mjm, mjds, m, d, seed=7, prefix=f"{label}: ")
      if nworld == 2:
        self.assertFalse(np.allclose(cfrc_ext[0], cfrc_ext[1]), label)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_helical_cylinder_near_surface(self):
    """Tests helical cylinder cap_beta parity vs C.

    Covers on-surface, rotated, and steep-pitch wraps.
    """
    r = 0.2
    cases = (
      ("origin_hi", "0 0 0", "0 0 0", 0.73, 1.0, 0.0, 1e-5),
      ("planar", "0 0 0", "0 0 0", 0.73, 0.0, 0.0, 1e-5),
      ("steep_60", "0 0 0", "0 0 0", 0.73, 60.0, 0.0, 1e-5),
      ("band_1e-7", "0 0 0", "0 0 0", 0.73, 1.0, 1e-7 * r, 5e-4),
      ("rot_far_surf", "9.51 2.41 4.12", "51 87 129", 0.0, 1.0, 1e-5 * r, 1e-3),
    )
    for label, pos, eul, z0, dz, off_r, rel_tol in cases:
      ro = r + off_r
      _, mjd, m, d = test_data.fixture(
        xml=f"""
        <mujoco>
          <worldbody>
            <body pos="{pos}" euler="{eul}">
              <geom name="cyl" type="cylinder" size="{r} 100"/>
              <site name="side" pos="{1.75 * r} 0 {z0}"/>
              <site name="s0" pos="0 {ro:.17g} {z0}"/>
              <site name="s1" pos="0 {-ro:.17g} {z0 + dz:.17g}"/>
            </body>
          </worldbody>
          <tendon>
            <spatial stiffness="1000" springlength="0 0.5">
              <site site="s0"/><geom geom="cyl" sidesite="side" capstan="0.4"/><site site="s1"/>
            </spatial>
          </tendon>
        </mujoco>
        """,
      )
      d.cap_beta.fill_(wp.inf)
      mjw.kinematics(m, d)
      mjw.com_pos(m, d)
      mjw.tendon(m, d)
      ref = float(mjd.cap_beta[0])
      self.assertGreater(ref, 0.0, label)
      self.assertLess(abs(float(d.cap_beta.numpy()[0, 0]) - ref) / ref, rel_tol, label)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_rne_postconstraint_sleep(self):
    """rne_postconstraint matches C for mixed-sleep capstan spatial tendons.

    Covers a capstan spatial tendon asleep in one world and awake in another.
    """
    mjm, mjd, _, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" sleep_tolerance="0.05">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <site name="sw" pos="0 0 1"/>
          <site name="peg" pos="0.5 0 1"/>
          <body pos="1 0 0">
            <joint type="slide" axis="1 0 0" damping="10"/><geom size="0.1" mass="1"/><site name="s_sleep"/>
          </body>
          <body pos="3 0 0"><joint type="slide" axis="1 0 0"/><geom size="0.1" mass="1"/></body>
        </worldbody>
        <tendon>
          <spatial stiffness="10" springlength="0.5">
            <site site="sw"/><site site="peg" capstan="0.4"/><site site="s_sleep"/>
          </spatial>
        </tendon>
      </mujoco>
      """
    )
    mjd_awake = copy.copy(mjd)
    mjd_awake.qvel[0] = 0.2
    mujoco.mj_forward(mjm, mjd_awake)
    self.assertEqual(mjd_awake.efc_type[0], mujoco.mjtConstraint.mjCNSTR_FRICTION_CAPSTAN)
    self.assertGreater(abs(float(mjd_awake.efc_force[0])), 1e-2)
    mujoco.mj_rnePostConstraint(mjm, mjd_awake)

    mjd.tree_asleep[:] = [0, -1]
    mjd.tree_awake[:] = [0, 1]
    mjd.ntree_awake = 1
    mjd.qvel[1] = 1.0
    mjd.nefc = 0
    mujoco.mj_rnePostConstraint(mjm, mjd)

    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=2, njmax=4)
    d_awake = mjw.put_data(mjm, mjd_awake, njmax=4)
    d.ntree_awake[1:2].assign([mjm.ntree])
    d.nefc[1:2].assign([mjd_awake.nefc])
    for name in (
      "tree_awake",
      "qvel",
      "qacc",
      "ten_wrapadr",
      "ten_wrapnum",
      "ten_J",
      "ten_length",
      "ten_velocity",
      "wrap_obj",
      "wrap_xpos",
      "cap_weight",
      "cvel",
      "cdof_dot",
    ):
      wp.copy(getattr(d, name)[1], getattr(d_awake, name)[0])
    for name in ("type", "id", "force"):
      wp.copy(getattr(d.efc, name)[1], getattr(d_awake.efc, name)[0])

    for arr in (d.cacc, d.cfrc_ext, d.cfrc_int):
      arr.fill_(wp.inf)
    mjw.rne_postconstraint(m, d)
    cacc, cfrc_ext, cfrc_int = d.cacc.numpy(), d.cfrc_ext.numpy(), d.cfrc_int.numpy()
    for w, ref in enumerate((mjd, mjd_awake)):
      _assert_eq(cacc[w], ref.cacc, f"cacc_w{w}")
      _assert_eq(cfrc_ext[w], ref.cfrc_ext, f"cfrc_ext_w{w}")
      _assert_eq(cfrc_int[w], ref.cfrc_int, f"cfrc_int_w{w}")
    self.assertFalse(np.allclose(cfrc_ext[0], cfrc_ext[1]))

  def test_branch_kernels_do_not_recompile_shared_module(self):
    """Their block_dim differs from the rest of smooth.py, so each must have its own module."""
    for factory in (smooth._kinematics_branch, smooth._comvel_branch, smooth._cacc_branch):
      for enable_sleep in (False, True):
        self.assertNotEqual(factory(enable_sleep).module, smooth._subtree_com_world.module)


def _capstan_geom_models():
  """Geom/chain capstan test models.

  Covers planar/helical cylinders, spheres, inside wrap, spools, and reversal.
  """
  models = []

  # Planar and helical cylinders across pi/4..3pi/2, lift-off, and grazing wrap
  cyl_xml = """
  <mujoco>
    <worldbody>
      <body pos="0 0 0">
        <joint name="c0" type="free"/>
        <geom name="cyl" type="cylinder" size="0.2 0.5" euler="90 0 0"/>
      </body>
      <body pos="0 0 0">
        <joint name="b1" type="free"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
        <site name="s1" pos="0 0 0"/>
      </body>
      <site name="s0" pos="-0.6 0 -0.3"/>
      <site name="s_arc_l" pos="-0.5 0 0"/>
      <site name="s_arc_r" pos="0 0 0.5"/>
    </worldbody>
    <tendon>
      <spatial name="cyl_helical" stiffness="100" tensionref="mean">
        <site site="s0"/>
        <geom geom="cyl" capstan="0.35"/>
        <site site="s1"/>
      </spatial>
      <spatial name="cyl_planar" stiffness="100" tensionref="first">
        <site site="s_arc_l"/>
        <geom geom="cyl" capstan="0.25"/>
        <site site="s_arc_r"/>
      </spatial>
    </tendon>
  </mujoco>
  """
  q_cyl = [
    np.array([0, 0, 0, 1, 0, 0, 0, 0.6, 0.25, -0.25, 1, 0, 0, 0]),  # helical wrap
    np.array([0, 0, 0, 1, 0, 0, 0, 0.6, 0.0, 0.85, 1, 0, 0, 0]),  # lift-off above cylinder
    np.array([0.1, -0.1, 0.05, 0.99, 0.05, 0.1, -0.05, 0.3, 0.4, -0.5, 1, 0, 0, 0]),  # large arc > pi/2
    np.array([0, 0, 0, 1, 0, 0, 0, 0.2, 0.0, 0.2, 1, 0, 0, 0]),  # near grazing
  ]
  models.append(("cyl_helical_planar", cyl_xml, q_cyl, None))

  # 6-DOF sphere (exterior + inside wrap when straight chord passes near sphere center / sidesite)
  sph_xml = """
  <mujoco>
    <worldbody>
      <body pos="0 0 0">
        <joint type="free"/>
        <geom name="sph" type="sphere" size="0.25"/>
      </body>
      <body pos="0 0 0">
        <joint type="free"/>
        <geom name="inside_cyl" type="cylinder" size="0.15 0.4" euler="90 0 0"/>
      </body>
      <site name="a0" pos="-0.6 0 -0.1"/>
      <site name="a1" pos="0.6 0 0.2"/>
      <site name="a_side" pos="0 0 0.5"/>
      <site name="b0" pos="-0.5 0 0.1"/>
      <site name="b1" pos="0.5 0 -0.1"/>
      <site name="b_side" pos="0 0 0.5"/>
    </worldbody>
    <tendon>
      <spatial name="sph_wrap" stiffness="100" tensionref="mean">
        <site site="a0"/>
        <geom geom="sph" sidesite="a_side" capstan="0.4"/>
        <site site="a1"/>
      </spatial>
      <spatial name="inside_wrap" stiffness="100" tensionref="last">
        <site site="b0"/>
        <geom geom="inside_cyl" sidesite="b_side" capstan="0.3"/>
        <site site="b1"/>
      </spatial>
    </tendon>
  </mujoco>
  """
  q_sph = [
    np.array([0, 0.15, 0.2, 1, 0, 0, 0, 0, 0, 0.3, 1, 0, 0, 0]),  # exterior sphere + inside wrap cyl
    np.array([0, 0, 0.35, 1, 0, 0, 0, 0, 0, -0.35, 1, 0, 0, 0]),  # inside wrap sphere + exterior cyl
  ]
  models.append(("sphere_and_inside_wrap", sph_xml, q_sph, None))

  # Spool + 2 moving frictional idlers + frictional site with tensionref="mean"
  # (planar slide+hinge chain)
  spool_chain_xml = """
  <mujoco>
    <worldbody>
      <body name="sheave_base" pos="0 0 0">
        <joint type="slide" axis="1 0 0"/>
        <joint name="j_spool" type="hinge" axis="0 1 0"/>
        <geom name="spool" type="cylinder" size="0.12 0.3" euler="90 0 0"/>
        <site name="p0" pos="-0.2 0 -0.1"/>
      </body>
      <body pos="0.4 0 0.2">
        <joint name="j_i0" type="slide" axis="0 0 1"/>
        <geom name="i0" type="cylinder" size="0.1 0.3" euler="90 0 0"/>
        <site name="side_i0" pos="0 0 0.2"/>
      </body>
      <body pos="0.8 0 -0.2">
        <joint name="j_i1" type="hinge" axis="0 1 0"/>
        <geom name="i1" type="cylinder" size="0.12 0.3" euler="90 0 0"/>
        <site name="side_i1" pos="0 0 -0.2"/>
        <site name="fs" pos="0.2 0 -0.3"/>
      </body>
      <site name="p1" pos="1.3 0 -0.7"/>
    </worldbody>
    <tendon>
      <spatial name="spool_idlers_mean" stiffness="100" tensionref="mean">
        <site site="p0"/>
        <geom geom="spool" turns="1.5"/>
        <geom geom="i0" sidesite="side_i0" capstan="0.25"/>
        <geom geom="i1" sidesite="side_i1" capstan="0.35"/>
        <site site="fs" capstan="0.2"/>
        <site site="p1"/>
      </spatial>
    </tendon>
  </mujoco>
  """
  q_sc = [
    np.array([0.05, 0.2, 0.05, 0.2]),
    np.array([-0.05, -0.3, -0.35, -0.15]),  # idler lift-off
  ]
  models.append(("spool_2idlers_site_mean", spool_chain_xml, q_sc, None))

  # 3b. Floating-base LCA-trimmed single-geom sheave
  lca_xml = """
  <mujoco>
    <worldbody>
      <body name="base" pos="0 0 0">
        <joint type="free"/>
        <geom size="0.05" mass="1"/>
        <site name="la" pos="-0.5 0 -0.3"/>
        <body pos="0 0 0.1">
          <joint type="hinge" axis="0 1 0"/>
          <geom name="sheave" type="cylinder" size="0.12 0.3" euler="90 0 0"/>
          <site name="ls" pos="0 0 0.25"/>
        </body>
        <body pos="0.5 0 -0.3">
          <joint type="slide" axis="0 0 1"/>
          <geom size="0.05" mass="1"/>
          <site name="lb" pos="0 0 0"/>
        </body>
      </body>
    </worldbody>
    <tendon>
      <spatial name="lca_sheave" stiffness="100" tensionref="mean">
        <site site="la"/>
        <geom geom="sheave" sidesite="ls" capstan="0.3"/>
        <site site="lb"/>
      </spatial>
    </tendon>
  </mujoco>
  """
  q_lca = [
    np.array([0.1, -0.05, 0.02, 0.99, 0.04, 0.07, -0.04, 0.3, -0.05]),
    np.array([-0.1, 0.04, -0.03, 0.99, -0.05, 0.03, 0.06, -0.2, 0.1]),
  ]
  models.append(("floating_base_lca_sheave", lca_xml, q_lca, None))

  # Path reversal symmetry (tensionref="mean") on a 2-idler + sphere + site path
  rev_xml = """
  <mujoco>
    <worldbody>
      <site name="e0" pos="-0.7 0 -0.3"/>
      <body pos="-0.2 0 0.2">
        <joint type="hinge" axis="0 1 0"/>
        <geom name="g0" type="cylinder" size="0.1 0.3" euler="90 0 0"/>
        <site name="side_g0" pos="0 0 0.2"/>
      </body>
      <site name="sm" pos="0.2 0 -0.25"/>
      <body pos="0.5 0 0.15">
        <joint type="slide" axis="0 0 1"/>
        <geom name="g1" type="sphere" size="0.12"/>
        <site name="side_g1" pos="0 0 0.2"/>
      </body>
      <site name="e1" pos="1.0 0 -0.35"/>
    </worldbody>
    <tendon>
      <spatial name="fwd" stiffness="100" tensionref="mean">
        <site site="e0"/>
        <geom geom="g0" sidesite="side_g0" capstan="0.3"/>
        <site site="sm" capstan="0.2"/>
        <geom geom="g1" sidesite="side_g1" capstan="0.25"/>
        <site site="e1"/>
      </spatial>
      <spatial name="rev" stiffness="100" tensionref="mean">
        <site site="e1"/>
        <geom geom="g1" sidesite="side_g1" capstan="0.25"/>
        <site site="sm" capstan="0.2"/>
        <geom geom="g0" sidesite="side_g0" capstan="0.3"/>
        <site site="e0"/>
      </spatial>
    </tendon>
  </mujoco>
  """
  models.append(("path_reversal_mean", rev_xml, [np.array([0.2, 0.05]), np.array([-0.3, -0.1])], None))

  # Downstream cylinder idler tilted -45 deg around z at runtime
  tilt_xml = """
  <mujoco>
    <worldbody>
      <site name="s0" pos="-0.6 -0.15 -0.25"/>
      <body pos="-0.2 0 0.15">
        <geom name="c0" type="cylinder" size="0.1 0.3" euler="90 0 0"/><site name="side0" pos="0 0 0.25"/>
      </body>
      <body pos="0.2 0 0.15">
        <joint type="slide" axis="0 0 1"/>
        <geom name="c1" type="cylinder" size="0.1 0.3" euler="90 0 0"/><site name="side1" pos="0 0 0.25"/>
      </body>
      <body pos="0.6 0.25 -0.25"><joint type="slide" axis="0 0 1"/><geom size="0.05" mass="1"/><site name="s1"/></body>
    </worldbody>
    <tendon>
      <spatial stiffness="100" tensionref="mean">
        <site site="s0"/><geom geom="c0" sidesite="side0" capstan="0.3"/>
        <geom geom="c1" sidesite="side1" capstan="0.4"/><site site="s1"/>
      </spatial>
    </tendon>
  </mujoco>
  """

  def _tilt_c1(mjm):
    c1 = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "c1")
    ang = -0.25 * np.pi
    q_out = np.zeros(4)
    mujoco.mju_mulQuat(q_out, np.array([np.cos(0.5 * ang), 0.0, 0.0, np.sin(0.5 * ang)]), mjm.geom_quat[c1])
    mjm.geom_quat[c1] = q_out

  models.append(("tilted_idler", tilt_xml, [np.array([0.0, 0.0]), np.array([0.05, -0.1])], _tilt_c1))

  # Pinched cylinders (seglen == 0): helical, planar, and spool-fed
  pbodies, ptendons = [], []
  for p, z, y0, y1, tref, c0, c1, spool in (
    ("p", 0.0, -0.15, 0.15, "mean", 0.3, 0.4, False),
    ("q", -0.8, 0.0, 0.0, "first", 0.3, 0.4, False),
    ("s", 0.8, 0.0, 0.1, "last", 0.25, 0.35, True),
  ):
    if spool:
      pbodies.append(
        f'<body pos="-0.45 0 {z}"><joint axis="0 1 0"/><geom name="sd" type="cylinder" size="0.1 0.3" euler="90 0 0"/>'
        f'<site name="{p}0" pos="-0.2 0 -0.1"/></body>'
      )
      sp = '<geom geom="sd" turns="1.5"/>'
    else:
      pbodies.append(f'<site name="{p}0" pos="-0.6 {y0} {z}"/>')
      sp = ""
    pbodies.append(
      f'<body pos="-0.08 0 {z}"><joint type="slide" axis="0 0 1"/>'
      f'<geom name="{p}c0" type="cylinder" size="0.15 0.3" euler="90 0 0"/><site name="{p}s0" pos="0 0 0.25"/></body>'
      f'<body pos="0.08 0 {z}"><joint type="slide" axis="0 0 1"/>'
      f'<geom name="{p}c1" type="cylinder" size="0.15 0.3" euler="90 0 0"/><site name="{p}s1" pos="0 0 -0.25"/></body>'
      f'<site name="{p}1" pos="0.6 {y1} {z}"/>'
    )
    ptendons.append(
      f'<spatial stiffness="100" tensionref="{tref}"><site site="{p}0"/>{sp}'
      f'<geom geom="{p}c0" sidesite="{p}s0" capstan="{c0}"/>'
      f'<geom geom="{p}c1" sidesite="{p}s1" capstan="{c1}"/><site site="{p}1"/></spatial>'
    )
  pinch_xml = f"<mujoco><worldbody>{''.join(pbodies)}</worldbody><tendon>{''.join(ptendons)}</tendon></mujoco>"
  models.append(("degenerate_segment", pinch_xml, [np.zeros(7), np.array([0.04, -0.04, 0.03, -0.03, 0.2, 0.04, -0.04])], None))
  return models


def _capstan_fixture(nworld, overrides=()):
  """Capstan friction model with distinct states per world, and the MuJoCo forward of each world."""
  mjm, _, m, d = test_data.fixture("tendon/capstan.xml", nworld=nworld, overrides=overrides)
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


if __name__ == "__main__":
  wp.init()
  absltest.main()
