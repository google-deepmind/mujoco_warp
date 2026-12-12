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

"""Tests for smooth dynamics adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import adjoint
from mujoco_warp._src import diff
from mujoco_warp._src import smooth_adjoint


class SmoothAdjointTest(parameterized.TestCase):
  """Position and velocity VJPs include gravity and Coriolis forces."""

  def setUp(self):
    super().setUp()
    saved_rules = diff.RULES.copy()
    self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))

  @parameterized.product(nworld=(1, 2), fixed_bodies=(0, 129))
  def test_comvel_reverse(self, nworld, fixed_bodies):
    """Joint order, shared rotational axes and descendant terms match native comVel."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <default><geom size=".04" mass=".5" contype="0" conaffinity="0"/></default>
        <worldbody>
          <body><freejoint/><geom/>
            <body pos=".3 .1 0"><joint type="slide" axis="0 1 0"/><joint type="ball"/><geom/>
              <body pos=".1 -.2 .3"><joint axis="1 1 0"/><joint axis="0 1 0"/><geom/></body>
              {'<body pos=".1 0 0"><geom/></body>' * fixed_bodies}
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      qpos_noise=0.1,
    )
    rng = np.random.default_rng(367)
    d.qvel.assign(rng.normal(size=d.qvel.shape).astype(np.float32))
    mjw.forward(m, d)
    cvel_bar = rng.normal(size=(nworld, m.nbody, 6)).astype(np.float32)
    dot_bar = rng.normal(size=(nworld, m.nv, 6)).astype(np.float32)
    bc = adjoint.create_backward_context(m, d)
    if fixed_bodies:
      bc.smooth_children.fill_(wp.nan)
    else:
      self.assertIsNone(bc.smooth_children)
    bc.adj_cdof.zero_()
    result = wp.full_like(d.qvel, 0.25)
    smooth_adjoint.comvel_backward(
      m, d, wp.array(cvel_bar, dtype=wp.spatial_vector), wp.array(dot_bar, dtype=wp.spatial_vector), result, bc
    )
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      native.qpos[:] = d.qpos.numpy()[world]
      mujoco.mj_kinematics(mjm, native)
      mujoco.mj_comPos(mjm, native)
      # At fixed qpos both outputs are linear in qvel, so basis vectors give the exact transpose.
      expected = np.zeros(m.nv)
      for dof, direction in enumerate(np.eye(m.nv)):
        native.qvel[:] = direction
        mujoco.mj_comVel(mjm, native)
        expected[dof] = np.sum(native.cvel * cvel_bar[world]) + np.sum(native.cdof_dot * dot_bar[world])
      np.testing.assert_allclose(result.numpy()[world] - 0.25, expected, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*result.numpy()))

  @parameterized.product(nworld=(1, 2), fixed_bodies=(0, 129))
  def test_rne(self, nworld, fixed_bodies):
    """Check derivatives of the RNE force residual at fixed acceleration."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body pos="0 0 1">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 .3 0 0" size=".04" mass="1" contype="0" conaffinity="0"/>
            <body pos=".3 0 0">
              <joint axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 .2 0 .1" size=".03" mass=".7" contype="0" conaffinity="0"/>
              {'<body pos=".1 -.03 .02"><geom size=".01" mass=".002" contype="0" conaffinity="0"/></body>' * fixed_bodies}
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    qpos = np.array([[0.3, -0.4], [-0.2, 0.5]], np.float32)[:nworld]
    qvel = np.array([[0.7, -0.5], [-0.4, 0.6]], np.float32)[:nworld]
    qacc = np.array([[0.4, -0.8], [-0.6, 0.3]], np.float32)[:nworld]
    seed = np.array([[0.7, -0.3], [-0.2, 0.8]], np.float32)[:nworld]
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    mjw.forward(m, d)
    d.qacc.assign(qacc)
    bc = adjoint.create_backward_context(m, d)
    position_bar = wp.full_like(d.qpos, 0.25)
    velocity_bar = wp.full_like(d.qvel, -0.125)
    smooth_adjoint.rne_backward(m, d, wp.array(seed), None, None, position_bar, velocity_bar, bc)
    for field, actual in (("qpos", position_bar.numpy() - 0.25), ("qvel", velocity_bar.numpy() + 0.125)):
      expected = np.zeros_like(actual)
      for world in range(nworld):
        native = mujoco.MjData(mjm)
        for column in range(m.nv):
          values = []
          for sign in (-1, 1):
            native.qpos[:], native.qvel[:], native.qacc[:] = qpos[world], qvel[world], qacc[world]
            getattr(native, field)[column] += sign * 1e-6
            mujoco.mj_kinematics(mjm, native)
            mujoco.mj_comPos(mjm, native)
            mujoco.mj_comVel(mjm, native)
            force = np.zeros(m.nv)
            mujoco.mj_rne(mjm, native, 1, force)
            values.append(seed[world] @ force)
          expected[world, column] = (values[1] - values[0]) / 2e-6
      self.assertGreater(np.linalg.norm(expected), 1e-4)
      np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
      if nworld == 2:
        self.assertFalse(np.allclose(*actual))

  @parameterized.product(nworld=(1, 2), joint=("hinge", "slide", "ball", "free"))
  def test_spring_qpos(self, nworld, joint):
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody><body>
          <joint type="{joint}" stiffness="2"/>
          <geom type="box" size=".1 .2 .3" mass="1" contype="0" conaffinity="0"/>
        </body></worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    qpos = d.qpos.numpy()
    for world in range(nworld):
      position = qpos[world].astype(float)
      mujoco.mj_integratePos(mjm, position, np.linspace(0.3, 0.8, m.nv), 0.4 * (world + 1))
      qpos[world] = position
    d.qpos.assign(qpos)
    seed = np.linspace(-0.7, 0.4, nworld * m.nv, dtype=np.float32).reshape(nworld, m.nv)
    result = wp.full_like(d.qpos, 0.25)
    smooth_adjoint.spring_qpos_vjp(m, d, wp.array(seed), result)
    actual = result.numpy() - 0.25
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      for direction in np.eye(m.nv):
        values, perturbed = [], []
        for sign in (-1, 1):
          native.qpos[:] = qpos[world]
          mujoco.mj_integratePos(mjm, native.qpos, direction, sign * 1e-6)
          perturbed.append(native.qpos.copy())
          mujoco.mj_forward(mjm, native)
          values.append(-seed[world] @ native.qfrc_passive)
        tangent = (perturbed[1] - perturbed[0]) / 2e-6
        np.testing.assert_allclose(actual[world] @ tangent, (values[1] - values[0]) / 2e-6, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))


if __name__ == "__main__":
  wp.init()
  absltest.main()
