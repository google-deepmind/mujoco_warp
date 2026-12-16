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
"""Tests for kinematics and smooth dynamics backward pass."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src.backward import forward_bwd
from mujoco_warp._src.backward import smooth_bwd


def _values(shape, scale=1.0, phase=0.0):
  """Return a deterministic, non-degenerate float32 array in [-scale, scale]."""
  idx = np.arange(1, int(np.prod(shape)) + 1, dtype=np.float64)
  return (scale * np.sin(idx * (1.3 + 0.7 * phase) + phase)).reshape(shape).astype(np.float32)


def _check_qpos_fd(mjm, qpos, actual, evaluate, *, eps=1e-6, rtol=1e-5, atol=1e-5):
  """Check an analytical qpos gradient against central FD along each tangent direction."""
  for direction in np.eye(mjm.nv):
    values, positions = [], []
    for sign in (-1, 1):
      position = qpos.astype(float)
      mujoco.mj_integratePos(mjm, position, direction, sign * eps)
      positions.append(position)
      values.append(evaluate(position))
    tangent = (positions[1] - positions[0]) / (2 * eps)
    np.testing.assert_allclose(actual @ tangent, (values[1] - values[0]) / (2 * eps), rtol=rtol, atol=atol)


class SmoothTest(parameterized.TestCase):
  """Kinematics, actuator and rigid body dynamics gradients."""

  @parameterized.parameters(1, 2)
  def test_joint_servos(self, nworld):
    """Two transmissions sharing a joint accumulate with their own gears and clamps."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="slide" type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="slide" kp="3" kv="2" gear="2" forcerange="-2 2"/>
          <motor joint="slide" gear="-1"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    d.ctrl.assign(np.array([[0.1, 0.4], [2.0, 0.3]], dtype=np.float32)[:nworld])
    d.ctrl.requires_grad = True
    d.qvel.fill_(0.1)
    mjw.forward(m, d)
    bc = forward_bwd._create_backward_context(m, d)
    bc.adj_efc_Ma.zero_()
    d.ctrl.grad.fill_(0.5)
    bc.lam.fill_(1.0)
    smooth_bwd._actuation_backward(m, d, d, d, d.qacc, bc)
    np.testing.assert_allclose(d.ctrl.grad.numpy(), [[6.5, -0.5], [0.5, -0.5]][:nworld])
    np.testing.assert_allclose(bc.adj_qpos.numpy(), [[-12], [0]][:nworld])
    np.testing.assert_allclose(bc.adj_qvel.numpy(), [[-8], [0]][:nworld])

  @parameterized.product(nworld=(1, 2), contact=(False, True), fixed_bodies=(0, 129))
  def test_pose_projection(self, nworld, contact, fixed_bodies):
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body pos=".2 -.1 1" euler="15 -20 10">
            <freejoint/>
            <geom type="box" pos=".1 -.05 .04" size=".08 .12 .1" mass="2" contype="0" conaffinity="0"/>
            <body pos=".2 .1 0">
              <joint axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 .2 .1 0" size=".03" mass=".7" contype="0" conaffinity="0"/>
              {'<body pos=".1 -.03 .02"><geom size=".01" mass=".002" contype="0" conaffinity="0"/></body>' * fixed_bodies}
            </body>
          </body>
          <body pos="-.8 .2 .5">
            <joint axis="1 1 0"/>
            <geom size=".06" pos=".1 .03 .02" mass="1.1" contype="0" conaffinity="0"/>
            <body pos=".2 .1 0"/>
          </body>
          <body pos="0 .2 .1">
            <body>
              <joint/>
              <geom size=".04" mass=".7" contype="0" conaffinity="0"/>
            </body>
            <body pos="0 .2 0">
              <joint axis="0 1 0"/>
              <geom size=".04" mass=".5" contype="0" conaffinity="0"/>
            </body>
            <body pos=".1 .1 0"/>
          </body>
          <body pos="1 0 0">
            <freejoint/>
            <inertial pos="0 0 0" mass="1" diaginertia=".1 .2 .2"/>
            <body pos=".2 .1 0">
              <geom size=".03" mass=".1" contype="0" conaffinity="0"/>
            </body>
            <body pos=".1 .2 0"/>
          </body>
          <body pos="2 0 0">
            <freejoint/>
            <inertial pos="0 0 0" mass="1" diaginertia=".1 .2 .2"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    qpos = d.qpos.numpy()
    for world in range(nworld):
      position = qpos[world].astype(float)
      mujoco.mj_integratePos(mjm, position, _values((m.nv,), 1.0, world).astype(float), 0.2 * (world + 1))
      qpos[world] = position
    d.qpos.assign(qpos)
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    bc = forward_bwd._create_backward_context(m, d)
    count = m.ngeom if contact else m.nbody
    pos = _values((nworld, count, 3), 1.0, 2.0)
    quat = _values((nworld, count, 4), 1.0, 3.0)
    cdof = _values((nworld, m.nv, 6), 1.0, 4.0)
    # Translating the reference COM shifts the linear part of each motion axis.
    com = np.zeros((nworld, m.nbody, 3), np.float32)
    axes = d.cdof.numpy()
    for dof, root in enumerate(mjm.body_rootid[mjm.dof_bodyid]):
      com[:, root] += np.cross(axes[:, dof, :3], cdof[:, dof, 3:])
    bc.res_qpos.fill_(0.25)
    smooth_bwd.kinematics_qpos_vjp(
      m,
      d,
      wp.array(pos, dtype=wp.vec3),
      wp.array(quat, dtype=wp.quat),
      wp.array(cdof, dtype=wp.spatial_vector),
      bc.res_qpos,
      contact=contact,
      adj_com=wp.array(com, dtype=wp.vec3),
    )
    actual = bc.res_qpos.numpy() - 0.25
    for world in range(nworld):
      native = mujoco.MjData(mjm)

      def evaluate(position):
        native.qpos[:] = position
        mujoco.mj_forward(mjm, native)
        rotations = np.empty((count, 4))
        for item in range(count):
          body = mjm.geom_bodyid[item] if contact else item
          local = mjm.geom_quat[item] if contact else mjm.body_iquat[item]
          mujoco.mju_mulQuat(rotations[item], native.xquat[body], local)
        points = native.geom_xpos if contact else native.xipos
        return (
          np.sum(pos[world] * points)
          + np.sum(quat[world] * rotations)
          + np.sum(cdof[world] * native.cdof)
          + np.sum(com[world] * native.subtree_com)
        )

      _check_qpos_fd(mjm, qpos[world], actual[world], evaluate)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))

  @parameterized.product(nworld=(1, 2), fixed_bodies=(0, 129))
  def test_comvel_reverse(self, nworld, fixed_bodies):
    """Joint order, shared rotational axes and descendant terms match native comVel."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <default>
          <geom size=".04" mass=".5" contype="0" conaffinity="0"/>
        </default>
        <worldbody>
          <body>
            <freejoint/>
            <geom/>
            <body pos=".3 .1 0">
              <joint type="slide" axis="0 1 0"/>
              <joint type="ball"/>
              <geom/>
              <body pos=".1 -.2 .3">
                <joint axis="1 1 0"/>
                <joint axis="0 1 0"/>
                <geom/>
              </body>
              {'<body pos=".1 0 0"><geom/></body>' * fixed_bodies}
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    qpos = d.qpos.numpy().astype(float)
    for world, position in enumerate(qpos):
      mujoco.mj_integratePos(mjm, position, _values((m.nv,), 1.0, world).astype(float), 0.1 * (world + 1))
    d.qpos.assign(qpos.astype(np.float32))
    d.qvel.assign(_values(d.qvel.shape, 1.0, 2.0))
    mjw.forward(m, d)
    cvel_bar = _values((nworld, m.nbody, 6), 1.0, 3.0)
    dot_bar = _values((nworld, m.nv, 6), 1.0, 4.0)
    bc = forward_bwd._create_backward_context(m, d)
    adj_cdof = wp.zeros_like(d.cdof, requires_grad=False)
    bc.res_qvel.fill_(0.25)
    smooth_bwd._com_vel_backward(
      m, d, bc, wp.array(cvel_bar, dtype=wp.spatial_vector), wp.array(dot_bar, dtype=wp.spatial_vector), adj_cdof
    )
    result = bc.res_qvel.numpy()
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
      np.testing.assert_allclose(result[world] - 0.25, expected, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*result))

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
    bc = forward_bwd._create_backward_context(m, d)
    bc.res_qpos.fill_(0.25)
    bc.res_qvel.fill_(-0.125)
    bc.lam.assign(seed)
    smooth_bwd._rne_backward(m, d, bc, uses_velocity_solve=False)
    for is_vel, actual in ((False, bc.res_qpos.numpy() - 0.25), (True, bc.res_qvel.numpy() + 0.125)):
      expected = np.zeros_like(actual)
      for world in range(nworld):
        native = mujoco.MjData(mjm)
        for column in range(m.nv):
          values = []
          for sign in (-1, 1):
            native.qpos[:], native.qvel[:], native.qacc[:] = qpos[world], qvel[world], qacc[world]
            if is_vel:
              native.qvel[column] += sign * 1e-6
            else:
              native.qpos[column] += sign * 1e-6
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

  @parameterized.product(nworld=(1, 2), forces=("zero", "sparse", "dense", "force", "torque"))
  def test_applied_wrench_gradients(self, nworld, forces):
    """Wrench and pose VJPs include welded descendants and stay within each body tree."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".003" gravity="0 0 0" solver="Newton" integrator="Euler"/>
        <default>
          <geom size=".05" mass="1" contype="0" conaffinity="0"/>
          <joint damping=".03"/>
        </default>
        <worldbody>
          <body pos=".2 -.1 .3" euler="15 -20 10">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 .3 .1 0"/>
            <body name="fixed" pos=".3 .1 0">
              <geom pos=".05 -.02 .03"/>
              <body pos=".2 -.1 .1">
                <joint type="ball"/>
                <geom type="box" size=".07 .05 .09"/>
              </body>
            </body>
            <body pos="-.1 .2 .1">
              <joint type="slide" axis="1 0 0"/>
              <geom/>
            </body>
          </body>
          <body name="free" pos="1 0 .5" euler="20 10 -15">
            <freejoint/>
            <geom type="box" size=".08 .1 .12"/>
          </body>
          <body pos="-1 0 0">
            <geom/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    qpos = d.qpos.numpy()
    for world in range(nworld):
      position = qpos[world].astype(float)
      mujoco.mj_integratePos(mjm, position, _values((m.nv,), 1.0, world).astype(float), 0.2)
      qpos[world] = position
    qvel = _values((nworld, m.nv), 0.2, 2.0)
    wrench = _values((nworld, m.nbody, 6), 0.3, 3.0)
    if forces == "zero":
      wrench.fill(0.0)
    elif forces == "sparse":
      keep = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, name) for name in ("fixed", "free")]
      wrench[:, [body for body in range(m.nbody) if body not in keep]] = 0.0
    elif forces == "force":
      wrench[:, :, 3:] = 0.0
    elif forces == "torque":
      wrench[:, :, :3] = 0.0
    seed = _values((nworld, m.nv), 1.0, 4.0)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.xfrc_applied.assign(wrench)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.qvel.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    d.xfrc_applied.grad.fill_(wp.spatial_vector(0.25))
    d.qpos.grad.fill_(0.125)
    tape.backward(grads={out.qvel: wp.array(seed)})
    wrench_grad = d.xfrc_applied.grad.numpy() - 0.25
    position_grad = d.qpos.grad.numpy() - 0.125
    for world in range(nworld):
      native = mujoco.MjData(mjm)

      def evaluate(position, applied):
        mujoco.mj_resetData(mjm, native)
        native.qpos[:], native.qvel[:], native.xfrc_applied[:] = position, qvel[world], applied
        mujoco.mj_step(mjm, native)
        return seed[world] @ native.qvel

      evaluate(qpos[world], wrench[world])
      np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
      expected = np.empty((m.nbody, 6))
      for index in np.ndindex(expected.shape):
        values = []
        for sign in (-1, 1):
          applied = wrench[world].astype(float)
          applied[index] += sign * 1e-6
          values.append(evaluate(qpos[world], applied))
        expected[index] = (values[1] - values[0]) / 2e-6
      np.testing.assert_allclose(wrench_grad[world], expected, rtol=1e-5, atol=1e-5)
      _check_qpos_fd(mjm, qpos[world], position_grad[world], lambda pos: evaluate(pos, wrench[world]))
    self.assertGreater(np.linalg.norm(wrench_grad), 1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(*wrench_grad))
      self.assertFalse(np.allclose(*out.qvel.numpy()))

  @parameterized.product(nworld=(1, 2), extra=(0, 30))
  def test_free_base_rne(self, nworld, extra):
    """Free rotation includes off-center inertias, gravity, an applied wrench and the mass term."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option>
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body pos=".1 -.2 1" euler="20 10 -15" gravcomp=".25">
            <freejoint/>
            <geom type="box" pos=".03 .05 .02" size=".1 .2 .1" mass="1.3"/>
            <body pos=".1 .02 .15" gravcomp=".6">
              <joint type="ball"/>
              <geom type="capsule" fromto="0 0 0 .25 .1 0" size=".04" mass=".7"/>
              <body pos=".25 .1 0">
                <joint axis="0 1 0"/>
                <geom type="capsule" fromto="0 0 0 .15 0 .1" size=".03" mass=".4"/>
              </body>
            </body>
          </body>
          <body pos="0 0 .7">
            <joint type="slide" axis="0 1 0"/>
            <geom size=".05" mass=".7"/>
            <body pos=".1 .1 0">
              <geom size=".03" mass=".1"/>
            </body>
            {'<body pos=".2 -.1 .02"><geom size=".01" mass=".002"/></body>' * extra}
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    qpos = d.qpos.numpy().astype(float)
    for world, position in enumerate(qpos):
      mujoco.mj_integratePos(mjm, position, _values((m.nv,), 1.0, world).astype(float), 0.2)
    d.qpos.assign(qpos.astype(np.float32))
    d.qvel.assign(_values(d.qvel.shape, 0.3, 2.0))
    wrench = _values((nworld, m.nbody, 6), 1.0, 3.0)
    d.xfrc_applied.assign(wrench)
    mjw.forward(m, d)
    qacc, lam, y, v = (_values(d.qvel.shape, 1.0, 4.0 + i) for i in range(4))
    d.qacc.assign(qacc)
    bc = forward_bwd._create_backward_context(m, d)
    bc.res_qpos.fill_(0.25)
    bc.res_qvel.zero_()
    bc.lam.assign(lam)
    bc.adj_efc_Ma.assign(y)
    bc.qacc_delta.assign(v)
    smooth_bwd._rne_backward(m, d, bc, uses_velocity_solve=True)
    actual = bc.res_qpos.numpy() - 0.25
    np.testing.assert_array_equal(actual[:, :3], 0.0)
    qpos, qvel = d.qpos.numpy().astype(float), d.qvel.numpy()
    native = mujoco.MjData(mjm)
    mass = np.empty((m.nv, m.nv))
    for world in range(nworld):
      native.qvel[:] = qvel[world]

      def evaluate(position):
        native.qpos[:] = position
        mujoco.mj_forward(mjm, native)
        mujoco.mj_fullM(mjm, native, mass)
        residual = mass @ qacc[world] + native.qfrc_bias - native.qfrc_gravcomp
        for body in range(1, m.nbody):
          load = -wrench[world, body].astype(float)
          mujoco.mj_applyFT(mjm, native, load[:3], load[3:], native.xipos[body], body, residual)
        return lam[world] @ residual - y[world] @ mass @ v[world]

      _check_qpos_fd(mjm, qpos[world], actual[world], evaluate)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))

  @parameterized.product(nworld=(1, 2), base_gravcomp=(1, 0))
  def test_gravcomp_update(self, nworld, base_gravcomp):
    """Gravity compensation updates take effect only when flg_gravcomp is set."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".01"/>
        <worldbody>
          <body gravcomp="{base_gravcomp}">
            <joint axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 .2 0 0" size=".02" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={"body_gravcomp": nworld},
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    qpos = np.array([[0.4], [-0.2]], np.float32)[:nworld]
    comp = np.array([[0.0, 1.0], [0.0, 0.3]], np.float32)[:nworld]
    d.qpos.assign(qpos)
    d.qvel.fill_(0.2)
    m.body_gravcomp.zero_()
    seed = wp.ones_like(out.qvel)

    def run():
      with wp.Tape() as tape:
        mjw.step(m, d, out)
      tape.zero()
      tape.backward(grads={out.qvel: seed})

    run()
    if d.qpos.device.is_cuda:
      with wp.ScopedCapture() as capture:
        run()
    m.body_gravcomp.assign(comp)
    if d.qpos.device.is_cuda:
      wp.capture_launch(capture.graph)
    else:
      run()

    def velocity(q):
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[0], mjd.qvel[0] = q, 0.2
      mujoco.mj_step(mjm, mjd)
      return mjd.qvel[0]

    for w in range(nworld):
      mjm.body_gravcomp[:] = comp[w] if base_gravcomp else 0.0
      q = float(qpos[w, 0])
      expected = (velocity(q + 1e-6) - velocity(q - 1e-6)) / 2e-6
      np.testing.assert_allclose(out.qvel.numpy()[w, 0], velocity(q), atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(d.qpos.grad.numpy()[w, 0], expected, atol=1e-5, rtol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

  @parameterized.product(nworld=(1, 2), joint=("hinge", "slide", "ball", "free"))
  def test_spring_qpos(self, nworld, joint):
    """Check the state, rest pose and polynomial coefficients for each spring type."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".01" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint type="{joint}" stiffness="2 .5 .3"/>
            <geom type="box" size=".1 .2 .3" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={"qpos_spring": nworld, "jnt_stiffness": nworld, "jnt_stiffnesspoly": nworld},
    )
    if nworld == 2:
      # A zero spring still has a derivative with respect to its coefficients.
      m.jnt_stiffness[1:].zero_()
      m.jnt_stiffnesspoly[1:].zero_()
    m.qpos_spring.requires_grad = m.jnt_stiffness.requires_grad = m.jnt_stiffnesspoly.requires_grad = True
    qpos = d.qpos.numpy().copy()
    for world in range(nworld):
      position = qpos[world].astype(float)
      mujoco.mj_integratePos(mjm, position, np.linspace(0.3, 0.8, m.nv), 0.4 * (world + 1))
      qpos[world] = position
    d.qpos.assign(qpos)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.qvel.fill_(wp.inf)
    seed = np.linspace(-0.7, 0.4, nworld * m.nv, dtype=np.float32).reshape(nworld, m.nv)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qvel: wp.array(seed)})
    qpos_grad = d.qpos.grad.numpy()

    def eval_step(world, q, rest):
      mjm.qpos_spring[:] = rest
      native = mujoco.MjData(mjm)
      native.qpos[:] = q
      mujoco.mj_step(mjm, native)
      return seed[world] @ native.qvel

    for world in range(nworld):
      mjm.jnt_stiffness[:] = m.jnt_stiffness.numpy()[world]
      mjm.jnt_stiffnesspoly[:] = m.jnt_stiffnesspoly.numpy()[world]
      q, rest = qpos[world], m.qpos_spring.numpy()[world]
      _check_qpos_fd(mjm, q, qpos_grad[world], lambda x: eval_step(world, x, rest), rtol=1e-4)
      _check_qpos_fd(mjm, rest, m.qpos_spring.grad.numpy()[world], lambda x: eval_step(world, q, x), rtol=1e-4)
      for name in ("jnt_stiffness", "jnt_stiffnesspoly"):
        field = getattr(mjm, name)
        actual = vars(m)[name].grad.numpy()[world]
        for index in np.ndindex(field.shape):
          value = field[index]
          field[index] = value + 1e-6
          plus = eval_step(world, q, rest)
          field[index] = value - 1e-6
          minus = eval_step(world, q, rest)
          field[index] = value
          np.testing.assert_allclose(actual[index], (plus - minus) / 2e-6, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*qpos_grad))

  @parameterized.product(integrator=("Euler", "implicitfast"), worlds=((1, 1), (2, 1), (2, 2)))
  def test_mass_and_armature(self, integrator, worlds):
    """Mass and armature gradients include both the acceleration and integration terms."""
    nworld, model_worlds = worlds
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".04" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint type="slide" damping="10" armature=".3"/>
            <geom size=".1" mass=".7" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={"body_mass": model_worlds, "dof_armature": model_worlds},
    )
    d.qvel.assign(np.array([[0.8], [-0.6]], np.float32)[:nworld])
    d.qfrc_applied.fill_(1.2)
    if model_worlds == 2:
      mass = m.body_mass.numpy()
      mass[1, 1] = 1.1
      m.body_mass.assign(mass)
      m.dof_armature.assign(np.array([[0.3], [0.2]], np.float32))
    m.body_mass.requires_grad = m.dof_armature.requires_grad = True
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    for name in ("qpos", "qvel", "qacc"):
      vars(out)[name].fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    m.body_mass.grad.fill_(0.25)
    m.dof_armature.grad.fill_(0.25)
    tape.backward(
      grads={out.qpos: wp.full_like(out.qpos, 0.3), out.qvel: wp.ones_like(out.qvel), out.qacc: wp.full_like(out.qacc, 0.01)}
    )
    masses = m.body_mass.numpy()[:, 1] + m.dof_armature.numpy()[:, 0]
    mass = masses[np.arange(nworld) % model_worlds]
    dt = mjm.opt.timestep
    force = 1.2 - 10 * d.qvel.numpy()[:, 0]
    per_world = -dt * (1 + 0.3 * dt) * force / (mass + dt * 10) ** 2 - 0.01 * force / mass**2
    expected = 0.25 + per_world.reshape(-1, model_worlds).sum(axis=0)
    np.testing.assert_allclose(m.body_mass.grad.numpy()[:, 1], expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m.dof_armature.grad.numpy()[:, 0], expected, rtol=1e-5, atol=1e-5)
    for world in range(nworld):
      mjm.body_mass[1] = m.body_mass.numpy()[world % model_worlds, 1]
      mjm.dof_armature[0] = m.dof_armature.numpy()[world % model_worlds, 0]
      native = mujoco.MjData(mjm)
      mujoco.mj_setConst(mjm, native)
      native.qvel[:], native.qfrc_applied[:] = d.qvel.numpy()[world], 1.2
      mujoco.mj_step(mjm, native)
      np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*out.qvel.numpy()))
    tape.zero()
    np.testing.assert_array_equal(m.body_mass.grad.numpy(), 0)
    np.testing.assert_array_equal(m.dof_armature.grad.numpy(), 0)

  @parameterized.product(worlds=((1, 1), (2, 1), (2, 2)), case=(("Euler", "hinge"), ("implicitfast", "free")))
  def test_inertial_parameters(self, worlds, case):
    """Check shared and per-world inertial parameters on joint and welded bodies."""
    nworld, model_worlds = worlds
    integrator, joint = case
    names = ("body_mass", "body_inertia", "body_ipos", "body_iquat")
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".01" solver="Newton" integrator="{integrator}"/>
        <worldbody>
          <body pos=".2 -.1 .3" euler="17 -23 9">
            <joint type="{joint}" axis=".2 .7 .3" damping=".6" armature=".03"/>
            <inertial pos=".13 -.08 .1" mass="1" diaginertia=".2 .3 .4" euler="11 19 -27"/>
            <geom type="box" size=".1 .2 .3" contype="0" conaffinity="0"/>
            <body pos=".3 .1 -.2" euler="21 -13 19">
              <joint type="ball" damping=".2" armature=".02"/>
              <inertial pos="-.1 .05 .07" mass=".6" diaginertia=".04 .06 .07" euler="-9 31 7"/>
              <geom size=".1" contype="0" conaffinity="0"/>
              <body pos=".2 .1 -.1" gravcomp=".3">
                <inertial pos="-.03 .08 .04" mass=".2" diaginertia=".01 .02 .025" euler="5 3 11"/>
              </body>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={name: model_worlds for name in (*names, "body_subtreemass")},
    )
    qpos = d.qpos.numpy().copy()
    for world in range(nworld):
      position = qpos[world].astype(float)
      mujoco.mj_integratePos(mjm, position, _values((m.nv,), phase=world).astype(float), 0.2)
      qpos[world] = position
    d.qpos.assign(qpos)
    qvel = _values(d.qvel.shape, 3.0, 1.3)
    d.qvel.assign(qvel)
    wrench = _values((nworld, m.nbody, 6), phase=1.5)
    d.xfrc_applied.assign(wrench)
    for name in names:
      field = vars(m)[name]
      if model_worlds == 2:
        values = field.numpy()
        if name == "body_iquat":
          for body in range(1, m.nbody):
            rotation = values[1, body].astype(float)
            mujoco.mju_quatIntegrate(rotation, np.array([0.2, -0.3, 0.4]), 0.2)
            values[1, body] = rotation
        else:
          values[1] *= 1.2
        field.assign(values)
      field.requires_grad = True
    mjw.set_const(m, d, groups=mjw.SetConstGroup.FIXED)
    seed = _values(d.qvel.shape, phase=2.0)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.qvel.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    for name in names:
      vars(m)[name].grad.fill_(0.125)
    tape.backward(grads={out.qvel: wp.array(seed)})
    parameters = {name: vars(m)[name].numpy().astype(float) for name in names}

    def reference(check_forward=False):
      loss = 0.0
      for world in range(nworld):
        for name in names:
          getattr(mjm, name)[:] = parameters[name][world % model_worlds]
        native = mujoco.MjData(mjm)
        mujoco.mj_setConst(mjm, native)
        native.qpos[:], native.qvel[:] = qpos[world], qvel[world]
        native.xfrc_applied[:] = wrench[world]
        mujoco.mj_step(mjm, native)
        if check_forward:
          np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
        loss += seed[world] @ native.qvel
      return loss

    reference(check_forward=True)
    for name in names:
      actual = vars(m)[name].grad.numpy() - 0.125
      self.assertGreater(np.linalg.norm(actual[:, 1:]), 1e-5)
      for batch in range(model_worlds):
        for body in range(1, m.nbody):
          original = parameters[name][batch, body].copy()
          for direction in np.eye(1 if name == "body_mass" else 3):
            values, perturbed = [], []
            for sign in (-1, 1):
              value = original.copy()
              if name == "body_iquat":
                mujoco.mju_quatIntegrate(value, direction, sign * 1e-5)
              else:
                value += sign * 1e-5 * direction.reshape(value.shape)
              parameters[name][batch, body] = value
              perturbed.append(value)
              values.append(reference())
            parameters[name][batch, body] = original
            tangent = (perturbed[1] - perturbed[0]) / 2e-5
            np.testing.assert_allclose(
              np.sum(actual[batch, body] * tangent),
              (values[1] - values[0]) / 2e-5,
              rtol=2e-4,
              atol=2e-5,
              err_msg=f"{name} {batch} {body}",
            )
    if nworld == 2:
      self.assertFalse(np.allclose(*out.qvel.numpy()))

  def test_batched_inertial_parameters(self):
    """Each parameter sums only the worlds that share the same model row."""
    nworld = 17  # The last batch is partial for each nontrivial batch size.
    sizes = {"body_mass": 1, "body_inertia": 2, "body_ipos": 3, "body_iquat": 5}
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <body>
            <geom size=".1"/>
          </body>
          <body>
            <joint axis="1 0 0" damping=".2"/>
            <joint axis="0 1 0" damping=".1"/>
            <inertial pos=".1 -.1 .2" mass="1" diaginertia=".2 .3 .4" euler="11 19 -27"/>
            <body pos=".2 .1 0">
              <geom type="box" size=".1 .04 .05" mass=".6"/>
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes=sizes,
    )
    d.qpos.assign(_values(d.qpos.shape))
    d.qvel.assign(_values(d.qvel.shape, phase=0.5))
    d.xfrc_applied.assign(_values((nworld, m.nbody, 6), phase=1.1))
    mid, out = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2)]
    seed = wp.array(_values(out.qvel.shape, phase=1.7))

    def gradients(model):
      for name in sizes:
        vars(model)[name].requires_grad = True
      with wp.Tape() as tape:
        mjw.step(model, d, mid)
        mjw.step(model, mid, out)
        mjw.fwd_kinematics(model, out)
      tape.zero()
      tape.backward(grads={out.qvel: seed})
      return {name: vars(model)[name].grad.numpy() for name in sizes}

    individual = gradients(mjw.put_model(mjm, batch_sizes={name: nworld for name in sizes}))
    shared = gradients(m)
    for name, size in sizes.items():
      expected = np.zeros_like(shared[name], dtype=float)
      np.add.at(expected, np.arange(nworld) % size, individual[name])
      np.testing.assert_array_equal(shared[name][:, :2], 0.0)
      np.testing.assert_allclose(shared[name], expected, rtol=1e-5, atol=1e-5, err_msg=name)

  @parameterized.parameters("body_ipos", "body_iquat")
  def test_compiled_inertial_layout(self, field):
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco><worldbody><body>
        <freejoint/>
        <geom type="box" size=".1 .2 .3" mass="1" contype="0" conaffinity="0"/>
      </body></worldbody></mujoco>
      """,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nconmax=0, njmax=0)
    with wp.Tape():
      mjw.step(m, d, out)
    # Enabling gradients after the first step must still check the layout.
    vars(m)[field].requires_grad = True
    with self.assertRaisesRegex(NotImplementedError, f"{field}.*missing couplings"), wp.Tape():
      mjw.step(m, d, out)

  @parameterized.product(nworld=(1, 2), prefix=(0, 28))
  def test_floating_chain(self, nworld, prefix):
    """Check tangent derivatives, including a free rotation across a warp boundary."""
    sliders = (
      ""
      if not prefix
      else f"""
      <replicate count="{prefix}" offset=".2 0 0">
        <body>
          <joint type="slide" damping=".1"/>
          <geom size=".03" mass=".2"/>
        </body>
      </replicate>"""
    )
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".004" integrator="implicitfast">
          <flag contact="disable"/>
        </option>
        <worldbody>
          {sliders}
          <body pos="0 0 1" euler="8 4 10" gravcomp=".15">
            <freejoint/>
            <geom type="box" pos=".01 -.03 .02" size=".12 .1 .1" mass="2"/>
            <body pos=".11 0 .05">
              <joint type="ball" armature=".1" damping=".15"/>
              <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03" mass=".4"/>
              <body pos=".3 0 0">
                <joint name="wrist" axis="0 1 0" damping=".35" armature=".04"/>
                <geom pos=".08 .04 0" size=".07" mass=".35"/>
              </body>
            </body>
          </body>
        </worldbody>
        <actuator>
          <position joint="wrist" kp="8" kv=".6"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    arrays = d.qpos, d.qvel, d.ctrl, d.qfrc_applied, d.xfrc_applied
    for i, a in enumerate(arrays[1:]):
      a.assign(_values(a.numpy().shape, 0.1, i))
    initial = [a.numpy().copy().astype(float) for a in arrays]
    seed = _values((nworld, m.nq + m.nv), 1.0, 4.0)
    states = [d] + [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(4)]
    out = states[-1]
    with wp.Tape() as tape:
      for src, dst in zip(states, states[1:]):
        mjw.step(m, src, dst)
    tape.backward(grads={a: wp.array(s.copy()) for a, s in zip((out.qpos, out.qvel), np.split(seed, [m.nq], axis=1))})
    actual = [a.grad.numpy() for a in arrays]
    for w in range(nworld):
      for k in range(5):
        tangent = _values((m.nv,), 1.0, 5.0 + k).astype(float)
        directions = [_values(a[w].shape, 1.0, 10.0 + 4 * k + i).astype(float) for i, a in enumerate(initial[1:])]
        values, positions = [], []
        for sign in (-1, 1):
          mujoco.mj_resetData(mjm, mjd)
          mjd.qpos[:] = initial[0][w]
          mujoco.mj_integratePos(mjm, mjd.qpos, tangent, sign * 1e-6)
          positions.append(mjd.qpos.copy())
          fields = mjd.qvel, mjd.ctrl, mjd.qfrc_applied, mjd.xfrc_applied
          for a, x, h in zip(fields, initial[1:], directions):
            a[:] = x[w] + sign * 1e-6 * h
          mujoco.mj_step(mjm, mjd, nstep=4)
          values.append(seed[w] @ np.concatenate([mjd.qpos, mjd.qvel]))
        directions.insert(0, (positions[1] - positions[0]) / 2e-6)
        result = sum(np.sum(a[w] * h) for a, h in zip(actual, directions))
        np.testing.assert_allclose(result, (values[1] - values[0]) / 2e-6, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual[0]))


class ActuationTest(parameterized.TestCase):
  @parameterized.product(
    nworld=(1, 2),
    integrator=("Euler", "implicitfast"),
    dyn=("integrator", "filter", "filterexact"),
    early=(False, True),
    rollout=((2, False), (4, True)),
  )
  def test_activation(self, nworld, integrator, dyn, early, rollout):
    """Activation and its rate both receive seeds on the final step."""
    steps, limited = rollout
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".005" integrator="{integrator}" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" axis="1 0 0" damping=".2"/>
            <geom size=".1" mass=".3"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="slide" dyntype="{dyn}" dynprm=".025" actearly="{str(early).lower()}"
                   actlimited="{str(limited).lower()}" actrange="-.3 .3" gaintype="affine" gainprm="2 .6 .2"
                   biastype="affine" biasprm="0 -1.3 -.4"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    inputs = d.qpos, d.qvel, d.act, d.ctrl
    state = np.array([[0.14, 0.2, 0.02, 0.12], [-0.12, -0.08, 0.299, 0.6]], np.float32)[:nworld]
    for i, a in enumerate(inputs):
      a.assign(state[:, i : i + 1].copy())
    states = [d] + [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(steps)]
    out = states[-1]
    with wp.Tape() as tape:
      for src, dst in zip(states, states[1:]):
        mjw.step(m, src, dst)
    weights = np.array([0.08, -0.31, 0.21, 0.024], np.float32)
    outputs = out.qpos, out.qvel, out.act, out.act_dot
    d.act.grad.fill_(0.17)
    d.ctrl.grad.fill_(-0.23)
    tape.backward(grads={a: wp.full_like(a, float(w)) for a, w in zip(outputs, weights)})
    actual = np.column_stack([a.grad.numpy() for a in inputs])
    np.testing.assert_array_equal(d.act.numpy()[:, 0], state[:, 2])

    def evaluate(x):
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[0], mjd.qvel[0], mjd.act[0], mjd.ctrl[0] = x
      mujoco.mj_step(mjm, mjd, nstep=steps)
      return np.array([mjd.qpos[0], mjd.qvel[0], mjd.act[0], mjd.act_dot[0]])

    for w in range(nworld):
      x = state[w].astype(float)
      np.testing.assert_allclose([a.numpy()[w, 0] for a in outputs], evaluate(x), rtol=1e-5, atol=1e-5)
      reference = np.array([0.0, 0.0, 0.17, -0.23])
      reference += [weights @ (evaluate(x + h) - evaluate(x - h)) / 2e-6 for h in np.eye(4) * 1e-6]
      np.testing.assert_allclose(actual[w], reference, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))

  @parameterized.product(
    nworld=(1, 2),
    integrator=("Euler", "implicitfast"),
    mode=(
      "affine",
      "euler_explicit",
      "control",
      "unclamped_control",
      "force",
      "joint",
      "actuation_disabled",
      "damper_disabled",
      "actuator_damping",
      "stateful_bias",
    ),
  )
  def test_affine_velocity_gradient(self, nworld, integrator, mode):
    """Direct velocity derivatives include small damping, explicit Euler, actuators, and clamps."""
    ctrl_limit = 'ctrlrange="-.3 .3"' if mode in ("control", "unclamped_control") else ""
    force_limit = 'forcerange="-.1 .1"' if mode == "force" else ""
    joint_limit = 'actuatorfrcrange="-.1 .1"' if mode == "joint" else ""
    damping = 'damping=".0004 .0002 .0001"' if mode == "actuator_damping" else ""
    gain_type = "fixed" if mode == "stateful_bias" else "affine"
    dynamics = 'dyntype="filter" dynprm=".1" actearly="true"' if mode == "stateful_bias" else ""
    second_actuator = (
      '<general joint="slide" gear="-1" gainprm=".7" biastype="affine" biasprm="0 0 -.0005"/>'
      if mode != "actuator_damping"
      else ""
    )
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".001" gravity="0 0 0" solver="Newton" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" damping=".003 .002 .001" {joint_limit}/>
            <geom size=".1" mass="100" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="slide" gear="2" gaintype="{gain_type}" gainprm="1 0 .0007"
                   biastype="affine" biasprm="0 0 -.0009" {ctrl_limit} {force_limit} {damping} {dynamics}/>
          {second_actuator}
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={"actuator_gainprm": nworld},
    )
    flags = {
      "euler_explicit": mjw.DisableBit.EULERDAMP,
      "unclamped_control": mjw.DisableBit.CLAMPCTRL,
      "actuation_disabled": mjw.DisableBit.ACTUATION,
      "damper_disabled": mjw.DisableBit.DAMPER,
    }
    m.opt.disableflags |= flags.get(mode, 0)
    mjm.opt.disableflags = int(m.opt.disableflags)
    gain = m.actuator_gainprm.numpy()
    if nworld == 2:
      gain[1, 0, 2] *= 1.5
      m.actuator_gainprm.assign(gain)
    velocity = np.array([[0.4], [-0.3]], np.float32)[:nworld]
    control = np.array([[0.6, 0.1], [-0.8, -0.2]], np.float32)[:nworld, : m.nu]
    d.qvel.assign(velocity)
    d.ctrl.assign(control)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.qacc.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qacc: wp.ones_like(out.qacc)})
    expected = np.empty((nworld, 1))
    for world in range(nworld):
      mjm.actuator_gainprm[:] = gain[world]
      native = mujoco.MjData(mjm)
      native.qvel[:], native.ctrl[:] = velocity[world], control[world]
      mujoco.mj_forward(mjm, native)
      np.testing.assert_allclose(out.qacc.numpy()[world], native.qacc, rtol=1e-5, atol=1e-7)
      values = []
      for sign in (-1, 1):
        native.qvel[:] = velocity[world].astype(float) + sign * 1e-6
        mujoco.mj_forward(mjm, native)
        values.append(native.qacc.copy())
      expected[world] = (values[1] - values[0]) / 2e-6
    np.testing.assert_allclose(d.qvel.grad.numpy(), expected, rtol=1e-4, atol=1e-9)
    if nworld == 2:
      self.assertFalse(np.allclose(*out.qacc.numpy()))

  @parameterized.product(integrator=("Euler", "implicitfast"), layout=((1, 1), (2, 1), (2, 2)))
  def test_actuator_parameters(self, integrator, layout):
    """Check a two-step rollout with affine gain, early activation and force saturation."""
    nworld, batch = layout
    fields = (
      "dof_damping",
      "dof_dampingpoly",
      "actuator_gainprm",
      "actuator_biasprm",
      "actuator_dynprm",
      "actuator_armature",
      "actuator_damping",
      "actuator_dampingpoly",
      "actuator_gear",
    )
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".01" gravity="0 0 0" integrator="{integrator}"/>
        <worldbody>
          <body>
            <joint name="s" type="slide" damping=".13 .04 .05" armature=".02"/>
            <geom size=".1" mass="1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <actuator>
          <general joint="s" gear="-1.4" armature=".03" damping=".17 .02 .08" dyntype="filterexact"
                   dynprm=".08" actearly="true" gaintype="affine" gainprm="1.3 .4 -.1"
                   biastype="affine" biasprm=".04 -.8 -.3" forcerange="-.9 .9"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={name: batch for name in fields},
    )
    for name in fields:
      field = vars(m)[name]
      if batch == 2:
        values = field.numpy().copy()
        values[1] *= 1.02
        field.assign(values)
      field.requires_grad = True
    initial = np.array([[0.15, 0.29, 0.7, 0.2], [-0.23, -0.54, -0.5, -0.3]], np.float32)[:nworld]
    for array, values in zip((d.qpos, d.qvel, d.ctrl, d.act), initial.T):
      array.assign(values[:, None])
    mid, out = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2)]
    for array in (out.qvel, out.act, out.act_dot):
      array.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, mid)
      mjw.step(m, mid, out)
    tape.backward(
      grads={
        out.qvel: wp.ones_like(out.qvel),
        out.act: wp.full_like(out.act, 0.4),
        out.act_dot: wp.full_like(out.act_dot, 0.03),
      }
    )
    expected = {name: np.zeros(vars(m)[name].numpy().shape, dtype=float) for name in fields}
    for w in range(nworld):
      for name in fields:
        getattr(mjm, name)[:] = vars(m)[name].numpy()[w % batch]

      def reference():
        native = mujoco.MjData(mjm)
        mujoco.mj_setConst(mjm, native)  # Simple bodies cache the reflected armature in dof_M0.
        native.qpos[0], native.qvel[0], native.ctrl[0], native.act[0] = initial[w]
        mujoco.mj_step(mjm, native, nstep=2)
        return np.array([native.qvel[0], native.act[0], native.act_dot[0]])

      actual = [a.numpy()[w, 0] for a in (out.qvel, out.act, out.act_dot)]
      np.testing.assert_allclose(actual, reference(), rtol=1e-5, atol=1e-5)
      for name in fields:
        field = getattr(mjm, name)
        for index in np.ndindex(field.shape):
          value = field[index]
          field[index] = value + 1e-6
          plus = reference()
          field[index] = value - 1e-6
          minus = reference()
          field[index] = value
          expected[name][w % batch][index] += (plus - minus) @ [1.0, 0.4, 0.03] / 2e-6
    for name in fields:
      self.assertGreater(np.linalg.norm(expected[name]), 1e-7, msg=name)
      np.testing.assert_allclose(vars(m)[name].grad.numpy(), expected[name], rtol=1e-5, atol=1e-5, err_msg=name)
    if nworld == 2:
      self.assertFalse(np.allclose(*out.qvel.numpy()))

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"), limit=("control", "force"))
  def test_damped_control(self, nworld, integrator, limit):
    """Control gradients account for damping and actuator limits."""
    limits = 'ctrlrange="-.5 .5"' if limit == "control" else 'forcerange="-.5 .5"'
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".04" gravity="0 0 0" integrator="{integrator}" solver="Newton"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" damping=".4" armature=".1"/>
            <geom size=".1" mass="2" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="slide" {limits}/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    velocity = np.array([[0.4], [-0.3]], np.float32)[:nworld]
    control = np.array([[0.2], [0.8]], np.float32)[:nworld]
    d.qvel.assign(velocity)
    d.ctrl.assign(control)
    m.dof_damping.requires_grad = True
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.qpos.fill_(wp.inf)
    out.qvel.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qpos: wp.full_like(out.qpos, 0.3), out.qvel: wp.ones_like(out.qvel)})
    dt, mass, damping = mjm.opt.timestep, 2.1, 0.4
    denominator = mass + dt * damping
    weight = 1 + 0.3 * dt
    expected_ctrl = dt * weight / denominator * (np.abs(control) < 0.5)
    expected_velocity = np.full((nworld, 1), mass * weight / denominator)
    expected_damping = -dt * weight * (mass * velocity + dt * np.clip(control, -0.5, 0.5)) / denominator**2
    np.testing.assert_allclose(d.ctrl.grad.numpy(), expected_ctrl, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d.qvel.grad.numpy(), expected_velocity, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m.dof_damping.grad.numpy(), expected_damping.sum(0, keepdims=True), rtol=1e-5, atol=1e-5)
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      native.qvel[:], native.ctrl[:] = velocity[world], control[world]
      mujoco.mj_step(mjm, native)
      np.testing.assert_allclose(out.qpos.numpy()[world], native.qpos, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*out.qvel.numpy()))
      self.assertFalse(np.allclose(*d.ctrl.grad.numpy()))

  @parameterized.product(nworld=(1, 2), position_control=((0.1, 0.17), (0.44, 0.98), (-0.15, 0.2), (-0.14, 0.5)))
  def test_servo(self, nworld, position_control):
    """Check the free, control-limited, torque-limited and force-limited branches."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".006" gravity="0 0 0" integrator="implicitfast"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" damping=".2" stiffness=".1" actuatorfrcrange="-.9 .9"/>
            <geom size=".1" mass=".3"/>
          </body>
        </worldbody>
        <actuator>
          <position joint="slide" kp="2.5" kv=".3" gear="1.3" ctrlrange="-.6 .6" forcerange="-1.2 1.2"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={"dof_damping": nworld, "dof_dampingpoly": nworld, "jnt_stiffness": nworld},
    )
    q, u = position_control
    state = np.array([[q, 0.12, u, 0.2, 0.14], [q + 0.01, -0.13, u, 0.53, 0.38]], np.float32)[:nworld]
    poly = np.array([[[0.23, 0.16]], [[0.42, 0.21]]], np.float32)[:nworld]
    m.dof_dampingpoly.assign(poly)
    fields = d.qpos, d.qvel, d.ctrl, m.dof_damping, m.jnt_stiffness
    for i, a in enumerate(fields):
      a.assign(state[:, i : i + 1].copy())
    m.dof_damping.requires_grad = True
    m.jnt_stiffness.requires_grad = True
    states = [d] + [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(4)]
    out = states[-1]
    out.qvel.fill_(wp.inf)
    with wp.Tape() as tape:
      for src, dst in zip(states, states[1:]):
        mjw.step(m, src, dst)
    tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
    actual = np.column_stack([a.grad.numpy() for a in fields])

    def evaluate(x):
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[0], mjd.qvel[0], mjd.ctrl[0], mjm.dof_damping[0], mjm.jnt_stiffness[0] = x
      mujoco.mj_step(mjm, mjd, nstep=4)
      return mjd.qvel[0]

    for w in range(nworld):
      x = state[w].astype(float)
      mjm.dof_dampingpoly[:] = poly[w]
      reference = [(evaluate(x + h) - evaluate(x - h)) / 2e-6 for h in np.eye(5) * 1e-6]
      np.testing.assert_allclose(actual[w], reference, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))


if __name__ == "__main__":
  wp.init()
  absltest.main()
