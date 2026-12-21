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
"""Tests for tendon backward pass."""

import dataclasses

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src.backward.types import BackwardFields


class TendonTest(parameterized.TestCase):
  @parameterized.parameters(1, 2, 5)
  def test_parameter_batches(self, nworld):
    """Sum partial batches into existing gradients without mixing parameter layouts."""
    batch = min(2, nworld)
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" timestep=".01"/>
        <worldbody>
          <body>
            <joint name="slider" type="slide"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
        <tendon>
          <fixed stiffness="3" damping=".2" springlength="0 .1">
            <joint joint="slider" coef="1"/>
          </fixed>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={"tendon_stiffness": batch, "tendon_damping": nworld},
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    m.opt.deterministic = mjw.DeterminismType.ATOMICS
    stiffness = np.arange(batch, dtype=np.float32) + 3.0
    damping = np.linspace(0.2, 1.0, nworld, dtype=np.float32)
    qpos = np.linspace(0.3, 0.7, nworld, dtype=np.float32)
    d.qpos.assign(qpos[:, None])
    d.qvel.fill_(0.5)
    m.tendon_stiffness.assign(stiffness[:, None])
    m.tendon_damping.assign(damping[:, None])
    params = (m.tendon_stiffness, m.tendon_damping, m.tendon_lengthspring)
    for param in params:
      param.requires_grad = True
    out.qvel.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    seed = wp.ones_like(out.qvel)

    def reverse():
      tape.zero()
      for param in params:
        param.grad.fill_(0.25)
      tape.backward(grads={out.qvel: seed})

    reverse()
    with wp.ScopedCapture() as capture:
      reverse()
    for param in params:
      param.grad.fill_(wp.inf)
    wp.capture_launch(capture.graph)

    def evaluate(x, position):
      mujoco.mj_resetData(mjm, mjd)
      mjm.tendon_stiffness[0], mjm.tendon_damping[0], mjm.tendon_lengthspring[0, 1] = x
      mjd.qpos[0], mjd.qvel[0] = position, 0.5
      mujoco.mj_step(mjm, mjd)
      return mjd.qvel[0]

    velocity = out.qvel.numpy()
    actual = [param.grad.numpy() for param in params]
    dk, db, dr = (np.full(g.shape, 0.25) for g in actual)
    for w in range(nworld):
      x = np.array([stiffness[w % batch], damping[w], 0.1])
      np.testing.assert_allclose(velocity[w, 0], evaluate(x, qpos[w]), atol=1e-6)
      grad = [(evaluate(x + h, qpos[w]) - evaluate(x - h, qpos[w])) / 2e-6 for h in 1e-6 * np.eye(3)]
      dk[w % batch, 0] += grad[0]
      db[w, 0] += grad[1]
      dr[0, 0, 1] += grad[2]
    for g, expected in zip(actual, (dk, db, dr), strict=True):
      np.testing.assert_allclose(g, expected, rtol=1e-5, atol=1e-6)
    if nworld > 1:
      self.assertFalse(np.allclose(velocity[0], velocity[1]))

  def test_deterministic_atomics(self):
    """Shared joint, site and broadcast parameter gradients repeat across graph launches."""
    if not wp.get_device().is_cuda:
      self.skipTest("Requires concurrent floating-point atomics.")
    nworld = 1024
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast"/>
        <worldbody>
          <site name="anchor" pos=".3 .4 0"/>
          <site name="end" pos="-.2 .5 .1"/>
          <body>
            <joint name="hinge" axis="1 0 0" armature=".1"/>
            <geom size=".1" mass="1"/>
            <body pos=".1 .4 .2">
              <joint armature=".15"/>
              <geom size=".05" mass=".7"/>
              <site name="tip" pos=".3 .1 .05"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <fixed stiffness="3" damping=".1">
            <joint joint="hinge" coef="1"/>
          </fixed>
          <fixed stiffness="5" damping=".2">
            <joint joint="hinge" coef="-.5"/>
          </fixed>
          <spatial stiffness="7" damping=".4" armature=".1">
            <site site="anchor"/>
            <site site="tip"/>
            <site site="end"/>
          </spatial>
          <spatial stiffness="2" damping=".1" armature=".05">
            <site site="anchor"/>
            <site site="tip"/>
          </spatial>
          <spatial stiffness="1" damping=".3" armature=".02">
            <site site="end"/>
            <site site="tip"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    m.opt.deterministic = mjw.DeterminismType.ALL
    params = (m.tendon_stiffness, m.tendon_damping, m.tendon_stiffnesspoly, m.tendon_dampingpoly, m.tendon_lengthspring)
    for param in params:
      param.requires_grad = True
    rng = np.random.default_rng(42)
    qpos = rng.uniform(-0.4, 0.4, d.qpos.shape).astype(np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(rng.normal(size=d.qvel.shape).astype(np.float32))
    seed = wp.array(rng.normal(size=d.qvel.shape).astype(np.float32))

    def run():
      with wp.Tape() as tape:
        mjw.step(m, d, out)
      tape.zero()
      tape.backward(grads={out.qvel: seed})

    run()
    with wp.ScopedCapture() as capture:
      run()
    arrays = (out.qvel, d.qpos.grad, d.qvel.grad, *(p.grad for p in params))
    wp.capture_launch(capture.graph)
    expected = [a.numpy().copy() for a in arrays]
    for value in expected:
      self.assertTrue(np.isfinite(value).all())
      self.assertGreater(np.linalg.norm(value), 0.0)
    velocity, bar = d.qvel.numpy()[0], seed.numpy()[0]

    def loss(x):
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[:] = x
      mjd.qvel[:] = velocity
      mujoco.mj_step(mjm, mjd)
      return mjd.qvel @ bar

    q = qpos[0].astype(float)
    grad = [(loss(q + h) - loss(q - h)) / 2e-6 for h in 1e-6 * np.eye(m.nq)]
    np.testing.assert_allclose(expected[1][0], grad, rtol=1e-4, atol=1e-6)
    for _ in range(3):
      for a in arrays:
        a.fill_(wp.inf)
      wp.capture_launch(capture.graph)
      for a, value in zip(arrays, expected):
        np.testing.assert_array_equal(a.numpy(), value)

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"))
  def test_cable(self, nworld, integrator):
    """Check both tension branches, slack, and the damping derivative at zero."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".01" gravity="0 0 0" integrator="{integrator}"/>
        <worldbody>
          <site name="a"/>
          <body pos=".3 0 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size=".05" mass="1"/>
            <site name="b"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="10" damping="5" springlength="0 .5" armature=".2">
            <site site="a"/>
            <site site="b"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={"tendon_damping": nworld, "tendon_stiffness": nworld, "tendon_lengthspring": nworld},
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    for param in (m.tendon_damping, m.tendon_stiffness, m.tendon_lengthspring):
      param.requires_grad = True

    def evaluate(x):
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[0], mjd.qvel[0], mjm.tendon_damping[0], mjm.tendon_stiffness[0], mjm.tendon_lengthspring[0, 1] = x
      mujoco.mj_step(mjm, mjd)
      return mjd.qvel[0]

    for q, v, damping in ((0.0, 0.4, 5.0), (0.25, 0.4, 5.0), (0.25, -0.4, 5.0), (0.25, 0.4, 0.0)):
      x = np.array([[q, v, damping, 10.0, 0.5], [0.28, -0.15, 1.5, 10.0, 0.5]], np.float32)[:nworld]
      for i, field in enumerate((d.qpos, d.qvel, m.tendon_damping)):
        field.assign(x[:, i : i + 1].copy())
      out.qvel.fill_(wp.inf)
      with wp.Tape() as tape:
        mjw.step(m, d, out)
      tape.zero()
      tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
      velocity = out.qvel.numpy()
      gradients = np.column_stack(
        [
          d.qpos.grad.numpy(),
          d.qvel.grad.numpy(),
          m.tendon_damping.grad.numpy(),
          m.tendon_stiffness.grad.numpy(),
          m.tendon_lengthspring.grad.numpy()[:, 0, 1],
        ]
      )
      for w, state in enumerate(x.astype(float)):
        np.testing.assert_allclose(velocity[w, 0], evaluate(state), atol=1e-6)
        expected = [(evaluate(state + h) - evaluate(state - h)) / 2e-6 for h in 1e-6 * np.eye(5)]
        np.testing.assert_allclose(gradients[w], expected, rtol=2e-4, atol=2e-6)
      if nworld == 2:
        self.assertFalse(np.allclose(*velocity))

  @parameterized.parameters("spool", "multi-geom")
  def test_unsupported_wrap(self, kind):
    """Step and direct kinematics reject unsupported tendon paths before writing."""
    wraps = (
      '<geom geom="drum" turns="-1.5"/>'
      if kind == "spool"
      else '<geom geom="drum" sidesite="side"/>\n            <geom geom="idler" sidesite="side"/>'
    )
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body>
            <joint axis="0 1 0"/>
            <geom name="drum" type="cylinder" size=".04 .03" zaxis="0 1 0"/>
            <site name="anchor" pos="0 .01 -.08"/>
          </body>
          <geom name="idler" type="cylinder" size=".03 .02" pos="-.15 0 -.06" zaxis="0 1 0"/>
          <site name="side" pos="0 0 .2"/>
          <site name="fixed" pos="-.3 0 -.1"/>
        </worldbody>
        <tendon>
          <spatial>
            <site site="anchor"/>
            {wraps}
            <site site="fixed"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nconmax=0, njmax=0)
    d.qpos.fill_(0.5)
    d.ten_length.fill_(wp.inf)
    out.ten_length.fill_(wp.inf)
    with wp.Tape() as tape:
      with self.assertRaisesRegex(NotImplementedError, kind):
        mjw.fwd_kinematics(m, d)
      with self.assertRaisesRegex(NotImplementedError, kind):
        mjw.step(m, d, out)
      self.assertEmpty(tape.launches)
    np.testing.assert_array_equal(d.ten_length.numpy(), wp.inf)
    np.testing.assert_array_equal(out.ten_length.numpy(), wp.inf)
    mjd.qpos[:] = 0.5
    mujoco.mj_step(mjm, mjd)
    mjw.fwd_kinematics(m, d)
    mjw.step(m, d, out)
    for data in (d, out):
      np.testing.assert_allclose(data.ten_length.numpy()[0], mjd.ten_length, rtol=1e-5, atol=1e-5)

  @parameterized.parameters(1, 2)
  def test_inside_cylinder(self, nworld):
    """An inside wrap of zero arc length has finite derivatives through the tangent points."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom name="cylinder" type="cylinder" size=".4 .6"/>
          <site name="inside" pos=".1 0 0"/>
          <body pos="1.2 -.36 .2"><joint type="slide" axis="1 0 0"/><geom size=".05"/><site name="start"/></body>
          <body pos=".92 .52 -.2"><joint type="slide" axis="0 1 0"/><geom size=".05"/><site name="end"/></body>
        </worldbody>
        <tendon>
          <spatial><site site="start"/><geom geom="cylinder" sidesite="inside"/><site site="end"/></spatial>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    qpos = np.array([[0.03, -0.04], [-0.11, 0.17]], np.float32)[:nworld]
    d.qpos.assign(qpos)
    d.ten_length.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.fwd_kinematics(m, d)
    tape.backward(grads={d.ten_length: wp.ones_like(d.ten_length)})
    actual = d.qpos.grad.numpy()
    for w in range(nworld):
      mjd.qpos[:] = qpos[w]
      mujoco.mj_forward(mjm, mjd)
      self.assertGreater(mjd.ten_wrapnum[0], 2)
      np.testing.assert_allclose(d.ten_length.numpy()[w], mjd.ten_length, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(actual[w], mjd.ten_J.ravel(), rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))

  @parameterized.product(nworld=(1, 2), integrator=("Euler", "implicitfast"))
  def test_spatial_armature_update(self, nworld, integrator):
    """Tendon and geared actuator inertia can change after recording and graph capture."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="{integrator}" timestep=".013" gravity="0 0 -.4"/>
        <worldbody>
          <site name="anchor" pos="0 1 0"/>
          <body pos=".1 .1 0">
            <joint axis="0 0 1" damping=".12" armature=".1"/>
            <geom size=".04" mass="1"/>
            <body pos=".15 .45 .35">
              <joint axis="1 0 0" damping=".13" armature=".15"/>
              <geom size=".05" mass=".7"/>
              <site name="tip" pos=".1 .15 -.02"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <spatial name="cable" damping=".7" armature=".1">
            <site site="anchor"/>
            <site site="tip"/>
          </spatial>
        </tendon>
        <actuator>
          <motor tendon="cable" gear=".5" armature=".8"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={"tendon_armature": nworld, "actuator_armature": nworld},
    )
    state = np.array([[0.5, -0.17, 0.45, -0.81], [-0.1, 0.3, -0.25, 0.35]], np.float32)[:nworld]
    d.qpos.assign(state[:, :2].copy())
    d.qvel.assign(state[:, 2:].copy())
    d.ctrl.fill_(0.23)
    a, b, out = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(3)]
    if integrator == "implicitfast":
      out = dataclasses.replace(a, **{name: getattr(out, name) for name in BackwardFields.STEP_SAVED})
    seed = wp.ones_like(out.qvel)

    def run():
      with wp.Tape() as tape:
        mjw.step(m, d, a)
        mjw.step(m, a, b)
        mjw.step(m, b, out)
      tape.zero()
      tape.backward(grads={out.qvel: seed})

    m.tendon_armature.zero_()
    m.actuator_armature.zero_()
    run()
    if d.qpos.device.is_cuda:
      with wp.ScopedCapture() as capture:
        run()
    for armature, actuator in ((3.0, 0.0), (0.0, 0.8), (0.0, 0.0)):
      values = np.array([[armature, actuator], [0.0, 0.0]], np.float32)[:nworld]
      m.tendon_armature.assign(values[:, :1].copy())
      m.actuator_armature.assign(values[:, 1:].copy())
      mjw.set_const(m, d)
      out.qvel.fill_(wp.inf)
      if d.qpos.device.is_cuda:
        wp.capture_launch(capture.graph)
      else:
        run()
      actual = np.column_stack([d.qpos.grad.numpy(), d.qvel.grad.numpy()])
      velocity = out.qvel.numpy()
      for w in range(nworld):
        mjm.tendon_armature[0], mjm.actuator_armature[0] = values[w]
        mujoco.mj_setConst(mjm, mjd)

        def evaluate(x):
          mujoco.mj_resetData(mjm, mjd)
          mjd.qpos[:], mjd.qvel[:] = np.split(x, 2)
          mjd.ctrl[0] = 0.23
          mujoco.mj_step(mjm, mjd, nstep=3)
          return mjd.qvel.copy()

        x = state[w].astype(float)
        np.testing.assert_allclose(velocity[w], evaluate(x), rtol=1e-5, atol=1e-5)
        expected = [(evaluate(x + h).sum() - evaluate(x - h).sum()) / 2e-6 for h in np.eye(4) * 1e-6]
        np.testing.assert_allclose(actual[w], expected, rtol=2e-4, atol=2e-5)
      if nworld == 2:
        self.assertFalse(np.allclose(*actual))

  @parameterized.product(
    nworld=(1, 2),
    case=(
      ("implicitfast", 1, 0.0, ".6"),
      ("implicitfast", 4, 0.3, ".6"),
      ("Euler", 1, 0.3, ".6"),
      ("implicitfast", 1, 0.0, "0 1.5"),
    ),
  )
  def test_free_body_tendon(self, nworld, case):
    """Free-body damping uses the full block even with diagonal mass and a slack cable."""
    integrator, steps, armature, springlength = case
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".03" integrator="{integrator}" gravity="0 0 -2"/>
        <worldbody>
          <site name="anchor" pos="-.3 .4 1.1"/>
          <body pos=".2 -.1 .5">
            <joint type="free" damping=".2" armature=".03"/>
            <inertial pos="0 0 0" mass="1" diaginertia=".2 .3 .4"/>
            <geom type="box" size=".1 .2 .3" contype="0" conaffinity="0"/>
            <site name="end" pos=".15 .07 .05"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="t0" stiffness="2" damping=".4" springlength="{springlength}">
            <site site="anchor"/>
            <site site="end"/>
          </spatial>
        </tendon>
        <actuator>
          <general tendon="t0" gaintype="affine" gainprm="1 0 -.03" biastype="affine" biasprm="0 -.2 -.2"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    self.assertEqual(m.body_freeadr.size, 1)
    np.testing.assert_array_equal(m.M_rownnz.numpy(), 1)
    m.tendon_armature.fill_(armature)
    mjm.tendon_armature[:] = armature
    mjw.set_const(m, d)
    mujoco.mj_setConst(mjm, mujoco.MjData(mjm))
    qpos = d.qpos.numpy()
    if nworld == 2:
      position = qpos[1].astype(float)
      mujoco.mj_integratePos(mjm, position, np.array([0.3, -0.2, 0.1, -0.4, 0.2, 0.3]), 0.2)
      qpos[1] = position
    qvel = np.array([[0.2, -0.3, 0.4, 0.5, -0.7, 0.3], [-0.3, 0.1, -0.2, -0.4, 0.6, -0.5]], np.float32)[:nworld]
    ctrl = np.array([[0.4], [-0.3]], np.float32)[:nworld]
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    d.ctrl.assign(ctrl)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.M.fill_(wp.inf)
    out.qvel.fill_(wp.inf)
    seed = np.linspace(-0.3, 0.7, nworld * m.nv, dtype=np.float32).reshape(nworld, m.nv)
    states = [d]
    if steps == 4:
      a, b = [mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0) for _ in range(2)]
      # Reusing a's workspace requires rebuilding both the tendon path and its velocity.
      c = dataclasses.replace(a, **{name: wp.empty_like(getattr(a, name)) for name in BackwardFields.STEP_SAVED})
      states.extend((a, b, c))
    states.append(out)
    with wp.Tape() as tape:
      for src, dst in zip(states, states[1:]):
        mjw.step(m, src, dst)
    tape.backward(grads={out.qvel: wp.array(seed)})
    mass, velocity = out.M.numpy(), out.qvel.numpy()
    gradients = {name: getattr(d, name).grad.numpy() for name in ("qpos", "qvel", "ctrl")}
    for world in range(nworld):
      native = mujoco.MjData(mjm)
      native.qpos[:], native.qvel[:], native.ctrl[:] = qpos[world], qvel[world], ctrl[world]
      mujoco.mj_step(mjm, native, nstep=steps)
      np.testing.assert_allclose(mass[world], native.M, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(velocity[world], native.qvel, rtol=1e-5, atol=1e-5)
      for field, columns in (("qpos", m.nv), ("qvel", m.nv), ("ctrl", m.nu)):
        gradient = gradients[field][world]
        for column in range(columns):
          values, positions = [], []
          for sign in (-1, 1):
            mujoco.mj_resetData(mjm, native)
            native.qpos[:], native.qvel[:], native.ctrl[:] = qpos[world], qvel[world], ctrl[world]
            if field == "qpos":
              mujoco.mj_integratePos(mjm, native.qpos, np.eye(m.nv)[column], sign * 1e-6)
            else:
              getattr(native, field)[column] += sign * 1e-6
            positions.append(native.qpos.copy())
            mujoco.mj_step(mjm, native, nstep=steps)
            values.append(seed[world] @ native.qvel)
          actual = gradient @ ((positions[1] - positions[0]) / 2e-6) if field == "qpos" else gradient[column]
          np.testing.assert_allclose(actual, (values[1] - values[0]) / 2e-6, rtol=2e-4, atol=1e-5, err_msg=field)
    if nworld == 2:
      self.assertFalse(np.allclose(*velocity))

  @parameterized.parameters(1, 2)
  def test_cross_tree(self, nworld):
    """A tendon spanning two trees applies force without an implicit damping block."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".03" gravity="0 0 0" integrator="implicitfast"/>
        <worldbody>
          <body>
            <joint type="slide" axis="0 1 0"/>
            <geom size=".1" mass="1"/>
            <site name="a"/>
          </body>
          <body pos=".55 .2 0">
            <freejoint/>
            <inertial pos="0 0 0" mass="1" diaginertia=".2 .3 .4"/>
            <geom size=".1" mass="1"/>
            <site name="b" pos=".15 .07 .05"/>
          </body>
        </worldbody>
        <tendon>
          <spatial name="t" damping="9 2 .3">
            <site site="a"/>
            <site site="b"/>
          </spatial>
        </tendon>
        <actuator>
          <velocity tendon="t" kv="20"/>
        </actuator>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={"tendon_damping": nworld},
    )
    self.assertEqual(m.body_freeadr.size, 1)
    np.testing.assert_array_equal(m.M_rownnz.numpy(), 1)
    qpos = np.tile(mjm.qpos0, (nworld, 1)).astype(np.float32)
    qvel = np.tile(np.linspace(0.45, -0.9, m.nv, dtype=np.float32), (nworld, 1))
    damping = np.array([[9.0], [4.0]], np.float32)[:nworld]
    if nworld == 2:
      qpos[1, 0] += 0.12
      qvel[1] *= -0.5
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    m.tendon_damping.assign(damping)
    m.tendon_damping.requires_grad = True
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.qvel.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
    velocity = out.qvel.numpy()
    actual = np.column_stack([d.qpos.grad.numpy()[:, 0], d.qvel.grad.numpy(), m.tendon_damping.grad.numpy()])

    def evaluate(x):
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[0], mjd.qvel[:], mjm.tendon_damping[0] = x[0], x[1:-1], x[-1]
      mujoco.mj_step(mjm, mjd)
      return mjd.qvel.copy()

    for w, x in enumerate(np.column_stack([qpos[:, 0], qvel, damping]).astype(float)):
      np.testing.assert_allclose(velocity[w], evaluate(x), rtol=1e-5, atol=1e-5)
      expected = [(evaluate(x + h).sum() - evaluate(x - h).sum()) / 2e-6 for h in np.eye(len(x)) * 1e-6]
      np.testing.assert_allclose(actual[w], expected, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))

  @parameterized.product(nworld=(1, 2), geom=("sphere", "cylinder"))
  def test_wrap_tangency(self, nworld, geom):
    """Check path length and moment arms with a moving obstacle and two moving endpoints."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <default><geom mass="1" contype="0" conaffinity="0"/></default>
        <worldbody>
          <body pos=".05 -.03 0">
            <joint axis="0 1 0"/>
            <geom name="obstacle" type="{geom}" size=".35 .6"/>
            <site name="side" pos="0 .7 0"/>
          </body>
          <body pos="1.1 .06 .17"><joint type="slide" axis="0 1 0"/><geom size=".05"/><site name="a"/></body>
          <body pos="-1 .09 -.1"><joint type="slide" axis="1 0 0"/><geom size=".05"/><site name="b"/></body>
        </worldbody>
        <tendon>
          <spatial><site site="a"/><geom geom="obstacle" sidesite="side"/><site site="b"/></spatial>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    qpos = np.array([[0.07, -0.05, 0.1], [-0.13, 0.04, -0.1]], np.float32)[:nworld]
    d.qpos.assign(qpos)
    with wp.Tape() as tape:
      mjw.fwd_kinematics(m, d)
    jacobian_bar = np.array([[0.1, -0.3, 0.2], [0.12, 0.25, -0.17]], np.float32)[:nworld]
    tape.backward(grads={d.ten_length: wp.full_like(d.ten_length, 30.0), d.ten_J: wp.array(jacobian_bar)})
    actual = d.qpos.grad.numpy()

    def objective(position, seed):
      mjd.qpos[:] = position
      mujoco.mj_forward(mjm, mjd)
      self.assertEqual(mjd.ten_wrapnum[0], 4)
      return 30.0 * mjd.ten_length[0] + mjd.ten_J.ravel() @ seed

    for w, position in enumerate(qpos):
      seed = jacobian_bar[w]
      reference = [(objective(position + h, seed) - objective(position - h, seed)) / 2e-6 for h in np.eye(m.nq) * 1e-6]
      np.testing.assert_allclose(actual[w], reference, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))

  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "Capstan friction requires MuJoCo 4.1.1 or newer.")
  def test_capstan_unsupported(self):
    """A taped step must not silently omit the frictional bends of a capstan tendon."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <site name="anchor" pos="-1 0 0"/>
          <site name="peg" pos="0 0 1"/>
          <body pos="1 0 0">
            <joint type="slide"/>
            <geom size=".05"/>
            <site name="end"/>
          </body>
        </worldbody>
        <tendon>
          <spatial stiffness="5">
            <site site="anchor"/><site site="peg" capstan=".3"/><site site="end"/>
          </spatial>
        </tendon>
      </mujoco>
      """
    )
    out = mjw.make_data(mjm, naconmax=d.naconmax, njmax=d.njmax)
    out.qpos.fill_(wp.inf)
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, "capstan friction"):
      mjw.step(m, d, out)
    self.assertEmpty(tape.launches)
    np.testing.assert_array_equal(out.qpos.numpy(), wp.inf)

  @parameterized.parameters(1, 2)
  def test_pulley_gradient(self, nworld):
    """A batched pulley divisor scales the length gradient of its branch."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <site name="origin"/>
          <body pos=".5 .2 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size=".05"/>
            <site name="end"/>
          </body>
        </worldbody>
        <tendon>
          <spatial>
            <site site="origin"/><site site="end"/>
            <pulley divisor="2"/>
            <site site="origin"/><site site="end"/>
          </spatial>
        </tendon>
      </mujoco>
      """,
      nworld=nworld,
      batch_sizes={"wrap_prm": nworld},
    )
    prm = m.wrap_prm.numpy().copy()
    prm[:, 2] = [2, 4][:nworld]
    m.wrap_prm.assign(prm)
    d.qpos.assign(np.array([[0.1], [-0.2]], dtype=np.float32)[:nworld])
    d.ten_length.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.fwd_kinematics(m, d)
    tape.backward(grads={d.ten_length: wp.ones_like(d.ten_length)})
    for w in range(nworld):
      mjm.wrap_prm[:] = prm[w]
      mjd.qpos[:] = d.qpos.numpy()[w]
      mujoco.mj_forward(mjm, mjd)
      np.testing.assert_allclose(d.ten_length.numpy()[w], mjd.ten_length, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(d.qpos.grad.numpy()[w], mjd.ten_J.ravel(), rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))


if __name__ == "__main__":
  wp.init()
  absltest.main()
