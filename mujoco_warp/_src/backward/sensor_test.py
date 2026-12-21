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

"""End-to-end sensor adjoints of a recorded physics step."""

import dataclasses

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import diff
from mujoco_warp._src.backward.types import BackwardFields


def _check_sensor_derivatives(test, mjm, d, out, seed, velocity_seed, rtol=2e-4, atol=2e-5):
  """Check joint tangents, velocities, controls and applied forces in native double precision."""
  fields = ("qpos", "qvel", "ctrl", "qfrc_applied")
  qpos, qvel, ctrl, force = [getattr(d, k).numpy().astype(float) for k in fields]
  gradients = {k: getattr(d, k).grad.numpy() for k in fields if getattr(d, k).size}
  measured = out.sensordata.numpy()
  mjd = mujoco.MjData(mjm)
  for w in range(d.nworld):

    def loss(dq, dv, du, df):
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[:] = qpos[w]
      mujoco.mj_integratePos(mjm, mjd.qpos, dq, 1.0)
      mjd.qvel[:] = qvel[w] + dv
      mjd.ctrl[:] = ctrl[w] + du
      mjd.qfrc_applied[:] = force[w] + df
      mujoco.mj_step(mjm, mjd)
      return mjd.sensordata @ seed[w] + mjd.qvel @ velocity_seed[w]

    zeros = [np.zeros(n) for n in (mjm.nv, mjm.nv, mjm.nu, mjm.nv)]
    loss(*zeros)
    np.testing.assert_allclose(measured[w], mjd.sensordata, rtol=rtol, atol=atol)
    for i, k in enumerate(fields):
      if not len(zeros[i]):
        continue
      grad = gradients[k][w]
      eps = 1e-6
      for direction in np.eye(len(zeros[i])):
        delta = zeros.copy()
        delta[i] = direction * eps
        plus = loss(*delta)
        delta[i] = -delta[i]
        minus = loss(*delta)
        tangent = direction
        if k == "qpos":
          a, b = qpos[w].copy(), qpos[w].copy()
          mujoco.mj_integratePos(mjm, a, direction, eps)
          mujoco.mj_integratePos(mjm, b, direction, -eps)
          tangent = (a - b) / (2 * eps)
        test.assertAlmostEqual(
          float(grad @ tangent),
          (plus - minus) / (2 * eps),
          delta=atol + rtol * abs((plus - minus) / (2 * eps)),
          msg=f"world {w}, {k}, axis {np.argmax(direction)}",
        )


class SensorTest(parameterized.TestCase):
  @parameterized.parameters((1, 1), (2, 1), (2, 2))
  def test_inertial_parameters(self, nworld, batch):
    """The measured axes and the origin of angular momentum move with the inertial frames."""
    names = ("body_mass", "body_ipos", "body_iquat")
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="root">
            <joint axis="0 0 1"/>
            <inertial pos=".1 .2 0" mass="1" diaginertia=".1 .2 .25" euler="10 20 30"/>
            <body name="arm" pos=".3 -.2 .1">
              <joint axis="1 0 0"/>
              <inertial pos="0 .1 .2" mass=".7" diaginertia=".03 .04 .05" euler="5 -20 10"/>
            </body>
          </body>
        </worldbody>
        <sensor>
          <framexaxis objtype="body" objname="arm" reftype="body" refname="root"/>
          <subtreeangmom body="root"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={name: batch for name in (*names, "body_subtreemass")},
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.sensordata.requires_grad = True
    out.sensordata.fill_(wp.inf)
    parameters = {name: getattr(m, name).numpy().astype(float) for name in names}
    if batch == 2:
      parameters["body_mass"][1, 2] *= 1.3
      parameters["body_ipos"][1, 1, 0] += 0.2
      mujoco.mju_quatIntegrate(parameters["body_iquat"][1, 2], np.array([0.3, -0.2, 0.5]), 0.4)
    for name in names:
      field = getattr(m, name)
      field.assign(parameters[name].astype(np.float32))
      field.requires_grad = True
    mjw.set_const(m, d, groups=mjw.SetConstGroup.FIXED)
    q = np.array([[0.1, -0.4], [-0.3, 0.2]], np.float32)[:nworld]
    v = np.array([[2.0, 0.3], [-1.0, 0.7]], np.float32)[:nworld]
    d.qpos.assign(q)
    d.qvel.assign(v)
    seed = np.array([[0.3, 0.6, -0.2, 0.4, 0.7, 1.0], [-0.1, -0.6, 0.4, 0.1, 0.6, -0.5]], np.float32)[:nworld]
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.sensordata: wp.array(seed)})

    def reference():
      result = []
      for w in range(nworld):
        for name in names:
          getattr(mjm, name)[:] = parameters[name][w % batch]
        mujoco.mj_setConst(mjm, mjd)
        mjd.qpos[:], mjd.qvel[:] = q[w], v[w]
        mujoco.mj_step(mjm, mjd)
        result.append(mjd.sensordata.copy())
      return np.array(result)

    actual = out.sensordata.numpy()
    np.testing.assert_allclose(actual, reference(), rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))
    for name in names:
      grad = getattr(m, name).grad.numpy()
      for row in range(batch):
        for b in (1, 2):
          original = parameters[name][row, b].copy()
          for axis in np.eye(1 if name == "body_mass" else 3):
            values, losses = [], []
            for h in (-1e-5, 1e-5):
              value = original.copy()
              if name == "body_iquat":
                mujoco.mju_quatIntegrate(value, axis, h)
              else:
                value += h * axis.reshape(value.shape)
              parameters[name][row, b] = value
              values.append(value)
              losses.append(np.sum(seed * reference()))
            parameters[name][row, b] = original
            derivative = np.sum(grad[row, b] * (values[1] - values[0])) / 2e-5
            np.testing.assert_allclose(derivative, (losses[1] - losses[0]) / 2e-5, rtol=2e-4, atol=2e-5, err_msg=name)

  def test_state_only(self):
    """A state-only tape skips sensor gradients and contact matches."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="1 1 .01" gap=".01"/>
          <body pos="0 0 .105">
            <joint type="slide"/>
            <geom size=".1"/>
            <site name="imu"/>
          </body>
        </worldbody>
        <sensor>
          <accelerometer site="imu"/>
          <gyro site="imu"/>
          <contact data="dist" reduce="mindist"/>
        </sensor>
      </mujoco>
      """,
      nconmax=1,
      njmax=0,
    )
    d.qvel.fill_(0.3)
    out = mjw.make_data(mjm, nconmax=1, njmax=0)
    out.qvel.fill_(wp.inf)
    out.sensordata.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
    step = next(diff.recorded_states(tape))[1]
    np.testing.assert_allclose(out.sensordata.numpy()[0, -1], 0.005, atol=1e-6)
    self.assertEmpty(step.matches)
    self.assertIsNone(step.context.adj_cacc)
    self.assertIsNone(step.context.adj_subtree_angmom)
    self.assertIsNone(step.context.adj_contact_force)
    self.assertIsNone(out.sensordata.grad)
    np.testing.assert_allclose(d.qvel.grad.numpy(), 1.0, atol=1e-6)
    tape.zero()
    with self.assertRaisesRegex(RuntimeError, "sensordata gradients before recording"):
      tape.backward(grads={out.sensordata: wp.ones_like(out.sensordata)})

  @parameterized.parameters((mjw.DisableBit.CONSTRAINT, 4), (mjw.DisableBit.CONTACT, 4), (0, 0))
  def test_contact_disabled(self, flag, nconmax):
    """Disabled collisions need no sensor matches, force seeds or geometry scratch."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="box" size=".2 .2 .1"/>
          <body pos="0 0 .21">
            <joint type="slide"/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
        </worldbody>
        <sensor>
          <contact data="dist"/>
          <contact data="force"/>
        </sensor>
      </mujoco>
      """,
      nconmax=nconmax,
      njmax=16,
    )
    m.opt.disableflags |= flag
    d.qpos.fill_(-0.02)
    out = mjw.make_data(mjm, nconmax=nconmax, njmax=16)
    out.sensordata.requires_grad = True
    out.sensordata.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.sensordata: wp.ones_like(out.sensordata)})
    _, step = next(diff.recorded_states(tape))
    self.assertEmpty(step.matches)
    self.assertIsNone(step.context.adj_contact_force)
    self.assertIsNone(step.context.adj_contact_pos)
    self.assertIsNone(step.context.collision_ctx)
    np.testing.assert_array_equal(out.sensordata.numpy(), 0.0)
    np.testing.assert_array_equal(d.qpos.grad.numpy(), 0.0)

  @parameterized.parameters(1, 2)
  def test_replay_reselects_contact(self, nworld):
    """An untaped replay refreshes the signed contact IDs even without a velocity solve."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0">
          <flag eulerdamp="disable"/>
        </option>
        <worldbody>
          <geom type="plane" size="1 1 .01"/>
          <body name="rocker" pos="0 0 .09">
            <joint axis="0 1 0"/>
            <geom pos="-.15 0 0" size=".1"/>
            <geom pos=".15 0 0" size=".1"/>
          </body>
        </worldbody>
        <sensor><contact body1="rocker" data="dist" reduce="mindist"/></sensor>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=4,
      njmax=16,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=16)
    out.sensordata.requires_grad = True
    out.sensordata.fill_(wp.inf)
    d.qvel.assign(np.array([[0.2], [-0.1]], np.float32)[:nworld])
    angle = np.array([[0.02], [-0.03]], np.float32)[:nworld]
    d.qpos.assign(angle)
    seed = wp.ones_like(out.sensordata, requires_grad=False)
    with wp.Tape() as tape:
      mjw.step(m, d, out)

    def replay():
      mjw.step(m, d, out)
      tape.zero()
      tape.backward(grads={out.sensordata: seed})

    replay()
    with wp.ScopedCapture() as graph:
      replay()
    for sign in (-1.0, 1.0):
      q = sign * angle
      d.qpos.assign(q)
      wp.capture_launch(graph.graph)
      np.testing.assert_allclose(out.sensordata.numpy(), -0.01 - 0.15 * np.abs(np.sin(q)), atol=1.0e-6)
      np.testing.assert_allclose(d.qpos.grad.numpy(), -0.15 * np.sign(q) * np.cos(q), rtol=1.0e-5, atol=1.0e-6)

  @parameterized.parameters(1, 2)
  def test_shared_sensor_inputs(self, nworld):
    """Sharing the first and third workspaces preserves the first step's force and IMU loss."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="implicitfast" timestep=".006" iterations="50"/>
        <worldbody>
          <geom type="plane" size="1 1 .01"/>
          <body name="base" pos="0 0 .084">
            <joint type="slide" axis="0 0 1"/>
            <joint type="hinge" axis="0 1 0"/>
            <geom name="box" type="box" size=".1 .11 .1" mass="1"/>
            <site name="imu" pos=".1 .02 0"/>
          </body>
        </worldbody>
        <sensor>
          <contact geom1="box" data="force torque pos" reduce="netforce"/>
          <accelerometer site="imu"/>
          <subtreeangmom body="base"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=8,
      njmax=32,
    )
    d.qpos.assign(np.array([[0.005, 0.033], [-0.002, -0.07]], np.float32)[:nworld])
    d.qvel.assign(np.array([[0.11, 0.12], [-0.31, 0.6]], np.float32)[:nworld])
    seed = np.random.default_rng(13).normal(size=d.sensordata.shape).astype(np.float32)

    def evaluate(shared):
      a, b, c = [mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=32) for _ in range(3)]
      a.sensordata.requires_grad = True
      a.sensordata.fill_(wp.inf)
      if shared:
        c = dataclasses.replace(a, **{k: getattr(c, k) for k in (*BackwardFields.STEP_SAVED, "sensordata")})
      with wp.Tape() as tape:
        mjw.step(m, d, a)
        mjw.step(m, a, b)
        mjw.step(m, b, c)
      last, middle, first = (s for _, s in diff.recorded_states(tape))
      self.assertNotEmpty(first.matches)
      self.assertEmpty(middle.matches)
      self.assertEmpty(last.matches)
      grads = {a.sensordata: wp.array(seed), c.qvel: wp.ones_like(c.qvel)}

      def backward():
        tape.zero()
        tape.backward(grads=grads)
        return np.column_stack([x.grad.numpy() for x in (d.qpos, d.qvel, d.qfrc_applied)])

      actual = backward()
      np.testing.assert_allclose(backward(), actual, rtol=2e-4, atol=2e-4)
      return actual

    expected = evaluate(False)
    np.testing.assert_allclose(evaluate(True), expected, rtol=2e-4, atol=2e-4)
    if nworld == 2:
      self.assertFalse(np.allclose(*expected))

  @parameterized.product(nworld=(1, 2), cone=("pyramidal", "elliptic"))
  def test_net_wrench(self, nworld, cone):
    """A changing force split moves the centroid and changes the net moment arm."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option cone="{cone}" gravity="0 0 -3" iterations="80" tolerance="1e-12" jacobian="sparse"/>
        <default><geom friction=".8 .004 .001" condim="6"/></default>
        <worldbody>
          <geom type="plane" name="plane" size="1 1 .01"/>
          <body name="hand" pos="0 0 .094">
            <joint name="x" type="slide" axis="1 0 0"/>
            <joint name="z" type="slide" axis="0 0 1"/>
            <joint name="angle" type="hinge" axis="0 1 0"/>
            <geom name="left" size=".1" mass=".6" pos="-.15 .03 0"/>
            <geom name="right" size=".1" mass=".9" pos=".12 -.04 0"/>
          </body>
        </worldbody>
        <actuator><motor joint="angle"/></actuator>
        <sensor>
          <contact body1="hand" data="found force torque pos" reduce="netforce"/>
          <contact body2="hand" data="force torque" reduce="maxforce" num="2"/>
          <contact body2="hand" data="dist pos" reduce="mindist" num="2"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=4,
      njmax=32,
    )
    d.qpos.assign(np.array([[0.01, 0.001, 0.01], [-0.02, -0.001, -0.015]], np.float32)[:nworld])
    d.qvel.assign(np.array([[0.17, -0.11, 0.09], [-0.21, -0.03, -0.04]], np.float32)[:nworld])
    d.ctrl.assign(np.array([[0.08], [-0.04]], np.float32)[:nworld])
    out = mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=32)
    if nworld == 2:
      m.opt.deterministic = mjw.DeterminismType.ALL
    out.sensordata.requires_grad = True
    out.sensordata.fill_(wp.inf)
    rng = np.random.default_rng(645)
    seed = rng.normal(size=out.sensordata.shape).astype(np.float32)
    vseed = rng.normal(size=out.qvel.shape).astype(np.float32)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.sensordata: wp.array(seed), out.qvel: wp.array(vseed)})
    np.testing.assert_array_equal(out.sensordata.numpy()[:, 0], 2.0)
    _check_sensor_derivatives(self, mjm, d, out, seed, vseed, rtol=0.004, atol=0.003)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.ctrl.grad.numpy()))

  @parameterized.parameters(1, 2)
  def test_intermediate_sensor(self, nworld):
    """A sensor seed on the earlier step can extend a shared state-only workspace."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <geom name="plane" type="plane" size="1 1 .1"/>
          <body pos="0 0 .08">
            <joint type="slide" axis="0 0 1"/>
            <geom name="ball" size=".1"/>
            <site name="imu"/>
          </body>
        </worldbody>
        <sensor>
          <accelerometer site="imu"/>
          <contact geom1="ball" data="force dist"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=4,
      njmax=16,
    )
    d.qvel.assign(np.array([[0.11], [-0.31]], np.float32)[:nworld])
    mid, last = [mjw.make_data(mjm, nworld=nworld, nconmax=4, njmax=16) for _ in range(2)]
    mid.sensordata.requires_grad = True
    mid.sensordata.fill_(wp.inf)
    sensor_seed = np.random.default_rng(111).normal(size=mid.sensordata.shape).astype(np.float32)
    seed = wp.array(sensor_seed)

    def evaluate():
      with wp.Tape() as tape:
        mjw.step(m, d, mid)
        mjw.step(m, mid, last)
      final, first = (s for _, s in diff.recorded_states(tape))
      self.assertIs(first.context, final.context)
      tape.zero()
      tape.backward(grads={mid.sensordata: seed})

    evaluate()
    with wp.ScopedCapture() as graph:
      evaluate()
    for scale in (1.0, 0.0, -1.0):
      seed.assign(scale * sensor_seed)
      wp.capture_launch(graph.graph)
      _check_sensor_derivatives(self, mjm, d, mid, scale * sensor_seed, np.zeros_like(d.qvel.numpy()), rtol=3e-3, atol=0.001)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

  @parameterized.product(nworld=(1, 2), case=(("pyramidal", 1, True), ("pyramidal", 3, False), ("elliptic", 3, False)))
  def test_flex_contact_sensor(self, nworld, case):
    """A force sensor seeds the flex solve. A distance sensor also sees contacts in the gap."""
    cone, condim, gap = case
    njmax = 0 if gap else 24
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option cone="{cone}" gravity="0 0 0" timestep=".001" iterations="80" tolerance="1e-12"/>
        <worldbody>
          <geom type="plane" size="1 1 .1" gap=".01" condim="{condim}"/>
          <flexcomp name="sheet" type="grid" count="2 2 1" dim="2" mass="1"
                    spacing=".2 .2 .2" pos=".02 .03 {0.025 if gap else 0.015}" radius=".02">
            <contact selfcollide="none" condim="{condim}"/>
            <elasticity young="1000" poisson=".3" damping=".1"/>
          </flexcomp>
        </worldbody>
        <sensor>
          <contact data="dist pos" reduce="mindist"/>
          <contact data="force" reduce="netforce"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=8,
      njmax=njmax,
    )
    q = np.zeros(d.qpos.shape, np.float32)
    q[0, 2] = -0.002
    if nworld == 2:
      q[1, 5] = -0.003
      q[1, 8] = 0.006
    d.qpos.assign(q)
    d.qvel.assign(np.tile(np.array([[0.05, 0.01, -0.002], [-0.04, 0.02, 0.003]], np.float32)[:nworld], (1, 4)))
    out = mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=njmax)
    out.sensordata.requires_grad = True
    out.sensordata.fill_(wp.inf)
    seed = np.array([[1.0, 0.3, 0.2, -0.5, 0.1, 0.2, 0.3], [-0.7, 0.0, 0.1, 0.4, 0.3, -0.1, 0.2]], np.float32)[:nworld]
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.sensordata: wp.array(seed)})
    self.assertFalse(out.overflow.numpy().any())
    self.assertGreater(out.nacon.numpy()[0], 0)
    rows = 0 if gap else (3 if cone == "elliptic" else 4)
    np.testing.assert_array_equal(out.nefc.numpy(), np.array([4, 3])[:nworld] * rows)
    _check_sensor_derivatives(self, mjm, d, out, seed, np.zeros_like(q), rtol=2e-3, atol=1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(*out.sensordata.numpy()))
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

  @parameterized.product(nworld=(1, 2), cone=("pyramidal", "elliptic"), gap=(False, True))
  def test_contact_sensor(self, nworld, cone, gap):
    """Forward match IDs include both orderings and contacts without a constraint."""
    height = 0.302 if gap else 0.29
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option cone="{cone}" gravity="0 0 -4" iterations="80" tolerance="1e-12"/>
        <default><geom friction=".7 .003 .0001" gap=".01" condim="3"/></default>
        <worldbody>
          <geom name="base" size=".2"/>
          <body pos=".03 .017 {height}">
            <joint name="x" type="slide" axis="1 0 0"/>
            <joint name="z" type="slide" axis="0 0 1"/>
            <geom name="ball" size=".1" mass=".6"/>
            <site name="imu" pos=".03 .04 0"/>
          </body>
        </worldbody>
        <actuator><motor joint="x"/></actuator>
        <sensor>
          <contact geom1="base" geom2="ball" data="found dist pos normal tangent" reduce="mindist" num="2"/>
          <contact geom1="ball" geom2="base" data="linvel angvel"/>
          <contact geom1="base" geom2="ball" data="force torque" reduce="maxforce"/>
          <contact geom1="ball" geom2="base" data="force torque pos" reduce="netforce"/>
          <accelerometer site="imu"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=6,
      njmax=12,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=6, njmax=12)
    d.qpos.assign(np.array([[0.002, -0.0004], [-0.003, 0.0008]], np.float32)[:nworld])
    d.qvel.assign(np.array([[0.18, -0.13], [-0.21, 0.08]], np.float32)[:nworld])
    d.ctrl.assign(np.array([[0.17], [-0.11]], np.float32)[:nworld])
    rng = np.random.default_rng(618)
    seed = rng.normal(size=out.sensordata.shape).astype(np.float32)
    vseed = rng.normal(size=out.qvel.shape).astype(np.float32)
    out.sensordata.requires_grad = True
    out.sensordata.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    step = next(diff.recorded_states(tape))[1]
    self.assertLen(step.matches, 3)
    self.assertEqual(int(out.nacon.numpy()[0]), nworld)
    self.assertEqual(bool(np.all(out.contact.efc_address.numpy()[:nworld, 0] < 0)), gap)
    force, state = out.efc.force.numpy().copy(), out.efc.state.numpy().copy()
    tape.backward(grads={out.sensordata: wp.array(seed), out.qvel: wp.array(vseed)})
    np.testing.assert_array_equal(out.efc.force.numpy(), force)
    np.testing.assert_array_equal(out.efc.state.numpy(), state)
    np.testing.assert_array_equal(out.sensordata.grad.numpy(), 0.0)
    _check_sensor_derivatives(self, mjm, d, out, seed, vseed, rtol=3e-3, atol=1e-3)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

  @parameterized.product(nworld=(1, 2), free=(False, True))
  def test_inertial_sensors(self, nworld, free):
    """Reverse the G1 IMU and angular momentum through a nontrivial tree."""
    joint = "<freejoint/>" if free else '<joint type="hinge" axis="0 1 0"/>'
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option integrator="implicitfast"/>
        <worldbody>
          <body name="root" pos=".2 .3 .5">
            {joint}
            <geom type="box" size=".18 .14 .09" pos=".11 .07 .01" mass="1.4" contype="0" conaffinity="0"/>
            <body pos=".21 .13 -.12">
              <joint name="arm" axis=".1 .2 .9" damping=".1"/>
              <geom type="capsule" size=".05 .12" pos="0 .16 .03" mass=".6" contype="0" conaffinity="0"/>
              <site name="imu" pos=".12 -.07 .04" quat=".8 -.3 .05 .2"/>
            </body>
          </body>
        </worldbody>
        <actuator><motor joint="arm"/></actuator>
        <sensor>
          <gyro site="imu"/>
          <velocimeter site="imu"/>
          <accelerometer site="imu"/>
          <framezaxis objtype="body" objname="world" reftype="site" refname="imu"/>
          <subtreeangmom body="root"/>
          <jointvel joint="arm"/>
          <jointpos joint="arm"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    rng = np.random.default_rng(18)
    if nworld == 2:
      m.opt.deterministic = mjw.DeterminismType.ALL
    q = d.qpos.numpy().astype(float)
    for x in q:
      mujoco.mj_integratePos(mjm, x, rng.normal(size=m.nv), 0.3)
    d.qpos.assign(q.astype(np.float32))
    for a in (d.qvel, d.ctrl, d.qfrc_applied):
      a.assign(rng.normal(size=a.shape, scale=0.2).astype(np.float32))
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.sensordata.requires_grad = True
    out.sensordata.fill_(wp.inf)
    seed = rng.normal(size=out.sensordata.shape).astype(np.float32)
    vseed = rng.normal(size=out.qvel.shape).astype(np.float32)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    step = next(diff.recorded_states(tape))[1]
    self.assertIsNone(step.context.adj_cacc)
    self.assertIsNone(step.context.adj_subtree_angmom)
    tape.backward(grads={out.sensordata: wp.array(seed), out.qvel: wp.array(vseed)})
    self.assertIsNotNone(step.context.adj_cacc)
    self.assertIsNotNone(step.context.adj_subtree_angmom)
    self.assertIsNone(step.context.adj_contact_force)
    np.testing.assert_array_equal(out.sensordata.grad.numpy(), 0.0)
    _check_sensor_derivatives(self, mjm, d, out, seed, vseed)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))


if __name__ == "__main__":
  wp.init()
  absltest.main()
