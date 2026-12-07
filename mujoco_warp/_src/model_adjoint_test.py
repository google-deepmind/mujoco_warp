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

"""Tests for shared and batched inertial-parameter adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import diff


class ModelAdjointTest(parameterized.TestCase):
  """Mass and armature gradients include the implicit integration solve."""

  def setUp(self):
    super().setUp()
    saved_rules = diff.RULES.copy()
    self.addCleanup(lambda: (diff.RULES.clear(), diff.RULES.update(saved_rules)))
    self.addCleanup(setattr, wp, "sqrt", wp.sqrt)

  @parameterized.product(integrator=("Euler", "implicitfast"), worlds=((1, 1), (2, 1), (2, 2)))
  def test_mass_and_armature(self, integrator, worlds):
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
      getattr(out, name).fill_(wp.inf)
    bc = mjw.create_backward_context(m, d)
    with wp.Tape() as tape:
      mjw.step(m, d, out, bc=bc)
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
    nworld, model_worlds = worlds
    integrator, joint = case
    names = ("body_inertia", "body_ipos", "body_iquat")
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
            </body>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
      batch_sizes={name: model_worlds for name in names},
    )
    rng = np.random.default_rng(23)
    qpos = d.qpos.numpy()
    for world in range(nworld):
      position = qpos[world].astype(float)
      mujoco.mj_integratePos(mjm, position, rng.normal(size=m.nv), 0.2)
      qpos[world] = position
    d.qpos.assign(qpos)
    d.qvel.assign(rng.normal(size=d.qvel.shape).astype(np.float32) * 3)
    for name in names:
      field = getattr(m, name)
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
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    out.qvel.fill_(wp.inf)
    bc = mjw.create_backward_context(m, d)
    seed = rng.normal(size=d.qvel.shape).astype(np.float32)
    with wp.Tape() as tape:
      mjw.step(m, d, out, bc=bc)
    for name in names:
      getattr(m, name).grad.fill_(0.125)
    tape.backward(grads={out.qvel: wp.array(seed)})
    parameters = {name: getattr(m, name).numpy().astype(float) for name in names}

    def reference(check_forward=False):
      loss = 0.0
      for world in range(nworld):
        for name in names:
          getattr(mjm, name)[:] = parameters[name][world % model_worlds]
        native = mujoco.MjData(mjm)
        mujoco.mj_setConst(mjm, native)
        native.qpos[:], native.qvel[:] = qpos[world], d.qvel.numpy()[world]
        mujoco.mj_step(mjm, native)
        if check_forward:
          np.testing.assert_allclose(out.qvel.numpy()[world], native.qvel, rtol=1e-5, atol=1e-5)
        loss += seed[world] @ native.qvel
      return loss

    reference(check_forward=True)
    for name in names:
      actual = getattr(m, name).grad.numpy() - 0.125
      self.assertGreater(np.linalg.norm(actual[:, 1:]), 1e-5)
      for batch in range(model_worlds):
        for body in range(1, m.nbody):
          original = parameters[name][batch, body].copy()
          for direction in np.eye(3):
            values, perturbed = [], []
            for sign in (-1, 1):
              value = original.copy()
              if name == "body_iquat":
                mujoco.mju_quatIntegrate(value, direction, sign * 1e-5)
              else:
                value += sign * 1e-5 * direction
              parameters[name][batch, body] = value
              perturbed.append(value)
              values.append(reference())
            parameters[name][batch, body] = original
            tangent = (perturbed[1] - perturbed[0]) / 2e-5
            np.testing.assert_allclose(
              actual[batch, body] @ tangent,
              (values[1] - values[0]) / 2e-5,
              rtol=2e-4,
              atol=2e-5,
              err_msg=f"{name} {batch} {body}",
            )
    if nworld == 2:
      self.assertFalse(np.allclose(*out.qvel.numpy()))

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
    bc = mjw.create_backward_context(m, d)
    out = mjw.make_data(mjm, nconmax=0, njmax=0)
    with wp.Tape():
      mjw.step(m, d, out, bc=bc)
    # The layout check remains effective after caching support with no parameter gradients.
    getattr(m, field).requires_grad = True
    with self.assertRaisesRegex(NotImplementedError, f"{field}.*missing couplings"), wp.Tape():
      mjw.step(m, d, out, bc=bc)


if __name__ == "__main__":
  wp.init()
  absltest.main()
