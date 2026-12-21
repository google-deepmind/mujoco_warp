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
"""Tests for flex contact adjoints."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data


class FlexContactTest(parameterized.TestCase):
  @parameterized.product(
    nworld=(1, 2),
    case=(("sphere", ".05", -0.05), ("capsule", ".05 .05", -0.1), ("box", "1 1 .05", -0.05), ("cylinder", ".04 .05", -0.05)),
  )
  def test_sheet_distance(self, nworld, case):
    """Replay the measured triangle with both gaps or a cylinder's CCD witness."""
    geom, size, z = case
    ccd = geom == "cylinder"
    njmax = 16 if ccd else 0
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0" timestep=".001" ccd_tolerance="1e-10"/>
        <worldbody>
          <geom type="{geom}" size="{size}" pos=".01 .03 {z}" gap=".0025" condim="1"/>
          <flexcomp name="sheet" type="grid" count="2 2 1" dim="2" mass="1"
                    spacing=".2 .2 .2" pos=".02 .03 {0.015 if ccd else 0.025}" radius=".02">
            <contact selfcollide="none" condim="1" gap=".002"/>
            <elasticity young="1000" poisson=".3" damping=".1"/>
          </flexcomp>
        </worldbody>
        <sensor>
          <contact data="dist" reduce="mindist"/>
        </sensor>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=16,
      njmax=njmax,
      batch_sizes={"geom_gap": nworld},
    )
    q = np.zeros(d.qpos.shape, np.float32)
    q[:, 2] = -0.002
    if nworld == 2:
      q[1, 2::3] += 0.002
    gaps = np.array([[0.0025], [0.005]], np.float32)[:nworld]
    m.geom_gap.assign(gaps)
    m.flex_radius.requires_grad = True
    d.qpos.assign(q)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=16, njmax=njmax)
    out.sensordata.requires_grad = True
    out.sensordata.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.sensordata: wp.ones_like(out.sensordata)})
    self.assertFalse(out.overflow.numpy().any())
    self.assertTrue(np.all((out.nefc.numpy() > 0) == ccd))
    measured = out.sensordata.numpy()[:, 0]
    translation = d.qpos.grad.numpy()[:, 2::3].sum(axis=1)
    for world in range(nworld):
      mjm.geom_gap[:] = gaps[world]
      mujoco.mj_setConst(mjm, mjd)

      def distance(h):
        mujoco.mj_resetData(mjm, mjd)
        mjd.qpos[:] = q[world]
        mjd.qpos[2::3] += h
        mujoco.mj_step(mjm, mjd)
        self.assertGreater(mjd.ncon, 0)
        return mjd.sensordata[0]

      np.testing.assert_allclose(measured[world], distance(0.0), atol=1e-5)
      expected = (distance(1e-5) - distance(-1e-5)) / 2e-5
      np.testing.assert_allclose(translation[world], expected, atol=2e-4)
    np.testing.assert_allclose(m.flex_radius.grad.numpy(), -nworld, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*measured))

  @parameterized.product(nworld=(1, 2), jacobian=("dense", "sparse"), elastic2d=("both", "none"))
  def test_interpolated_contact(self, nworld, jacobian, elastic2d):
    """The contact Jacobian and impedance use distinct weights for interpolated flexes."""
    if elastic2d == "both" and not hasattr(mujoco.MjModel, "nflexcagevert"):
      self.skipTest("Shell cages require MuJoCo 4.1.1 or newer.")
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton" tolerance="1e-10" iterations="80" jacobian="{jacobian}" cone="elliptic"
                gravity="0 0 0" timestep=".002"/>
        <worldbody>
          <body pos=".006 .002 .053">
            <joint type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".009" mass="1" condim="1"/>
          </body>
          <flexcomp name="grid" type="grid" count="4 2 4" spacing=".03 .06 .03" dim="3"
                    cellcount="1 1 1" radius=".001" mass="5" dof="trilinear">
            <elasticity young="100" poisson=".3" damping=".01" elastic2d="{elastic2d}" thickness=".01"/>
            <contact condim="1" selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=8,
      njmax=16,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=16)
    rng = np.random.default_rng(10)
    qpos = rng.normal(0, 0.0003, d.qpos.shape).astype(np.float32)
    qvel = rng.normal(0, 0.02, d.qvel.shape).astype(np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    out.qvel.fill_(wp.inf)
    out.nefc.fill_(-1)
    seed = rng.normal(size=d.qvel.shape).astype(np.float32)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qvel: wp.array(seed)})
    rows = out.nefc.numpy().copy()
    self.assertTrue(np.all(rows > 0))
    self.assertFalse(out.overflow.numpy().any())
    if nworld == 2:
      self.assertFalse(np.allclose(*out.qvel.numpy()))
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

    # The dense forward retains only four bodies in its Jacobian. Compare its
    # derivative with that exact map, and use the native solver for sparse rows.
    for name, initial in (("qpos", qpos), ("qvel", qvel)):
      direction = rng.normal(size=initial.shape)
      actual = np.sum(getattr(d, name).grad.numpy() * direction, axis=1)
      if m.is_sparse:
        data = mujoco.MjData(mjm)
        for w in range(nworld):
          values = []
          for sign in (-1, 1):
            mujoco.mj_resetData(mjm, data)
            data.qpos[:], data.qvel[:] = qpos[w], qvel[w]
            getattr(data, name)[:] += sign * 1e-7 * direction[w]
            mujoco.mj_step(mjm, data)
            self.assertEqual(data.nefc, rows[w])
            values.append(data.qvel @ seed[w])
          np.testing.assert_allclose(actual[w], (values[1] - values[0]) / 2e-7, rtol=1e-5, atol=1e-5)
      else:
        h = 1e-5 if name == "qpos" else 1e-3
        values = []
        for sign in (-1, 1):
          d.qpos.assign(qpos)
          d.qvel.assign(qvel)
          getattr(d, name).assign((initial + sign * h * direction).astype(np.float32))
          mjw.step(m, d, out)
          np.testing.assert_array_equal(out.nefc.numpy(), rows)
          values.append(np.sum(seed * out.qvel.numpy().astype(float), axis=1))
        np.testing.assert_allclose(actual, (values[1] - values[0]) / (2 * h), rtol=2e-3, atol=2e-4)

  @parameterized.parameters("box", "mesh")
  def test_flex_contact_replay(self, floor):
    """Flex replay differentiates the contacts selected by the Warp forward step."""
    geom = 'type="box" size="1 1 .05" pos="0 0 -.05"' if floor == "box" else 'type="mesh" mesh="floor"'
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton" iterations="100" tolerance="1e-10" cone="elliptic"/>
        <asset><mesh name="floor" vertex="-1 -1 -.1 1 -1 -.1 1 1 -.1 -1 1 -.1 -1 -1 0 1 -1 0 1 1 0 -1 1 0"/></asset>
        <worldbody>
          <geom {geom} friction=".4 .01 .001"/>
          <flexcomp name="sheet" type="grid" count="2 2 1" dim="2" mass="1" spacing=".2 .2 .2" pos=".02 .03 .015" radius=".02">
            <contact selfcollide="none" friction=".6 .02 .002"/>
            <elasticity young="1000" poisson=".3" damping=".1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nconmax=32,
      njmax=128,
    )
    rng = np.random.default_rng(51)
    qpos = d.qpos.numpy().copy() + rng.uniform(-0.001, 0.001, d.qpos.shape).astype(np.float32)
    qvel = rng.uniform(-0.3, 0.4, d.qvel.shape).astype(np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    m.flex_friction.requires_grad = True
    out = mjw.make_data(mjm, nconmax=32, njmax=128)
    out.qvel.fill_(wp.inf)
    seed = rng.normal(size=d.qvel.shape).astype(np.float32)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qvel: wp.array(seed)})
    gradients = {name: getattr(d, name).grad.numpy().copy() for name in ("qpos", "qvel")}
    self.assertGreater(out.nacon.numpy()[0], 0)
    self.assertFalse(out.overflow.numpy().any())
    self.assertTrue(np.isfinite(m.flex_friction.grad.numpy()).all())
    # Use the actual forward manifold as the oracle; native contact selection can differ.
    for name, initial, epsilon in (("qpos", qpos, 1e-5), ("qvel", qvel, 1e-3)):
      for _ in range(3):
        direction = rng.normal(size=initial.shape).astype(np.float32)
        values = []
        for sign in (-1, 1):
          d.qpos.assign(qpos)
          d.qvel.assign(qvel)
          getattr(d, name).assign(initial + sign * epsilon * direction)
          mjw.step(m, d, out)
          values.append(np.sum(seed.astype(float) * out.qvel.numpy()))
        np.testing.assert_allclose(
          np.sum(gradients[name] * direction),
          (values[1] - values[0]) / (2 * epsilon),
          rtol=2e-3,
          atol=1e-4,
          err_msg=name,
        )

  @parameterized.product(
    nworld=(1, 2),
    triangle=(
      ".16 .12 .04  -.115 .01 -.03  .19 .01 .11",  # Clipped box face.
      ".05 .04 .20  -.18 -.16 .05  .12 .07 -.09",  # Triangle normal.
      ".02 -.16 -.01  .04 .08 .11  -.04 .16 -.04",  # Intersecting edges.
      ".06 .15 -.16  -.17 .12 -.22  .12 .17 -.07",  # Separated edges.
    ),
  )
  def test_box_triangle(self, nworld, triangle):
    """Differentiate a step with a rounded triangle clipped against a box."""
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option timestep=".001" iterations="80" tolerance="1e-10" gravity="0 0 0"/>
        <worldbody>
          <geom type="box" size=".1 .13 .12"/>
          <flexcomp name="sheet" type="direct" dim="2" point="{triangle}" element="0 1 2" radius=".025" mass=".9">
            <contact selfcollide="none"/>
            <elasticity young="100" damping=".001"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=16,
      njmax=64,
    )
    m.opt.tolerance.fill_(1e-10)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=16, njmax=64)
    rng = np.random.default_rng(105)
    qpos = rng.normal(0, 0.0003, size=d.qpos.shape).astype(np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(rng.normal(0, 0.02, size=d.qvel.shape).astype(np.float32))
    seed = rng.normal(size=d.qvel.shape).astype(np.float32)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    rows = out.nefc.numpy().copy()
    self.assertTrue(np.all(rows > 0))
    tape.backward(grads={out.qvel: wp.array(seed)})
    gradient = d.qpos.grad.numpy()
    if nworld == 2:
      self.assertFalse(np.allclose(*gradient))

    # The Warp and CPU collision routines can select different manifolds.
    # Perturb the vertices on the same branch of the Warp forward pass.
    reference = np.empty_like(gradient)
    for i, delta in enumerate(np.eye(m.nq, dtype=np.float32) * 2e-4):
      values = []
      for position in (qpos - delta, qpos + delta):
        d.qpos.assign(position)
        mjw.step(m, d, out)
        np.testing.assert_array_equal(out.nefc.numpy(), rows)
        values.append(np.sum(seed * out.qvel.numpy().astype(float), axis=1))
      reference[:, i] = (values[1] - values[0]) / (2 * delta[i])
    for actual, expected in zip(gradient, reference):
      self.assertLess(np.linalg.norm(actual - expected), 2e-3 * np.linalg.norm(expected) + 1e-4)


if __name__ == "__main__":
  wp.init()
  absltest.main()
