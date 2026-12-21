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
"""Tests for flex force backward pass."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data


class FlexAdjointTest(parameterized.TestCase):
  """Compare flex gradients with MuJoCo finite differences."""

  @parameterized.product(nworld=(1, 2), refresh=(False, True))
  def test_shell_bending(self, nworld, refresh):
    """Check shell bending gradients on a moving mesh with shared and boundary edges."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" timestep=".001" solver="Newton" integrator="Euler">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing=".2 .2 .2" dim="2" mass="1" radius=".005">
            <elasticity young="500" poisson=".2" thickness=".04" damping=".03" elastic2d="bend"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    rng = np.random.default_rng(13)
    qpos = rng.normal(0, 0.015, (nworld, m.nq)).astype(np.float32)
    qvel = rng.normal(0, 0.2, (nworld, m.nv)).astype(np.float32)
    seed = rng.normal(size=qvel.shape).astype(np.float32)
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    m.flex_bending.requires_grad = True
    m.flex_damping.requires_grad = True
    out.qacc.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
      if refresh:
        mjw.fwd_kinematics(m, out)
    positions = out.flexvert_xpos.numpy().copy()
    tape.backward(grads={out.qacc: wp.array(seed)})
    np.testing.assert_array_equal(out.flexvert_xpos.numpy(), positions)

    def cost():
      total = 0.0
      for w in range(nworld):
        mujoco.mj_forward(mjm, native[w])
        total += np.dot(seed[w], native[w].qacc)
      return total

    native = [mujoco.MjData(mjm) for _ in range(nworld)]
    for w, state in enumerate(native):
      state.qpos[:], state.qvel[:] = qpos[w], qvel[w]
      mujoco.mj_forward(mjm, state)
      np.testing.assert_allclose(out.qacc.numpy()[w], state.qacc, rtol=1e-5, atol=1e-5)

    for inputs, grad in (
      ([s.qpos for s in native], d.qpos.grad),
      ([s.qvel for s in native], d.qvel.grad),
      ([mjm.flex_bending], m.flex_bending.grad),
      ([mjm.flex_damping], m.flex_damping.grad),
    ):
      expected = np.empty_like(grad.numpy(), dtype=float).reshape(len(inputs), -1)
      for w, values in enumerate(inputs):
        for i, value in enumerate(values):
          values[i] = value + 1e-6
          plus = cost()
          values[i] = value - 1e-6
          minus = cost()
          values[i] = value
          expected[w, i] = (plus - minus) / 2e-6
      np.testing.assert_allclose(grad.numpy().reshape(expected.shape), expected, rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*out.qacc.numpy()))
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

  @parameterized.product(nworld=(1, 2), elastic2d=("none", "both"))
  def test_interpolated_flex(self, nworld, elastic2d):
    """Check acceleration and vertex position gradients for volume cells and shell cages."""
    if elastic2d == "both" and not hasattr(mujoco.MjModel, "nflexcagevert"):
      self.skipTest("Shell cages require MuJoCo 4.1.1 or newer.")
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0" timestep=".001"><flag contact="disable"/></option>
        <worldbody>
          <flexcomp name="grid" type="grid" count="4 2 4" spacing=".15 .2 .15" dim="3"
                    cellcount="1 1 1" radius=".001" mass="5" dof="trilinear">
            <elasticity young="100" poisson=".3" damping=".01" elastic2d="{elastic2d}" thickness=".04"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    rng = np.random.default_rng(19)
    d.qpos.assign(rng.normal(0.0, 0.006, d.qpos.shape).astype(np.float32))
    d.qvel.assign(rng.normal(0.0, 0.1, d.qvel.shape).astype(np.float32))
    qpos, qvel = d.qpos.numpy().astype(float), d.qvel.numpy().astype(float)
    seed = rng.normal(size=qvel.shape).astype(np.float32)
    vertices = rng.normal(size=(nworld, m.nflexvert, 3)).astype(np.float32)
    m.flex_damping.requires_grad = True
    out.qacc.fill_(wp.inf)
    out.flexvert_xpos.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qacc: wp.array(seed), out.flexvert_xpos: wp.array(vertices, dtype=wp.vec3)})

    data = mujoco.MjData(mjm)

    def cost(w, pos, vel):
      mujoco.mj_resetData(mjm, data)
      data.qpos[:], data.qvel[:] = pos, vel
      mujoco.mj_forward(mjm, data)
      return data.qacc @ seed[w] + np.sum(data.flexvert_xpos * vertices[w])

    h = 1e-6
    for w in range(nworld):
      pos, vel = qpos[w], qvel[w]
      cost(w, pos, vel)
      np.testing.assert_allclose(out.qacc.numpy()[w], data.qacc, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(out.flexvert_xpos.numpy()[w], data.flexvert_xpos, rtol=1e-5, atol=1e-5)
      dp, dv = rng.normal(size=(2, m.nv))
      expected = (cost(w, pos + h * dp, vel + h * dv) - cost(w, pos - h * dp, vel - h * dv)) / (2 * h)
      actual = d.qpos.grad.numpy()[w] @ dp + d.qvel.grad.numpy()[w] @ dv
      np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    damping = mjm.flex_damping[0]
    values = []
    for sign in (1, -1):
      mjm.flex_damping[0] = damping + sign * h
      values.append(sum(cost(w, qpos[w], qvel[w]) for w in range(nworld)))
    np.testing.assert_allclose(m.flex_damping.grad.numpy()[0], (values[0] - values[1]) / (2 * h), rtol=1e-5, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*out.qacc.numpy()))
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))


if __name__ == "__main__":
  wp.init()
  absltest.main()
