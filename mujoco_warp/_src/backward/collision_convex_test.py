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
"""Tests for convex and heightfield contact backward passes."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import diff
from mujoco_warp._src.backward import collision_convex as convex_bwd
from mujoco_warp._src.backward import collision_gjk as gjk_bwd
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.types import GeomType


@wp.kernel(enable_backward=False)
def _segment_witness(
  # In:
  intercept: wp.array[float],
  slope: wp.array[float],
  # Out:
  ends_out: wp.array[wp.vec3i],
  point_out: wp.array[wp.vec3],
  valid_out: wp.array[bool],
):
  i = wp.tid()
  cylinder = Geom()
  cylinder.rot = wp.identity(n=3, dtype=float)
  cylinder.size = wp.vec3(0.02, 0.05, 0.0)
  mesh = Geom()
  mesh.rot = wp.identity(n=3, dtype=float)
  a = wp.vec3(intercept[i] - 0.1 * slope[i], 0.021, -0.1)
  b = wp.vec3(intercept[i] + 0.1 * slope[i], 0.021, 0.1)
  vertices = wp.matrix_from_rows(a, b, b)
  edge = gjk_bwd._mesh_feature(mesh, vertices, 0)
  feature = wp.vec4i()
  ends = gjk_bwd._segment_ends(cylinder, edge, GeomType.CYLINDER.value, GeomType.MESH.value, feature)
  ends_out[i] = ends
  feature[0] = gjk_bwd._end_feature(GeomType.CYLINDER.value, feature[0], ends[0])
  feature[1] = gjk_bwd._end_feature(GeomType.MESH.value, feature[1], ends[1])
  normal = wp.vec3(0.0, 1.0, 0.0)
  dist, point, frame = convex_bwd._convex_replay(
    cylinder, mesh, GeomType.CYLINDER.value, GeomType.MESH.value, normal, feature, wp.mat33(), vertices
  )
  point_out[i] = point
  valid_out[i] = convex_bwd._valid_contact(dist, point, frame, dist, point + wp.vec3(0.0, 0.0, 10.16), normal, 1.0e-6, 0.1)


def _velocity_loss_grad(mjm, d, seed, nstep, eps):
  """Use double precision to resolve contact normal changes above GJK search noise."""
  mjd = mujoco.MjData(mjm)
  qvel = d.qvel.numpy()

  def loss(w, qpos):
    mujoco.mj_resetData(mjm, mjd)
    mjd.qpos[:], mjd.qvel[:] = qpos, qvel[w]
    mujoco.mj_step(mjm, mjd, nstep)
    return mjd.qvel @ seed[w]

  return np.array(
    [[(loss(w, q + dq) - loss(w, q - dq)) / (2 * eps) for dq in eps * np.eye(mjm.nq)] for w, q in enumerate(d.qpos.numpy())]
  )


class ConvexContactTest(parameterized.TestCase):
  def test_finite_segment_witness(self):
    """An infinite-line solution 10.16 m away must clamp to a cylinder rim."""
    ends = wp.empty(4, dtype=wp.vec3i)
    point = wp.full(4, wp.vec3(wp.inf), dtype=wp.vec3)
    valid = wp.full(4, True, dtype=bool)
    wp.launch(
      _segment_witness,
      dim=4,
      inputs=[wp.array([0.01016, -0.01016, 0.0, 0.0], dtype=float), wp.array([0.001, 0.001, 0.001, 0.1], dtype=float)],
      outputs=[ends, point, valid],
    )
    np.testing.assert_array_equal(ends.numpy(), [[-1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 0]])
    np.testing.assert_array_less(np.abs(point.numpy()[:2, 2]), 0.051)
    np.testing.assert_array_equal(valid.numpy(), False)

  @parameterized.product(
    nworld=(1, 2),
    case=(
      ("sphere", "disable", 1),
      ("ellipsoid", "disable", 1),
      ("capsule", "enable", 2),
      ("cylinder", "enable", 2),
      ("box", "enable", 4),
      ("mesh", "enable", 4),
      ("boxbox", "enable", 4),
    ),
  )
  def test_convex_contacts(self, nworld, case):
    """Hold the active face or generator fixed across a normal translation."""
    kind, multiccd, ncontact = case
    floor = 'type="mesh" mesh="floor"' if kind != "boxbox" else 'type="box" size=".32 .25 .1"'
    shape = {
      "sphere": 'type="sphere" size=".05"',
      "ellipsoid": 'type="ellipsoid" size=".06 .04 .05"',
      "capsule": 'type="capsule" zaxis="1 0 0" size=".05 .2"',
      "cylinder": 'type="cylinder" zaxis="1 0 0" size=".05 .2"',
      "box": 'type="box" size=".12 .08 .05"',
      "boxbox": 'type="box" size=".12 .08 .05"',
      "mesh": 'type="mesh" mesh="block"',
    }[kind]
    mjm, _, m, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <option gravity="0 0 0" iterations="60" tolerance="1e-10" ccd_tolerance="1e-9">
          <flag multiccd="{multiccd}"/>
        </option>
        <asset>
          <mesh name="floor" vertex="-.32 -.25 -.1 .32 -.25 -.1 .32 .25 -.1 -.32 .25 -.1
                                      -.32 -.25 .1 .32 -.25 .1 .32 .25 .1 -.32 .25 .1"/>
          <mesh name="block" vertex="-.12 -.08 -.05 .12 -.08 -.05 .12 .08 -.05 -.12 .08 -.05
                                      -.12 -.08 .05 .12 -.08 .05 .12 .08 .05 -.12 .08 .05"/>
        </asset>
        <worldbody>
          <geom {floor} condim="1"/>
          <body pos=".17 .018 .143">
            <joint type="slide" axis="0 0 1"/>
            <geom {shape} condim="1" mass=".7"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=8,
      njmax=16,
    )
    # One pair can produce four contacts. Reuse one EPA workspace row per world.
    d, out = [mjw.make_data(mjm, nworld=nworld, nconmax=8, nccdmax=1, njmax=16) for _ in range(2)]
    d.qpos.assign(np.array([[0.001], [-0.002]], np.float32)[:nworld])
    d.qvel.assign(np.array([[-0.12], [0.03]], np.float32)[:nworld])
    seed = np.array([[0.7], [-0.45]], np.float32)[:nworld]
    out.qvel.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    step = next(diff.recorded_states(tape))[1]
    tape.backward(grads={out.qvel: wp.array(seed)})
    self.assertEqual(out.nacon.numpy()[0], ncontact * nworld)
    ctx = step.context.collision_ctx
    self.assertTrue(
      np.all(ctx.contact_feature.numpy()[: nworld * ncontact, 2] >= 0), ctx.contact_feature.numpy()[: nworld * ncontact]
    )
    np.testing.assert_array_equal(ctx.overflow.numpy(), 0)
    expected = _velocity_loss_grad(mjm, d, seed, nstep=1, eps=1e-5)
    np.testing.assert_allclose(d.qpos.grad.numpy(), expected, rtol=4e-3, atol=3e-4)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

  @parameterized.product(nworld=(1, 2), terrain=(False, True), cone=("pyramidal", "elliptic"))
  def test_contact_replay(self, nworld, terrain, cone):
    """Reuse the contact workspace across steps and compare the result to the forward derivative."""
    floor = 'type="hfield" hfield="slope"' if terrain else 'type="ellipsoid" size=".4 .3 .2" pos="-.3 .22 -.15"'
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option cone="{cone}" iterations="80" timestep=".002" tolerance="1e-10" ccd_tolerance="1e-10" gravity="0 0 0"/>
        <asset><hfield name="slope" nrow="2" ncol="2" size="1 1 .1 .1" elevation="0 .6 .4 1"/></asset>
        <worldbody>
          <geom {floor}/>
          <body pos="-.27 .21 .17">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 0 1"/>
            <geom type="sphere" size=".15" mass=".7"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=8,
      njmax=16,
    )
    m.opt.tolerance.fill_(1.0e-10)
    mid, out = [mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=16) for _ in range(2)]
    qpos = np.array([[0.02, 0.01], [-0.04, -0.012]], np.float32)[:nworld]
    d.qpos.assign(qpos)
    d.qvel.assign(np.array([[0.13, -0.08], [-0.04, -0.06]], np.float32)[:nworld])
    seed = np.array([[0.4, -0.8], [-0.3, 0.9]], np.float32)[:nworld]

    mid.qvel.fill_(wp.inf)
    out.qvel.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, mid)
      mjw.step(m, mid, out)
    second, first = (state for _, state in diff.recorded_states(tape))
    self.assertIs(first.context, second.context)
    self.assertIsNone(first.context.collision_ctx)
    tape.backward(grads={out.qvel: wp.array(seed)})
    ctx = first.context.collision_ctx
    self.assertIsNotNone(ctx)
    self.assertEqual(ctx.prism.size > 0, terrain)
    np.testing.assert_array_equal(ctx.overflow.numpy(), 0)
    self.assertTrue(np.all(out.nefc.numpy() > 0))
    actual = d.qpos.grad.numpy().copy()
    tape.zero()
    tape.backward(grads={out.qvel: wp.array(seed)})
    self.assertIs(first.context.collision_ctx, ctx)
    np.testing.assert_allclose(d.qpos.grad.numpy(), actual, rtol=1e-5, atol=1e-6)

    expected = _velocity_loss_grad(mjm, d, seed, nstep=2, eps=1e-4)
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-4)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))

  @parameterized.parameters(1, 2)
  def test_heightfield_pairs(self, nworld):
    """Sphere and capsule contacts retain their own features on a shared heightfield."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" tolerance="1e-10"/>
        <default><geom condim="1" mass="1"/></default>
        <asset><hfield name="slope" nrow="2" ncol="2" size="1 1 .1 .1" elevation="0 .6 .4 1"/></asset>
        <worldbody>
          <geom type="hfield" hfield="slope"/>
          <body pos="-.3 .2 .17"><joint type="slide"/><geom type="sphere" size=".15"/></body>
          <body pos=".3 -.2 .19"><joint type="slide"/><geom type="capsule" size=".1 .06"/></body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=8,
      njmax=16,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=16)
    seed = np.array([[0.5, -0.2], [-0.3, 0.7]], np.float32)[:nworld]
    qpos = np.array([[0.0, 0.0], [0.008, -0.006]], np.float32)[:nworld]
    d.qpos.assign(qpos)
    d.qvel.assign(seed)
    out.qvel.fill_(wp.inf)
    with wp.Tape() as tape:
      mjw.step(m, d, out)
    tape.backward(grads={out.qvel: wp.array(seed)})
    actual = d.qpos.grad.numpy()
    np.testing.assert_array_equal(out.nefc.numpy(), 2)

    expected = _velocity_loss_grad(mjm, d, seed, nstep=1, eps=1e-6)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))


if __name__ == "__main__":
  wp.init()
  absltest.main()
