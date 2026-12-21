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

"""Tests for fixed-hit ray derivatives."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src.types import vec6


@wp.kernel(enable_backward=True)
def _distance_loss(
  # In:
  distance: wp.array2d[float],
  geomid: wp.array2d[int],
  # Out:
  loss_out: wp.array[float],
):
  w = wp.tid()
  t = distance[w, 0]
  if geomid[w, 0] >= 0:
    loss_out[w] = 0.5 * t * t
  else:
    loss_out[w] = 0.0


class RayTest(parameterized.TestCase):
  @parameterized.product(
    nworld=(1, 2),
    case=(("sphere", ".4"), ("capsule", ".4 .32"), ("cylinder", ".4 .32"), ("ellipsoid", ".4 .35 .5"), ("box", ".4 .35 .5")),
  )
  def test_rigid_hit(self, nworld, case):
    """Origin, direction and pose gradients include the changing surface normal."""
    shape, size = case
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <body>
            <joint type="slide" axis="0 1 0"/>
            <joint type="hinge" axis="0 1 0"/>
            <geom type="{shape}" size="{size}" pos=".07 .03 .04"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    q = np.array([[0.02, 0.1], [-0.05, 0.2]], np.float32)[:nworld]
    p = np.array([1.3, 0.15, 0.1])
    v = np.array([-1.0, 0.02, 0.03])
    if nworld == 2:
      m.opt.deterministic = mjw.DeterminismType.ALL
    nbar = np.array([[0.5, 0.7, -0.3], [-0.2, 0.4, 0.5]])[:nworld]
    tbar = np.array([0.8, -0.35])[:nworld]
    d.qpos.assign(q)
    pnt = wp.array(p.reshape(1, 1, 3), dtype=wp.vec3)
    vec = wp.array(v.reshape(1, 1, 3), dtype=wp.vec3)
    with wp.Tape() as tape:
      mjw.fwd_kinematics(m, d)
      dist, ids, normal = mjw.ray(m, d, pnt, vec)
    np.testing.assert_array_equal(ids.numpy(), 0)
    tape.backward(grads={dist: wp.array(tbar[:, None], dtype=float), normal: wp.array(nbar[:, None, :], dtype=wp.vec3)})

    def loss(x):
      total = 0.0
      for i in range(nworld):
        mjd.qpos[:] = x[6 + 2 * i : 8 + 2 * i]
        mujoco.mj_forward(mjm, mjd)
        hit = np.zeros(1, np.int32)
        n = np.zeros(3)
        t = mujoco.mj_ray(mjm, mjd, x[:3], x[3:6], None, True, -1, hit, n)
        self.assertEqual(hit[0], 0)
        total += tbar[i] * t + nbar[i] @ n
      return total

    x = np.concatenate([p, v, q.flatten()])
    eps = 1e-6
    expected = np.array([(loss(x + h) - loss(x - h)) / (2 * eps) for h in eps * np.eye(len(x))])
    actual = np.concatenate([a.grad.numpy().flatten() for a in (pnt, vec, d.qpos)])
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=2e-5)
    np.testing.assert_array_equal(dist.grad.numpy(), 0.0)
    np.testing.assert_array_equal(normal.grad.numpy(), 0.0)
    if nworld == 2:
      self.assertFalse(np.allclose(*d.qpos.grad.numpy()))

  @parameterized.parameters(1, 2)
  def test_reused_outputs(self, nworld):
    """A later miss must preserve the first hit and the native loss kernel's input."""
    _, _, m, d = test_data.fixture(xml='<mujoco><worldbody><geom size="1"/></worldbody></mujoco>', nworld=nworld)
    pos = wp.array([[[2.0, 0.0, 0.0]], [[3.0, 0.0, 0.0]]][:nworld], dtype=wp.vec3)
    direction = wp.array([[[-1.0, 0.0, 0.0]]] * nworld, dtype=wp.vec3)
    reverse = wp.array([[[1.0, 0.0, 0.0]]] * nworld, dtype=wp.vec3)
    dist = wp.full((nworld, 1), wp.inf, dtype=float)
    ids = wp.full((nworld, 1), -1, dtype=int)
    normal = wp.full((nworld, 1), wp.vec3(wp.inf), dtype=wp.vec3)
    loss = wp.full(nworld, wp.inf, dtype=float, requires_grad=True)
    seed = wp.ones(nworld, dtype=float)
    groups = vec6(-1, -1, -1, -1, -1, -1)
    exclude = wp.full(1, -1, dtype=int)

    def evaluate():
      with wp.Tape() as tape:
        mjw.rays(m, d, pos, direction, groups, True, exclude, dist, ids, normal)
        wp.launch(_distance_loss, dim=nworld, inputs=[dist, ids], outputs=[loss])
        mjw.rays(m, d, pos, reverse, groups, True, exclude, dist, ids, normal)
      tape.zero()
      tape.backward(grads={loss: seed})

    evaluate()
    with wp.ScopedCapture() as capture:
      evaluate()
    dist.fill_(wp.inf)
    ids.fill_(-2)
    loss.fill_(wp.inf)
    pos.grad.fill_(wp.inf)
    reverse.grad.fill_(wp.inf)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(ids.numpy(), -1)
    np.testing.assert_array_equal(dist.numpy(), -1.0)
    expected = np.arange(1, nworld + 1)
    np.testing.assert_allclose(loss.numpy(), 0.5 * expected**2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pos.grad.numpy()[:, 0, 0], expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(reverse.grad.numpy(), 0.0)

  @parameterized.parameters(1, 2)
  def test_overlapping_outputs(self, nworld):
    """The outputs cannot overwrite the ray, hit pose or surface parameters."""
    _, _, m, d = test_data.fixture(
      xml='<mujoco><worldbody><geom size=".4"/></worldbody></mujoco>',
      nworld=nworld,
      batch_sizes={"geom_size": nworld},
    )
    pos = wp.array([[[2.0, 0.0, 0.0]], [[3.0, 0.0, 0.0]]][:nworld], dtype=wp.vec3)
    storage = wp.full((nworld, 2), wp.vec3(-1.0, 0.0, 0.0), dtype=wp.vec3)
    vec = storage[:, :1]
    dist = wp.full((nworld, 1), wp.inf, dtype=float)
    ids = wp.full((nworld, 1), -1, dtype=int)
    args = (m, d, pos, vec, vec6(-1, -1, -1, -1, -1, -1), True, wp.full(1, -1, dtype=int), dist)
    normal = storage[:, 1:]
    sizes = m.geom_size.numpy().copy()
    with wp.Tape() as tape:
      for alias in (pos, vec, storage[:, :1], d.geom_xpos, m.geom_size[:, :1]):
        with self.assertRaisesRegex(ValueError, "distinct"):
          mjw.rays(*args, ids, alias)
      if nworld == 1:
        with self.assertRaisesRegex(ValueError, "distinct"):
          mjw.rays(*args, m.geom_type.reshape((1, 1)), normal)
      self.assertEmpty(tape.launches)
      np.testing.assert_array_equal(dist.numpy(), wp.inf)
      np.testing.assert_array_equal(m.geom_size.numpy(), sizes)
      mjw.rays(*args, ids, normal)
    tape.backward(grads={dist: wp.ones_like(dist)})
    np.testing.assert_array_equal(ids.numpy(), 0)
    expected = np.arange(2, nworld + 2) - 0.4
    np.testing.assert_allclose(dist.numpy()[:, 0], expected, atol=1e-6)
    np.testing.assert_array_equal(pos.grad.numpy()[:, 0, 0], 1.0)
    np.testing.assert_allclose(vec.grad.numpy()[:, 0, 0], expected, atol=1e-6)

  @parameterized.parameters(1, 2)
  def test_retained_step(self, nworld):
    """A ray output can share an allocation with a retained step if its elements are disjoint."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep=".01" gravity="0 0 0"/>
        <worldbody>
          <body>
            <joint type="slide" axis="1 0 0" stiffness="10"/>
            <geom size=".1" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=0,
      njmax=0,
    )
    out = mjw.make_data(mjm, nworld=nworld, nconmax=0, njmax=0)
    positions = np.array([[0.2], [-0.1]], np.float32)[:nworld]
    storage = wp.full((2 * nworld, 1), wp.inf, dtype=float)
    d.qpos, dist = storage[::2], storage[1::2]
    d.qpos.assign(positions)
    d.qvel.fill_(0.1)
    m.jnt_stiffness.requires_grad = True
    pnt = wp.array([[[2.0, 0.0, 0.0]]], dtype=wp.vec3)
    vec = wp.array([[[-1.0, 0.0, 0.0]]], dtype=wp.vec3)
    ids = wp.full(dist.shape, -1, dtype=int)
    normal = wp.full(dist.shape, wp.vec3(wp.inf), dtype=wp.vec3)
    args = (m, out, pnt, vec, vec6(-1, -1, -1, -1, -1, -1), True, wp.full(1, -1, dtype=int))
    with wp.Tape() as tape:
      mjw.step(m, d, out)
      aliases = [storage[::2], d.qvel, out.qacc]
      if nworld == 1:
        aliases.extend((m.jnt_stiffness[:, :1], m.opt.timestep.reshape((1, 1))))
      for alias in aliases:
        with self.assertRaisesRegex(ValueError, "preserve earlier states"):
          mjw.rays(*args, alias, ids, normal)
      self.assertLen(tape.launches, 1)
      np.testing.assert_array_equal(ids.numpy(), -1)
      np.testing.assert_array_equal(m.jnt_stiffness.numpy(), 10.0)
      np.testing.assert_array_equal(m.opt.timestep.numpy(), np.float32(0.01))
      mjw.rays(*args, dist, ids, normal)
    tape.backward(grads={out.qvel: wp.ones_like(out.qvel)})
    np.testing.assert_array_equal(d.qpos.numpy(), positions)
    np.testing.assert_allclose(dist.numpy(), 1.9 - positions, atol=1e-5)
    np.testing.assert_allclose(m.jnt_stiffness.grad.numpy(), -0.01 * positions.sum(), atol=1e-6)

  def test_retained_shape(self):
    """A query on a second model must preserve the first hit's surface curvature."""
    _, _, m, d = test_data.fixture(xml='<mujoco><worldbody><geom size=".4"/></worldbody></mujoco>')
    _, _, other, data = test_data.fixture(xml='<mujoco><worldbody><geom size=".2"/></worldbody></mujoco>')
    pnt = wp.array([[[2.0, 0.0, 0.0]]], dtype=wp.vec3)
    vec = wp.array([[[-1.0, 0.0, 0.0]]], dtype=wp.vec3)
    dist = wp.full((1, 1), wp.inf, dtype=float)
    ids = wp.full((1, 1), -1, dtype=int)
    args = (other, data, pnt, vec, vec6(-1, -1, -1, -1, -1, -1), True, wp.full(1, -1, dtype=int), dist)
    with wp.Tape() as tape:
      _, _, normal = mjw.ray(m, d, pnt, vec)
      with self.assertRaisesRegex(ValueError, "preserve earlier states"):
        mjw.rays(*args, ids, m.geom_size[:, :1])
      with self.assertRaisesRegex(ValueError, "preserve earlier states"):
        mjw.rays(*args, m.geom_type.reshape((1, 1)), wp.empty_like(normal))
    self.assertLen(tape.launches, 1)
    np.testing.assert_array_equal(dist.numpy(), wp.inf)
    tape.backward(grads={normal: wp.array([[[0.0, 1.0, 0.0]]], dtype=wp.vec3)})
    np.testing.assert_allclose(pnt.grad.numpy(), [[[0.0, 2.5, 0.0]]], atol=1e-6)

  def test_mask_and_misses(self):
    """Masked outputs pass their adjoints through, while misses replace the outputs."""
    _, _, m, d = test_data.fixture(xml='<mujoco><worldbody><geom type="sphere" size="1"/></worldbody></mujoco>', nworld=2)
    pnt = wp.array([[[2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, 1.0, 0.0]]], dtype=wp.vec3)
    vec = wp.array([[[-1.0, 0.0, 0.0]] * 3], dtype=wp.vec3)
    dist = wp.full((2, 3), wp.inf, dtype=float)
    normal = wp.zeros((2, 3), dtype=wp.vec3)
    ids = wp.full((2, 3), -1, dtype=int)
    mask = wp.array([[True, True], [False, True]], dtype=bool)
    with wp.Tape() as tape:
      mjw.rays(
        m,
        d,
        pnt,
        vec,
        vec6(-1, -1, -1, -1, -1, -1),
        True,
        wp.full(3, -1, dtype=int),
        dist,
        ids,
        normal,
        mask=mask,
        mask_id=wp.array([0, 1, 1], dtype=int),
      )
    tape.backward(grads={dist: wp.ones_like(dist), normal: wp.ones_like(normal)})
    np.testing.assert_array_equal(dist.grad.numpy(), [[0, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(normal.grad.numpy()[1, 0], 1.0)
    np.testing.assert_allclose(pnt.grad.numpy()[0, 0], [1.0, 1.0, 1.0], atol=1e-6)
    np.testing.assert_array_equal(pnt.grad.numpy()[0, 1:], 0.0)


if __name__ == "__main__":
  wp.init()
  absltest.main()
