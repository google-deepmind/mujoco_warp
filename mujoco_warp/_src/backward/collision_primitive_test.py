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
"""Tests for primitive collision backward pass."""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import collision_primitive_core
from mujoco_warp._src import math
from mujoco_warp._src.backward import collision_primitive as collision_primitive_bwd
from mujoco_warp._src.backward import forward as forward_bwd
from mujoco_warp._src.types import vec8i


@wp.kernel(enable_backward=False)
def _box_box_boundary_witness(
  # In:
  positions_in: wp.array[wp.vec3],
  rotations_in: wp.array[wp.mat33],
  sizes_in: wp.array[wp.vec3],
  margin: float,
  # Out:
  count_out: wp.array[int],
  candidates_out: wp.array[vec8i],
  feature_out: wp.array[wp.vec3i],
  dist_out: wp.array[float],
  pos_out: wp.array[wp.vec3],
  normal_out: wp.array[wp.vec3],
):
  count, dist, pos, normal, candidates, feature = collision_primitive_core.box_box_witness(
    positions_in[0], rotations_in[0], sizes_in[0], positions_in[1], rotations_in[1], sizes_in[1], margin
  )
  count_out[0] = count
  candidates_out[0] = candidates
  feature_out[0] = feature
  for i in range(count):
    dist_out[i] = dist[i]
    pos_out[i] = pos[i]
    normal_out[i] = normal


@wp.kernel(enable_backward=True)
def _box_box_boundary_replay(
  # In:
  positions_in: wp.array[wp.vec3],
  rotations_in: wp.array[wp.mat33],
  sizes_in: wp.array[wp.vec3],
  candidates_in: wp.array[vec8i],
  feature_in: wp.array[wp.vec3i],
  # Out:
  dist_out: wp.array[float],
  pos_out: wp.array[wp.vec3],
  normal_out: wp.array[wp.vec3],
):
  i = wp.tid()
  dist, pos, normal = collision_primitive_bwd._box_box_from_witness(
    positions_in[0],
    rotations_in[0],
    sizes_in[0],
    positions_in[1],
    rotations_in[1],
    sizes_in[1],
    feature_in[0],
    candidates_in[0][i],
  )
  dist_out[i] = dist
  pos_out[i] = pos
  normal_out[i] = normal


@wp.kernel(enable_backward=False)
def _box_box_recover_witness(
  # In:
  positions_in: wp.array[wp.vec3],
  quaternions_in: wp.array[wp.quat],
  sizes_in: wp.array[wp.vec3],
  reference_pos: wp.vec3,
  reference_dist: float,
  margin: float,
  # Out:
  feature_out: wp.array[wp.vec4i],
  dist_out: wp.array[float],
  pos_out: wp.array[wp.vec3],
  normal_out: wp.array[wp.vec3],
):
  feature = collision_primitive_bwd._box_box_witness(
    positions_in[0],
    quaternions_in[0],
    positions_in[1],
    quaternions_in[1],
    sizes_in[0],
    sizes_in[1],
    reference_pos,
    reference_dist,
    margin,
  )
  dist, pos, normal = collision_primitive_bwd._box_box_from_witness(
    positions_in[0],
    math.quat_to_mat(quaternions_in[0]),
    sizes_in[0],
    positions_in[1],
    math.quat_to_mat(quaternions_in[1]),
    sizes_in[1],
    wp.vec3i(feature[0], feature[1], feature[2]),
    feature[3],
  )
  feature_out[0] = feature
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal


@wp.kernel(enable_backward=True)
def _capsule_box_miss_replay(
  # In:
  capsule_pos_in: wp.array[wp.vec3],
  slot: int,
  feature: wp.vec3i,
  # Out:
  dist_out: wp.array[float],
  pos_out: wp.array[wp.vec3],
  normal_out: wp.array[wp.vec3],
):
  dist, pos, normal = collision_primitive_bwd._capsule_box_from_witness(
    capsule_pos_in[0],
    wp.vec3(0.0, 0.0, 1.0),
    0.125,
    0.5,
    wp.vec3(),
    wp.identity(n=3, dtype=float),
    wp.vec3(1.0),
    slot,
    feature,
  )
  dist_out[0] = dist
  pos_out[0] = pos
  normal_out[0] = normal


class CollisionPrimitiveTest(parameterized.TestCase):
  """Contact distance, position and frame gradients match native geometry."""

  @parameterized.named_parameters(
    ("reference_corners", 1.0, False, [96, 160, 144, 80]),
    ("incident_corners", 2.0, False, [41, 34, 22, 24]),
    ("parallel_boundary", 0.1, True, [19, 22]),
  )
  def test_box_box_boundary_witness(self, half_y, parallel, expected_candidates):
    """Boundary witnesses reproduce primal contacts and their fixed-feature derivatives."""
    if parallel:
      positions = [[0.0, 0.0, 0.0], [0.2, 0.0, 0.205]]
      rotations = [np.eye(3), np.eye(3)]
      sizes = [[0.1, half_y, 0.1], [0.1, 0.1, 0.1]]
      margin = 0.01
    else:
      positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.19]]
      rotations = [np.eye(3), np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])]
      sizes = [[0.25, half_y, 0.1], [1.25, 1.25, 0.1]]
      margin = 0.0
    inputs = [
      wp.array(positions, dtype=wp.vec3),
      wp.array(rotations, dtype=wp.mat33),
      wp.array(sizes, dtype=wp.vec3),
    ]
    count = wp.full(1, -1, dtype=int)
    candidates = wp.full(1, -1, dtype=vec8i)
    feature = wp.full(1, -1, dtype=wp.vec3i)
    forward = [wp.full(8, wp.inf, dtype=dtype) for dtype in (float, wp.vec3, wp.vec3)]
    wp.launch(
      _box_box_boundary_witness,
      dim=1,
      inputs=[*inputs, margin],
      outputs=[count, candidates, feature, *forward],
    )
    n = int(count.numpy()[0])
    self.assertEqual(n, len(expected_candidates))
    np.testing.assert_array_equal(candidates.numpy()[0][:n], expected_candidates)
    np.testing.assert_array_equal(feature.numpy()[0], [2, 1, 4])
    replay = [wp.full(n, wp.inf, dtype=dtype) for dtype in (float, wp.vec3, wp.vec3)]
    wp.launch(_box_box_boundary_replay, dim=n, inputs=[*inputs, candidates, feature], outputs=replay)
    for actual, expected in zip(replay, forward):
      np.testing.assert_allclose(actual.numpy(), expected.numpy()[:n], rtol=1e-5, atol=1e-5)

    seeds = [
      np.linspace(0.2, 0.7, n, dtype=np.float32),
      np.linspace(-0.4, 0.6, 3 * n, dtype=np.float32).reshape(n, 3),
      np.linspace(0.3, -0.2, 3 * n, dtype=np.float32).reshape(n, 3),
    ]
    gradients = [wp.zeros_like(array) for array in inputs]
    wp.launch(
      _box_box_boundary_replay,
      dim=n,
      inputs=[*inputs, candidates, feature],
      outputs=replay,
      adjoint=True,
      adj_inputs=[*gradients, None, None],
      adj_outputs=[wp.array(seed, dtype=out.dtype) for out, seed in zip(replay, seeds)],
    )
    # Feature selection is nonsmooth at exact ties; differentiate the selected witness.
    step = 1e-3
    for array, gradient in zip(inputs, gradients):
      actual = gradient.numpy().copy()
      base = array.numpy().copy()
      expected = np.empty_like(base)
      for index in np.ndindex(base.shape):
        values = []
        for sign in (-1, 1):
          perturbed = base.copy()
          perturbed[index] += sign * step
          array.assign(perturbed)
          wp.launch(_box_box_boundary_replay, dim=n, inputs=[*inputs, candidates, feature], outputs=replay)
          values.append(sum(np.sum(out.numpy().astype(float) * seed) for out, seed in zip(replay, seeds)))
        expected[index] = (values[1] - values[0]) / (2 * step)
      array.assign(base)
      self.assertTrue(np.isfinite(actual).all())
      np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-4)

  @parameterized.named_parameters(
    ("parallel_edge", 1 | 64, np.eye(3)),
    ("singular_face", 16 | 64, [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
  )
  def test_box_box_degenerate_replay(self, candidate, rotation):
    """A fixed clipping boundary can become parallel or edge-on during replay."""
    inputs = [
      wp.array([[0, 0, 0], [0, 0, 0.19]], dtype=wp.vec3, requires_grad=True),
      wp.array([np.eye(3), rotation], dtype=wp.mat33, requires_grad=True),
      wp.full(2, 0.1, dtype=wp.vec3, requires_grad=True),
    ]
    candidates = wp.full(1, candidate, dtype=vec8i)
    feature = wp.array([[2, 1, 4]], dtype=wp.vec3i)
    outputs = [wp.full(1, wp.inf, dtype=dtype, requires_grad=True) for dtype in (float, wp.vec3, wp.vec3)]
    with wp.Tape() as tape:
      wp.launch(_box_box_boundary_replay, dim=1, inputs=[*inputs, candidates, feature], outputs=outputs)
    tape.backward(grads={out: wp.ones_like(out, requires_grad=False) for out in outputs})
    for out in outputs:
      self.assertTrue(np.isfinite(out.numpy()).all())
    for array in inputs:
      self.assertTrue(np.isfinite(array.grad.numpy()).all())

  @parameterized.parameters(False, True)
  def test_box_box_witness_recovery(self, separated):
    """A rounded margin retains a witness; a real miss replays zero outputs."""
    positions = wp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0 if separated else 0.205]], dtype=wp.vec3)
    sizes = wp.full(2, 0.1, dtype=wp.vec3)
    rotations = wp.array([np.eye(3), np.eye(3)], dtype=wp.mat33)
    quaternions = wp.array([[1.0, 0.0, 0.0, 0.0]] * 2, dtype=wp.quat)
    count = wp.full(1, -1, dtype=int)
    candidates = wp.full(1, -1, dtype=vec8i)
    feature = wp.full(1, -1, dtype=wp.vec3i)
    forward = [wp.full(8, wp.inf, dtype=dtype) for dtype in (float, wp.vec3, wp.vec3)]
    wp.launch(
      _box_box_boundary_witness,
      dim=1,
      inputs=[positions, rotations, sizes, 1.0],
      outputs=[count, candidates, feature, *forward],
    )
    self.assertEqual(count.numpy()[0], 4)
    reference_pos = wp.vec3(forward[1].numpy()[0])
    # One ULP models the margin discrepancy from recomputing a rotation in float32.
    margin = 0.0 if separated else float(np.nextafter(forward[0].numpy()[0], np.float32(-np.inf)))
    recovered_feature = wp.full(1, -2, dtype=wp.vec4i)
    replay = [wp.full(1, wp.inf, dtype=dtype) for dtype in (float, wp.vec3, wp.vec3)]
    wp.launch(
      _box_box_recover_witness,
      dim=1,
      inputs=[positions, quaternions, sizes, reference_pos, margin, margin],
      outputs=[recovered_feature, *replay],
    )
    if separated:
      self.assertEqual(recovered_feature.numpy()[0, 0], -1)
      for output in replay:
        np.testing.assert_array_equal(output.numpy(), 0.0)
      candidates.fill_(-1)
      feature.assign([[-1, 0, 0]])
      inputs = [positions, rotations, sizes]
      gradients = [wp.zeros_like(array) for array in inputs]
      wp.launch(
        _box_box_boundary_replay,
        dim=1,
        inputs=[*inputs, candidates, feature],
        outputs=replay,
        adjoint=True,
        adj_inputs=[*gradients, None, None],
        adj_outputs=[wp.ones_like(output) for output in replay],
      )
      for gradient in gradients:
        np.testing.assert_array_equal(gradient.numpy(), 0.0)
    else:
      np.testing.assert_array_equal(recovered_feature.numpy()[0], [2, 1, 4, candidates.numpy()[0, 0]])
      for actual, expected in zip(replay, forward):
        np.testing.assert_allclose(actual.numpy()[0], expected.numpy()[0], rtol=1e-5, atol=1e-5)

  @parameterized.parameters((0, (-4, 0, 0)), (1, (-4, 0, 0)), (1, (0, 4, 0)))
  def test_capsule_box_missing_witness(self, slot, feature):
    """A missing primary witness or secondary contact has zero outputs and derivatives."""
    # The +z axis points away from corner (-x, -y, +z). Changing either zero component
    # to a positive value would make the secondary contact duplicate the primary one.
    position = wp.array([[-1.05, -1.05, 1.55]], dtype=wp.vec3)
    inputs = [position, slot, wp.vec3i(feature)]
    outputs = [wp.full(1, wp.inf, dtype=dtype) for dtype in (float, wp.vec3, wp.vec3)]
    wp.launch(_capsule_box_miss_replay, dim=1, inputs=inputs, outputs=outputs)
    for output in outputs:
      np.testing.assert_array_equal(output.numpy(), 0.0)
    gradient = wp.zeros_like(position)
    wp.launch(
      _capsule_box_miss_replay,
      dim=1,
      inputs=inputs,
      outputs=outputs,
      adjoint=True,
      adj_inputs=[gradient, None, None],
      adj_outputs=[wp.ones_like(output) for output in outputs],
    )
    np.testing.assert_array_equal(gradient.numpy(), 0.0)

  def _check_contact_qpos_fd(self, mjm, d, actual, qpos, worlds, addresses, positions, frames, distances, msg=""):
    """Compare analytical contact pose qpos gradients against central FD of mj_forward."""
    for world in range(d.nworld):
      native = mujoco.MjData(mjm)
      native.qpos[:] = qpos[world]
      mujoco.mj_forward(mjm, native)
      ids = np.flatnonzero(worlds == world)
      points = d.contact.pos.numpy()[ids]

      def contacts():
        self.assertEqual(native.ncon, len(ids), msg=msg)
        order = np.argmin(np.linalg.norm(points[:, None] - native.contact.pos[None], axis=-1), axis=1)
        self.assertLen(set(order), len(ids))
        return [native.contact[index] for index in order]

      for cid, contact in zip(ids, contacts()):
        np.testing.assert_allclose(d.contact.pos.numpy()[cid], contact.pos, rtol=1e-5, atol=1e-5, err_msg=msg)
        np.testing.assert_allclose(d.contact.dist.numpy()[cid], contact.dist, rtol=1e-5, atol=1e-5, err_msg=msg)
        np.testing.assert_allclose(d.contact.frame.numpy()[cid], contact.frame.reshape(3, 3), rtol=1e-5, atol=1e-5, err_msg=msg)
      for direction in np.eye(mjm.nv):
        values, positions_fd = [], []
        for sign in (-1, 1):
          position = qpos[world].astype(float)
          mujoco.mj_integratePos(mjm, position, direction, sign * 1e-6)
          positions_fd.append(position)
          native.qpos[:] = position
          mujoco.mj_forward(mjm, native)
          values.append(
            sum(
              (float(distances[world, addresses[cid]]) * contact.dist if addresses[cid] >= 0 else 0.0)
              + positions[cid] @ contact.pos
              + np.sum(frames[cid] * contact.frame.reshape(3, 3))
              for cid, contact in zip(ids, contacts())
            )
          )
        tangent = (positions_fd[1] - positions_fd[0]) / 2e-6
        np.testing.assert_allclose(actual[world] @ tangent, (values[1] - values[0]) / 2e-6, rtol=2e-4, atol=2e-5, err_msg=msg)

  @parameterized.product(
    nworld=(1, 2),
    case=(
      ("plane_sphere", "plane", "sphere", "0 0 0", ".1 -.07 .38", "11 7 5", "13 17 7", "1 1 .1", ".5 .5 .5"),
      ("plane_capsule", "plane", "capsule", "0 0 0", ".1 -.1 .13", "0 0 0", "80 12 23", "1 1 .1", ".3 .6 .3"),
      ("plane_ellipsoid", "plane", "ellipsoid", "0 0 0", ".12 -.08 .5", "8 12 3", "20 -13 9", "1 1 .1", ".7 .4 .6"),
      ("plane_cylinder", "plane", "cylinder", "0 0 0", ".1 -.1 .15", "9 -6 7", "30 10 17", "1 1 .1", ".3 .5 .3"),
      ("plane_box", "plane", "box", "0 0 0", ".1 .08 .3", "12 -4 7", "9 -5 15", "1 1 .1", ".6 .4 .5"),
      ("sphere_sphere", "sphere", "sphere", "-.3 .1 -.1", ".25 .25 .32", "0 0 0", "0 0 0", ".6 .6 .6", ".4 .4 .4"),
      ("sphere_capsule", "sphere", "capsule", ".33 .12 .1", "0 0 0", "0 0 0", "15 -10 7", ".25 .25 .25", ".18 .7 .18"),
      ("sphere_cylinder", "sphere", "cylinder", ".55 .12 .8", "0 0 0", "0 0 0", "0 0 0", ".2 .2 .2", ".5 .7 .5"),
      ("sphere_box", "sphere", "box", ".56 .46 .67", "0 0 0", "0 0 0", "0 0 0", ".2 .2 .2", ".5 .4 .6"),
      ("capsule_capsule", "capsule", "capsule", "0 0 0", "0 .18 .1", "0 0 0", "0 90 0", ".1 .7 .1", ".1 .5 .1"),
      ("capsule_box", "capsule", "box", ".4 .2 .8", "0 0 0", "0 -40 0", "0 0 0", ".5 .8 .5", ".5 .4 .9"),
      ("capsule_box_face", "capsule", "box", ".35 .05 .28", "0 0 0", "0 86 12", "0 0 0", ".15 .4 .15", ".5 .4 .2"),
      ("capsule_box_corner", "capsule", "box", ".56 .46 .26", "0 0 0", "35 55 -40", "0 0 0", ".2 .4 .2", ".5 .4 .2"),
      ("capsule_box_edge_end", "capsule", "box", ".72 .05 .28", "0 0 0", "0 85 15", "0 0 0", ".2 .2 .2", ".5 .4 .2"),
      ("capsule_box_edge_side", "capsule", "box", "-.1 .3 .26", "0 0 0", "-87 45 0", "0 0 0", ".15 .8 .15", ".5 .4 .2"),
      ("box_box_face", "box", "box", "0 0 0", "-.28 .4 1.15", "0 0 0", "2 3 9", ".6 .6 .5", ".6 .4 .7"),
      ("box_box_face_ref2", "box", "box", "-.28 .4 1.15", "0 0 0", "2 3 9", "0 0 0", ".6 .4 .7", ".6 .6 .5"),
      ("box_box_edge", "box", "box", "0 0 0", "0 0 1.6", "0 45 0", "44 0 90", ".5 .5 .5", ".6 .4 .7"),
      ("box_box_edge_neg", "box", "box", "0 0 0", "0 0 -1.6", "0 45 0", "44 0 90", ".5 .5 .5", ".6 .4 .7"),
      ("box_box_gap", "box", "box", "0 0 0", "0 0 .2", "0 0 0", "0 -10 0", ".5 .5 .1", ".2 .2 .1"),
    ),
  )
  def test_contact_geometry(self, nworld, case):
    """Primitive contact pose gradients match native finite differences."""
    name, first, second, pos0, pos1, euler0, euler1, size0, size1 = case
    gap = 0.05 if name == "box_box_gap" else 0.0
    first_geom = f'<geom type="{first}" size="{size0}"/>'
    if first == "plane":
      first_geom = f'<geom type="plane" pos="{pos0}" euler="{euler0}" size="{size0}"/>'
    else:
      first_geom = f'<body pos="{pos0}" euler="{euler0}"><freejoint/>{first_geom}</body>'
    mjm, _, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solver="Newton" iterations="100" tolerance="1e-12"><flag nativeccd="disable"/></option>
        <default>
          <geom condim="1"/>
        </default>
        <worldbody>
          {first_geom}
          <body pos="{pos1}" euler="{euler1}">
            <freejoint/>
            <geom type="{second}" size="{size1}" mass="1" gap="{gap}"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
      nconmax=8,
      njmax=8,
      batch_sizes={"geom_size": nworld},
    )
    qpos = d.qpos.numpy()
    if nworld == 2:
      position = qpos[1].astype(float)
      mujoco.mj_integratePos(mjm, position, np.linspace(-0.3, 0.4, m.nv), 0.001)
      qpos[1] = position
    d.qpos.assign(qpos)
    d.contact.pos.fill_(wp.vec3(wp.inf))
    d.contact.frame.fill_(wp.mat33(wp.inf))
    d.contact.dist.fill_(wp.inf)
    mjw.forward(m, d)
    bc = forward_bwd._create_backward_context(m, d)
    count = int(d.nacon.numpy()[0])
    self.assertGreaterEqual(count, nworld)
    position_seed = np.array([0.3, -0.2, 0.1], np.float32)
    frame_seed = np.linspace(-0.2, 0.3, 9, dtype=np.float32).reshape(3, 3)
    positions = np.zeros(d.contact.pos.shape + (3,), np.float32)
    frames = np.zeros(d.contact.frame.shape + (3, 3), np.float32)
    distances = np.zeros(d.efc.pos.shape, np.float32)
    worlds = d.contact.worldid.numpy()[:count]
    addresses = d.contact.efc_address.numpy()[:count, 0]
    if gap:
      # Slot 0 lies in the gap. Replaying with just the margin shifts active slots 1 and 2.
      slots = d.contact.geomcollisionid.numpy()[:count]
      for world in range(nworld):
        np.testing.assert_array_equal(np.sort(slots[(worlds == world) & (addresses >= 0)]), [1, 2])
    else:
      self.assertTrue(np.all(addresses >= 0))
    for cid, world in enumerate(worlds):
      scale = (world + 1) * (1 + 0.1 * cid)
      positions[cid] = scale * position_seed
      frames[cid] = scale * frame_seed
      if addresses[cid] >= 0:
        distances[world, addresses[cid]] = 0.7 * scale
    bc.res_qpos.fill_(0.25)
    # Pose residuals must not write an unregistered model-parameter gradient.
    m.geom_size.requires_grad = True
    m.geom_size.grad.fill_(wp.vec3(0.25))
    adj_cdof = wp.zeros_like(d.cdof, requires_grad=False)
    adj_subtree_com = wp.zeros_like(d.subtree_com, requires_grad=False)
    collision_primitive_bwd.contact_qpos_vjp(
      m,
      d,
      wp.array(positions, dtype=wp.vec3),
      wp.array(frames, dtype=wp.mat33),
      wp.array(distances),
      adj_cdof,
      adj_subtree_com,
      bc.res_qpos,
    )
    actual = bc.res_qpos.numpy() - 0.25
    self._check_contact_qpos_fd(mjm, d, actual, qpos, worlds, addresses, positions, frames, distances, msg=name)
    if nworld == 2:
      self.assertFalse(np.allclose(*actual))
    np.testing.assert_array_equal(m.geom_size.grad.numpy(), 0.25)
    out = mjw.make_data(mjm, nworld=nworld, nconmax=8, njmax=8)
    with self.assertRaisesRegex(NotImplementedError, "geom_size"), wp.Tape():
      mjw.step(m, d, out)
    np.testing.assert_array_equal(m.geom_size.grad.numpy(), 0.25)

  def test_multi_pair_contact_geometry(self):
    """Models with multiple primitive pair types compile and match finite differences."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option solver="Newton" iterations="100" tolerance="1e-12"><flag nativeccd="disable"/></option>
        <default>
          <geom condim="1"/>
        </default>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body pos="-.6 0 .18">
            <freejoint/>
            <geom type="sphere" size=".2" mass="1"/>
          </body>
          <body pos=".05 0 .14" euler="8 -6 12">
            <freejoint/>
            <geom type="box" size=".16 .14 .15" mass="1"/>
          </body>
          <body pos=".7 0 .13" euler="75 10 15">
            <freejoint/>
            <geom type="capsule" size=".12 .22" mass="1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nconmax=16,
      njmax=32,
    )
    mjw.forward(m, d)
    count = int(d.nacon.numpy()[0])
    self.assertGreaterEqual(count, 3)
    bc = forward_bwd._create_backward_context(m, d)
    worlds = d.contact.worldid.numpy()[:count]
    addresses = d.contact.efc_address.numpy()[:count, 0]
    pos_seed = np.zeros(d.contact.pos.shape + (3,), np.float32)
    frame_seed = np.zeros(d.contact.frame.shape + (3, 3), np.float32)
    dist_seed = np.zeros(d.efc.pos.shape, np.float32)
    pos_seed[:count] = np.linspace(-0.2, 0.3, 3 * count, dtype=np.float32).reshape(count, 3)
    frame_seed[:count] = np.linspace(0.1, -0.25, 9 * count, dtype=np.float32).reshape(count, 3, 3)
    for cid in range(count):
      dist_seed[0, addresses[cid]] = 0.5 + 0.1 * cid
    collision_primitive_bwd.contact_qpos_vjp(
      m,
      d,
      wp.array(pos_seed, dtype=wp.vec3),
      wp.array(frame_seed, dtype=wp.mat33),
      wp.array(dist_seed),
      wp.zeros_like(d.cdof, requires_grad=False),
      wp.zeros_like(d.subtree_com, requires_grad=False),
      bc.res_qpos,
    )
    self._check_contact_qpos_fd(mjm, d, bc.res_qpos.numpy(), d.qpos.numpy(), worlds, addresses, pos_seed, frame_seed, dist_seed)

  @parameterized.parameters(
    ("capsule", "mesh", "capsule-mesh"),
    ("box", "box", "nativeccd disabled"),
  )
  def test_collision_support(self, first_type, second_type, message):
    """Rejects unsupported collision pairs before recording."""
    geoms = {
      "capsule": '<geom type="capsule" size=".1 .2"/>',
      "box": '<geom type="box" size=".1 .2 .3"/>',
      "mesh": '<geom type="mesh" mesh="tetrahedron"/>',
    }
    _, _, m, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <asset>
          <mesh name="tetrahedron" vertex="0 0 0 .2 0 0 0 .2 0 0 0 .2"/>
        </asset>
        <worldbody>
          {geoms[first_type]}
          <body pos="0 0 .3">
            <freejoint/>
            {geoms[second_type]}
          </body>
        </worldbody>
      </mujoco>
      """,
      nconmax=8,
      njmax=32,
    )
    reasons = collision_primitive_bwd.unsupported_collisions(m)
    self.assertRegex(", ".join(reasons), message)


if __name__ == "__main__":
  wp.init()
  absltest.main()
