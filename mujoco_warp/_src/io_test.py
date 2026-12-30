# Copyright 2025 The Newton Developers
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

"""Tests for io functions."""

import contextlib
import dataclasses
import tempfile
import warnings
from unittest import mock

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjwarp
from mujoco_warp import ConeType
from mujoco_warp import IntegratorType
from mujoco_warp import test_data
from mujoco_warp._src import io
from mujoco_warp._src import types
from mujoco_warp._src import util_pkg
from mujoco_warp._src import warp_util
from mujoco_warp._src.io import put_model


def _allocate_worlds(
  candidates: list[tuple[int, float]],
  nworld: int,
) -> list[int]:
  """Assign worlds contiguously by prm fraction (largest remainder method).

  Returns list of length nworld with candidate indices (not mesh IDs).
  """
  total_prm = sum(prm for _, prm in candidates)
  if total_prm <= 0:
    # uniform if all prm are zero
    total_prm = len(candidates)
    candidates = [(mid, 1.0) for mid, _ in candidates]
  # largest remainder method for exact allocation
  quotas = [(prm / total_prm) * nworld for _, prm in candidates]
  floors = [int(q) for q in quotas]
  remainders = [(quotas[i] - floors[i], i) for i in range(len(candidates))]
  allocated = sum(floors)
  # distribute remaining slots by largest fractional remainder
  remainders.sort(key=lambda x: -x[0])
  for j in range(nworld - allocated):
    floors[remainders[j][1]] += 1
  assignment = []
  for idx, count in enumerate(floors):
    assignment.extend([idx] * count)
  return assignment


def _populate_dependent_fields(m, spec, padded_model, dataid_table, nworld, geom_variants, body_variants):
  """Compile each unique variant and set per-world dependent fields.

  Updates: geom_size, geom_aabb, geom_rbound, geom_pos, body_mass,
  body_subtreemass, body_inertia, body_invweight0, body_ipos, body_iquat.

  Saves and restores spec state so the spec is not left mutated.
  """
  # Identify unique dataid rows (variant configurations)
  unique_rows = {}
  for w in range(nworld):
    key = tuple(dataid_table[w])
    if key not in unique_rows:
      unique_rows[key] = w  # first world with this config

  if len(unique_rows) <= 1:
    return  # nothing to do if all worlds are the same

  # Save spec state so we can restore after compilation (index-based to
  # handle unnamed geoms)
  spec_geoms = list(spec.geoms)
  saved_geom_state = {}
  for idx, g in enumerate(spec_geoms):
    saved_geom_state[idx] = (
      g.meshname,
      g.contype,
      g.conaffinity,
      g.mass,
    )

  # Build index map: geom_id (in padded_model) -> spec geom index
  geom_id_to_spec_idx = {}
  for idx, g in enumerate(spec_geoms):
    if g.name:
      gid = mujoco.mj_name2id(padded_model, mujoco.mjtObj.mjOBJ_GEOM, g.name)
      if gid >= 0:
        geom_id_to_spec_idx[gid] = idx

  # For unnamed geoms, match by body and order within body
  body_geom_order = {}  # body_name -> list of (geom_id, spec_idx)
  for idx, g in enumerate(spec_geoms):
    if not g.name and g.type == mujoco.mjtGeom.mjGEOM_MESH:
      # find parent body name via spec
      for b in spec.bodies:
        if any(bg is g for bg in b.geoms):
          if b.name not in body_geom_order:
            body_geom_order[b.name] = []
          body_geom_order[b.name].append(idx)
          break

  # Match unnamed geoms by position in body
  for body_name, spec_indices in body_geom_order.items():
    body_id = mujoco.mj_name2id(padded_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    unnamed_model_geoms = [
      gid
      for gid in range(padded_model.ngeom)
      if padded_model.geom_bodyid[gid] == body_id
      and padded_model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
      and mujoco.mj_id2name(padded_model, mujoco.mjtObj.mjOBJ_GEOM, gid) == ""
    ]
    for k, spec_idx in enumerate(spec_indices):
      if k < len(unnamed_model_geoms):
        geom_id_to_spec_idx[unnamed_model_geoms[k]] = spec_idx

  # Compile each unique variant to get reference field values
  compiled_variants = {}  # key -> compiled MjModel
  for key, first_world in unique_rows.items():
    # Apply this variant's mesh assignments to the spec
    for geom_id, candidates in geom_variants.items():
      mesh_id = dataid_table[first_world, geom_id]
      if mesh_id >= 0 and geom_id in geom_id_to_spec_idx:
        mesh_name = mujoco.mj_id2name(padded_model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
        geom = spec_geoms[geom_id_to_spec_idx[geom_id]]
        geom.meshname = mesh_name

    for body_name, variants in body_variants.items():
      body = next(b for b in spec.bodies if b.name == body_name)
      mesh_geoms = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]
      # get model geom ids for ALL mesh geoms in this body (named + unnamed)
      body_id = mujoco.mj_name2id(padded_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
      mesh_geom_ids = [
        gid
        for gid in range(padded_model.ngeom)
        if padded_model.geom_bodyid[gid] == body_id and padded_model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
      ]
      # find variant by matching dataid
      for var_meshes, _ in variants:
        if len(mesh_geom_ids) > 0 and len(var_meshes) > 0:
          if dataid_table[first_world, mesh_geom_ids[0]] == var_meshes[0]:
            for k, geom in enumerate(mesh_geoms):
              if k < len(var_meshes):
                mesh_name = mujoco.mj_id2name(padded_model, mujoco.mjtObj.mjOBJ_MESH, var_meshes[k])
                geom.meshname = mesh_name
                geom.contype = 1
                geom.conaffinity = 1
              else:
                geom.contype = 0
                geom.conaffinity = 0
                geom.mass = 0
            break

    compiled_variants[key] = spec.compile()

  # Restore spec state
  for idx, g in enumerate(spec_geoms):
    if idx in saved_geom_state:
      meshname, contype, conaffinity, mass = saved_geom_state[idx]
      g.meshname = meshname
      g.contype = contype
      g.conaffinity = conaffinity
      g.mass = mass

  # Now build per-world arrays from compiled variants
  ngeom = padded_model.ngeom
  nbody = padded_model.nbody

  geom_size = np.zeros((nworld, ngeom, 3), dtype=np.float32)
  geom_rbound = np.zeros((nworld, ngeom), dtype=np.float32)
  geom_aabb = np.zeros((nworld, ngeom, 2, 3), dtype=np.float32)
  geom_pos = np.zeros((nworld, ngeom, 3), dtype=np.float32)
  body_mass = np.zeros((nworld, nbody), dtype=np.float32)
  body_subtreemass = np.zeros((nworld, nbody), dtype=np.float32)
  body_inertia = np.zeros((nworld, nbody, 3), dtype=np.float32)
  body_invweight0 = np.zeros((nworld, nbody, 2), dtype=np.float32)
  body_ipos = np.zeros((nworld, nbody, 3), dtype=np.float32)
  body_iquat = np.zeros((nworld, nbody, 4), dtype=np.float32)

  for w in range(nworld):
    key = tuple(dataid_table[w])
    ref = compiled_variants[key]
    geom_size[w] = ref.geom_size
    geom_rbound[w] = ref.geom_rbound
    geom_aabb[w] = ref.geom_aabb.reshape(ngeom, 2, 3)
    geom_pos[w] = ref.geom_pos
    body_mass[w] = ref.body_mass
    body_subtreemass[w] = ref.body_subtreemass
    body_inertia[w] = ref.body_inertia
    body_invweight0[w] = ref.body_invweight0
    body_ipos[w] = ref.body_ipos
    body_iquat[w] = ref.body_iquat

  m.geom_size = wp.array(geom_size, dtype=wp.vec3)
  m.geom_rbound = wp.array(geom_rbound, dtype=float)
  m.geom_aabb = wp.array(geom_aabb, dtype=wp.vec3)
  m.geom_pos = wp.array(geom_pos, dtype=wp.vec3)
  m.body_mass = wp.array(body_mass, dtype=float)
  m.body_subtreemass = wp.array(body_subtreemass, dtype=float)
  m.body_inertia = wp.array(body_inertia, dtype=wp.vec3)
  m.body_invweight0 = wp.array(body_invweight0, dtype=wp.vec2)
  m.body_ipos = wp.array(body_ipos, dtype=wp.vec3)
  m.body_iquat = wp.array(body_iquat, dtype=wp.quat)


def per_world_mesh(spec: mujoco.MjSpec, nworld: int):
  """Per-world mesh randomization from custom/tuple annotations.

  Returns:
    Tuple of (Model, padded MjModel).
  """
  spec = spec.copy()
  model = spec.compile()

  # no-op if no tuples
  if model.ntuple == 0:
    return put_model(model), model

  body_names = {b.name for b in spec.bodies if b.name}

  # --- Pad bodies to max variant geom count ---
  padded = False
  for tuple_id in range(model.ntuple):
    tuple_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TUPLE, tuple_id)
    if tuple_name not in body_names:
      continue
    start = model.tuple_adr[tuple_id]
    size = model.tuple_size[tuple_id]

    # find max mesh geoms across all variants
    max_geoms = 0
    max_variant_meshes = []
    for i in range(size):
      if model.tuple_objtype[start + i] != mujoco.mjtObj.mjOBJ_TUPLE:
        continue
      var_tuple_id = model.tuple_objid[start + i]
      var_start = model.tuple_adr[var_tuple_id]
      var_size = model.tuple_size[var_tuple_id]
      var_meshes = []
      for j in range(var_size):
        if model.tuple_objtype[var_start + j] == mujoco.mjtObj.mjOBJ_MESH:
          var_meshes.append(model.tuple_objid[var_start + j])
      if len(var_meshes) > max_geoms:
        max_geoms = len(var_meshes)
        max_variant_meshes = var_meshes

    # count current mesh geoms in body
    body = next(b for b in spec.bodies if b.name == tuple_name)
    current_mesh_geoms = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]

    # pad if needed
    if max_geoms > len(current_mesh_geoms):
      for k in range(len(current_mesh_geoms), max_geoms):
        mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, max_variant_meshes[k])
        geom = body.add_geom()
        geom.type = mujoco.mjtGeom.mjGEOM_MESH
        geom.meshname = mesh_name
        geom.contype = 0
        geom.conaffinity = 0
      padded = True

  # rebuild model from padded spec
  if padded:
    model = spec.compile()

  m = put_model(model)

  geom_names = {g.name for g in spec.geoms}
  body_names = {b.name for b in spec.bodies if b.name}
  # resolve ambiguity: names matching both geom and body are treated as body-level only
  ambiguous = geom_names & body_names
  geom_names = geom_names - ambiguous
  ngeom = model.ngeom

  # Start from base dataid tiled for all worlds
  base_dataid = model.geom_dataid.copy()
  dataid_table = np.tile(base_dataid, (nworld, 1))  # (nworld, ngeom)

  # Track which geoms have been randomized so we can compile variants
  geom_variants = {}  # geom_id -> list of (mesh_id, prm)
  body_variants = {}  # body_name -> list of (variant_meshes, prm)

  # --- Geom-level tuples ---
  for tuple_id in range(model.ntuple):
    tuple_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TUPLE, tuple_id)
    if tuple_name not in geom_names:
      continue
    start = model.tuple_adr[tuple_id]
    size = model.tuple_size[tuple_id]
    # skip body-level tuples (those containing tuple-type elements)
    if any(model.tuple_objtype[start + i] == mujoco.mjtObj.mjOBJ_TUPLE for i in range(size)):
      continue

    candidates = []
    for i in range(size):
      if model.tuple_objtype[start + i] != mujoco.mjtObj.mjOBJ_MESH:
        continue
      mesh_id = model.tuple_objid[start + i]
      prm = model.tuple_objprm[start + i]
      candidates.append((mesh_id, prm))

    if not candidates:
      continue

    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, tuple_name)
    geom_variants[geom_id] = candidates
    assignment = _allocate_worlds(candidates, nworld)
    for w in range(nworld):
      dataid_table[w, geom_id] = candidates[assignment[w]][0]

  # --- Body-level tuples ---
  for tuple_id in range(model.ntuple):
    tuple_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TUPLE, tuple_id)
    if tuple_name not in body_names:
      continue
    start = model.tuple_adr[tuple_id]
    size = model.tuple_size[tuple_id]

    # collect variant info
    variants = []
    for i in range(size):
      if model.tuple_objtype[start + i] != mujoco.mjtObj.mjOBJ_TUPLE:
        continue
      var_tuple_id = model.tuple_objid[start + i]
      prm = model.tuple_objprm[start + i]

      # read variant tuple's mesh list
      var_start = model.tuple_adr[var_tuple_id]
      var_size = model.tuple_size[var_tuple_id]
      var_meshes = []
      for j in range(var_size):
        if model.tuple_objtype[var_start + j] == mujoco.mjtObj.mjOBJ_MESH:
          var_meshes.append(model.tuple_objid[var_start + j])
      variants.append((var_meshes, prm))

    if not variants:
      continue

    # find all mesh geoms in this body (including unnamed padded geoms)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tuple_name)
    mesh_geom_ids = [
      gid for gid in range(ngeom) if model.geom_bodyid[gid] == body_id and model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
    ]

    body_variants[tuple_name] = variants

    # allocate worlds
    prm_candidates = [(0, prm) for _, prm in variants]  # dummy mesh_id
    assignment = _allocate_worlds(prm_candidates, nworld)

    for w in range(nworld):
      variant_idx = assignment[w]
      var_meshes = variants[variant_idx][0]
      for k, geom_id in enumerate(mesh_geom_ids):
        if k < len(var_meshes):
          dataid_table[w, geom_id] = var_meshes[k]
        else:
          dataid_table[w, geom_id] = -1  # disable unused geom slot

  # no-op if no randomization found
  if not geom_variants and not body_variants:
    return m, model

  m.geom_dataid = wp.array(dataid_table, dtype=int)

  # Populate dependent per-world fields from variant compilations
  _populate_dependent_fields(m, spec, model, dataid_table, nworld, geom_variants, body_variants)

  return m, model


def _assert_eq(a, b, name):
  tol = 5e-4
  err_msg = f"mismatch: {name}"
  np.testing.assert_allclose(a, b, err_msg=err_msg, atol=tol, rtol=tol)


# NOTE: modify io_jax_test _IO_TEST_MODELS if changed here.
_IO_TEST_MODELS = (
  "pendula.xml",
  "collision_sdf/tactile.xml",
  "flex/floppy.xml",
  "actuation/tendon_force_limit.xml",
  "hfield/hfield.xml",
)


_MESH_RANDOMIZE_XML = """
<mujoco>
  <asset>
    <mesh name="cube_small" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
    <mesh name="cube_large" vertex="0 0 0  2 0 0  0 2 0  0 0 2"/>
    <mesh name="object_A_0" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
    <mesh name="object_A_1" vertex="1 0 0  2 0 0  1 1 0  1 0 1"/>
    <mesh name="object_A_2" vertex="0 1 0  1 1 0  0 2 0  0 1 1"/>
    <mesh name="object_B_0" vertex="0 0 0  3 0 0  0 3 0  0 0 3"/>
    <mesh name="object_B_1" vertex="3 0 0  6 0 0  3 3 0  3 0 3"/>
  </asset>
  <worldbody>
    <body pos="0 0 2">
      <freejoint/>
      <geom name="cube" type="mesh" mesh="cube_small"/>
    </body>
    <body name="object" pos="0 0 1">
      <freejoint/>
      <geom name="object_col_0" type="mesh" mesh="object_B_0"/>
      <geom name="object_col_1" type="mesh" mesh="object_B_1"/>
    </body>
  </worldbody>
  <custom>
    <tuple name="cube">
      <element objtype="mesh" objname="cube_small" prm="0.5"/>
      <element objtype="mesh" objname="cube_large" prm="0.5"/>
    </tuple>
    <tuple name="object_A">
      <element objtype="mesh" objname="object_A_0" prm="0"/>
      <element objtype="mesh" objname="object_A_1" prm="0"/>
      <element objtype="mesh" objname="object_A_2" prm="0"/>
    </tuple>
    <tuple name="object_B">
      <element objtype="mesh" objname="object_B_0" prm="0"/>
      <element objtype="mesh" objname="object_B_1" prm="0"/>
    </tuple>
    <tuple name="object">
      <element objtype="tuple" objname="object_A" prm="0.6"/>
      <element objtype="tuple" objname="object_B" prm="0.4"/>
    </tuple>
  </custom>
</mujoco>
"""


class IOTest(parameterized.TestCase):
  @parameterized.named_parameters(
    dict(
      testcase_name="control_timestamps",
      times=np.array([0.0, 0.1, 0.4]),
      expected_indices=[0, 1, 1, 1, 2, 2, 2],
    ),
    dict(
      testcase_name="interval_boundaries",
      times=np.array([0.0, 0.1, 0.4, 0.6]),
      expected_indices=[0, 1, 1, 1, 2, 2],
    ),
    dict(
      testcase_name="substep_interval",
      times=np.array([0.0, 0.04, 0.06, 0.2]),
      expected_indices=[0, 2],
    ),
    dict(
      testcase_name="floating_point_boundaries",
      times=np.array([0.0, 0.3, 0.6, 0.9]),
      expected_indices=[0, 0, 0, 1, 1, 1, 2, 2, 2],
    ),
  )
  def test_load_trajectory_npz_roundtrip(self, times, expected_indices):
    model = mujoco.MjModel.from_xml_string(
      """
      <mujoco>
        <option timestep="0.1"/>
        <worldbody><body><joint name="joint"/><geom size="0.1"/></body></worldbody>
        <actuator><motor joint="joint"/></actuator>
      </mujoco>
      """
    )
    data = mujoco.MjData(model)
    ctrl = np.array([[1.0], [2.0], [3.0]])

    with tempfile.TemporaryDirectory() as tmp_dir:
      trajectory_path = f"{tmp_dir}/trajectory.npz"
      np.savez(
        trajectory_path,
        ctrl=ctrl,
        times=times,
        qpos=np.array([[0.25]]),
        qvel=np.array([[0.5]]),
      )
      loaded_ctrl = io.load_trajectory(trajectory_path, model, data)

    np.testing.assert_array_equal(loaded_ctrl, ctrl[expected_indices])
    np.testing.assert_array_equal(data.qpos, [0.25])
    np.testing.assert_array_equal(data.qvel, [0.5])

  @parameterized.parameters((23, 24), (47, 48), (48, 48), (49, 64), (63, 64), (64, 80), (79, 80), (80, 96))
  def test_augmented_cholesky_padding(self, nv, expected):
    """16-byte rows up to H_ONE_TILE_MAX, the blocked Cholesky's augmented tiles past it."""
    _, _, m, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <worldbody>
          <replicate count="{nv}">
            <body>
              <joint/>
              <geom size="0.1"/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
      """
    )
    self.assertEqual(m.nv_pad, expected)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  def test_mesh_hull_blocks(self):
    """Tests put_model hull blocks and the fallback packing match the MuJoCo compiler."""
    mjm, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="tet" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
          <mesh name="ico" vertex="0 1 1.618  0 -1 1.618  0 1 -1.618  0 -1 -1.618
                                   1 1.618 0  -1 1.618 0  1 -1.618 0  -1 -1.618 0
                                   1.618 0 1  -1.618 0 1  1.618 0 -1  -1.618 0 -1"/>
          <mesh name="antiprism" vertex="0 0 1  .9165 0 .4  0 .9165 .4  -.9165 0 .4  0 -.9165 .4
                                         0 0 -1  .6481 .6481 -.4  -.6481 .6481 -.4  -.6481 -.6481 -.4  .6481 -.6481 -.4"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="tet"/>
          <geom type="mesh" mesh="ico" pos="3 0 0"/>
          <geom type="mesh" mesh="antiprism" pos="6 0 0"/>
        </worldbody>
      </mujoco>
      """
    )
    self.assertEqual(mjm.mesh_hullvertadr[0], -1)
    self.assertGreater(mjm.mesh_hullvertadr[2], 0)

    hullvertadr, hullblk, edge_vert, edge_id = io._mesh_hull_blocks(mjm)
    np.testing.assert_array_equal(hullvertadr, mjm.mesh_hullvertadr)
    np.testing.assert_array_equal(hullblk, mjm.mesh_hullblk)
    np.testing.assert_array_equal(edge_vert, mjm.mesh_hulledge_vert)
    np.testing.assert_array_equal(edge_id, mjm.mesh_hulledge_id)

    self.assertEqual(m.nmeshhullvert, mjm.nmeshhullvert)
    self.assertEqual(m.nmeshhullblk, mjm.nmeshhullblk)
    np.testing.assert_array_equal(m.mesh_hullvertadr.numpy(), mjm.mesh_hullvertadr)
    np.testing.assert_array_equal(m.mesh_hullblk.numpy(), mjm.mesh_hullblk)
    np.testing.assert_array_equal(m.mesh_hulledge_vert.numpy(), mjm.mesh_hulledge_vert)
    np.testing.assert_array_equal(m.mesh_hulledge_id.numpy(), mjm.mesh_hulledge_id)

  def test_mesh_extrema(self):
    """Tests put_model copies mesh_extrema from the MuJoCo compiler."""
    mjm, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="vis" vertex="0 0 0  1 0 0  0 1 0  0 0 1" face="0 2 1  0 1 3  1 2 3  0 3 2"/>
          <mesh name="tet" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
          <mesh name="ico" vertex="0 1 1.618  0 -1 1.618  0 1 -1.618  0 -1 -1.618
                                   1 1.618 0  -1 1.618 0  1 -1.618 0  -1 -1.618 0
                                   1.618 0 1  -1.618 0 1  1.618 0 -1  -1.618 0 -1"/>
          <mesh name="antiprism" vertex="0 0 1  .9165 0 .4  0 .9165 .4  -.9165 0 .4  0 -.9165 .4
                                         0 0 -1  .6481 .6481 -.4  -.6481 .6481 -.4  -.6481 -.6481 -.4  .6481 -.6481 -.4"/>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="vis" contype="0" conaffinity="0"/>
          <geom type="mesh" mesh="tet" pos="2 0 0"/>
          <geom type="mesh" mesh="ico" pos="5 0 0"/>
          <geom type="mesh" mesh="antiprism" pos="8 0 0"/>
        </worldbody>
      </mujoco>
      """
    )
    self.assertEqual(mjm.mesh_graphadr[0], -1)
    self.assertGreaterEqual(mjm.mesh_graphadr[2], 0)
    self.assertGreaterEqual(mjm.mesh_graphadr[3], 0)
    self.assertEqual(m.mesh_extrema.shape, (4, 27))
    extrema = m.mesh_extrema.numpy()
    np.testing.assert_array_equal(extrema, mjm.mesh_extrema)
    np.testing.assert_array_equal(extrema[0], np.zeros(27, dtype=np.int32))
    self.assertGreater(np.max(extrema[2]), 0)
    self.assertGreater(np.max(extrema[3]), 0)
    self.assertEqual(m.mesh_hullvert_p75, 12)
    self.assertEqual(m.mesh_hullvert_max, 12)

    _, _, m_empty, _ = test_data.fixture(xml="<mujoco/>")
    self.assertEqual(m_empty.mesh_extrema.shape, (0, 27))
    self.assertEqual(m_empty.mesh_hullvert_p75, 0)
    self.assertEqual(m_empty.mesh_hullvert_max, 0)

    # Skewed franka-like distribution: 5 x 16-vert octagonal prisms + 1 x 405-vert sphere hull.
    ang = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    prism = np.array([[np.cos(a), np.sin(a), z] for z in (-1.0, 1.0) for a in ang], dtype=np.float64)
    idx = np.arange(405, dtype=np.float64)
    y = 1.0 - 2.0 * (idx + 0.5) / 405.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = idx * (np.pi * (3.0 - np.sqrt(5.0)))
    sphere405 = np.stack([np.cos(theta) * r, y, np.sin(theta) * r], axis=1)
    spec = mujoco.MjSpec()
    for i in range(5):
      mesh = spec.add_mesh(name=f"p{i}", uservert=prism.ravel())
      spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, pos=[3.0 * i, 0.0, 0.0])
    big = spec.add_mesh(name="big", uservert=sphere405.ravel())
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=big.name, pos=[15.0, 0.0, 0.0])
    m_skew = put_model(spec.compile())
    self.assertEqual(m_skew.mesh_hullvert_p75, 16)
    self.assertEqual(m_skew.mesh_hullvert_max, 405)

  def test_M_tile_pattern(self):
    """Two 24-DOF chains: tile 1 holds DOFs of both, tile 2 only couples to the second chain."""
    links = "".join('<body><joint axis="0 1 0"/><geom size=".1"/>' for _ in range(24)) + "</body>" * 24
    mjm = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{links}{links}</worldbody></mujoco>")
    m = put_model(mjm)
    np.testing.assert_array_equal(m.M_tile_colmask.numpy()[:3, 0], [0b0, 0b1, 0b10])
    np.testing.assert_array_equal(m.M_tile_offdiag.numpy()[:3], [1, 1, 1])
    self.assertFalse(m.M_tile_full)  # tile 2 never couples to tile 0

  def test_default_njmax_nnz_includes_scalar_joint_limits(self):
    """Include slide and hinge limits in the sparse Jacobian capacity."""
    mjm = mujoco.MjModel.from_xml_string(
      """
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <body>
            <joint type="slide" limited="true" range="-1 1"/>
            <joint type="hinge" limited="true" range="-1 1"/>
            <geom size="0.1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    self.assertEqual(io._default_njmax_nnz(mjm, nconmax=0, njmax=2), 2)

  @parameterized.parameters("disable", "enable")
  def test_dense_jacobian_nv_above_60(self, sleep):
    """A dense Jacobian is rejected above 60 DOFs, with sleep as well."""
    mjm = mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <option jacobian="dense"><flag sleep="{sleep}"/></option>
        <worldbody>
          <replicate count="11" offset="2 0 0">
            <body pos="0 0 .08"><freejoint/><geom size=".1"/></body>
          </replicate>
        </worldbody>
      </mujoco>
    """)
    self.assertGreater(mjm.nv, 60)
    with self.assertRaises(ValueError):
      mjwarp.put_model(mjm)

  # TODO(team): remove with the nvmax argument
  def test_nvmax_deprecated(self):
    """Nvmax is accepted and ignored with a deprecation warning."""
    mjm = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body><freejoint/><geom size='.1'/></body></worldbody></mujoco>")
    with self.assertWarns(DeprecationWarning):
      mjwarp.make_data(mjm, nvmax=4)
    with self.assertWarns(DeprecationWarning):
      mjwarp.put_data(mjm, mujoco.MjData(mjm), nvmax=4)

  def test_max_efc_J_rownnz(self):
    """Bound constraint rows by the widest contact, equality, friction or limit row."""
    mjm = mujoco.MjModel.from_xml_string(
      """
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom size=".1"/>
            <replicate count="2" euler="0 0 180">
              <body pos=".2 0 0">
                <joint axis="0 1 0"/>
                <geom size=".05"/>
                <body pos=".2 0 0">
                  <joint axis="0 1 0"/>
                  <geom size=".05"/>
                </body>
              </body>
            </replicate>
          </body>
          <body pos="0 0 1">
            <joint axis="0 1 0"/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    # the arm tips can collide; the bound counts the dofs that move either, shared or not: 6 + 2 + 2
    self.assertEqual(mjwarp.put_model(mjm).max_efc_J_rownnz, 10)

    mjm = mujoco.MjModel.from_xml_string(
      """
      <mujoco>
        <worldbody>
          <replicate count="4" offset=".5 0 0">
            <body>
              <joint name="hinge" axis="0 1 0"/>
              <geom size=".1"/>
            </body>
          </replicate>
        </worldbody>
        <tendon>
          <fixed name="tendon0">
            <joint joint="hinge0" coef="1"/>
            <joint joint="hinge1" coef="1"/>
          </fixed>
          <fixed name="tendon1">
            <joint joint="hinge2" coef="1"/>
            <joint joint="hinge3" coef="1"/>
          </fixed>
        </tendon>
        <equality>
          <tendon tendon1="tendon0" tendon2="tendon1"/>
        </equality>
      </mujoco>
      """
    )
    # the tendon equality spans all four hinges, a contact only two
    self.assertEqual(mjwarp.put_model(mjm).max_efc_J_rownnz, 4)

  def test_default_njmax_nnz_includes_bilateral_limits(self):
    """Count both limit sides when the range is narrower than twice the margin."""
    mjm = mujoco.MjModel.from_xml_string(
      """
      <mujoco>
        <option jacobian="sparse"/>
        <worldbody>
          <body>
            <joint name="slide" type="slide" limited="true" range="-1 1" margin="1.5"/>
            <joint type="hinge" limited="true" range="-1 1"/>
            <geom size="0.1" contype="0" conaffinity="0"/>
          </body>
        </worldbody>
        <tendon>
          <fixed limited="true" range="-1 1" margin="1.5">
            <joint joint="slide" coef="1"/>
          </fixed>
        </tendon>
      </mujoco>
      """
    )

    self.assertEqual(io._default_njmax_nnz(mjm, nconmax=0, njmax=5), 5)

  def test_make_put_data(self):
    """Tests that make_data and put_data are producing the same shapes for all arrays."""
    mjm, _, _, d = test_data.fixture("pendula.xml")
    md = mjwarp.make_data(mjm)

    # same number of fields
    self.assertEqual(len(d.__dict__), len(md.__dict__))

    # test shapes for all arrays
    for attr, val in md.__dict__.items():
      if isinstance(val, wp.array):
        self.assertEqual(val.shape, getattr(d, attr).shape, f"{attr} shape mismatch")

  def test_put_data_builds_jtdaj_block_list(self):
    """put_data builds the sparse-Newton JTDAJ block list straight from the loaded efc.

    make_constraint builds efc.jtdaj_* while assembling constraints, but put_data does not run it;
    it must populate the list so a put_data state is directly solvable, matching make_constraint.
    """
    mjm, mjd, m, d = test_data.fixture(
      "constraints.xml",
      keyframe=2,
      overrides={
        "opt.jacobian": mujoco.mjtJacobian.mjJAC_SPARSE,
        "opt.solver": mujoco.mjtSolver.mjSOL_NEWTON,
      },
    )
    self.assertTrue(m.is_sparse)
    self.assertGreater(mjd.nefc, 0)

    nblock = int(d.efc.jtdaj_nblock.numpy()[0])
    adr = d.efc.jtdaj_adr.numpy()[0, :nblock].copy()
    nrow = d.efc.jtdaj_nrow.numpy()[0, :nblock].copy()

    # the blocks partition exactly the rows that are not DOF friction (those get no block)
    etype = mjd.efc_type[: mjd.nefc]
    eid = mjd.efc_id[: mjd.nefc]
    is_dof_friction = etype == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
    self.assertTrue(is_dof_friction.any())
    self.assertGreater(nblock, 0)
    covered = np.zeros(mjd.nefc, dtype=bool)
    for a, n in zip(adr.tolist(), nrow.tolist()):
      self.assertFalse(covered[a : a + n].any())
      covered[a : a + n] = True
    np.testing.assert_array_equal(covered, ~is_dof_friction)

    # each block is one constraint instance: a maximal run of rows sharing (efc_type, efc_id)
    for a, n in zip(adr.tolist(), nrow.tolist()):
      self.assertTrue((etype[a : a + n] == etype[a]).all())
      self.assertTrue((eid[a : a + n] == eid[a]).all())
      if a > 0:  # maximal: the preceding row belongs to a different instance
        self.assertTrue(etype[a - 1] != etype[a] or eid[a - 1] != eid[a])

  def test_put_data_dense_mujoco_jacobian_sparse_blocks(self):
    """MuJoCo's dense efc_J loads as sparse rows that share their JTDAJ block's support."""
    # MuJoCo is dense below 60 DOFs, MJWarp sparse above 32; the spinning box has DOF friction rows
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="5 5 .1"/>
          <body name="b0" pos="0 0 .049">
            <freejoint/>
            <geom type="box" size=".05 .05 .05"/>
          </body>
          <body name="b1" pos="0 0 .148">
            <freejoint/>
            <geom type="box" size=".05 .05 .05"/>
          </body>
          <body name="b2" pos="0 0 .247">
            <freejoint/>
            <geom type="box" size=".05 .05 .05"/>
          </body>
          <body name="b3" pos="0 0 .346">
            <freejoint/>
            <geom type="box" size=".05 .05 .05"/>
          </body>
          <body name="b4" pos="1 0 1">
            <freejoint/>
            <geom type="box" size=".05 .05 .05"/>
          </body>
          <body name="b5" pos="1.2 0 1">
            <joint type="free" frictionloss=".1"/>
            <geom type="box" size=".05 .05 .05"/>
          </body>
        </worldbody>
        <equality>
          <weld body1="b4" body2="b5"/>
        </equality>
        <keyframe>
          <key qvel="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 2 3"/>
        </keyframe>
      </mujoco>
      """,
      keyframe=0,
    )
    self.assertFalse(mujoco.mj_isSparse(mjm))
    self.assertTrue(m.is_sparse)
    self.assertIn(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF, mjd.efc_type[: mjd.nefc])

    rownnz, rowadr = d.efc.J_rownnz.numpy()[0], d.efc.J_rowadr.numpy()[0]
    colind, J = d.efc.J_colind.numpy()[0, 0], d.efc.J.numpy()[0, 0]
    for r in range(mjd.nefc):
      row = np.zeros(mjm.nv)
      row[colind[rowadr[r] : rowadr[r] + rownnz[r]]] = J[rowadr[r] : rowadr[r] + rownnz[r]]
      np.testing.assert_allclose(row, mjd.efc_J.reshape((mjd.nefc, mjm.nv))[r], atol=1e-6)
    nblock = d.efc.jtdaj_nblock.numpy()[0]
    for a, n in zip(d.efc.jtdaj_adr.numpy()[0, :nblock], d.efc.jtdaj_nrow.numpy()[0, :nblock]):
      for r in range(a + 1, a + n):
        np.testing.assert_array_equal(colind[rowadr[r] : rowadr[r] + rownnz[r]], colind[rowadr[a] : rowadr[a] + rownnz[a]])

    # solving the loaded state from a cold start reaches MuJoCo's solution
    d.qacc.fill_(wp.inf)
    d.qacc_warmstart.zero_()
    mjwarp.solve(m, d)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-4, atol=1e-4)

    with self.assertRaises(ValueError):
      mjwarp.put_data(mjm, mjd, njmax_nnz=1)

  def test_flex_edge_without_dofs(self):
    """Only the edge from the mocap body to the slider contributes a row."""
    _, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="anchor" mocap="true" pos=".1 0 0"/>
          <body name="tip" pos=".2 0 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size=".01" mass="2"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="f" dim="1" body="world anchor tip" element="0 1 1 2">
            <contact contype="0" conaffinity="0"/>
          </flex>
        </deformable>
        <equality>
          <flex flex="f"/>
        </equality>
      </mujoco>
      """,
    )
    self.assertEqual(mjd.ne, 1)
    d.ne.fill_(-1)
    mjwarp.forward(m, d)
    self.assertEqual(d.ne.numpy()[0], mjd.ne)
    np.testing.assert_array_equal(m.flexedge_efcadr.numpy(), [-1, 0])

  @parameterized.parameters("auto", "sparse")
  def test_put_data_flex_equality_blocks(self, jacobian):
    """Each edge row of a flex equality loads as its own JTDAJ block."""
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
      <mujoco>
        <option jacobian="{jacobian}"/>
        <worldbody>
          <flexcomp name="rope" type="grid" dim="1" count="14 1 1" spacing=".1 .1 .1" radius=".03" mass="1">
            <edge equality="true"/>
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <pin id="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=0.5,
    )
    self.assertEqual(mujoco.mj_isSparse(mjm), jacobian == "sparse")
    self.assertTrue(m.is_sparse)
    self.assertGreater(mjd.nefc, 1)

    nblock = d.efc.jtdaj_nblock.numpy()[0]
    np.testing.assert_array_equal(d.efc.jtdaj_adr.numpy()[0, :nblock], np.arange(mjd.nefc))
    np.testing.assert_array_equal(d.efc.jtdaj_nrow.numpy()[0, :nblock], 1)

    d.qacc.fill_(wp.inf)
    d.qacc_warmstart.zero_()
    mjwarp.solve(m, d)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, rtol=1e-4, atol=1e-4)

  @parameterized.parameters(types.Option, types.Model, types.Data, types.Constraint, types.RenderContext)
  def test_is_batched_metadata(self, dataclass_type):
    """Verify that all fields specified with 'nworld' or '*' are marked with _is_batched=True."""
    mjm, _, m, d = test_data.fixture("pendula.xml")
    if dataclass_type is types.RenderContext:
      obj = mjwarp.create_render_context(mjm, nworld=1)
    elif dataclass_type is types.Option:
      obj = m.opt
    elif dataclass_type is types.Model:
      obj = m
    elif dataclass_type is types.Data:
      obj = d
    elif dataclass_type is types.Constraint:
      obj = d.efc
    else:
      raise ValueError(f"Unsupported dataclass_type: {dataclass_type}")

    for f in dataclasses.fields(dataclass_type):
      if not warp_util.is_array_spec(f.type):
        continue
      spec_shape = getattr(f.type, "shape", ())
      if not (spec_shape and spec_shape[0] in ("*", "nworld")):
        continue
      arr = getattr(obj, f.name)
      if arr is None:
        continue
      self.assertTrue(
        getattr(arr, "_is_batched", False),
        msg=(
          f"{dataclass_type.__name__} field '{f.name}' has shape spec {spec_shape} "
          "but its instantiated array does not have _is_batched=True"
        ),
      )

  @parameterized.parameters(*_IO_TEST_MODELS)
  def test_put_data_sizes(self, xml):
    EXPECTED_SIZES = {
      "pendula.xml": (48, 64),
      "collision_sdf/tactile.xml": (64, 256),
      "flex/floppy.xml": (256, 512),
      "actuation/tendon_force_limit.xml": (48, 64),
      "actuation/tendon_force_limit.xml": (48, 64),
      "hfield/hfield.xml": (96, 384),
    }
    _, _, _, d = test_data.fixture(xml)
    nconmax_expected, njmax_expected = EXPECTED_SIZES[xml]
    self.assertEqual(d.naconmax, nconmax_expected)
    self.assertEqual(d.njmax, njmax_expected)

  def test_get_data_into_m(self):
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <worldbody>
          <body pos="0 0 0" >
            <geom type="box" pos="0 0 0" size=".5 .5 .5" />
            <joint type="hinge" />
          </body>
          <body pos="0 0 0.1">
            <geom type="sphere" size="0.5"/>
            <freejoint/>
          </body>
        </worldbody>
      </mujoco>
    """)

    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)

    mjd_ref = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd_ref)

    m = mjwarp.put_model(mjm)
    d = mjwarp.put_data(mjm, mjd)

    mjd.M.fill(-123)

    mjwarp.get_data_into(mjd, mjm, d)
    np.testing.assert_allclose(mjd.qLD, mjd_ref.qLD)
    np.testing.assert_allclose(mjd.M, mjd_ref.M)

  @parameterized.parameters(1, 2)
  def test_get_data_into_filters_sensor_contacts(self, nworld):
    """Tests that get_data_into exports only constraint contacts and preserves efc ordering."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
        <mujoco>
          <worldbody>
            <body>
              <freejoint/>
              <geom name="a" type="sphere" size=".1"/>
            </body>
            <body pos="0 0 .15">
              <freejoint/>
              <geom name="b" type="sphere" size=".1"/>
            </body>
            <body pos=".24 0 0">
              <freejoint/>
              <geom name="c" type="sphere" size=".1" margin=".02" gap=".05"/>
            </body>
            <body pos="0 0 1">
              <freejoint/>
              <geom name="d" type="sphere" size=".1"/>
            </body>
          </worldbody>
          <sensor>
            <distance geom1="a" geom2="b" cutoff="2"/>
            <distance geom1="a" geom2="d" cutoff="2"/>
          </sensor>
        </mujoco>
      """,
      nworld=nworld,
      nconmax=8,
      njmax=8,
    )

    mjds = [mjd]
    if nworld == 2:
      mjd1 = mujoco.MjData(mjm)
      qpos = d.qpos.numpy()
      qpos[1, 9] = 0.6
      d.qpos.assign(qpos)
      mjd1.qpos[:] = qpos[1]
      mujoco.mj_forward(mjm, mjd1)
      mjds.append(mjd1)

    d.nacon.fill_(-1)
    d.nefc.fill_(-1)
    d.sensordata.fill_(wp.inf)
    d.contact.dist.fill_(wp.inf)
    d.contact.worldid.fill_(-1)
    d.contact.type.fill_(-1)
    d.contact.efc_address.fill_(-1)
    d.efc.pos.fill_(wp.inf)

    mjwarp.forward(m, d)

    for world_id in range(nworld):
      result = mujoco.MjData(mjm)
      mjwarp.get_data_into(result, mjm, d, world_id=world_id)
      self.assertEqual(result.ncon, mjds[world_id].ncon)
      self.assertEqual(result.nefc, mjds[world_id].nefc)
      _assert_eq(result.sensordata, mjds[world_id].sensordata, f"sensordata_world_{world_id}")
      _assert_eq(
        result.contact.dist[: result.ncon],
        mjds[world_id].contact.dist[: mjds[world_id].ncon],
        f"contact_dist_world_{world_id}",
      )
      _assert_eq(
        result.contact.efc_address[: result.ncon],
        mjds[world_id].contact.efc_address[: mjds[world_id].ncon],
        f"efc_address_world_{world_id}",
      )
      _assert_eq(
        result.efc_pos[: result.nefc],
        mjds[world_id].efc_pos[: mjds[world_id].nefc],
        f"efc_pos_world_{world_id}",
      )

    if nworld == 2:
      self.assertNotEqual(mjds[0].ncon, mjds[1].ncon)
      self.assertFalse(np.allclose(d.sensordata.numpy()[0], d.sensordata.numpy()[1]))

  @parameterized.named_parameters(
    dict(testcase_name="nworld=1", nworld=1, world_id=0),
    dict(testcase_name="nworld=2_world_id=1", nworld=2, world_id=1),
  )
  def test_get_data_into(self, nworld, world_id):
    # keyframe=0: ncon=8, nefc=32
    mjm, mjd, _, d = test_data.fixture("humanoid/humanoid.xml", keyframe=0, nworld=nworld)

    # keyframe=2: ncon=0, nefc=0
    mujoco.mj_resetDataKeyframe(mjm, mjd, 2)
    d.time.fill_(0.12345)

    # check that mujoco._functions._realloc_con_efc allocates for contact and efc
    mjwarp.get_data_into(mjd, mjm, d, world_id=world_id)
    self.assertEqual(mjd.ncon, 8)
    self.assertEqual(mjd.nefc, 32)

    # compare fields
    self.assertEqual(d.solver_niter.numpy()[world_id], mjd.solver_niter[0])
    self.assertEqual(d.nacon.numpy()[0], mjd.ncon * nworld)
    self.assertEqual(d.ne.numpy()[world_id], mjd.ne)
    self.assertEqual(d.nf.numpy()[world_id], mjd.nf)
    self.assertEqual(d.nl.numpy()[world_id], mjd.nl)
    self.assertEqual(d.nisland.numpy()[world_id], mjd.nisland)
    _assert_eq(d.time.numpy()[world_id], mjd.time, "time")

    for field in [
      "energy",
      "qpos",
      "qvel",
      "act",
      "qacc_warmstart",
      "ctrl",
      "qfrc_applied",
      "xfrc_applied",
      "eq_active",
      "mocap_pos",
      "mocap_quat",
      "qacc",
      "act_dot",
      "xpos",
      "xquat",
      "xipos",
      "xiquat",
      "xanchor",
      "xaxis",
      "geom_xpos",
      "geom_xquat",
      "site_xpos",
      "site_xquat",
      "cam_xpos",
      "cam_xmat",
      "light_xpos",
      "light_xdir",
      "subtree_com",
      "cdof",
      "cinert",
      "flexvert_xpos",
      "flexedge_length",
      "flexedge_velocity",
      "actuator_length",
      "crb",
      # TODO(team): qLDiagInv sparse factorization
      "ten_velocity",
      "actuator_velocity",
      "cvel",
      "cdof_dot",
      "qfrc_bias",
      "qfrc_spring",
      "qfrc_damper",
      "qfrc_gravcomp",
      "qfrc_fluid",
      "qfrc_passive",
      "subtree_linvel",
      "subtree_angmom",
      "actuator_force",
      "qfrc_actuator",
      "qfrc_smooth",
      "qacc_smooth",
      "qfrc_constraint",
      "qfrc_inverse",
      # TODO(team): qM
      # TODO(team): qLD
      "cacc",
      "cfrc_int",
      "cfrc_ext",
      "ten_length",
      "ten_J",
      "ten_wrapadr",
      "ten_wrapnum",
      "wrap_obj",
      "wrap_xpos",
      "sensordata",
    ]:
      _assert_eq(
        getattr(d, field).numpy()[world_id].reshape(-1),
        getattr(mjd, field).reshape(-1),
        field,
      )
    _assert_eq(mjd.xmat.reshape((-1, 3, 3)), test_data.quat_to_mat(d.xquat.numpy()[world_id]), "xmat")
    _assert_eq(mjd.ximat.reshape((-1, 3, 3)), test_data.quat_to_mat(d.xiquat.numpy()[world_id]), "ximat")
    _assert_eq(mjd.geom_xmat.reshape((-1, 3, 3)), test_data.quat_to_mat(d.geom_xquat.numpy()[world_id]), "geom_xmat")
    _assert_eq(mjd.site_xmat.reshape((-1, 3, 3)), test_data.quat_to_mat(d.site_xquat.numpy()[world_id]), "site_xmat")

    # actuator_moment
    actuator_moment_dense = np.zeros((mjm.nu, mjm.nv))
    mujoco.mju_sparse2dense(actuator_moment_dense, mjd.actuator_moment, mjd.moment_rownnz, mjd.moment_rowadr, mjd.moment_colind)
    wp_actuator_moment = np.zeros((mjm.nu, mjm.nv))
    mujoco.mju_sparse2dense(
      wp_actuator_moment,
      d.actuator_moment.numpy()[world_id],
      d.moment_rownnz.numpy()[world_id],
      d.moment_rowadr.numpy()[world_id],
      d.moment_colind.numpy()[world_id],
    )
    _assert_eq(
      wp_actuator_moment.reshape(-1),
      actuator_moment_dense.reshape(-1),
      "actuator_moment",
    )

    # contact
    ncon = int(d.nacon.numpy()[0] / nworld)
    contact_fields = [
      "dist",
      "pos",
      "frame",
      "includemargin",
      "friction",
      "solref",
      "solreffriction",
      "solimp",
      "adhesion",
      "dim",
      "geom",
      # TODO(team): efc_address
    ]
    contact_fields.append("surfacevel")
    for field in contact_fields:
      _assert_eq(
        getattr(d.contact, field).numpy()[world_id * ncon : world_id * ncon + ncon].reshape(-1),
        getattr(mjd.contact, field).reshape(-1),
        field,
      )

    # efc
    nefc = d.nefc.numpy()[world_id]
    for field in [
      "type",
      "id",
      "pos",
      "margin",
      "D",
      "vel",
      "aref",
      "frictionloss",
      "state",
      "force",
    ]:
      _assert_eq(
        getattr(d.efc, field).numpy()[world_id, :nefc].reshape(-1),
        getattr(mjd, "efc_" + field).reshape(-1),
        field,
      )

  def test_get_data_into_realloc_island(self):
    """Verifies initial copy, arena reallocation after reset, and dynamic expansion of islands."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable"/>
        </option>
        <size memory="100M"/>
        <worldbody>
          <body name="b1">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
          <body name="b2" pos="1 0 0">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
          <body name="b3" pos="10 0 0">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
          <body name="b4" pos="11 0 0">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <equality>
          <weld name="w1" body1="b1" body2="b2"/>
          <weld name="w2" body1="b3" body2="b4" active="false"/>
        </equality>
      </mujoco>
    """,
      nworld=1,
    )
    mjwarp.forward(m, d)
    expected_nisland = int(d.nisland.numpy()[0])
    expected_nidof = int(d.nidof.numpy()[0])
    self.assertEqual(expected_nisland, 1)
    self.assertGreater(expected_nidof, 0)

    mjwarp.get_data_into(mjd, mjm, d, world_id=0)
    self.assertEqual(mjd.nisland, expected_nisland)
    self.assertEqual(mjd.nidof, expected_nidof)
    self.assertEqual(mjd.island_idofadr.shape[0], expected_nisland)
    self.assertEqual(mjd.ifrc_smooth.shape[0], expected_nidof)

    np.testing.assert_array_equal(mjd.tree_island, d.tree_island.numpy()[0])
    np.testing.assert_array_equal(mjd.dof_island, d.dof_island.numpy()[0])
    np.testing.assert_array_equal(mjd.island_idofadr[:expected_nisland], d.island_idofadr.numpy()[0, :expected_nisland])
    np.testing.assert_array_equal(mjd.island_dofadr[:expected_nisland], d.island_dofadr.numpy()[0, :expected_nisland])
    np.testing.assert_array_equal(mjd.island_nv[:expected_nisland], d.island_nv.numpy()[0, :expected_nisland])
    np.testing.assert_array_equal(mjd.island_nefc[:expected_nisland], d.island_nefc.numpy()[0, :expected_nisland])
    np.testing.assert_array_equal(mjd.island_ne[:expected_nisland], d.island_ne.numpy()[0, :expected_nisland])
    np.testing.assert_array_equal(mjd.island_nf[:expected_nisland], d.island_nf.numpy()[0, :expected_nisland])
    np.testing.assert_array_equal(mjd.island_iefcadr[:expected_nisland], d.island_iefcadr.numpy()[0, :expected_nisland])
    np.testing.assert_array_equal(mjd.map_dof2idof[: mjm.nv], d.map_dof2idof.numpy()[0, : mjm.nv])
    np.testing.assert_array_equal(mjd.map_idof2dof[: mjm.nv], d.map_idof2dof.numpy()[0, : mjm.nv])
    nefc = int(d.nefc.numpy()[0])
    np.testing.assert_array_equal(mjd.map_efc2iefc[:nefc], d.map_efc2iefc.numpy()[0, :nefc])
    np.testing.assert_array_equal(mjd.map_iefc2efc[:nefc], d.map_iefc2efc.numpy()[0, :nefc])
    np.testing.assert_array_equal(mjd.efc_island[:nefc], d.efc.island.numpy()[0, :nefc])

    mujoco.mj_resetData(mjm, mjd)
    self.assertEqual(mjd.nisland, 0)
    mjwarp.get_data_into(mjd, mjm, d, world_id=0)
    self.assertEqual(mjd.nisland, expected_nisland)
    self.assertEqual(mjd.nidof, expected_nidof)
    self.assertEqual(mjd.island_idofadr.shape[0], expected_nisland)
    d.eq_active.fill_(True)
    mjwarp.forward(m, d)
    expected_nisland2 = int(d.nisland.numpy()[0])
    expected_nidof2 = int(d.nidof.numpy()[0])
    self.assertEqual(expected_nisland2, 2)
    self.assertGreater(expected_nidof2, expected_nidof)

    mjwarp.get_data_into(mjd, mjm, d, world_id=0)
    self.assertEqual(mjd.nisland, expected_nisland2)
    self.assertEqual(mjd.nidof, expected_nidof2)
    self.assertEqual(mjd.island_idofadr.shape[0], expected_nisland2)
    self.assertEqual(mjd.ifrc_smooth.shape[0], expected_nidof2)

  def test_get_data_into_islands_disabled(self):
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag island="disable"/>
        </option>
        <worldbody>
          <body name="b">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
    """,
      nworld=1,
    )
    mjwarp.forward(m, d)
    mjwarp.get_data_into(mjd, mjm, d)
    self.assertEqual(mjd.nisland, 0)
    self.assertEqual(mjd.nidof, 0)

  # get_data_into only branches on cone (pyramidal vs elliptic) and discrete integrator.
  @parameterized.parameters(
    *((xml, ConeType.PYRAMIDAL, IntegratorType.EULER) for xml in _IO_TEST_MODELS),
    ("pendula.xml", ConeType.ELLIPTIC, IntegratorType.DISCRETE),
    ("hfield/hfield.xml", ConeType.ELLIPTIC, IntegratorType.EULER),
  )
  def test_get_data_into_io_test_models(self, xml, cone, integrator):
    """Tests get_data_into for field coverage across diverse model types."""
    overrides = {"opt.cone": cone, "opt.integrator": integrator}
    if xml == "flex/floppy.xml":
      overrides["opt.disableflags"] = mujoco.mjtDisableBit.mjDSBL_CONTACT
    mjm, _, m, d = test_data.fixture(xml, nworld=2, overrides=overrides)
    mjwarp.step(m, d)

    for world_id in range(2):
      # Create reference MjData from warp data (resizes contact/efc fields internally)
      mjd = mujoco.MjData(mjm)
      mjwarp.get_data_into(mjd, mjm, d, world_id=world_id)

      # Compare key fields, including flex/tendon data not covered by humanoid.xml
      for field in [
        "qpos",
        "qvel",
        "qacc",
        "ctrl",
        "act",
        "flexvert_xpos",
        "flexedge_length",
        "flexedge_velocity",
        "ten_length",
        "ten_velocity",
        "actuator_length",
        "actuator_velocity",
        "actuator_force",
        "xpos",
        "xquat",
        "geom_xpos",
        "tree_island",
      ]:
        if field == "tree_island" and d.nisland.numpy()[0] == 0:
          continue
        if getattr(mjd, field).size > 0:
          _assert_eq(
            getattr(mjd, field).reshape(-1),
            getattr(d, field).numpy()[world_id].reshape(-1),
            f"{field} (model: {xml}, world: {world_id})",
          )

      # flexedge_J
      if xml == "flex/floppy.xml":
        _assert_eq(
          mjd.flexedge_J.reshape(-1),
          d.flexedge_J.numpy()[world_id].reshape(-1),
          f"flexedge_J (world: {world_id})",
        )

  def test_ellipsoid_fluid_model(self):
    mjm = mujoco.MjModel.from_xml_string(
      """
    <mujoco>
      <option density="1.1" viscosity="0.05"/>
      <worldbody>
        <body>
          <geom type="sphere" size=".15" fluidshape="ellipsoid"/>
          <freejoint/>
        </body>
      </worldbody>
    </mujoco>
    """
    )

    m = mjwarp.put_model(mjm)

    np.testing.assert_allclose(m.geom_fluid.numpy()[0], mjm.geom_fluid)
    self.assertTrue(m.has_fluid)

    body_has = m.body_fluid_ellipsoid.numpy()
    self.assertTrue(body_has[mjm.geom_bodyid[0]])
    self.assertFalse(body_has[0])

    is_free = m.body_is_free.numpy()
    self.assertTrue(is_free[mjm.geom_bodyid[0]])
    self.assertFalse(is_free[0])

  def test_jacobian_auto(self):
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <option jacobian="auto"/>
        <worldbody>
          <replicate count="11">
          <body>
            <geom type="sphere" size=".1"/>
            <freejoint/>
            </body>
          </replicate>
        </worldbody>
      </mujoco>
    """)
    mjwarp.put_model(mjm)

  def test_put_data_qLD(self):
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <body>
          <geom type="sphere" size="1"/>
          <joint type="hinge"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    mjd = mujoco.MjData(mjm)
    d = mjwarp.put_data(mjm, mjd)
    self.assertTrue((d.qLD.numpy() == 0.0).all())

    mujoco.mj_forward(mjm, mjd)
    mjd.M[:] = 0.0
    d = mjwarp.put_data(mjm, mjd)
    self.assertTrue((d.qLD.numpy() == 0.0).all())

    mujoco.mj_forward(mjm, mjd)
    # For block-dense models d.qLD is the packed Cholesky factor recomputed from M, so
    # zero the mass matrix as well as qLD to drive the factor to zero on both paths.
    mjd.qLD[:] = 0.0
    mjd.M[:] = 0.0
    d = mjwarp.put_data(mjm, mjd)
    self.assertTrue((d.qLD.numpy() == 0.0).all())

  def test_static_geom_collision_with_put_data(self):
    """Test that static geoms (ground plane) work correctly with put_data."""
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <option timestep="0.02"/>
        <worldbody>
          <geom name="ground" type="plane" pos="0 0 0" size="0 0 1"/>
          <body name="box" pos="0 0 0.6">
            <freejoint/>
            <geom name="box" type="box" size="0.5 0.5 0.5"/>
          </body>
        </worldbody>
      </mujoco>
    """)
    mjd = mujoco.MjData(mjm)

    m = mjwarp.put_model(mjm)
    d = mjwarp.put_data(mjm, mjd, nconmax=16, njmax=16)

    with wp.ScopedCapture() as capture:
      mjwarp.step(m, d)

    # let the box fall and settle on the ground
    for _ in range(30):
      wp.capture_launch(capture.graph)

    # check that box is above ground
    # box center should be at z ≈ 0.5 when resting on ground
    box_z = d.xpos.numpy()[0, 1, 2]  # world 0, body 1 (box), z coordinate
    self.assertGreater(box_z, 0.4, msg=f"Box fell through ground plane (z={box_z}, should be > 0.4)")

  def test_make_data_nccdmax_exceeds_nconmax(self):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    with self.assertRaises(ValueError, msg="nccdmax.*nconmax"):
      mjwarp.make_data(mjm, nconmax=16, nccdmax=17)

  def test_make_data_naccdmax_exceeds_naconmax(self):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    with self.assertRaises(ValueError, msg="naccdmax.*naconmax"):
      mjwarp.make_data(mjm, nconmax=16, naconmax=16, naccdmax=17)

  def test_make_data_naccdmax_default(self):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    data = mjwarp.make_data(mjm, naconmax=5, njmax=3, naccdmax=None)
    self.assertEqual(data.naccdmax, 5, "naccdmax=None should default to naconmax")

  def test_put_data_naccdmax_default(self):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    mjd = mujoco.MjData(mjm)
    data = mjwarp.put_data(mjm, mjd, naconmax=5, njmax=3, naccdmax=None)
    self.assertEqual(data.naccdmax, 5, "naccdmax=None should default to naconmax")

  def test_make_data_naccdmax_from_nccdmax(self):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    data = mjwarp.make_data(mjm, nconmax=5, nccdmax=3)
    self.assertEqual(data.naccdmax, 3, "naccdmax from nccdmax")

  def test_put_data_naccdmax_from_nccdmax(self):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    mjd = mujoco.MjData(mjm)
    data = mjwarp.put_data(mjm, mjd, nconmax=5, nccdmax=3)
    self.assertEqual(data.naccdmax, 3, "naccdmax from nccdmax")

  def test_make_data_naccdmax_from_nccdmax_nworld(self):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    data = mjwarp.make_data(mjm, nworld=3, nconmax=7, nccdmax=5)
    self.assertEqual(data.naccdmax, 15, "naccdmax from nccdmax and nworld")

  def test_put_data_nccdmax_exceeds_nconmax(self):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    mjd = mujoco.MjData(mjm)
    with self.assertRaises(ValueError, msg="nccdmax.*nconmax"):
      mjwarp.put_data(mjm, mjd, nconmax=16, nccdmax=17)

  def test_put_data_naccdmax_exceeds_naconmax(self):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    mjd = mujoco.MjData(mjm)
    with self.assertRaises(ValueError, msg="naccdmax.*naconmax"):
      mjwarp.put_data(mjm, mjd, nconmax=16, naconmax=16, naccdmax=17)

  @parameterized.parameters(1, 2)
  def test_put_data_island(self, nworld):
    """Test that all island fields are correctly initialized from MjData by put_data."""
    mjm, mjd, _, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="a1">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
          <body name="a2" pos="1 0 0">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
          <body name="b1" pos="5 0 0">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
          <body name="b2" pos="6 0 0">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
          <body name="c_unconstrained" pos="10 0 0">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <equality>
          <weld body1="a1" body2="a2"/>
          <weld body1="b1" body2="b2"/>
        </equality>
      </mujoco>
      """,
      nworld=nworld,
    )

    self.assertGreater(mjd.nisland, 0)
    self.assertGreater(mjd.nidof, 0)
    self.assertGreater(mjd.nefc, 0)

    nisland = mjd.nisland
    nidof = mjd.nidof
    nefc = mjd.nefc

    fields = [
      ("tree_island", mjm.ntree),
      ("dof_island", mjm.nv),
      ("island_dofadr", nisland),
      ("island_idofadr", nisland),
      ("island_nv", nisland),
      ("island_nefc", nisland),
      ("island_ne", nisland),
      ("island_nf", nisland),
      ("island_iefcadr", nisland),
      ("map_dof2idof", mjm.nv),
      ("map_idof2dof", mjm.nv),
      ("map_efc2iefc", nefc),
      ("map_iefc2efc", nefc),
    ]

    for w in range(nworld):
      # Test warp helper island ID arrays
      dof_islandid = d.dof_islandid.numpy()[w]
      np.testing.assert_array_equal(dof_islandid[:nidof], mjd.dof_island[mjd.map_idof2dof[:nidof]])
      np.testing.assert_array_equal(dof_islandid[nidof:], np.full(mjm.nv - nidof, -1))
      np.testing.assert_array_equal(d.efc_islandid.numpy()[w, :nefc], mjd.efc_island[mjd.map_iefc2efc[:nefc]])

      # Test roundtrip with get_data_into
      result = mujoco.MjData(mjm)
      mujoco.mj_forward(mjm, result)
      mjwarp.get_data_into(result, mjm, d, world_id=w)

      for obj in (d, result):
        get_val = lambda name: getattr(obj, name).numpy()[w] if obj is d else getattr(obj, name)
        self.assertEqual(get_val("nisland"), nisland)
        self.assertEqual(get_val("nidof"), nidof)
        for name, sz in fields:
          np.testing.assert_array_equal(get_val(name)[:sz], getattr(mjd, name)[:sz])
        np.testing.assert_array_equal(
          obj.efc.island.numpy()[w, :nefc] if obj is d else obj.efc_island[:nefc],
          mjd.efc_island[:nefc],
        )

  @parameterized.parameters(1, 2)
  def test_put_data_island_unconstrained(self, nworld):
    """Test put_data island initialization for unconstrained model (nisland=0)."""
    mjm, mjd, _, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body name="free_body">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    self.assertEqual(mjd.nisland, 0)
    self.assertEqual(mjd.nefc, 0)

    for w in range(nworld):
      self.assertEqual(d.nisland.numpy()[w], 0)
      self.assertEqual(d.nidof.numpy()[w], 0)
      np.testing.assert_array_equal(d.tree_island.numpy()[w], np.full(mjm.ntree, -1))
      np.testing.assert_array_equal(d.dof_island.numpy()[w], np.full(mjm.nv, -1))
      np.testing.assert_array_equal(d.dof_islandid.numpy()[w], np.full(mjm.nv, -1))
      np.testing.assert_array_equal(d.efc_islandid.numpy()[w], np.full(d.njmax, -1))

  @parameterized.parameters(1, 2)
  def test_put_data_island_sleep(self, nworld):
    """Test put_data with sleeping islands and verify they remain asleep after a Warp step."""
    mjm, mjd, _, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option sleep_tolerance="0.01" gravity="0 0 0">
          <flag sleep="enable" island="enable"/>
        </option>
        <worldbody>
          <body name="a1">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
          <body name="a2" pos="1 0 0">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
          <body name="b1" pos="5 0 0">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
          <body name="b2" pos="6 0 0">
            <joint type="free"/>
            <geom size=".1"/>
          </body>
          <body name="c1" pos="10 0 0">
            <joint name="j_c1" type="free"/>
            <geom size=".1"/>
          </body>
          <body name="c2" pos="11 0 0">
            <joint name="j_c2" type="free"/>
            <geom size=".1"/>
          </body>
        </worldbody>
        <equality>
          <weld body1="a1" body2="a2"/>
          <weld body1="b1" body2="b2"/>
          <weld body1="c1" body2="c2"/>
        </equality>
      </mujoco>
      """
    )

    # Set velocity for island 2 so it stays awake while islands 0 and 1 go to sleep
    mjd.qvel[24] = 1.0
    mjd.qvel[30] = 1.0

    for _ in range(mujoco.mjMINAWAKE + 1):
      mujoco.mj_step(mjm, mjd)

    self.assertEqual(mjd.nisland, 1)
    self.assertTrue(np.all(mjd.tree_asleep[:4] >= 0))
    self.assertTrue(np.all(mjd.tree_asleep[4:] < 0))
    self.assertTrue(np.all(mjd.tree_awake[:4] == 0))
    self.assertTrue(np.all(mjd.tree_awake[4:] == 1))
    self.assertEqual(mjd.body_awake[0], types.SleepState.STATIC)
    self.assertTrue(np.all(mjd.body_awake[1:5] == types.SleepState.ASLEEP))
    self.assertTrue(np.all(mjd.body_awake[5:7] == types.SleepState.AWAKE))

    m = mjwarp.put_model(mjm)
    d = io.put_data(mjm, mjd, nworld=nworld)

    nisland = mjd.nisland
    nidof = mjd.nidof
    nefc = mjd.nefc

    fields = [
      ("tree_island", mjm.ntree),
      ("dof_island", mjm.nv),
      ("island_dofadr", nisland),
      ("island_idofadr", nisland),
      ("island_nv", nisland),
      ("island_nefc", nisland),
      ("island_ne", nisland),
      ("island_nf", nisland),
      ("island_iefcadr", nisland),
      ("map_dof2idof", mjm.nv),
      ("map_idof2dof", mjm.nv),
      ("map_efc2iefc", nefc),
      ("map_iefc2efc", nefc),
    ]

    for w in range(nworld):
      # Test roundtrip with get_data_into
      result = mujoco.MjData(mjm)
      io.get_data_into(result, mjm, d, world_id=w)

      for obj in (d, result):
        get_val = lambda name: getattr(obj, name).numpy()[w] if obj is d else getattr(obj, name)
        self.assertEqual(get_val("nisland"), nisland)
        self.assertEqual(get_val("nidof"), nidof)
        for name, sz in fields:
          np.testing.assert_array_equal(get_val(name)[:sz], getattr(mjd, name)[:sz])
        np.testing.assert_array_equal(
          obj.efc.island.numpy()[w, :nefc] if obj is d else obj.efc_island[:nefc],
          mjd.efc_island[:nefc],
        )
        np.testing.assert_array_equal(get_val("tree_asleep"), mjd.tree_asleep)
        np.testing.assert_array_equal(get_val("body_awake"), mjd.body_awake)

      np.testing.assert_array_equal(d.dof_islandid.numpy()[w, :nidof], mjd.dof_island[mjd.map_idof2dof[:nidof]])
      np.testing.assert_array_equal(d.efc_islandid.numpy()[w, :nefc], mjd.efc_island[mjd.map_iefc2efc[:nefc]])
      np.testing.assert_array_equal(d.tree_awake.numpy()[w], (mjd.tree_asleep < 0).astype(int))

    mjwarp.step(m, d)

    # Verify that sleeping islands remain asleep and the awake island remains awake after stepping.
    for w in range(nworld):
      np.testing.assert_array_equal(d.tree_asleep.numpy()[w][:4], mjd.tree_asleep[:4])
      self.assertTrue(np.all(d.tree_asleep.numpy()[w][4:] < 0))
      np.testing.assert_array_equal(d.tree_awake.numpy()[w], [0, 0, 0, 0, 1, 1])
      self.assertEqual(d.ntree_awake.numpy()[w], 2)
      self.assertEqual(d.body_awake.numpy()[w, 0], types.SleepState.STATIC)
      self.assertTrue(np.all(d.body_awake.numpy()[w, 1:5] == types.SleepState.ASLEEP))
      self.assertTrue(np.all(d.body_awake.numpy()[w, 5:7] == types.SleepState.AWAKE))
      self.assertEqual(d.nbody_awake.numpy()[w], 3)
      self.assertEqual(d.nv_awake.numpy()[w], 12)
      np.testing.assert_array_equal(d.qvel.numpy()[w, :24], np.zeros(24))
      np.testing.assert_array_equal(d.qacc.numpy()[w, :24], np.zeros(24))
      self.assertTrue(np.any(d.qvel.numpy()[w, 24:] != 0.0))

  def test_noslip_solver(self):
    with self.assertRaises(NotImplementedError):
      test_data.fixture(
        xml="""
        <mujoco>
          <option noslip_iterations="1" integrator="discrete"/>
        </mujoco>
        """
      )

  def test_spool_idler_chain(self):
    """A spool followed by an idler is a chain that starts at the drum."""
    _, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint axis="0 1 0"/>
            <geom name="drum" type="cylinder" size=".04 .03" zaxis="0 1 0"/>
            <site name="anchor" pos="0 0 .04"/>
          </body>
          <geom name="idler" type="cylinder" size=".02 .02" pos=".15 0 .08" zaxis="0 1 0"/>
          <site name="side" pos=".15 0 .11"/>
          <site name="load" pos=".3 0 -.1"/>
        </worldbody>
        <tendon>
          <spatial>
            <site site="anchor"/>
            <geom geom="drum" turns="2"/>
            <geom geom="idler" sidesite="side"/>
            <site site="load"/>
          </spatial>
        </tendon>
      </mujoco>
      """
    )
    # the drum is the first geom of the chain
    np.testing.assert_array_equal(m.wrap_chain_adr.numpy(), [0])
    self.assertEqual(m.max_wrap_chain, 2)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.1.1"),
    "Requires MuJoCo >= 4.1.1",
  )
  def test_primalnoslip_enableflag(self):
    self.assertEqual(types.EnableBit.PRIMALNOSLIP, mujoco.mjtEnableBit.mjENBL_PRIMALNOSLIP)
    _, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="1" integrator="discrete">
          <flag primalnoslip="enable"/>
        </option>
      </mujoco>
      """
    )
    self.assertTrue(m.opt.enableflags & types.EnableBit.PRIMALNOSLIP)
    self.assertEqual(m.opt.noslip_iterations, 1)

  def test_noslip_options(self):
    _, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option noslip_iterations="3" noslip_tolerance="1e-3"/>
      </mujoco>
      """
    )
    self.assertEqual(m.opt.noslip_iterations, 3)
    np.testing.assert_allclose(m.opt.noslip_tolerance.numpy(), [1e-3])

  @parameterized.parameters("linvel", "angvel")
  def test_contact_sensor_vel_flex_unsupported(self, data):
    """Contact sensor linvel or angvel with flex raises NotImplementedError."""
    with self.assertRaises(NotImplementedError):
      test_data.fixture(
        xml=f"""
        <mujoco>
          <worldbody>
            <geom type="plane" size="1 1 1"/>
            <flexcomp name="rope" type="grid" count="3 1 1" spacing=".1 .1 .1" pos="0 0 .5" dim="1" radius=".01"/>
          </worldbody>
          <sensor>
            <contact data="{data}"/>
          </sensor>
        </mujoco>
        """
      )

  @parameterized.parameters(*_IO_TEST_MODELS)
  def test_reset_data(self, xml):
    reset_datafield = [
      "ne",
      "nf",
      "nl",
      "nefc",
      "time",
      "energy",
      "qpos",
      "qvel",
      "act",
      "ctrl",
      "eq_active",
      "qfrc_applied",
      "xfrc_applied",
      "qacc",
      "qacc_warmstart",
      "act_dot",
      "sensordata",
      "mocap_pos",
      "mocap_quat",
      "M",
      "tree_asleep",
      "tree_awake",
      "body_awake",
      "body_awake_ind",
      "dof_awake_ind",
      "ntree_awake",
      "nbody_awake",
      "nv_awake",
      "flexvert_lambda",
      "flexvert_conage",
    ]

    mjm, mjd, m, d = test_data.fixture(xml)
    naconmax = d.naconmax

    # data fields
    for arr in reset_datafield:
      attr = getattr(d, arr)
      if attr.dtype == float:
        attr.fill_(wp.nan)
      else:
        attr.fill_(-1)

    for arr in d.contact.__dataclass_fields__:
      attr = getattr(d.contact, arr)
      if attr.dtype == float:
        attr.fill_(wp.nan)
      elif arr in ("flex", "elem", "vert", "efc_address"):
        attr.fill_(1)
      else:
        attr.fill_(-1)

    mujoco.mj_resetData(mjm, mjd)

    # set nacon in order to zero all contact memory
    wp.copy(d.nacon, wp.array([naconmax], dtype=int))
    mjwarp.reset_data(m, d)

    for arr in reset_datafield:
      d_arr = getattr(d, arr).numpy()
      for i in range(d_arr.shape[0]):
        di_arr = d_arr[i]
        if arr == "M":
          di_arr = di_arr.reshape(-1)[: mjd.M.size]
        _assert_eq(di_arr, getattr(mjd, arr), arr)

    _assert_eq(d.nacon.numpy(), 0, "nacon")

    for arr in d.contact.__dataclass_fields__:
      if arr in ("flex", "elem", "vert", "efc_address"):
        _assert_eq(getattr(d.contact, arr).numpy(), -1, arr)
      else:
        _assert_eq(getattr(d.contact, arr).numpy(), 0.0, arr)

  def test_reset_data_act(self):
    """Tests that reset_data zeros all activation states when na > nu."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="joint"/>
            <geom size="1"/>
          </body>
        </worldbody>
        <actuator>
          <dcmotor joint="joint" motorconst="0.05" resistance="2.0" inductance="0.01" thermal="10 5 0 0.004 25 25"/>
        </actuator>
      </mujoco>
      """
    )
    self.assertGreater(m.na, m.nu)

    d.ctrl.fill_(wp.inf)
    d.act.fill_(wp.inf)
    d.act_dot.fill_(wp.inf)

    mujoco.mj_resetData(mjm, mjd)
    mjwarp.reset_data(m, d)

    _assert_eq(d.ctrl.numpy()[0], mjd.ctrl, "ctrl")
    _assert_eq(d.act.numpy()[0], mjd.act, "act")
    _assert_eq(d.act_dot.numpy()[0], mjd.act_dot, "act_dot")

  def test_reset_data_world(self):
    """Tests per-world reset."""
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <body>
          <geom type="sphere" size="1"/>
          <joint type="slide"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    m = mjwarp.put_model(mjm)
    d = mjwarp.make_data(mjm, nworld=2)

    # nonzero values
    qvel = wp.array(np.array([[1.0], [2.0]]), dtype=float)

    wp.copy(d.qvel, qvel)

    # reset both worlds
    mjwarp.reset_data(m, d)

    _assert_eq(d.qvel.numpy()[0], 0.0, "qvel[0]")
    _assert_eq(d.qvel.numpy()[1], 0.0, "qvel[1]")

    wp.copy(d.qvel, qvel)

    # don't reset second world
    reset10 = wp.array(np.array([True, False]), dtype=bool)
    mjwarp.reset_data(m, d, reset=reset10)

    _assert_eq(d.qvel.numpy()[0], 0.0, "qvel[0]")
    _assert_eq(d.qvel.numpy()[1], 2.0, "qvel[1]")

    wp.copy(d.qvel, qvel)

    # don't reset both worlds
    reset00 = wp.array(np.array([False, False], dtype=bool))
    mjwarp.reset_data(m, d, reset=reset00)

    _assert_eq(d.qvel.numpy()[0], 1.0, "qvel[0]")
    _assert_eq(d.qvel.numpy()[1], 2.0, "qvel[1]")

    wp.copy(d.qvel, qvel)

    # int arrays are tolerated as a reset mask (nonzero means reset)
    reset10_int = wp.array(np.array([1, 0]), dtype=int)
    mjwarp.reset_data(m, d, reset=reset10_int)

    _assert_eq(d.qvel.numpy()[0], 0.0, "qvel[0]")
    _assert_eq(d.qvel.numpy()[1], 2.0, "qvel[1]")

  @parameterized.parameters(0, 1)
  def test_reset_data_partial_contacts(self, reset_world):
    """Tests that partial reset preserves other worlds' contacts without zombie slots."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body pos="0 0 -0.1">
            <geom size="0.1"/>
          </body>
          <body pos="0 0 0.08">
            <joint type="slide"/>
            <geom size="0.1"/>
            <site name="touch" size="0.15"/>
          </body>
        </worldbody>
        <sensor>
          <touch site="touch"/>
        </sensor>
      </mujoco>
      """,
      nworld=2,
    )
    keep_world = 1 - reset_world

    # Give each world a distinct penetration depth before stepping into contact.
    d.qpos.assign(np.array([[0.0], [-0.03]], dtype=np.float32))
    mjwarp.step(m, d)

    d.cfrc_ext.fill_(wp.inf)
    mjwarp.rne_postconstraint(m, d)
    cfrc_ext_before = d.cfrc_ext.numpy().copy()
    sensordata_before = d.sensordata.numpy().copy()

    nacon_before = int(d.nacon.numpy()[0])
    worldid_before = d.contact.worldid.numpy()[:nacon_before].copy()
    reset_slots = worldid_before == reset_world
    keep_slots = worldid_before == keep_world
    self.assertEqual(int(reset_slots.sum()), 1)
    self.assertEqual(int(keep_slots.sum()), 1)
    self.assertGreater(sensordata_before[keep_world, 0], 0.0)
    self.assertFalse(np.allclose(sensordata_before[0], sensordata_before[1]))

    keep_mjd_before = mujoco.MjData(mjm)
    mjwarp.get_data_into(keep_mjd_before, mjm, d, world_id=keep_world)
    self.assertEqual(keep_mjd_before.ncon, 1)

    mjwarp.reset_data(m, d, reset=wp.array([reset_world == 0, reset_world == 1], dtype=bool))

    # Shared nacon stays intact; only the reset world's slots become inactive (-1).
    self.assertEqual(int(d.nacon.numpy()[0]), nacon_before)
    worldid_after = d.contact.worldid.numpy()[:nacon_before]
    np.testing.assert_array_equal(worldid_after[reset_slots], -1)
    np.testing.assert_array_equal(worldid_after[keep_slots], keep_world)
    np.testing.assert_array_equal(d.contact.type.numpy()[:nacon_before][reset_slots], 0)
    np.testing.assert_array_equal(d.contact.efc_address.numpy()[:nacon_before][reset_slots], -1)
    self.assertEqual(int((worldid_after == reset_world).sum()), 0)
    self.assertEqual(int((worldid_after == keep_world).sum()), int(keep_slots.sum()))

    reset_mjd = mujoco.MjData(mjm)
    mjwarp.get_data_into(reset_mjd, mjm, d, world_id=reset_world)
    self.assertEqual(reset_mjd.ncon, 0)
    self.assertEqual(reset_mjd.nefc, 0)

    keep_mjd = mujoco.MjData(mjm)
    mjwarp.get_data_into(keep_mjd, mjm, d, world_id=keep_world)
    self.assertEqual(keep_mjd.ncon, keep_mjd_before.ncon)
    np.testing.assert_array_equal(keep_mjd.contact.dist, keep_mjd_before.contact.dist)
    np.testing.assert_array_equal(keep_mjd.contact.pos, keep_mjd_before.contact.pos)
    np.testing.assert_array_equal(keep_mjd.contact.geom, keep_mjd_before.contact.geom)
    np.testing.assert_array_equal(keep_mjd.efc_force, keep_mjd_before.efc_force)

    # Downstream contact consumers ignore inactive slots and keep the other world intact.
    d.sensordata.fill_(wp.inf)
    mjwarp.sensor_acc(m, d)
    sensordata_after = d.sensordata.numpy()
    np.testing.assert_array_equal(sensordata_after[reset_world], 0.0)
    np.testing.assert_allclose(sensordata_after[keep_world], sensordata_before[keep_world], rtol=1e-5, atol=1e-5)

    d.cfrc_ext.fill_(wp.inf)
    mjwarp.rne_postconstraint(m, d)
    cfrc_ext_after = d.cfrc_ext.numpy()
    np.testing.assert_array_equal(cfrc_ext_after[reset_world], 0.0)
    np.testing.assert_allclose(cfrc_ext_after[keep_world], cfrc_ext_before[keep_world], rtol=1e-5, atol=1e-5)

    # Resetting the remaining world leaves already-inactive slots at -1; full reset zeroes nacon.
    mjwarp.reset_data(m, d, reset=wp.array([keep_world == 0, keep_world == 1], dtype=bool))
    self.assertEqual(int(d.nacon.numpy()[0]), nacon_before)
    np.testing.assert_array_equal(d.contact.worldid.numpy()[:nacon_before], -1)
    np.testing.assert_array_equal(d.contact.type.numpy()[:nacon_before], 0)

    mjwarp.reset_data(m, d)
    self.assertEqual(int(d.nacon.numpy()[0]), 0)
    np.testing.assert_array_equal(d.contact.worldid.numpy()[:nacon_before], 0)

  @parameterized.parameters(0, 1)
  def test_reset_data_partial_contacts_flex(self, reset_world):
    """Tests that partial reset restores flex contact sentinels for the reset world only."""
    _, _, m, d = test_data.fixture("flex/floppy.xml", nworld=2)
    keep_world = 1 - reset_world
    self.assertGreaterEqual(d.naconmax, 2)

    d.nacon.assign(np.array([2], dtype=np.int32))
    worldid = np.zeros(d.naconmax, dtype=np.int32)
    worldid[:2] = [0, 1]
    d.contact.worldid.assign(worldid)
    ctype = np.zeros(d.naconmax, dtype=np.int32)
    ctype[:2] = int(types.ContactType.CONSTRAINT)
    d.contact.type.assign(ctype)
    flex_fields = (
      (d.contact.flex, [[0, 1], [2, 3]]),
      (d.contact.elem, [[4, 5], [6, 7]]),
      (d.contact.vert, [[8, 9], [10, 11]]),
    )
    for field, vals in flex_fields:
      arr = np.zeros((d.naconmax, 2), dtype=np.int32)
      arr[:2] = vals
      field.assign(arr)

    mjwarp.reset_data(m, d, reset=wp.array([reset_world == 0, reset_world == 1], dtype=bool))

    self.assertEqual(int(d.nacon.numpy()[0]), 2)
    worldid_after = d.contact.worldid.numpy()[:2]
    self.assertEqual(worldid_after[reset_world], -1)
    self.assertEqual(worldid_after[keep_world], keep_world)
    type_after = d.contact.type.numpy()[:2]
    self.assertEqual(type_after[reset_world], 0)
    self.assertEqual(type_after[keep_world], int(types.ContactType.CONSTRAINT))
    for field, vals in flex_fields:
      arr_after = field.numpy()[:2]
      np.testing.assert_array_equal(arr_after[reset_world], [-1, -1])
      np.testing.assert_array_equal(arr_after[keep_world], vals[keep_world])

  @parameterized.parameters(0, 1)
  def test_reset_data_partial_contacts_surfacevel(self, reset_world):
    """Tests that incremental collision with surfacevel skips masked-reset contact slots."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option>
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 0.01" condim="4" surfacevel="0.4 -0.2 0 0 0 1.2"/>
          <body pos="0 0 0.08">
            <joint type="slide"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
    )
    keep_world = 1 - reset_world
    self.assertTrue(m.flg_surfacevel)

    mjwarp.forward(m, d)
    nacon_before = int(d.nacon.numpy()[0])
    worldid_before = d.contact.worldid.numpy()[:nacon_before].copy()
    reset_slots = worldid_before == reset_world
    keep_slots = worldid_before == keep_world
    surfacevel_before = d.contact.surfacevel.numpy()[:nacon_before].copy()
    self.assertTrue(np.any(surfacevel_before[keep_slots] != 0.0))

    mjwarp.reset_data(m, d, reset=wp.array([reset_world == 0, reset_world == 1], dtype=bool))
    d.contact.surfacevel.fill_(wp.inf)
    mjwarp.collision(m, d, awake_prev=wp.clone(d.body_awake))

    surfacevel_after = d.contact.surfacevel.numpy()[:nacon_before]
    np.testing.assert_array_equal(surfacevel_after[reset_slots], 0.0)
    np.testing.assert_allclose(surfacevel_after[keep_slots], surfacevel_before[keep_slots], rtol=1e-5, atol=1e-5)

  def test_reset_data_reset_invalid(self):
    """Tests that reset_data validates the reset argument."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <geom type="sphere" size="1"/>
          <joint type="slide"/>
        </body>
      </worldbody>
    </mujoco>
    """,
      nworld=2,
    )

    with self.assertRaisesRegex(ValueError, "reset array must have shape"):
      mjwarp.reset_data(m, d, reset=wp.array(np.array([True, False, True]), dtype=bool))

    with self.assertRaisesRegex(ValueError, "reset array must be of bool or integer type"):
      mjwarp.reset_data(m, d, reset=wp.array(np.array([1.0, 0.0]), dtype=float))

    with self.assertRaisesRegex(ValueError, "reset must be None or a wp.array"):
      mjwarp.reset_data(m, d, reset=[True, False])

  def test_reset_data_keyframe(self):
    """Tests that reset_data_keyframe matches mj_resetDataKeyframe."""
    reset_datafield = ["time", "qpos", "qvel", "act", "mocap_pos", "mocap_quat", "ctrl"]
    key = 0

    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="mocap1" mocap="true">
          <geom type="sphere" size="0.1"/>
        </body>
        <body>
          <joint type="slide" name="slide1"/>
          <geom type="sphere" size="1"/>
        </body>
      </worldbody>
      <actuator>
        <general joint="slide1" dyntype="integrator"/>
      </actuator>
      <keyframe>
        <key name="k0" time="0.5" qpos="0.3" qvel="0.4" act="0.6" ctrl="0.7"
             mpos="0.1 0.2 0.3" mquat="0.7071068 0.7071068 0 0"/>
      </keyframe>
    </mujoco>
    """,
      keyframe=key,
    )

    # corrupt data
    for arr in reset_datafield:
      attr = getattr(d, arr)
      if attr.dtype == float:
        attr.fill_(wp.nan)
      else:
        attr.fill_(-1)

    mjwarp.reset_data_keyframe(m, d, key)

    for arr in reset_datafield:
      _assert_eq(getattr(d, arr).numpy()[0], getattr(mjd, arr), arr)

  def test_reset_data_keyframe_world(self):
    """Tests per-world reset for reset_data_keyframe, skipping worlds via an invalid key."""
    key = 0

    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <geom type="sphere" size="1"/>
          <joint type="slide"/>
        </body>
      </worldbody>
      <keyframe>
        <key name="k0" qpos="0.5"/>
      </keyframe>
    </mujoco>
    """,
      nworld=2,
    )

    # nonzero values
    qpos = wp.array(np.array([[1.0], [2.0]]), dtype=float)

    wp.copy(d.qpos, qpos)

    # reset both worlds
    mjwarp.reset_data_keyframe(m, d, key)

    _assert_eq(d.qpos.numpy()[0], 0.5, "qpos[0]")
    _assert_eq(d.qpos.numpy()[1], 0.5, "qpos[1]")

    wp.copy(d.qpos, qpos)

    # don't reset second world: give it an out-of-range key
    key10 = wp.array(np.array([0, -1]), dtype=int)
    mjwarp.reset_data_keyframe(m, d, key10)

    _assert_eq(d.qpos.numpy()[0], 0.5, "qpos[0]")
    _assert_eq(d.qpos.numpy()[1], 2.0, "qpos[1]")

    wp.copy(d.qpos, qpos)

    # don't reset either world
    key00 = wp.array(np.array([-1, -1]), dtype=int)
    mjwarp.reset_data_keyframe(m, d, key00)

    _assert_eq(d.qpos.numpy()[0], 1.0, "qpos[0]")
    _assert_eq(d.qpos.numpy()[1], 2.0, "qpos[1]")

  def test_reset_data_keyframe_per_world(self):
    """Tests reset_data_keyframe with a per-world keyframe array."""
    reset_datafield = ["time", "qpos", "qvel", "act", "mocap_pos", "mocap_quat", "ctrl"]

    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body name="mocap1" mocap="true">
          <geom type="sphere" size="0.1"/>
        </body>
        <body>
          <joint type="slide" name="slide1"/>
          <geom type="sphere" size="1"/>
        </body>
      </worldbody>
      <actuator>
        <general joint="slide1" dyntype="integrator"/>
      </actuator>
      <keyframe>
        <key name="k0" time="0.1" qpos="0.2" qvel="0.3" act="0.4" ctrl="0.5"
             mpos="0.1 0 0" mquat="1 0 0 0"/>
        <key name="k1" time="0.6" qpos="0.7" qvel="0.8" act="0.9" ctrl="1.0"
             mpos="0 0.2 0" mquat="0.7071068 0.7071068 0 0"/>
      </keyframe>
    </mujoco>
    """,
      nworld=4,
    )

    # get reference values using the plain mujoco API
    mjd0 = mujoco.MjData(mjm)
    mujoco.mj_resetDataKeyframe(mjm, mjd0, 0)
    mjd1 = mujoco.MjData(mjm)
    mujoco.mj_resetDataKeyframe(mjm, mjd1, 1)

    # corrupt data
    for arr in reset_datafield:
      getattr(d, arr).fill_(-1.0)

    # world 0 -> key 0
    # world 1 -> key 1
    # world 2 -> key < 0 (reset skipped)
    # world 3 -> key >= nkey (reset skipped)
    key = wp.array(np.array([0, 1, -1, 2]), dtype=int)
    mjwarp.reset_data_keyframe(m, d, key)

    for arr in reset_datafield:
      d_arr = getattr(d, arr).numpy()
      expected = [
        getattr(mjd0, arr),  # reference value for world 0
        getattr(mjd1, arr),  # reference value for world 1
        -1.0,  # corrupted value
        -1.0,  # corrupted value
      ]
      for worldid, exp in enumerate(expected):
        _assert_eq(d_arr[worldid], exp, f"{arr}[{worldid}]")

  def test_reset_data_keyframe_no_keyframes(self):
    """Tests reset_data_keyframe on a model without keyframes (nkey == 0)."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <geom type="sphere" size="1"/>
          <joint type="slide"/>
        </body>
      </worldbody>
    </mujoco>
    """,
      nworld=2,
    )
    self.assertEqual(m.nkey, 0)

    with self.assertRaisesRegex(ValueError, r"key \(0\) must be in \[0, 0\)"):
      mjwarp.reset_data_keyframe(m, d, 0)

    qpos = wp.array(np.array([[1.0], [2.0]]), dtype=float)
    wp.copy(d.qpos, qpos)

    # every world has an out-of-range key, so nothing is reset
    mjwarp.reset_data_keyframe(m, d, wp.array(np.array([0, 0]), dtype=int))

    _assert_eq(d.qpos.numpy()[0], 1.0, "qpos[0]")
    _assert_eq(d.qpos.numpy()[1], 2.0, "qpos[1]")

  def test_reset_data_keyframe_key_invalid(self):
    """Tests that reset_data_keyframe validates the key argument."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <geom type="sphere" size="1"/>
          <joint type="slide"/>
        </body>
      </worldbody>
      <keyframe>
        <key name="k0" qpos="0.5"/>
      </keyframe>
    </mujoco>
    """,
      nworld=2,
    )

    with self.assertRaisesRegex(ValueError, r"key \(-1\) must be in \[0, 1\)"):
      mjwarp.reset_data_keyframe(m, d, -1)
    with self.assertRaisesRegex(ValueError, r"key \(1\) must be in \[0, 1\)"):
      mjwarp.reset_data_keyframe(m, d, 1)
    with self.assertRaisesRegex(ValueError, "key array must have shape"):
      mjwarp.reset_data_keyframe(m, d, wp.array(np.array([0, 0, 0]), dtype=int))
    with self.assertRaisesRegex(ValueError, "key array must be of integer type"):
      mjwarp.reset_data_keyframe(m, d, wp.array(np.array([0.0, 0.0]), dtype=float))
    with self.assertRaisesRegex(ValueError, "key must be an int or a wp.array"):
      mjwarp.reset_data_keyframe(m, d, 0.5)

  def test_reset_data_keyframe_numpy_int(self):
    """Tests that reset_data_keyframe accepts numpy integer scalars."""
    _, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <geom type="sphere" size="1"/>
          <joint type="slide"/>
        </body>
      </worldbody>
      <keyframe>
        <key name="k0" qpos="0.5"/>
      </keyframe>
    </mujoco>
    """
    )

    for key in (np.int32(0), np.int64(0)):
      d.qpos.fill_(0.0)
      mjwarp.reset_data_keyframe(m, d, key)
      _assert_eq(d.qpos.numpy()[0], 0.5, "qpos")

  @parameterized.parameters(0, np.int32(0))
  def test_reset_data_keyframe_island_order(self, key):
    """Tests that scalar reset_data_keyframe clears island_order and nacon."""
    _, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option jacobian="sparse">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <geom type="plane" size="2 2 0.1"/>
          <body pos="0 0 0.08">
            <joint type="slide"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
        <keyframe>
          <key qpos="-0.01"/>
        </keyframe>
      </mujoco>
      """,
      nworld=2,
    )

    mjwarp.forward(m, d)
    self.assertTrue(d.island_order)
    self.assertTrue((d.island_groups.ngroup.numpy() > 0).all())
    self.assertGreater(int(d.nacon.numpy()[0]), 0)

    # Scalar keyframe reset resets all worlds and clears island_order and nacon.
    mjwarp.reset_data_keyframe(m, d, key)
    self.assertFalse(d.island_order)
    np.testing.assert_array_equal(d.island_groups.ngroup.numpy(), 0)
    self.assertEqual(int(d.nacon.numpy()[0]), 0)
    np.testing.assert_allclose(d.qpos.numpy(), np.full((2, 1), -0.01), rtol=1e-5, atol=1e-5)

    # Partial keyframe reset preserves island_order, nacon, and the untouched world's groups.
    mjwarp.forward(m, d)
    self.assertTrue(d.island_order)
    self.assertTrue((d.island_groups.ngroup.numpy() > 0).all())
    nacon_before = int(d.nacon.numpy()[0])
    self.assertGreater(nacon_before, 0)

    mjwarp.reset_data_keyframe(m, d, wp.array([0, -1], dtype=int))
    self.assertTrue(d.island_order)
    np.testing.assert_array_equal(d.island_groups.ngroup.numpy() > 0, [False, True])
    self.assertEqual(int(d.nacon.numpy()[0]), nacon_before)
    worldid_after = d.contact.worldid.numpy()[:nacon_before]
    self.assertNotIn(0, worldid_after)
    self.assertIn(1, worldid_after)
    self.assertIn(-1, worldid_after)

  def test_sdf(self):
    """Tests that an SDF can be loaded."""
    mjm, mjd, m, d = test_data.fixture("collision_sdf/cow.xml")

    self.assertIsInstance(m.oct_aabb, wp.array)
    self.assertEqual(m.oct_aabb.dtype, wp.vec3)
    self.assertEqual(len(m.oct_aabb.shape), 2)
    if m.oct_aabb.size > 0:
      self.assertEqual(m.oct_aabb.shape[1], 2)

  def test_plugin(self):
    with self.assertRaises(NotImplementedError):
      test_data.fixture(
        xml="""
      <mujoco>
        <extension>
          <plugin plugin="mujoco.pid"/>
          <plugin plugin="mujoco.sensor.touch_grid"/>
        </extension>
        <worldbody>
          <geom type="plane" size="10 10 .001"/>
          <body>
            <joint name="joint" type="slide"/>
            <geom type="sphere" size=".1"/>
            <site name="site"/>
          </body>
        </worldbody>
        <actuator>
          <plugin plugin="mujoco.pid" joint="joint"/>
        </actuator>
        <sensor>
          <plugin plugin="mujoco.sensor.touch_grid" objtype="site" objname="site">
            <config key="size" value="7 7"/>
            <config key="fov" value="45 45"/>
            <config key="gamma" value="0"/>
            <config key="nchannel" value="3"/>
          </plugin>
        </sensor>
      </mujoco>
      """
      )

  def test_sdf_plugin_shared_instance(self):
    """Tests that SDF geoms sharing a plugin instance are deduplicated."""
    mjm, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <extension>
          <plugin plugin="mujoco.sdf.nut">
            <instance name="unused">
              <config key="radius" value="0.4"/>
            </instance>
          </plugin>
          <plugin plugin="mujoco.sdf.torus">
            <instance name="torus">
              <config key="radius1" value="0.35"/>
              <config key="radius2" value="0.15"/>
            </instance>
          </plugin>
        </extension>
        <asset>
          <mesh name="torus">
            <plugin instance="torus"/>
          </mesh>
        </asset>
        <worldbody>
          <geom type="sdf" mesh="torus">
            <plugin instance="torus"/>
          </geom>
          <geom size="0.1" pos="0 2 0"/>
          <geom type="sdf" mesh="torus" pos="1 0 0">
            <plugin instance="torus"/>
          </geom>
          <geom type="sdf" mesh="torus" pos="2 0 0">
            <plugin instance="torus"/>
          </geom>
        </worldbody>
      </mujoco>
      """
    )

    self.assertEqual(mjm.nplugin, 2)
    # Ensure the retained instance starts at a non-zero plugin_attradr offset.
    self.assertGreater(mjm.plugin_attradr[1], 0)
    self.assertEqual(m.nplugin, 1)
    self.assertEqual(m.plugin.shape, (1,))
    self.assertEqual(m.plugin_attr.shape, (1,))
    np.testing.assert_array_equal(m.plugin.numpy(), [mjm.plugin[1]])
    np.testing.assert_array_equal(m.geom_plugin_index.numpy(), [0, -1, 0, 0])
    np.testing.assert_allclose(m.plugin_attr.numpy()[0, :2], [0.35, 0.15], rtol=1e-6, atol=1e-6)

  def test_sdf_plugin_unused_instance(self):
    """Tests that mesh-only and unreferenced plugin instances are excluded."""
    mjm, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <extension>
          <plugin plugin="mujoco.sdf.torus">
            <instance name="torus"/>
            <instance name="unused"/>
          </plugin>
        </extension>
        <asset>
          <mesh name="torus">
            <plugin instance="torus"/>
          </mesh>
        </asset>
        <worldbody>
          <geom type="mesh" mesh="torus"/>
          <geom size="0.1" pos="2 0 0"/>
        </worldbody>
      </mujoco>
      """
    )

    self.assertEqual(mjm.nplugin, 2)
    self.assertEqual(m.nplugin, 0)
    self.assertEqual(m.plugin.shape, (0,))
    self.assertEqual(m.plugin_attr.shape, (0,))
    np.testing.assert_array_equal(m.geom_plugin_index.numpy(), [-1, -1])

  def test_sdf_plugin_unset_attr(self):
    """Tests that unset plugin attributes preserve positional indices as 0.0."""
    _, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <extension>
          <plugin plugin="mujoco.sdf.gear">
            <instance name="gear">
              <config key="diameter" value="0.5"/>
              <config key="thickness" value="0.25"/>
            </instance>
          </plugin>
        </extension>
        <asset>
          <mesh name="gear">
            <plugin instance="gear"/>
          </mesh>
        </asset>
        <worldbody>
          <geom type="sdf" mesh="gear">
            <plugin instance="gear"/>
          </geom>
        </worldbody>
      </mujoco>
      """
    )

    plugin_attr = m.plugin_attr.numpy()
    np.testing.assert_allclose(plugin_attr[0, :5], [0.0, 0.5, 0.0, 0.25, 0.0], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(plugin_attr[0, 5:], 0.0)

  def test_contact_sensor_maxmatch(self):
    _, _, m, _ = test_data.fixture(
      xml="""
    <mujoco>
    </mujoco>
    """
    )

    self.assertEqual(m.opt.contact_sensor_maxmatch, 64)

    _, _, m, _ = test_data.fixture(
      xml="""
    <mujoco>
      <custom>
        <numeric data="5" name="contact_sensor_maxmatch"/>
      </custom>
    </mujoco>
    """
    )

    self.assertEqual(m.opt.contact_sensor_maxmatch, 5)

  @parameterized.parameters(
    '<worldbody><geom type="sphere" size=".1" condim="3" friction="0 0.1 0.1"/></worldbody>',
    '<worldbody><geom type="sphere" size=".1" condim="4" friction="1 0 0.1"/></worldbody>',
    '<worldbody><geom type="sphere" size=".1" condim="6" friction="1 1 0"/></worldbody>',
    """
      <worldbody>
        <geom name="g1" type="sphere" size=".1"/>
        <geom name="g2" type="sphere" size=".1" pos="0.5 0 0"/>
      </worldbody>
      <contact>
        <pair geom1="g1" geom2="g2" condim="3" friction="0 1 1 1 1"/>
      </contact>
    """,
    """
      <worldbody>
        <geom name="g1" type="sphere" size=".1"/>
        <geom name="g2" type="sphere" size=".1" pos="0.5 0 0"/>
      </worldbody>
      <contact>
        <pair geom1="g1" geom2="g2" condim="4" friction="1 0 0 1 1"/>
      </contact>
    """,
    """
      <worldbody>
        <geom name="g1" type="sphere" size=".1"/>
        <geom name="g2" type="sphere" size=".1" pos="0.5 0 0"/>
      </worldbody>
      <contact>
        <pair geom1="g1" geom2="g2" condim="6" friction="1 1 1 0 0"/>
      </contact>
    """,
  )
  def test_small_friction_warning(self, xml):
    """Tests that a warning is raised for small friction values."""
    with self.assertWarns(UserWarning):
      mjwarp.put_model(mujoco.MjModel.from_xml_string(f"<mujoco>{xml}</mujoco>"))

  @parameterized.product(active=["true", "false"], make_data=[True, False])
  def test_eq_active(self, active, make_data):
    mjm, mjd, m, d = test_data.fixture(
      xml=f"""
    <mujoco>
      <worldbody>
        <body name="body1">
          <joint/>
          <geom size=".1"/>
        </body>
        <body name="body2">
          <joint/>
          <geom size=".1"/>
        </body>
      </worldbody>
      <equality>
        <weld body1="body1" body2="body2" active="{active}"/>
      </equality>
    </mujoco>
    """
    )
    if make_data:
      d = mjwarp.make_data(mjm)

    _assert_eq(d.eq_active.numpy()[0], mjd.eq_active, "eq_active")

  def test_tree_structure_fields(self):
    """Tests that tree structure fields match between types.Model and mjModel."""
    mjm, _, m, _ = test_data.fixture("pendula.xml")

    # verify fields match MuJoCo
    for field in ["ntree", "tree_dofadr", "tree_dofnum", "tree_bodynum", "body_treeid", "dof_treeid"]:
      m_val = getattr(m, field)
      mjm_val = getattr(mjm, field)
      if isinstance(m_val, wp.array):
        m_val = m_val.numpy()
      np.testing.assert_array_equal(m_val, mjm_val, err_msg=f"mismatch: {field}")

  def test_tendon_type(self):
    """Tests that tendon_type matches mjModel for fixed and spatial tendons."""
    mjm, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <site name="site0"/>
          <body>
            <joint name="joint0"/>
            <geom size="0.1"/>
            <site name="site1" pos="1 0 0"/>
          </body>
        </worldbody>
        <tendon>
          <spatial>
            <site site="site0"/>
            <site site="site1"/>
          </spatial>
          <fixed>
            <joint joint="joint0" coef="1"/>
          </fixed>
        </tendon>
      </mujoco>
      """
    )

    expected = [types.TendonType.SPATIAL, types.TendonType.FIXED]
    np.testing.assert_array_equal(m.tendon_type.numpy(), expected)
    np.testing.assert_array_equal(mjm.tendon_type, expected)
    self.assertEqual(types.TendonType.FIXED, mujoco.mjtTendon.mjTENDON_FIXED)
    self.assertEqual(types.TendonType.SPATIAL, mujoco.mjtTendon.mjTENDON_SPATIAL)

  def test_model_batched_fields(self):
    """Test Model batched fields."""
    nworld = 2
    mjm, _, m, d = test_data.fixture("humanoid/humanoid.xml", keyframe=0, nworld=nworld)

    for f in dataclasses.fields(m):
      # TODO(team): test arrays that are warp only
      if not hasattr(mjm, f.name):
        continue
      if isinstance(f.type, wp.array) or type(f.type).__name__ == "_ArrayAnnotation":
        # get fields
        arr = getattr(m, f.name)
        mj_arr = getattr(mjm, f.name)

        if not hasattr(mj_arr, "shape"):
          continue

        # check that field is not empty
        if 0 in mj_arr.shape + arr.shape:
          continue

        # check for batched field
        if hasattr(arr, "_is_batched") and arr._is_batched:
          assert arr.shape[0] == 1

          # reshape if necessary
          if f.name in ("cam_mat0"):
            mj_arr = mj_arr.reshape((-1, 3, 3))

          # set batched field
          setattr(m, f.name, wp.array(np.tile(mj_arr, (nworld,) + arr.shape[1:]), dtype=f.type.dtype))

    mjwarp.forward(m, d)
    mjwarp.reset_data(m, d)
    mjwarp.forward(m, d)

  def test_put_model_batch_sizes(self):
    """Test put_model can allocate selected batched Model fields per world."""
    mjm = mujoco.MjModel.from_xml_string(
      """
      <mujoco>
        <asset>
          <texture name="red" type="2d" builtin="flat" width="4" height="4" rgb1="1 0 0" rgb2="1 0 0"/>
          <texture name="green" type="2d" builtin="flat" width="4" height="4" rgb1="0 1 0" rgb2="0 1 0"/>
          <material name="mat" texture="red" rgba="0.5 0.6 0.7 1"/>
        </asset>
        <worldbody>
          <geom type="sphere" size="0.1" material="mat"/>
        </worldbody>
      </mujoco>
      """
    )

    m_default = mjwarp.put_model(mjm)
    batch_sizes = {"mat_texid": 3, "geom_size": 2, "mat_rgba": 4}
    m = mjwarp.put_model(mjm, batch_sizes=batch_sizes)

    nrole = int(mujoco.mjtTextureRole.mjNTEXROLE)
    self.assertEqual(tuple(m.mat_texid.shape), (3, mjm.nmat, nrole))
    self.assertEqual(tuple(m.geom_size.shape), (2, mjm.ngeom))
    self.assertEqual(tuple(m.mat_rgba.shape), (4, mjm.nmat))

    np.testing.assert_array_equal(m.mat_texid.numpy(), np.repeat(m_default.mat_texid.numpy(), 3, axis=0))
    np.testing.assert_allclose(m.geom_size.numpy(), np.repeat(m_default.geom_size.numpy(), 2, axis=0))
    np.testing.assert_allclose(m.mat_rgba.numpy(), np.repeat(m_default.mat_rgba.numpy(), 4, axis=0))

    # field has batched dimension and defaults to batch size 1
    for f in dataclasses.fields(types.Model):
      if not warp_util.is_array_spec(f.type):
        continue
      spec_shape = getattr(f.type, "shape", ())
      if not spec_shape or spec_shape[0] != "*":
        continue
      val = getattr(m, f.name)
      if val is not None:
        expected = batch_sizes.get(f.name, 1)
        self.assertEqual(val.shape[0], expected, f"Field {f.name} does not have batch dimension {expected}")

    # Verify every "*"-annotated Model field can be allocated per-world with _is_batched=True.
    all_batched = {
      f.name: 2
      for f in dataclasses.fields(types.Model)
      if warp_util.is_array_spec(f.type) and f.type.shape and f.type.shape[0] == "*"
    }
    m_all = mjwarp.put_model(mjm, batch_sizes=all_batched)
    for name in all_batched:
      val = vars(m_all)[name]
      if val is not None:
        self.assertEqual(val.shape[0], 2, f"Field {name} does not have batch dimension 2")
        self.assertTrue(vars(val).get("_is_batched", False), f"Field {name} is missing _is_batched=True")

    red_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TEXTURE, "red")
    green_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TEXTURE, "green")
    mat_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_MATERIAL, "mat")
    rgb_role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)

    mat_texid = m.mat_texid.numpy()
    mat_texid[:, mat_id, rgb_role] = [red_id, green_id, red_id]
    m.mat_texid.assign(mat_texid)
    np.testing.assert_array_equal(m.mat_texid.numpy()[:, mat_id, rgb_role], [red_id, green_id, red_id])

  def test_put_model_batch_sizes_errors(self):
    """Test invalid put_model batch_sizes requests are rejected."""
    mjm = mujoco.MjModel.from_xml_string(
      """
      <mujoco>
        <worldbody>
          <geom type="sphere" size="0.1"/>
        </worldbody>
      </mujoco>
      """
    )

    with self.assertRaisesRegex(ValueError, "not a batched array field"):
      mjwarp.put_model(mjm, batch_sizes={"missing": 2})
    with self.assertRaisesRegex(ValueError, "not a batched array field"):
      mjwarp.put_model(mjm, batch_sizes={"nmat": 2})
    with self.assertRaisesRegex(ValueError, "not a batched array field"):
      mjwarp.put_model(mjm, batch_sizes={"geom_type": 2})
    with self.assertRaisesRegex(ValueError, "must be positive"):
      mjwarp.put_model(mjm, batch_sizes={"mat_texid": 0})

  def test_domain_randomize_cranklength(self):
    """Test cranklength can be modified per-world after put_model (2D)."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <joint name="j1" type="hinge" axis="0 0 1"/>
          <geom type="capsule" size="0.05" fromto="0 0 0 0.5 0 0" mass="1.0"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="j1" gear="1"/>
      </actuator>
    </mujoco>
    """
    )

    cl_np = m.actuator_cranklength.numpy()
    self.assertEqual(cl_np.ndim, 2)
    self.assertEqual(cl_np.shape, (1, mjm.nu))

    # verify we can write a new value per-world
    cl_np[0, 0] = 0.42
    wp.copy(
      m.actuator_cranklength,
      wp.array(cl_np, dtype=m.actuator_cranklength.dtype),
    )
    cl_read = m.actuator_cranklength.numpy()
    np.testing.assert_allclose(cl_read[0, 0], 0.42, atol=1e-6)

  def test_check_toolkit_driver_warns(self):
    """Tests that check_toolkit_driver warns."""
    mock_device = mock.MagicMock()
    mock_device.is_cuda = True
    with mock.patch("warp.get_device", return_value=mock_device):
      with mock.patch("warp.is_conditional_graph_supported", return_value=False):
        with self.assertWarns(UserWarning):
          warp_util.check_toolkit_driver()

  def test_put_data_nefc_zero_dense(self):
    """put_data succeeds for dense models with nefc=0 and non-empty efc_J."""
    # A tendon with frictionloss causes MuJoCo to pre-allocate efc_J with
    # size nv even when nefc=0, causing reshape((0, nv)) to fail.
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <worldbody>
          <body pos="0 0 1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" mass="1.0"/>
            <site name="s1" pos="0 0 0.1"/>
            <body pos="0.3 0 0">
              <joint type="hinge" axis="0 0 1"/>
              <geom type="sphere" size="0.05" mass="0.2"/>
              <site name="s2" pos="0 0 -0.05"/>
            </body>
          </body>
        </worldbody>
        <tendon>
          <spatial limited="true" range="0 0.5"
            damping="2.0" stiffness="10.0" frictionloss="0.5">
            <site site="s1"/>
            <site site="s2"/>
          </spatial>
        </tendon>
      </mujoco>
    """)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)

    self.assertFalse(mujoco.mj_isSparse(mjm))
    self.assertEqual(mjd.nefc, 0)

    m = mjwarp.put_model(mjm)
    d = mjwarp.put_data(mjm, mjd)

    if m.is_sparse:
      self.assertEqual(d.efc.J.shape[2], d.njmax * m.nv)
    else:
      self.assertEqual(d.efc.J.shape[2], m.nv_pad)

  def test_mesh_randomize_geom_level(self):
    """Test per-world mesh assignment for geom-level tuples."""
    nworld = 4
    spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
    mjm = spec.compile()

    m, _ = per_world_mesh(spec, nworld)

    cube_geom_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    cube_s_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_MESH, "cube_small")
    cube_l_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_MESH, "cube_large")

    dataid = m.geom_dataid.numpy()

    self.assertEqual(dataid.shape, (nworld, m.ngeom))
    self.assertEqual(dataid[0, cube_geom_id], cube_s_id)
    self.assertEqual(dataid[1, cube_geom_id], cube_s_id)
    self.assertEqual(dataid[2, cube_geom_id], cube_l_id)
    self.assertEqual(dataid[3, cube_geom_id], cube_l_id)

  def test_mesh_randomize_dependent_fields(self):
    """Test that dependent per-world fields match compiled variant values."""
    nworld = 4
    spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
    mjm = spec.compile()

    m, _ = per_world_mesh(spec, nworld)

    cube_geom_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    cube_body_id = mjm.geom_bodyid[cube_geom_id]

    geom = next(g for g in spec.geoms if g.name == "cube")
    geom.meshname = "cube_small"
    ref_s = spec.compile()
    geom.meshname = "cube_large"
    ref_l = spec.compile()

    geom_size = m.geom_size.numpy()
    geom_rbound = m.geom_rbound.numpy()
    body_mass = m.body_mass.numpy()

    np.testing.assert_allclose(geom_size[0, cube_geom_id], ref_s.geom_size[cube_geom_id], atol=1e-6)
    np.testing.assert_allclose(geom_rbound[0, cube_geom_id], ref_s.geom_rbound[cube_geom_id], atol=1e-6)
    np.testing.assert_allclose(body_mass[0, cube_body_id], ref_s.body_mass[cube_body_id], atol=1e-6)

    np.testing.assert_allclose(geom_size[2, cube_geom_id], ref_l.geom_size[cube_geom_id], atol=1e-6)
    np.testing.assert_allclose(geom_rbound[2, cube_geom_id], ref_l.geom_rbound[cube_geom_id], atol=1e-6)
    np.testing.assert_allclose(body_mass[2, cube_body_id], ref_l.body_mass[cube_body_id], atol=1e-6)

    self.assertNotAlmostEqual(
      float(geom_rbound[0, cube_geom_id]),
      float(geom_rbound[2, cube_geom_id]),
    )

  def test_mesh_randomize_body_level(self):
    """Test per-world mesh assignment for body-level tuples with padding."""
    nworld = 10
    spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
    mjm = spec.compile()

    # default object has 2 geoms (variant B), ngeom = 3
    self.assertEqual(mjm.ngeom, 3)

    m, _ = per_world_mesh(spec, nworld)

    # per_world_mesh pads object to 3 geoms (variant A max), ngeom = 4
    self.assertEqual(m.ngeom, 4)

    # use padded model for ID lookups
    padded_mjm = spec.compile()

    dataid = m.geom_dataid.numpy()

    object_A_0_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, "object_A_0")
    object_A_1_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, "object_A_1")
    object_A_2_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, "object_A_2")
    object_B_0_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, "object_B_0")
    object_B_1_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, "object_B_1")

    object_col_0 = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_GEOM, "object_col_0")
    object_col_1 = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_GEOM, "object_col_1")
    # object_col_2 is the padded geom (unnamed, last geom)
    object_col_2 = m.ngeom - 1

    # prm=[0.6, 0.4], nworld=10 → worlds 0-5 get variant A, 6-9 get variant B
    for w in range(6):
      self.assertEqual(dataid[w, object_col_0], object_A_0_id)
      self.assertEqual(dataid[w, object_col_1], object_A_1_id)
      self.assertEqual(dataid[w, object_col_2], object_A_2_id)

    # Variant B: 2 pieces → geom slot 2 disabled (dataid = -1)
    for w in range(6, 10):
      self.assertEqual(dataid[w, object_col_0], object_B_0_id)
      self.assertEqual(dataid[w, object_col_1], object_B_1_id)
      self.assertEqual(dataid[w, object_col_2], -1)

  def test_mesh_randomize_backward_compat(self):
    """Models without tuples: per_world_mesh is a no-op."""
    spec = mujoco.MjSpec.from_string("""
    <mujoco>
      <worldbody>
        <body>
          <freejoint/>
          <geom type="sphere" size="0.1"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    mjm = spec.compile()
    m, _ = per_world_mesh(spec, nworld=4)

    dataid = m.geom_dataid.numpy()
    self.assertEqual(dataid.shape[0], 1)
    self.assertEqual(dataid.shape[1], mjm.ngeom)

  # --- _allocate_worlds unit tests ---

  def test_allocate_worlds_rounding(self):
    """Largest remainder: prm=[0.5, 0.5], nworld=3 sums to exactly 3."""
    candidates = [(0, 0.5), (1, 0.5)]
    assignment = _allocate_worlds(candidates, nworld=3)
    self.assertEqual(len(assignment), 3)
    # each candidate should get at least 1 world
    self.assertGreaterEqual(assignment.count(0), 1)
    self.assertGreaterEqual(assignment.count(1), 1)

  def test_allocate_worlds_uniform(self):
    """Uniform fallback: prm=[0, 0, 0] assigns each at least 1 world."""
    candidates = [(0, 0.0), (1, 0.0), (2, 0.0)]
    assignment = _allocate_worlds(candidates, nworld=5)
    self.assertEqual(len(assignment), 5)
    for idx in range(3):
      self.assertGreaterEqual(assignment.count(idx), 1)

  def test_allocate_worlds_single_candidate(self):
    """Single candidate gets all worlds."""
    candidates = [(0, 1.0)]
    assignment = _allocate_worlds(candidates, nworld=10)
    self.assertEqual(len(assignment), 10)
    self.assertTrue(all(a == 0 for a in assignment))

  # --- per_world_mesh edge case tests ---

  def test_mesh_randomize_nworld_1(self):
    """Body-level randomization with nworld=1 doesn't crash."""
    spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
    mjm = spec.compile()

    m, padded_mjm = per_world_mesh(spec, nworld=1)

    dataid = m.geom_dataid.numpy()
    self.assertEqual(dataid.shape[0], 1)
    # check it doesn't crash on forward
    d = mjwarp.make_data(padded_mjm)
    mjwarp.forward(m, d)

  def test_mesh_randomize_equal_variant_geoms(self):
    """No padding when all body variants have the same geom count."""
    xml = """
    <mujoco>
      <asset>
        <mesh name="a0" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
        <mesh name="a1" vertex="1 0 0  2 0 0  1 1 0  1 0 1"/>
        <mesh name="b0" vertex="0 0 0  3 0 0  0 3 0  0 0 3"/>
        <mesh name="b1" vertex="3 0 0  6 0 0  3 3 0  3 0 3"/>
      </asset>
      <worldbody>
        <body name="obj" pos="0 0 1">
          <freejoint/>
          <geom name="obj_0" type="mesh" mesh="a0"/>
          <geom name="obj_1" type="mesh" mesh="a1"/>
        </body>
      </worldbody>
      <custom>
        <tuple name="var_a">
          <element objtype="mesh" objname="a0" prm="0"/>
          <element objtype="mesh" objname="a1" prm="0"/>
        </tuple>
        <tuple name="var_b">
          <element objtype="mesh" objname="b0" prm="0"/>
          <element objtype="mesh" objname="b1" prm="0"/>
        </tuple>
        <tuple name="obj">
          <element objtype="tuple" objname="var_a" prm="0.5"/>
          <element objtype="tuple" objname="var_b" prm="0.5"/>
        </tuple>
      </custom>
    </mujoco>
    """
    spec = mujoco.MjSpec.from_string(xml)
    mjm = spec.compile()
    original_ngeom = mjm.ngeom

    m, _ = per_world_mesh(spec, nworld=4)

    # no padding should have occurred
    self.assertEqual(m.ngeom, original_ngeom)

  def test_mesh_randomize_mixed_geom_and_body(self):
    """Both geom-level and body-level tuples in the same model."""
    nworld = 10
    spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
    mjm = spec.compile()

    m, _ = per_world_mesh(spec, nworld)

    dataid = m.geom_dataid.numpy()
    self.assertEqual(dataid.shape[0], nworld)

    # use padded model for ID lookups
    padded_mjm = spec.compile()

    # geom-level cube should have both small and large across worlds
    cube_geom_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    cube_s_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, "cube_small")
    cube_l_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, "cube_large")
    cube_variants = set(dataid[:, cube_geom_id])
    self.assertIn(cube_s_id, cube_variants)
    self.assertIn(cube_l_id, cube_variants)

    # body-level object should have variant A and B across worlds
    object_col_0 = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_GEOM, "object_col_0")
    object_A_0_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, "object_A_0")
    object_B_0_id = mujoco.mj_name2id(padded_mjm, mujoco.mjtObj.mjOBJ_MESH, "object_B_0")
    object_variants = set(dataid[:, object_col_0])
    self.assertIn(object_A_0_id, object_variants)
    self.assertIn(object_B_0_id, object_variants)

  def test_mesh_randomize_idempotent(self):
    """Calling per_world_mesh twice on the same spec produces same result."""
    nworld = 4
    spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
    mjm = spec.compile()

    m1, _ = per_world_mesh(spec, nworld)
    dataid1 = m1.geom_dataid.numpy().copy()

    # reset spec and do it again
    spec2 = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
    mjm2 = spec2.compile()

    m2, _ = per_world_mesh(spec2, nworld)
    dataid2 = m2.geom_dataid.numpy()

    np.testing.assert_array_equal(dataid1, dataid2)

  def test_mesh_randomize_spec_not_mutated(self):
    """Spec is restored to original state after per_world_mesh."""
    nworld = 4
    spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
    mjm = spec.compile()

    # record original mesh assignments
    orig_meshnames = {g.name: g.meshname for g in spec.geoms if g.name}

    m, _ = per_world_mesh(spec, nworld)

    # verify spec geoms were restored
    for g in spec.geoms:
      if g.name and g.name in orig_meshnames:
        self.assertEqual(g.meshname, orig_meshnames[g.name], f"meshname for geom {g.name} was mutated")

  def test_mesh_randomize_body_ipos_iquat(self):
    """Per-world body_ipos, body_iquat, geom_pos are propagated."""
    nworld = 4
    spec = mujoco.MjSpec.from_string(_MESH_RANDOMIZE_XML)
    mjm = spec.compile()

    m, _ = per_world_mesh(spec, nworld)

    # body_ipos should be (nworld, nbody, 3)
    body_ipos = m.body_ipos.numpy()
    self.assertEqual(body_ipos.shape[0], nworld)

    # body_iquat should be (nworld, nbody, 4)
    body_iquat = m.body_iquat.numpy()
    self.assertEqual(body_iquat.shape[0], nworld)

    # geom_pos should be (nworld, ngeom, 3)
    geom_pos = m.geom_pos.numpy()
    self.assertEqual(geom_pos.shape[0], nworld)

  @parameterized.parameters(0, mujoco.mjtDisableBit.mjDSBL_MULTICCD)
  def test_margin_box_box(self, disableflags):
    """Box-box with margin succeeds without error, with or without MULTICCD."""
    test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="box" size=".1 .1 .1" margin="0.01"/>
          </body>
          <body pos="0 0 .5">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.disableflags": disableflags},
    )

  def test_margin_multiccd_box_mesh(self):
    """MULTICCD + box-mesh with margin succeeds without error."""
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="box" size=".1 .1 .1" margin="0.01"/>
          </body>
          <body pos="0 0 .5">
            <freejoint/>
            <geom type="mesh" mesh="m"/>
          </body>
        </worldbody>
        <asset>
          <mesh name="m" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>
        </asset>
      </mujoco>
    """)
    mjwarp.put_model(mjm)

  def test_margin_multiccd_mesh_mesh(self):
    """MULTICCD + mesh-mesh with margin succeeds without error."""
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="mesh" mesh="m" margin="0.01"/>
          </body>
          <body pos="0 0 .5">
            <freejoint/>
            <geom type="mesh" mesh="m"/>
          </body>
        </worldbody>
        <asset>
          <mesh name="m" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>
        </asset>
      </mujoco>
    """)
    mjwarp.put_model(mjm)

  def test_margin_box_box_nativeccd_disabled(self):
    """Box-box with margin and NATIVECCD disabled succeeds without error."""
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="box" size=".1 .1 .1" margin="0.01"/>
          </body>
          <body pos="0 0 .5">
            <freejoint/>
            <geom type="box" size=".1 .1 .1"/>
          </body>
        </worldbody>
      </mujoco>
    """)
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MULTICCD
    mjwarp.put_model(mjm)

  def test_margin_pair_box_box(self):
    """Pair with margin on box-box succeeds without error."""
    test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <freejoint/>
            <geom name="b1" type="box" size=".1 .1 .1"/>
          </body>
          <body pos="0 0 .5">
            <freejoint/>
            <geom name="b2" type="box" size=".1 .1 .1"/>
          </body>
        </worldbody>
        <contact>
          <pair geom1="b1" geom2="b2" margin="0.01"/>
        </contact>
      </mujoco>
      """
    )

  @parameterized.parameters(*_IO_TEST_MODELS)
  def test_kernel_recompilation(self, xml):
    """Test that subsequent steps do not trigger kernel recompilation."""
    _, _, m, d = test_data.fixture(xml)
    # Warm up twice so models starting with nefc=0 also exercise the solver loop.
    mjwarp.step(m, d)
    mjwarp.step(m, d)
    wp.synchronize()

    created_kernels = []
    original_init = wp.Kernel.__init__

    def _tracking_init(self_kernel, *args, **kwargs):
      res = original_init(self_kernel, *args, **kwargs)
      created_kernels.append(self_kernel.key)
      return res

    # Second step: with cache enabled, should trigger zero new kernel instantiations
    with mock.patch.object(wp.Kernel, "__init__", _tracking_init):
      mjwarp.step(m, d)
      wp.synchronize()

      self.assertEmpty(
        created_kernels,
        f"Kernels were re-created on a subsequent step call: {created_kernels}",
      )

  def test_flex_equality_sleep_error(self):
    """Verify loading flex equality with sleep raises NotImplementedError."""
    xml = """
    <mujoco>
      <worldbody>
        <body name="b1"/>
        <body name="b2"/>
      </worldbody>
      <equality>
        <weld body1="b1" body2="b2"/>
      </equality>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    mjm.eq_type[0] = mujoco.mjtEq.mjEQ_FLEX

    with self.assertRaises(NotImplementedError):
      mjwarp.put_model(mjm)

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  def test_flex_rod_hinge_map(self):
    """Verify put_model maps each 1D rod bending hinge to its flex and flex_bending address."""
    mjm, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" mass="1">
            <elasticity young="1e3" thickness="1e-2" elastic2d="bend"/>
          </flexcomp>
          <flexcomp name="rope" type="grid" count="3 1 1" spacing="0.1 0.1 0.1" pos="0 1 0" radius="0.01" dim="1" mass="1"/>
          <flexcomp name="rod" type="grid" count="4 1 1" spacing="0.1 0.1 0.1" pos="0 2 0" radius="0.01" dim="1" mass="1">
            <elasticity young="1e7"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )
    rod = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_FLEX, "rod")
    adr = mjm.flex_bendingadr[rod]
    self.assertGreater(adr, 0)
    self.assertEqual(m.nflexrodhinge, 2)
    np.testing.assert_array_equal(m.flex_rodhinge_map.numpy(), [[rod, adr + 1], [rod, adr + 1 + types.ROD_HINGE_SIZE]])
    self.assertFalse(m.has_flex_edge_stiff_damp)
    self.assertTrue(m.has_flex_stiff)
    np.testing.assert_array_equal(m.flex_stiff_possible.numpy(), [True, False, True])

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  def test_put_model_efm_chol_1d_rod_iterations_zero_and_mixed(self):
    """Verify _get_efm_data extracts lazy 1D rod effChol with iterations=0 and skips mixed 1D/2D."""
    _, _, m_rod, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="Newton" iterations="0" timestep="0.002"/>
        <worldbody>
          <flexcomp name="rod" type="grid" count="5 1 1" spacing="0.08 0.08 0.08"
                    radius="0.008" dim="1" mass="0.2">
            <pin id="0"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e6" damping="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )
    self.assertTrue(m_rod.efm_chol_active)

    _, _, m_mixed, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="CG" iterations="50" timestep="0.002"/>
        <worldbody>
          <flexcomp name="rod" type="grid" count="4 1 1" spacing="0.1 0.1 0.1"
                    pos="0 0 0.5" radius="0.008" dim="1" mass="0.2">
            <pin id="0"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e6" damping="0.01"/>
          </flexcomp>
          <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1"
                    pos="0 1 0.5" radius="0.005" dim="2" mass="0.2">
            <pin id="0"/>
            <contact selfcollide="none" contype="0" conaffinity="0"/>
            <elasticity young="1e3" elastic2d="bend" thickness="0.01"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )
    self.assertFalse(m_mixed.efm_chol_active)

  @parameterized.parameters(
    # quadratic flexes are rejected before the self-collision check
    ("trilinear", "Self-collision of interpolated flexes"),
    ("quadratic", "Quadratic flex interpolation"),
  )
  def test_flex_interp_selfcollide_error(self, dof, message):
    """Verify loading an interpolated flex with self-collision raises NotImplementedError."""
    xml = f"""
    <mujoco>
      <worldbody>
        <flexcomp type="grid" count="3 3 3" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="cube" dim="3" mass="1" radius="0.005"
                  dof="{dof}">
          <contact selfcollide="auto"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)

    with self.assertRaisesRegex(NotImplementedError, message):
      mjwarp.put_model(mjm)

  # TODO(team): remove skipIf once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  def test_flex_ipc(self):
    """Verify per-flex ipc='true' loads for 2D flexes and rejects unsupported flex types."""
    xml_2d = """
    <mujoco>
      <option integrator="discrete" solver="Newton"/>
      <worldbody>
        <flexcomp type="grid" count="3 3 1" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="cloth" dim="2" mass="1" radius="0.005">
          <contact ipc="true"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml_2d)
    m = mjwarp.put_model(mjm)
    self.assertTrue(m.has_flex_ipc)
    self.assertFalse(m.has_non_ipc_flex)
    self.assertTrue(m.has_flex_selfcollide)
    self.assertFalse(m.has_flex_selfcollide_native)
    self.assertFalse(m.has_flex_selfcollide_ipc)
    np.testing.assert_array_equal(m.flex_ipc.numpy(), [True])
    d = mjwarp.make_data(mjm)
    mjwarp.step(m, d)
    self.assertTrue(np.all(np.isfinite(d.qpos.numpy())))

    # Pure-IPC flex with static geoms skips native flex collision/EFC, while a dynamic
    # articulated geom keeps native flex-geom flags enabled and global-IPC preserves per-flex
    # flags for dynamic EnableBit.IPC toggling.
    xml_static_global = """
    <mujoco>
      <option integrator="discrete">
        <flag ipc="enable"/>
      </option>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <geom type="box" size="0.1 0.1 0.1" pos="0 0 0.1"/>
        <flexcomp type="grid" count="3 3 1" spacing="0.1 0.1 0.1"
                  pos="0 0 0.195" name="cloth" dim="2" mass="1" radius="0.005"/>
      </worldbody>
    </mujoco>
    """
    mjm_sg = mujoco.MjModel.from_xml_string(xml_static_global)
    m_sg = mjwarp.put_model(mjm_sg)
    self.assertTrue(m_sg.has_flex_geom_contact)
    self.assertTrue(m_sg.has_flex_elem_geom_contact)
    self.assertTrue(m_sg.has_flex_selfcollide)
    self.assertTrue(m_sg.has_flex_selfcollide_native)
    self.assertFalse(m_sg.has_flex_geom_contact_ipc)
    self.assertFalse(m_sg.has_flex_elem_geom_contact_ipc)
    self.assertFalse(m_sg.has_flex_selfcollide_ipc)
    d_sg = mjwarp.make_data(mjm_sg)
    d_sg.qacc.fill_(wp.inf)
    d_sg.nacon.fill_(-1)
    mjwarp.forward(m_sg, d_sg)
    self.assertEqual(d_sg.nacon.numpy()[0], 0)
    self.assertTrue(np.all(np.isfinite(d_sg.qacc.numpy())))
    m_sg.opt.enableflags &= ~int(mjwarp.EnableBit.IPC)
    mjm_sg.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_IPC)
    mjd_sg = mujoco.MjData(mjm_sg)
    mujoco.mj_forward(mjm_sg, mjd_sg)
    d_sg.qacc.fill_(wp.inf)
    d_sg.nacon.fill_(-1)
    mjwarp.forward(m_sg, d_sg)
    self.assertGreater(d_sg.nacon.numpy()[0], 0)
    self.assertEqual(d_sg.nacon.numpy()[0], mjd_sg.ncon)
    np.testing.assert_allclose(d_sg.qacc.numpy()[0], mjd_sg.qacc, rtol=1e-4, atol=1e-4)

    xml_dynamic_geom = """
    <mujoco>
      <option integrator="discrete"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <body pos="0 0 0.3">
          <joint type="slide"/>
          <geom type="capsule" size="0.02 0.05" mass="0.1"/>
        </body>
        <flexcomp type="grid" count="3 3 1" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="cloth" dim="2" mass="1" radius="0.005">
          <contact ipc="true" selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    m_dyn = mjwarp.put_model(mujoco.MjModel.from_xml_string(xml_dynamic_geom))
    self.assertTrue(m_dyn.has_flex_geom_contact)
    self.assertTrue(m_dyn.has_flex_elem_geom_contact)
    self.assertTrue(m_dyn.has_flex_geom_contact_ipc)
    self.assertTrue(m_dyn.has_flex_elem_geom_contact_ipc)

    # Mixed 3D trilinear IPC + 2D non-IPC flexes with static box: native elem-geom is 2D-only
    # (has_flex_elem_geom_3d=False), while mixed flex-flex stays native under per-flex IPC.
    xml_mixed_3d = """
    <mujoco>
      <option integrator="discrete"/>
      <worldbody>
        <geom type="box" size="0.1 0.1 0.1" pos="0 0 0.1"/>
        <flexcomp type="box" count="2 2 2" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="pad_ipc" dim="3" dof="trilinear" mass="1">
          <contact ipc="true" selfcollide="none"/>
        </flexcomp>
        <flexcomp type="grid" count="2 2 1" spacing="0.1 0.1 0.1"
                  pos="0 0 0.195" name="cloth_efc" dim="2" mass="0.4" radius="0.005">
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm_m3 = mujoco.MjModel.from_xml_string(xml_mixed_3d)
    m_m3 = mjwarp.put_model(mjm_m3)
    self.assertTrue(m_m3.has_flex_geom_contact)
    self.assertTrue(m_m3.has_flex_elem_geom_contact)
    self.assertFalse(m_m3.has_flex_elem_geom_3d)
    self.assertTrue(m_m3.has_flex_flex_contact)
    self.assertFalse(m_m3.has_flex_geom_contact_ipc)
    self.assertFalse(m_m3.has_flex_elem_geom_contact_ipc)
    self.assertFalse(m_m3.has_flex_elem_geom_3d_ipc)
    self.assertFalse(m_m3.has_flex_flex_contact_ipc)
    mjd_m3 = mujoco.MjData(mjm_m3)
    mujoco.mj_forward(mjm_m3, mjd_m3)
    d_m3 = mjwarp.make_data(mjm_m3)
    d_m3.qacc.fill_(wp.inf)
    d_m3.nacon.fill_(-1)
    mjwarp.forward(m_m3, d_m3)
    self.assertGreater(d_m3.nacon.numpy()[0], 0)
    self.assertEqual(d_m3.nacon.numpy()[0], mjd_m3.ncon)
    np.testing.assert_allclose(d_m3.qacc.numpy()[0], mjd_m3.qacc, rtol=1e-4, atol=1e-4)

    # Unsupported 1D flex with per-flex ipc="true" raises NotImplementedError.
    xml_1d = """
    <mujoco>
      <option integrator="discrete" solver="Newton"/>
      <worldbody>
        <flexcomp type="grid" count="4 1 1" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="rod" dim="1" mass="0.2" radius="0.005">
          <contact ipc="true"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    with self.assertRaisesRegex(NotImplementedError, "per-flex ipc is only supported for 2D flexes and 3D trilinear flexes"):
      mjwarp.put_model(mujoco.MjModel.from_xml_string(xml_1d))

    # Unsupported adhesive 2D flex with per-flex ipc="true" raises NotImplementedError.
    xml_adh = """
    <mujoco>
      <option integrator="discrete" solver="Newton"/>
      <worldbody>
        <flexcomp type="grid" count="3 3 1" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="cloth" dim="2" mass="1" radius="0.005">
          <contact ipc="true" adhesion="10"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    with self.assertRaisesRegex(NotImplementedError, "flex adhesion is not supported"):
      mjwarp.put_model(mujoco.MjModel.from_xml_string(xml_adh))

    # Mixed 2D flexes: valid ipc="true" alongside adhesive ipc="false" loads cleanly, while
    # toggling global EnableBit.IPC later still rejects the adhesive 2D flex.
    xml_mixed = """
    <mujoco>
      <option integrator="discrete" solver="Newton"/>
      <worldbody>
        <flexcomp type="grid" count="2 2 1" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="cloth_ipc" dim="2" mass="0.4" radius="0.005">
          <contact ipc="true"/>
        </flexcomp>
        <flexcomp type="grid" count="2 2 1" spacing="0.1 0.1 0.1"
                  pos="1 0 0.5" name="cloth_efc" dim="2" mass="0.4" radius="0.005">
          <contact ipc="false" adhesion="10"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm_mix = mujoco.MjModel.from_xml_string(xml_mixed)
    m_mix = mjwarp.put_model(mjm_mix)
    self.assertTrue(m_mix.has_flex_ipc)
    self.assertTrue(m_mix.has_non_ipc_flex)
    np.testing.assert_array_equal(m_mix.flex_ipc.numpy(), [True, False])
    self.assertEqual(m_mix.ipc_flex_error, 4)

    d_mix = mjwarp.make_data(mjm_mix)
    m_mix.opt.enableflags |= int(mjwarp.EnableBit.IPC)
    with self.assertRaisesRegex(NotImplementedError, "flex adhesion is not supported"):
      mjwarp.forward(m_mix, d_mix)

    # 3D trilinear and 2D volumetric trilinear flexes with per-flex ipc="true" load cleanly.
    xml_3d = """
    <mujoco>
      <option integrator="discrete"/>
      <worldbody>
        <flexcomp type="box" count="2 2 2" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="vol" dim="3" dof="trilinear" mass="1">
          <contact ipc="true" selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    m_3d = mjwarp.put_model(mujoco.MjModel.from_xml_string(xml_3d))
    self.assertTrue(m_3d.has_flex_ipc)
    self.assertTrue(m_3d.has_ipc_eligible_flex)
    self.assertTrue(m_3d.has_ipc_interp_flex)
    self.assertTrue(m_3d.has_flex_ipc_interp)
    self.assertFalse(m_3d.has_non_ipc_flex)
    self.assertGreater(m_3d.ipc_tri.shape[0], 0)
    self.assertGreater(m_3d.ipc_edge.shape[0], 0)
    self.assertGreater(m_3d.ipc_tet_tri.shape[0], 0)

    xml_2d_trilin = """
    <mujoco>
      <option integrator="discrete"/>
      <worldbody>
        <flexcomp type="box" count="3 3 3" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="shell" dim="2" dof="trilinear" mass="1">
          <contact ipc="true" selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    m_2d_trilin = mjwarp.put_model(mujoco.MjModel.from_xml_string(xml_2d_trilin))
    self.assertTrue(m_2d_trilin.has_flex_ipc)
    self.assertTrue(m_2d_trilin.has_ipc_interp_flex)
    self.assertTrue(m_2d_trilin.has_flex_ipc_interp)

    # Unsupported quadratic 3D and shell-cage (elastic2d) flexes with per-flex ipc="true" raise.
    xml_quad = """
    <mujoco>
      <option integrator="discrete"/>
      <worldbody>
        <flexcomp type="box" count="3 3 3" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="quad" dim="3" dof="quadratic" mass="1">
          <contact ipc="true" selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    with self.assertRaisesRegex(NotImplementedError, "Quadratic flex interpolation"):
      mjwarp.put_model(mujoco.MjModel.from_xml_string(xml_quad))

    xml_cage = """
    <mujoco>
      <option integrator="discrete"/>
      <worldbody>
        <flexcomp type="box" count="3 3 3" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="shell" dim="2" dof="trilinear" mass="1">
          <elasticity young="1e4" poisson="0.3" elastic2d="both" thickness="0.01"/>
          <contact ipc="true" selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    with self.assertRaisesRegex(NotImplementedError, "shell-cage and quadratic interpolated flexes are not supported"):
      mjwarp.put_model(mujoco.MjModel.from_xml_string(xml_cage))

    xml_capstan = """
    <mujoco>
      <option integrator="discrete" solver="Newton"/>
      <worldbody>
        <site name="s0" pos="0 0 0"/>
        <site name="peg" pos="0.3 0.2 0"/>
        <body pos="0.6 0 0">
          <joint name="j0" type="slide" axis="1 0 0"/>
          <geom size="0.05" mass="1"/>
          <site name="s1"/>
        </body>
        <flexcomp type="grid" count="2 2 1" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="cloth" dim="2" mass="0.4" radius="0.005">
          <contact ipc="true"/>
        </flexcomp>
      </worldbody>
      <tendon>
        <spatial name="rope">
          <site site="s0"/>
          <site site="peg" capstan="0.4"/>
          <site site="s1"/>
        </spatial>
      </tendon>
      <actuator>
        <motor tendon="rope"/>
      </actuator>
    </mujoco>
    """
    with self.assertRaisesRegex(NotImplementedError, "IPC is not supported with capstan friction"):
      mjwarp.put_model(mujoco.MjModel.from_xml_string(xml_capstan))

  @parameterized.parameters(
    mujoco.mjtSleepPolicy.mjSLEEP_NEVER,
    mujoco.mjtSleepPolicy.mjSLEEP_ALLOWED,
    mujoco.mjtSleepPolicy.mjSLEEP_INIT,
  )
  def test_tree_sleep_policy_error(self, policy):
    """Verify loading a model with an unsupported sleep policy raises NotImplementedError."""
    xml = """
    <mujoco>
      <worldbody>
        <body>
          <geom type="sphere" size="1"/>
          <joint type="slide"/>
        </body>
      </worldbody>
    </mujoco>
    """
    mjm, _, _, _ = test_data.fixture(xml=xml)
    mjm.tree_sleep_policy[0] = policy

    with self.assertRaises(NotImplementedError):
      mjwarp.put_model(mjm)

  @parameterized.parameters(
    ('<worldbody><camera name="c" projection="perspective" distortion="0.1"/></worldbody>', False),
    (
      '<worldbody><camera name="c" resolution="4 4"/></worldbody><sensor><rangefinder camera="c"/></sensor>',
      True,
    ),
    (
      '<worldbody><camera name="c" resolution="4 4"/><site name="s"/></worldbody><sensor><camprojection site="s" camera="c"/></sensor>',
      True,
    ),
  )
  def test_camera_lens_distortion_error(self, body_xml, set_fisheye):
    """Verify unsupported perspective distortion or fisheye sensors raise NotImplementedError."""
    xml = f"<mujoco>{body_xml}</mujoco>"
    mjm = mujoco.MjModel.from_xml_string(xml)
    if set_fisheye:
      mjm.cam_projection[0] = mujoco.mjtProjection.mjPROJ_FISHEYE
    with self.assertRaises(NotImplementedError):
      mjwarp.put_model(mjm)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.1.1"), "Requires MuJoCo >= 4.1.1")
  @parameterized.parameters(
    '<distance site1="s1" geom2="g1"/>',
    '<normal geom1="g1" site2="s1"/>',
    '<fromto site1="s1" site2="s2"/>',
  )
  def test_collision_sensor_site_error(self, sensor_xml):
    """Verify collision sensors with site endpoints raise NotImplementedError."""
    with self.assertRaises(NotImplementedError):
      test_data.fixture(
        xml=f"""
        <mujoco>
          <worldbody>
            <geom name="g1" size="0.1"/>
            <site name="s1" size="0.1"/>
            <site name="s2" pos="1 0 0" size="0.1"/>
          </worldbody>
          <sensor>
            {sensor_xml}
          </sensor>
        </mujoco>
        """
      )

  def test_reset_data_sleep(self):
    """Verify resetting sleep-related fields on a multi-world setup."""
    mjm, _, m, d = test_data.fixture(
      xml="""
    <mujoco>
      <worldbody>
        <body>
          <geom type="sphere" size="1"/>
          <joint type="slide"/>
        </body>
      </worldbody>
    </mujoco>
    """,
      nworld=2,
    )

    # Set non-default sleep states (asleep) on both worlds
    # a tree is asleep if tree_asleep >= 0
    # There is 1 tree in this model (since 1 body is dynamic)
    tree_asleep = np.array([[5], [10]], dtype=np.int32)
    wp.copy(d.tree_asleep, wp.array(tree_asleep, dtype=int))

    # Set different tree_awake, body_awake
    tree_awake = np.array([[0], [0]], dtype=np.int32)
    wp.copy(d.tree_awake, wp.array(tree_awake, dtype=int))

    body_awake = np.full((2, 2), types.SleepState.ASLEEP, dtype=np.int32)
    wp.copy(d.body_awake, wp.array(body_awake, dtype=int))

    # Reset world 0 only
    reset0 = wp.array([True, False], dtype=bool)
    mjwarp.reset_data(m, d, reset=reset0)

    # Assert world 0 sleep fields were reset to fully awake
    np.testing.assert_array_equal(
      d.tree_asleep.numpy()[0],
      [-(1 + types.MJ_MINAWAKE)],
    )
    np.testing.assert_array_equal(d.tree_awake.numpy()[0], [1])
    # Body 0 is static/world body (gets STATIC). Body 1 has slide joint (gets AWAKE).
    np.testing.assert_array_equal(
      d.body_awake.numpy()[0],
      [types.SleepState.STATIC, types.SleepState.AWAKE],
    )

    # Assert world 1 sleep fields were NOT modified
    np.testing.assert_array_equal(d.tree_asleep.numpy()[1], [10])
    np.testing.assert_array_equal(d.tree_awake.numpy()[1], [0])
    np.testing.assert_array_equal(
      d.body_awake.numpy()[1],
      [types.SleepState.ASLEEP, types.SleepState.ASLEEP],
    )

  def test_ls_parallel_deprecation(self):
    _, _, m, _ = test_data.fixture(xml="<mujoco/>")

    # Constructor with ls_parallel argument raises TypeError (unrecognized parameter)
    with self.assertRaises(TypeError):
      types.Option(timestep=wp.array([0.01], dtype=float), ls_parallel=True)

    # Accessing (reading) the fields raises AttributeError
    with self.assertRaises(AttributeError):
      _ = m.opt.ls_parallel
    with self.assertRaises(AttributeError):
      _ = m.opt.ls_parallel_min_step

    # Directly setting any value raises AttributeError
    with self.assertRaises(AttributeError):
      m.opt.ls_parallel = False
    with self.assertRaises(AttributeError):
      m.opt.ls_parallel_min_step = 0.0

    # Test that override_model raises ValueError with helpful message
    from mujoco_warp._src.io import override_model

    with self.assertRaisesRegex(ValueError, "ls_parallel was removed in MuJoCo Warp 3.9.1"):
      override_model(m, {"opt.ls_parallel": True})
    with self.assertRaisesRegex(ValueError, "ls_parallel_min_step was removed in MuJoCo Warp 3.9.1"):
      override_model(m, {"opt.ls_parallel_min_step": 0.01})

  def test_put_data_contact_batching(self):
    """Tests that contacts are batched correctly (tiled, not repeated) across worlds."""
    nworld = 2
    mjm, mjd, _, d = test_data.fixture("humanoid/humanoid.xml", keyframe=0, nworld=nworld)
    self.assertGreater(mjd.ncon, 1, "The test model must have at least 2 contacts")

    # For each contact field, verify that it is tiled correctly
    ncon = mjd.ncon
    contact_fields = [
      "dist",
      "pos",
      "frame",
      "includemargin",
      "friction",
      "solref",
      "solreffriction",
      "solimp",
      "adhesion",
      "dim",
      "geom",
    ]
    contact_fields.append("surfacevel")
    for field in contact_fields:
      val_device = getattr(d.contact, field).numpy()
      val_host = getattr(mjd.contact, field)
      for w in range(nworld):
        device_slice = val_device[w * ncon : (w + 1) * ncon].reshape(-1)
        host_slice = val_host[:ncon].reshape(-1)
        _assert_eq(device_slice, host_slice, f"{field} mismatch in world {w}")

  @parameterized.parameters(1, 2)
  def test_contact_surfacevel_roundtrip(self, nworld):
    """Tests put_data, get_data_into, and reset_data for non-zero contact.surfacevel."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <geom type="plane" size="2 2 0.01" condim="4" surfacevel="0.4 -0.2 0 0 0 1.2"/>
          <body pos="0.1 0.2 0.095">
            <freejoint/>
            <geom size="0.1" condim="4"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertEqual(mjd.ncon, 1)
    expected = mjd.contact.surfacevel[0].copy()
    self.assertFalse(np.allclose(expected, 0.0))

    surfacevel = d.contact.surfacevel.numpy()
    for w in range(nworld):
      np.testing.assert_allclose(surfacevel[w], expected, rtol=1e-5, atol=1e-5)

    if nworld == 2:
      surfacevel[1] = [-0.5, 0.3, -0.7]
      d.contact.surfacevel.assign(surfacevel)

    for w in range(nworld):
      out = mujoco.MjData(mjm)
      mjwarp.get_data_into(out, mjm, d, world_id=w)
      np.testing.assert_allclose(out.contact.surfacevel[0], surfacevel[w], rtol=1e-5, atol=1e-5)

    mjwarp.reset_data(m, d)
    np.testing.assert_array_equal(d.contact.surfacevel.numpy()[:nworld], np.zeros((nworld, 3)))

  # TODO(team): remove once mujoco >= 4.1.1 is required.
  @absltest.skipIf(
    not util_pkg.check_version("mujoco>=4.1.1"),
    "Requires MuJoCo >= 4.1.1",
  )
  def test_flex_interp_negative_success(self):
    """Test that put_model succeeds for negative flex_interp (shell elements)."""
    xml = """
    <mujoco>
      <worldbody>
        <flexcomp type="grid" count="3 3 3" spacing="0.1 0.1 0.1"
                  pos="0 0 0.5" name="cube" dim="3" mass="1" radius="0.005"
                  dof="trilinear">
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    # Modify flex_interp to be negative (simulating quad shells or unsupported order)
    mjm.flex_interp[0] = -1

    # Should succeed without NotImplementedError
    m = mjwarp.put_model(mjm)
    self.assertEqual(m.has_1d_flex, False)
    self.assertEqual(m.has_2d_flex, False)
    self.assertEqual(m.has_3d_flex, True)
    self.assertEqual(m.has_reducible_flex, True)
    self.assertEqual(m.has_reducible_flex_pair, False)

    # Single rigid flex with default selfcollide="auto" cannot self-collide.
    xml_rigid = """
    <mujoco>
      <option integrator="discrete"/>
      <worldbody>
        <body name="b">
          <freejoint/>
          <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
          <flexcomp name="r" type="grid" count="3 3 1" spacing="0.1 0.1 0.1"
                    dim="2" mass="1" radius="0.01" rigid="true"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m_rigid = mjwarp.put_model(mujoco.MjModel.from_xml_string(xml_rigid))
    self.assertEqual(m_rigid.has_reducible_flex, True)
    self.assertEqual(m_rigid.has_reducible_flex_pair, False)

  @parameterized.parameters(
    ("cylinder", "box"),
    ("cylinder", "cylinder"),
    ("cylinder", "mesh"),
    ("capsule", "cylinder"),
    ("capsule", "mesh"),
  )
  def test_supported_cylinder_multiccd_no_warning(self, geom1_type, geom2_type):
    """Tests that supported cylinder and capsule MultiCCD pairs emit no warning."""

    def _make_geom_xml(gtype: str) -> str:
      if gtype == "mesh":
        return '<geom type="mesh" mesh="m"/>'
      elif gtype in ("cylinder", "capsule"):
        return f'<geom type="{gtype}" size=".1 .1"/>'
      elif gtype == "sphere":
        return '<geom type="sphere" size=".1"/>'
      else:
        return f'<geom type="{gtype}" size=".1 .1 .1"/>'

    mesh_asset = '<mesh name="m" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>' if "mesh" in (geom1_type, geom2_type) else ""
    mjm = mujoco.MjModel.from_xml_string(
      f"""
      <mujoco>
        <asset>
          {mesh_asset}
        </asset>
        <worldbody>
          <body>
            <freejoint/>
            {_make_geom_xml(geom1_type)}
          </body>
          <body pos="0 0 .5">
            <freejoint/>
            {_make_geom_xml(geom2_type)}
          </body>
        </worldbody>
      </mujoco>
      """
    )

    with warnings.catch_warnings():
      warnings.simplefilter("error")
      mjwarp.put_model(mjm)

  @parameterized.parameters(1, 2)
  def test_make_put_data_sleep_arrays(self, nworld):
    """Tests that make_data and put_data initialize all sleep arrays consistently."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0">
          <flag sleep="enable"/>
        </option>
        <worldbody>
          <body mocap="true">
            <geom size=".1"/>
          </body>
          <body pos="1 0 0">
            <joint type="slide"/>
            <geom size=".1"/>
          </body>
          <body pos="2 0 0">
            <joint type="slide"/>
            <geom size=".1"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )

    # make_data initializes awake counts and indices without requiring a step
    d_make = mjwarp.make_data(mjm, nworld=nworld)
    for w in range(nworld):
      self.assertEqual(d_make.ntree_awake.numpy()[w], 2)
      self.assertEqual(d_make.nbody_awake.numpy()[w], 4)
      self.assertEqual(d_make.nv_awake.numpy()[w], 2)
      np.testing.assert_array_equal(d_make.body_awake_ind.numpy()[w], [0, 1, 2, 3])
      np.testing.assert_array_equal(d_make.dof_awake_ind.numpy()[w], [0, 1])

    # put_data derives body_awake, counts, and indices from tree_asleep
    mjd.tree_asleep[:] = [0, -(1 + types.MJ_MINAWAKE)]
    d_put = mjwarp.put_data(mjm, mjd, nworld=nworld)
    for w in range(nworld):
      self.assertEqual(d_put.ntree_awake.numpy()[w], 1)
      self.assertEqual(d_put.nbody_awake.numpy()[w], 3)
      self.assertEqual(d_put.nv_awake.numpy()[w], 1)
      np.testing.assert_array_equal(
        d_put.body_awake.numpy()[w],
        [types.SleepState.STATIC, types.SleepState.AWAKE, types.SleepState.ASLEEP, types.SleepState.AWAKE],
      )
      np.testing.assert_array_equal(d_put.body_awake_ind.numpy()[w, :3], [0, 1, 3])
      np.testing.assert_array_equal(d_put.dof_awake_ind.numpy()[w, :1], [1])

    if nworld == 2:
      qvel = d_put.qvel.numpy()
      qvel[1, 0] = 1.0
      d_put.qvel.assign(qvel)
    mjwarp.step(m, d_put)
    self.assertEqual(d_put.tree_awake.numpy()[0, 0], 0)
    if nworld == 2:
      self.assertEqual(d_put.tree_awake.numpy()[1, 0], 1)
      self.assertFalse(np.allclose(d_put.qpos.numpy()[0], d_put.qpos.numpy()[1]))

  def test_get_data_into_nu_zero_nJmom(self):
    """get_data_into copies actuator_moment when nu == 0 and nJmom > 0."""
    mjm, mjd, _, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <body>
            <joint name="j0"/>
            <geom size="0.1"/>
          </body>
        </worldbody>
        <actuator>
          <dcmotor joint="j0" gear="2" motorconst="1" resistance="1" input="none"/>
        </actuator>
      </mujoco>
      """
    )
    self.assertEqual(mjm.nu, 0)
    self.assertEqual(mjm.nactuator, 1)
    self.assertEqual(mjm.nJmom, 1)

    result = mujoco.MjData(mjm)
    mjwarp.get_data_into(result, mjm, d)
    _assert_eq(result.moment_colind, mjd.moment_colind, "moment_colind")
    _assert_eq(result.actuator_moment, mjd.actuator_moment, "actuator_moment")

  @parameterized.parameters(1, 2)
  def test_plastic_io_and_reset(self, nworld):
    """Tests tendon_tree*, plastic I/O roundtrip, reset_data, and reset_data_keyframe."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option gravity="0 0 0" timestep="0.005"/>
        <worldbody>
          <site name="sw"/>
          <body name="m0" mocap="true">
            <site name="sm"/>
          </body>
          <body name="b0">
            <joint name="j_slide" type="slide" axis="1 0 0" stiffness="20" springref="0.1" springyield="0.05"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
          <body name="b1" pos="0 1 0">
            <joint name="j_hinge" stiffness="15" springref="-0.2" springyield="0.08"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
          <body name="b2" pos="0 2 0">
            <joint name="j_ball" type="ball" stiffness="12" springyield="0.06"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
          <body name="b3" pos="0 3 0">
            <joint name="j_slide2" type="slide" axis="1 0 0"/>
            <geom size="0.1" mass="1" contype="0" conaffinity="0"/>
          </body>
          <flexcomp name="tet" type="direct" dim="3" mass="1"
                    point="2 0 0  3 0 0  2 1 0  2 0 1" element="0 1 2 3">
            <contact contype="0" conaffinity="0" selfcollide="none"/>
            <elasticity young="500" poisson="0.25" yield="0.04"/>
            <pin id="0 1 2"/>
          </flexcomp>
        </worldbody>
        <tendon>
          <spatial name="t0" stiffness="20" springlength="0 0.05" springyield="0.02">
            <site site="sw"/>
            <site site="sm"/>
          </spatial>
          <fixed name="t1" stiffness="20" springlength="0.02 0.08" springyield="0.02">
            <joint joint="j_slide" coef="1"/>
          </fixed>
          <fixed name="t2" stiffness="20" springlength="0.03 0.09" springyield="0.02">
            <joint joint="j_slide" coef="1"/>
            <joint joint="j_hinge" coef="1"/>
          </fixed>
          <fixed name="t3" stiffness="20" springlength="0.04 0.1" springyield="0.02">
            <joint joint="j_slide" coef="1"/>
            <joint joint="j_hinge" coef="1"/>
            <joint joint="j_slide2" coef="0.5"/>
          </fixed>
        </tendon>
        <keyframe>
          <key qpos="0.25 -0.3 0.98 0.15 0.12 -0.05  0.1  0.1 -0.15 0.25"
               plastic="0.2 -0.25 1 0 0 0  0 0.06  0.03 0.09  0.04 0.1  0.05 0.11  0.01 0.02 -0.01 0.0 0.01 -0.02"/>
          <key qpos="0.0 0.0 1 0 0 0  0  0 0 0"/>
        </keyframe>
      </mujoco>
      """,
      nworld=nworld,
    )

    # Verify tendon_treenum and tendon_treeid match MuJoCo across 0/1/2/3-tree tendons.
    np.testing.assert_array_equal(m.tendon_treenum.numpy(), [0, 1, 2, 3])
    np.testing.assert_array_equal(m.tendon_treenum.numpy(), mjm.tendon_treenum)
    np.testing.assert_array_equal(m.tendon_treeid.numpy(), mjm.tendon_treeid)

    # make_data initializes plastic identically to MjData(mjm).
    mjd_fresh = mujoco.MjData(mjm)
    d_make = mjwarp.make_data(mjm, nworld=nworld)
    p_make = d_make.plastic.numpy()
    for w in range(nworld):
      _assert_eq(p_make[w], mjd_fresh.plastic, f"make_data_plastic_w{w}")

    # put_data and get_data_into roundtrip distinct per-world plastic states.
    custom = np.zeros((nworld, mjm.nplastic), dtype=np.float32)
    for w in range(nworld):
      custom[w] = 0.05 * (w + 1) + 0.01 * np.arange(mjm.nplastic, dtype=np.float32)
    d.plastic.assign(custom)
    for w in range(nworld):
      mjd_dst = mujoco.MjData(mjm)
      mjd_dst.plastic[:] = np.inf
      mjwarp.get_data_into(mjd_dst, mjm, d, world_id=w)
      _assert_eq(mjd_dst.plastic, custom[w], f"get_data_into_plastic_w{w}")

    # Full reset_data overwrites poisoned plastic with MuJoCo reset values.
    d.plastic.fill_(wp.inf)
    mujoco.mj_resetData(mjm, mjd)
    mjwarp.reset_data(m, d)
    p_reset = d.plastic.numpy()
    for w in range(nworld):
      _assert_eq(p_reset[w], mjd.plastic, f"reset_data_plastic_w{w}")

    # Per-world reset mask resets only world 0 and leaves world 1 untouched.
    if nworld == 2:
      d.plastic.assign(custom)
      mjwarp.reset_data(m, d, reset=wp.array([True, False], dtype=bool))
      p_masked = d.plastic.numpy()
      _assert_eq(p_masked[0], mjd.plastic, "reset_mask_w0")
      _assert_eq(p_masked[1], custom[1], "reset_mask_w1_untouched")

    # reset_data_keyframe handles explicit, default, and out-of-bounds keys.
    for key in (0, 1):
      d.plastic.fill_(wp.inf)
      mujoco.mj_resetDataKeyframe(mjm, mjd, key)
      mjwarp.reset_data_keyframe(m, d, key)
      p_key = d.plastic.numpy()
      for w in range(nworld):
        _assert_eq(p_key[w], mjd.plastic, f"reset_keyframe_{key}_w{w}")

    if nworld == 2:
      d.plastic.assign(custom)
      mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
      mjwarp.reset_data_keyframe(m, d, wp.array([0, -1], dtype=int))
      p_key_arr = d.plastic.numpy()
      _assert_eq(p_key_arr[0], mjd.plastic, "reset_keyframe_array_w0")
      _assert_eq(p_key_arr[1], custom[1], "reset_keyframe_array_w1_untouched")

      # Batched qpos_spring and tendon_lengthspring initialize distinct per-world plastic on reset.
      m_batched = mjwarp.put_model(mjm, batch_sizes={"qpos_spring": 2, "tendon_lengthspring": 2})
      qpos_spring = m_batched.qpos_spring.numpy().copy()
      qpos_spring[1, 0] = 0.42
      qpos_spring[1, 1] = -0.37
      m_batched.qpos_spring.assign(qpos_spring)
      ten_ls = m_batched.tendon_lengthspring.numpy().copy()
      ten_ls[1, 1] = [0.15, 0.25]
      m_batched.tendon_lengthspring.assign(ten_ls)

      d_batched = mjwarp.make_data(mjm, nworld=2)
      d_batched.plastic.fill_(wp.inf)
      mjwarp.reset_data(m_batched, d_batched)
      p_batched = d_batched.plastic.numpy()
      _assert_eq(p_batched[0, 0], qpos_spring[0, 0], "batched_reset_jnt0_w0")
      _assert_eq(p_batched[1, 0], 0.42, "batched_reset_jnt0_w1")
      _assert_eq(p_batched[1, 1], -0.37, "batched_reset_jnt1_w1")
      t1_adr = int(mjm.tendon_plasticadr[1])
      _assert_eq(p_batched[1, t1_adr : t1_adr + 2], np.array([0.15, 0.25]), "batched_reset_ten1_w1")
      self.assertFalse(np.allclose(p_batched[0], p_batched[1]))

  @parameterized.parameters(1, 2)
  def test_speculative_enable_and_contact_roundtrip(self, nworld):
    """Tests EnableBit.SPECULATIVE mapping and put_data/get_data_into contact round-trip."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option timestep="0.01" gravity="0 0 0">
          <flag speculative="enable"/>
        </option>
        <worldbody>
          <geom name="wall" type="box" size="1 1 0.02"/>
          <body pos="-0.3 0 0.25">
            <freejoint/>
            <geom size="0.04"/>
          </body>
          <body pos="0.3 0 0.15">
            <freejoint/>
            <geom size="0.04" gap="0.20"/>
          </body>
        </worldbody>
      </mujoco>
      """,
      nworld=nworld,
    )
    self.assertTrue(bool(m.opt.enableflags & int(types.EnableBit.SPECULATIVE)))

    # World 0: ball 0 approaches wall (speculative, dist > margin), ball 1 is in gap (exclude 1)
    # World 1: ball 0 moves away (only ball 1 in-gap contact)
    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qvel[0, 2] = -50.0
    if nworld == 2:
      qvel[1, 2] = 50.0
    d.qvel.assign(qvel)
    d.qacc.fill_(wp.inf)
    d.nacon.zero_()
    d.contact.dist.fill_(wp.inf)
    d.contact.type.fill_(-1)
    mjwarp.forward(m, d)

    # Verify get_data_into sets exclude == 0 for speculative and exclude == 1 for in-gap contact
    mjd_out = mujoco.MjData(mjm)
    mjwarp.get_data_into(mjd_out, mjm, d)
    self.assertEqual(mjd_out.ncon, 2)
    excludes = {
      tuple(sorted((int(mjd_out.contact[i].geom[0]), int(mjd_out.contact[i].geom[1])))): int(mjd_out.contact[i].exclude)
      for i in range(mjd_out.ncon)
    }
    self.assertEqual(excludes[(0, 1)], 0)
    self.assertEqual(excludes[(0, 2)], 1)

    # Verify put_data preserves ContactType.SPECULATIVE from MjData and omits it for in-gap contacts
    mjd.qvel[:] = qvel[0]
    mujoco.mj_forward(mjm, mjd)
    d_round = mjwarp.put_data(mjm, mjd, nworld=nworld)
    nacon_r = int(d_round.nacon.numpy()[0])
    self.assertEqual(nacon_r, 2 * nworld)
    geoms_r = d_round.contact.geom.numpy()[:nacon_r]
    types_r = d_round.contact.type.numpy()[:nacon_r]
    worlds_r = d_round.contact.worldid.numpy()[:nacon_r]
    for w in range(nworld):
      w_types = {
        tuple(sorted((int(geoms_r[i, 0]), int(geoms_r[i, 1])))): int(types_r[i])
        for i in range(nacon_r)
        if int(worlds_r[i]) == w
      }
      self.assertTrue(bool(w_types[(0, 1)] & int(types.ContactType.SPECULATIVE)))
      self.assertFalse(bool(w_types[(0, 2)] & int(types.ContactType.SPECULATIVE)))

    if nworld == 2:
      # World 0 has 2 contacts (speculative + in-gap), world 1 has 1 contact (in-gap only)
      nacon = int(d.nacon.numpy()[0])
      worldids = d.contact.worldid.numpy()[:nacon]
      self.assertEqual(int(np.sum(worldids == 0)), 2)
      self.assertEqual(int(np.sum(worldids == 1)), 1)
      self.assertFalse(np.allclose(d.qacc.numpy()[0], d.qacc.numpy()[1]))

  @parameterized.parameters(1, 2)
  def test_flexvert_lambda_io_sync(self, nworld):
    """Test that get_data and reset_data_keyframe handle flexvert_lambda and flexvert_conage."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <worldbody>
          <flexcomp name="cloth" type="grid" count="2 2 1" spacing=".1 .1 .1" radius=".01" dim="2" mass=".1">
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
        <keyframe>
          <key time="0"/>
        </keyframe>
      </mujoco>
      """,
      nworld=nworld,
    )

    test_lambda = np.array([[1.5 + w, 2.5 + w, 3.5 + w, 4.5 + w] for w in range(nworld)], dtype=np.float32)
    test_conage = np.array([[-1 + w, 0 + w, 2 + w, 5 + w] for w in range(nworld)], dtype=np.int32)
    d.flexvert_lambda.assign(test_lambda)
    d.flexvert_conage.assign(test_conage)

    for w in range(nworld):
      mjd.flexvert_lambda.fill(np.inf)
      mjd.flexvert_conage.fill(-1)
      io.get_data_into(mjd, mjm, d, world_id=w)
      np.testing.assert_allclose(mjd.flexvert_lambda, test_lambda[w], atol=1e-5)
      np.testing.assert_array_equal(mjd.flexvert_conage, test_conage[w])

    # Keyframe reset clears flexvert_lambda and flexvert_conage
    mjwarp.reset_data_keyframe(m, d, 0)
    np.testing.assert_array_equal(d.flexvert_lambda.numpy(), np.zeros_like(test_lambda))
    np.testing.assert_array_equal(d.flexvert_conage.numpy(), np.zeros_like(test_conage))

  def test_ipc_static_geom_feature_bounds(self):
    """Test that put_model computes tight static-geom IPC corner/edge bounds."""
    _, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <asset>
          <mesh name="tet" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
        </asset>
        <worldbody>
          <geom size=".05"/>
          <geom type="box" size=".1 .1 .1"/>
          <geom type="capsule" size=".05 .1"/>
          <geom type="mesh" mesh="tet"/>
          <geom size=".05" contype="0" conaffinity="0"/>
          <geom type="box" size=".1 .1 .1" contype="0" conaffinity="0"/>
          <body pos="1 0 0">
            <geom size=".05"/>
          </body>
          <body pos="0 0 1">
            <freejoint/>
            <geom size=".05"/>
            <geom type="mesh" mesh="tet"/>
          </body>
        </worldbody>
      </mujoco>
      """,
    )
    # Static colliding geoms: 2 spheres (2, 0) + box (8, 12) + capsule (2, 1) + tet mesh (4, 12)
    self.assertEqual(m.ipc_max_ngv, 2 + 8 + 2 + 4)
    self.assertEqual(m.ipc_max_nge, 12 + 1 + 12)

  @parameterized.parameters(
    ("max", types.FricMix.MAX, "mjFRICMIX_MAX"),
    ("geometric", types.FricMix.GEOMETRIC, "mjFRICMIX_GEOMETRIC"),
    ("min", types.FricMix.MIN, "mjFRICMIX_MIN"),
  )
  def test_fricmix(self, name, mjw_val, mj_name):
    """Tests that opt.fricmix matches mjModel and supports override_model."""
    mj_val = getattr(mujoco.mjtFricMix, mj_name)
    mjm, _, m, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <option fricmix="{name}"/>
        <worldbody>
          <geom size="0.1"/>
        </worldbody>
      </mujoco>
      """
    )

    self.assertEqual(mjw_val, mj_val)
    self.assertEqual(m.opt.fricmix, mjw_val)
    self.assertEqual(m.opt.fricmix, mjm.opt.fricmix)
    io.override_model(m, {"opt.fricmix": "min"})
    self.assertEqual(m.opt.fricmix, types.FricMix.MIN)

  @parameterized.parameters(
    ("average", types.SolMix.AVERAGE, "mjSOLMIX_AVERAGE"),
    ("series", types.SolMix.SERIES, "mjSOLMIX_SERIES"),
  )
  def test_solmix(self, name, mjw_val, mj_name):
    """Tests that opt.solmix matches mjModel and supports override_model."""
    mjm, _, m, _ = test_data.fixture(
      xml=f"""
      <mujoco>
        <option solmix="{name}"/>
        <worldbody>
          <geom size="0.1"/>
        </worldbody>
      </mujoco>
      """
    )

    self.assertEqual(mjw_val, getattr(mujoco.mjtSolMix, mj_name))
    self.assertEqual(m.opt.solmix, mjw_val)
    self.assertEqual(m.opt.solmix, mjm.opt.solmix)
    io.override_model(m, {"opt.solmix": "series"})
    self.assertEqual(m.opt.solmix, types.SolMix.SERIES)
    io.override_model(m, {"opt.solmix": "average"})
    self.assertEqual(m.opt.solmix, types.SolMix.AVERAGE)

  def test_h_perm_rigid_last_and_gate(self):
    """Tests static rigid-last RCM H permutation, pinned-vertex classification, and gate."""
    mjm, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option cone="elliptic" integrator="discrete"/>
        <worldbody>
          <geom type="plane" size="2 2 .1"/>
          <body name="hand" pos="0 0 .5">
            <joint name="lift" type="slide"/>
            <geom type="box" size=".1 .05 .02" mass="1"/>
            <body name="right_gripper" pos=".1 0 -.1">
              <joint name="right" type="slide" axis="-1 0 0"/>
              <geom type="box" size=".01 .05 .05" mass="1"/>
              <flexcomp name="rf" type="box" count="4 3 3" spacing=".03 .03 .03"
                        pos="-.05 0 -.05" dim="3" mass=".5">
                <edge equality="true"/>
                <pin id="0 1 2 3 4 5 6 7 8"/>
              </flexcomp>
            </body>
            <body name="left_gripper" pos="-.1 0 -.1">
              <joint name="left" type="slide" axis="1 0 0"/>
              <geom type="box" size=".01 .05 .05" mass="1"/>
              <flexcomp name="lf" type="box" count="4 3 3" spacing=".03 .03 .03"
                        pos=".05 0 -.05" dim="3" mass=".5">
                <edge equality="true"/>
                <pin id="0 1 2 3 4 5 6 7 8"/>
              </flexcomp>
            </body>
          </body>
          <body name="box" pos="0 0 .06">
            <freejoint/>
            <geom type="box" size=".04 .04 .04" mass=".5"/>
          </body>
        </worldbody>
        <equality>
          <joint joint1="right" joint2="left"/>
        </equality>
      </mujoco>
      """
    )
    self.assertGreater(m.nv, types.SPARSE_BLOCK_CHOLESKY_DIM)
    self.assertTrue(m.has_h_perm)

    h_perm = m.h_perm.numpy()
    h_invperm = m.h_invperm.numpy()
    arange = np.arange(m.nv, dtype=np.int32)
    np.testing.assert_array_equal(h_perm[h_invperm], arange)
    np.testing.assert_array_equal(h_invperm[h_perm], arange)

    # Rigid DOFs (lift, right, left, and trailing freejoint box) must all precede flex vertex DOFs.
    # Pinned flex vertices point to right_gripper/left_gripper (body_dofnum=1) and must stay rigid.
    rigid_dofs = [
      d for d in range(mjm.nv) if not (mjm.body_dofnum[mjm.dof_bodyid[d]] == 3 and mjm.body_jntnum[mjm.dof_bodyid[d]] == 3)
    ]
    flex_dofs = [d for d in range(mjm.nv) if d not in rigid_dofs]
    self.assertEqual(len(rigid_dofs), 9)
    self.assertTrue(np.all(h_perm[rigid_dofs] < len(rigid_dofs)))
    self.assertTrue(np.all(h_perm[flex_dofs] >= len(rigid_dofs)))

    # A regular strip flex already ordered along its length does not pass the 0.85 tile-GEMM gate.
    _, _, m_strip, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <flexcomp name="strip" type="grid" count="20 2 1" spacing=".05 .05 .05" dim="2" mass=".5">
            <elasticity young="1e4" poisson="0.3"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )
    self.assertGreater(m_strip.nv, types.SPARSE_BLOCK_CHOLESKY_DIM)
    self.assertFalse(m_strip.has_h_perm)
    np.testing.assert_array_equal(m_strip.h_perm.numpy(), np.arange(m_strip.nv, dtype=np.int32))
    np.testing.assert_array_equal(m_strip.h_invperm.numpy(), np.arange(m_strip.nv, dtype=np.int32))

    # Non-flex model (nv > 96) stays identity.
    link = '<body><joint axis="0 1 0"/><geom size=".1" contype="0" conaffinity="0"/>'
    links = link * 36 + "</body>" * 36
    _, _, m_rigid, _ = test_data.fixture(xml=f"<mujoco><worldbody>{links}{links}{links}</worldbody></mujoco>")
    self.assertGreater(m_rigid.nv, types.SPARSE_BLOCK_CHOLESKY_DIM)
    self.assertFalse(m_rigid.has_h_perm)
    np.testing.assert_array_equal(m_rigid.h_perm.numpy(), np.arange(m_rigid.nv, dtype=np.int32))

    # Small flex (nv <= 96) stays identity.
    _, _, m_small, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete"/>
        <worldbody>
          <flexcomp name="f" type="box" count="3 3 3" spacing=".05 .05 .05" dim="3" mass=".5">
            <edge equality="true"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )
    self.assertLessEqual(m_small.nv, types.SPARSE_BLOCK_CHOLESKY_DIM)
    self.assertFalse(m_small.has_h_perm)
    np.testing.assert_array_equal(m_small.h_perm.numpy(), np.arange(m_small.nv, dtype=np.int32))

  def test_put_model_pinned_trilinear_flex(self):
    """Tests that put_model/put_data do not collide remapped pinned flex nodes."""
    mjm, _, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" solver="Newton"/>
        <worldbody>
          <body name="column_0" pos=".7 .4 .5">
            <geom type="box" size=".1 .1 .5"/>
            <flexcomp name="left" type="box" pos="-.24 0 .1" dim="3" spacing=".03 .01 .01"
                      radius=".001" mass=".5" dof="trilinear">
              <edge equality="strain"/>
              <contact selfcollide="none"/>
              <pin id="4 5 6 7"/>
            </flexcomp>
          </body>
          <body name="column_1" pos="-.7 .4 .5">
            <geom type="box" size=".1 .1 .5"/>
            <flexcomp name="right" type="box" pos=".24 0 .1" dim="3" spacing=".03 .01 .01"
                      radius=".001" mass=".5" dof="trilinear">
              <edge equality="strain"/>
              <contact selfcollide="none"/>
              <pin id="0 1 2 3"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """
    )

    self.assertEqual(m.nflex, mjm.nflex)
    self.assertEqual(m.nefmK, 0)
    self.assertEqual(d.qpos.shape, (1, mjm.nq))
    _, _, flex_interp_assemblable, efm_general_csr, _ = io._efm_flex_flags(mjm)
    efm_d = io._get_efm_data(mjm, efm_general_csr, flex_interp_assemblable)
    self.assertIsNotNone(efm_d)
    self.assertEqual(efm_d.ncon, 0)
    self.assertEqual(efm_d.nefc, 0)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan(self):
    """Tests capstan friction fields of put_model, put_data and make_data."""
    mjm, mjd, m, d = test_data.fixture("tendon/capstan.xml", nworld=2)

    capblock = np.nonzero(mjm.tendon_capnum > 0)[0]
    self.assertEqual(m.ncap, mjm.ncap)
    self.assertEqual(m.nJtenslip, mjm.nJtenslip)
    self.assertEqual(m.ncapblock, capblock.size)
    np.testing.assert_array_equal(m.capblock_tendonid.numpy(), capblock)
    for field in ("tendon_tensionref", "tendon_capadr", "tendon_capnum", "tendon_slipadr", "cap_tendonid"):
      np.testing.assert_array_equal(getattr(m, field).numpy(), getattr(mjm, field), field)
    np.testing.assert_allclose(m.wrap_capstan.numpy()[0], mjm.wrap_capstan)

    # put_data: capstan arrays and the block layout of the rows MuJoCo instantiated
    for field in ("ten_Jslip", "cap_beta", "cap_weight"):
      np.testing.assert_allclose(getattr(d, field).numpy()[1], getattr(mjd, field), rtol=1e-6, atol=1e-6, err_msg=field)
    is_cap = mjd.efc_type[: mjd.nefc] == types.ConstraintType.FRICTION_CAPSTAN
    rows = {mjd.efc_id[r]: r for r in np.nonzero(is_cap)[0]}
    efcadr = d.capblock_efcadr.numpy()
    blk_num = d.capblock_num.numpy()
    beta = d.capblock_beta.numpy()
    for i, t in enumerate(capblock):
      adr, num = mjm.tendon_capadr[t], mjm.tendon_capnum[t]
      present = [adr + k for k in range(num) if adr + k in rows]
      self.assertEqual(efcadr[1, i], rows[present[0]] if present else -1)
      self.assertEqual(blk_num[1, i], len(present))
      for k, c in enumerate(present):
        self.assertAlmostEqual(beta[1, i, k], mjd.cap_beta[c], places=6)
      np.testing.assert_array_equal(beta[1, i, len(present) :], 0.0)
    self.assertIn(-1, efcadr[1])
    self.assertTrue((efcadr[1] >= 0).any())

    d = mjwarp.make_data(mjm, nworld=2)
    np.testing.assert_array_equal(d.capblock_efcadr.numpy(), -1)
    np.testing.assert_array_equal(d.capblock_num.numpy(), 0)
    self.assertEqual(d.ten_Jslip.shape, (2, mjm.nJtenslip))
    self.assertEqual(d.capblock_beta.shape, (2, capblock.size))

    # get_data_into copies ten_Jslip, cap_beta, cap_weight, and ten_tref for the selected world
    expect = {}
    for field in ("ten_Jslip", "cap_beta", "cap_weight", "ten_tref"):
      arr = getattr(d, field).numpy()
      w_vals = np.arange(1, arr.size + 1, dtype=np.float32).reshape(arr.shape) * 0.25
      getattr(d, field).assign(w_vals)
      expect[field] = w_vals
    mjd_out = mujoco.MjData(mjm)
    for field in ("ten_Jslip", "cap_beta", "cap_weight", "ten_tref"):
      getattr(mjd_out, field)[:] = -999.0
    mjwarp.get_data_into(mjd_out, mjm, d, world_id=1)
    for field in ("ten_Jslip", "cap_beta", "cap_weight", "ten_tref"):
      np.testing.assert_array_equal(getattr(mjd_out, field), expect[field][1], err_msg=field)
      self.assertFalse(np.allclose(expect[field][0], expect[field][1]), field)

    # Multi-bend zero-slip bend: keep cap_beta > 0 when another bend slips, zero all when none slip.
    mjd_z = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd_z)
    b_t = int(capblock[0])  # branch tendon (2 bends)
    b_adr, b_nnz, b_sadr = mjm.tendon_capadr[b_t], mjm.ten_J_rownnz[b_t], mjm.tendon_slipadr[b_t]
    mjd_z.ten_Jslip[b_sadr : b_sadr + b_nnz] = 0.0
    _, _, beta_one, _ = io._capblock_data(mjm, mjd_z, mjd_z.nefc)
    np.testing.assert_allclose(beta_one[0, :2], mjd_z.cap_beta[b_adr : b_adr + 2], rtol=1e-6)
    mjd_z.ten_Jslip[b_sadr + b_nnz : b_sadr + 2 * b_nnz] = 0.0
    _, _, beta_none, _ = io._capblock_data(mjm, mjd_z, mjd_z.nefc)
    np.testing.assert_array_equal(beta_none[0, :2], 0.0)

  # TODO(team): remove once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_reset_data(self):
    """Tests that reset_data clears actuator_force and resets capblock_efcadr when ncap > 0."""
    xml = """
    <mujoco>
      <worldbody>
        <site name="s0" pos="0 0 0"/>
        <site name="peg" pos="0.3 0.2 0"/>
        <body pos="0.6 0 0">
          <joint name="j0" type="slide" axis="1 0 0"/>
          <geom size="0.05" mass="1"/>
          <site name="s1"/>
        </body>
      </worldbody>
      <tendon>
        <spatial name="rope">
          <site site="s0"/>
          <site site="peg" capstan="0.4"/>
          <site site="s1"/>
        </spatial>
      </tendon>
      <actuator>
        <motor tendon="rope"/>
      </actuator>
    </mujoco>
    """
    mjm, _, m, d = test_data.fixture(xml=xml, nworld=2)
    d.actuator_force.assign(np.array([[-10.0], [-7.0]], dtype=np.float32))
    d.ten_tref.assign(np.array([[4.0], [9.0]], dtype=np.float32))
    d.capblock_efcadr.assign(np.array([[3], [5]], dtype=np.int32))

    # Partial reset clears world 0 (no leak into inverse ten_tref) while preserving world 1.
    mjwarp.reset_data(m, d, reset=wp.array([True, False], dtype=bool))
    np.testing.assert_array_equal(d.actuator_force.numpy(), [[0.0], [-7.0]])
    np.testing.assert_array_equal(d.ten_tref.numpy(), [[0.0], [9.0]])
    np.testing.assert_array_equal(d.capblock_efcadr.numpy(), [[-1], [5]])
    mjd = mujoco.MjData(mjm)
    mujoco.mj_inverse(mjm, mjd)
    d.ten_tref.fill_(-999.0)
    mjwarp.inverse(m, d)
    np.testing.assert_allclose(d.ten_tref.numpy()[:, 0], [float(mjd.ten_tref[0]), 7.0], atol=1e-5)

    # Full reset clears both worlds, including zero-input actuators (nu = 0 < nactuator = 1).
    mjwarp.reset_data(m, d)
    np.testing.assert_array_equal(d.actuator_force.numpy(), 0.0)
    np.testing.assert_array_equal(d.ten_tref.numpy(), 0.0)
    np.testing.assert_array_equal(d.capblock_efcadr.numpy(), -1)

    _, _, m_u, d_u = test_data.fixture(
      xml=xml.replace('<motor tendon="rope"/>', '<dcmotor tendon="rope" gear="3" motorconst="2" resistance="1" input="none"/>'),
      nworld=2,
    )
    self.assertEqual((m_u.nu, m_u.nactuator), (0, 1))
    d_u.actuator_force.fill_(-5.0)
    d_u.capblock_efcadr.fill_(2)
    mjwarp.reset_data(m_u, d_u)
    np.testing.assert_array_equal(d_u.actuator_force.numpy(), 0.0)
    np.testing.assert_array_equal(d_u.capblock_efcadr.numpy(), -1)

  # TODO(team): remove version check once mujoco >= 4.2.0 is required
  @parameterized.parameters("4.1.0", "4.2.0.dev1044170845")
  def test_capstan_absent_mujoco_4_1_0(self, version):
    """put_model, make_data, put_data and get_data_into work without capstan fields."""
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <worldbody>
          <site name="s0"/>
          <body pos="1 0 0">
            <joint type="slide" axis="1 0 0"/>
            <geom size=".1"/>
            <site name="s1"/>
          </body>
        </worldbody>
        <tendon>
          <spatial frictionloss="1"><site site="s0"/><site site="s1"/></spatial>
        </tendon>
      </mujoco>
    """)
    mjd = mujoco.MjData(mjm)
    mjd.qvel[0] = 1.0
    mujoco.mj_forward(mjm, mjd)

    check_version = util_pkg.check_version

    def check_version_old(spec, installed=None):
      if installed is None and spec.startswith("mujoco>="):
        return util_pkg._parse_version(version) >= util_pkg._parse_version(spec[len("mujoco>=") :])
      return check_version(spec, installed=installed)

    def missing(self):
      raise AttributeError

    capstan_model = (
      "ncap",
      "nJtenslip",
      "tendon_tensionref",
      "tendon_capadr",
      "tendon_capnum",
      "tendon_slipadr",
      "wrap_capstan",
      "cap_tendonid",
    )
    capstan_data = ("ten_tref", "ten_Jslip", "cap_beta", "cap_weight")
    with contextlib.ExitStack() as stack:
      stack.enter_context(mock.patch.object(util_pkg, "check_version", check_version_old))
      stack.enter_context(mock.patch.object(io, "_MUJOCO_4_1_1", check_version_old("mujoco>=4.1.1")))
      for cls, names in ((mujoco.MjModel, capstan_model), (mujoco.MjData, capstan_data)):
        for name in names:
          stack.enter_context(mock.patch.object(cls, name, property(missing), create=True))
      self.assertFalse(hasattr(mjm, "ncap"))
      m = mjwarp.put_model(mjm)
      mjwarp.make_data(mjm)
      d = mjwarp.put_data(mjm, mjd)
      mjwarp.forward(m, d)
      mjwarp.get_data_into(mujoco.MjData(mjm), mjm, d)
    self.assertEqual(m.ncap, 0)
    self.assertEqual(m.ncapblock, 0)
    np.testing.assert_allclose(d.qacc.numpy()[0], mjd.qacc, atol=1e-5)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_not_implemented(self):
    """Tests that unsupported options with capstan friction raise NotImplementedError."""
    mjm, _, m, d = test_data.fixture("tendon/capstan.xml")
    mjm.opt.noslip_iterations = 2
    with self.assertRaisesRegex(NotImplementedError, "noslip"):
      mjwarp.put_model(mjm)
    mjm.opt.noslip_iterations = 0
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_IPC
    with self.assertRaisesRegex(NotImplementedError, "IPC is not supported with capstan friction"):
      mjwarp.put_model(mjm)
    m.opt.integrator = mjwarp.IntegratorType.DISCRETE
    m.opt.enableflags |= mjwarp.EnableBit.IPC
    with self.assertRaisesRegex(NotImplementedError, "IPC is not supported with capstan friction"):
      mjwarp.forward(m, d)

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  def test_capstan_default_njmax(self):
    """make_data defaults reserve capstan rows so contact+capstan models do not overflow nefc."""
    balls = "".join(
      f'<body pos="{0.3 * i} 0 0.049"><joint type="slide" axis="0 0 1"/><geom size="0.05" mass="1"/></body>' for i in range(6)
    )
    pegs = "".join(f'<site name="p{k}" pos="{0.1 * (k + 1)} {0.1 * (k % 2)} 1"/>' for k in range(5))
    mid = "".join(f'<site site="p{k}" capstan="0.35"/>' for k in range(5))
    tendons = "".join(f'<spatial stiffness="50"><site site="s0"/>{mid}<site site="s1"/></spatial>' for _ in range(10))
    mjm = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <worldbody>
        <geom type="plane" size="5 5 0.1"/>
        {balls}
        <site name="s0" pos="0 0 1"/>
        {pegs}
        <body pos="0.7 0 1"><joint type="slide" axis="1 0 0"/><geom size="0.02" mass="1"/><site name="s1"/></body>
      </worldbody>
      <tendon>{tendons}</tendon>
    </mujoco>
    """)
    self.assertEqual((mjm.ncap, io._default_njmax(mjm)), (50, 128))
    m = mjwarp.put_model(mjm)
    d = mjwarp.make_data(mjm, nworld=2)
    self.assertEqual(d.njmax, 128)
    mjwarp.step(m, d)
    self.assertGreater(int(d.nefc.numpy().max()), 64)
    self.assertEqual(int(d.overflow.numpy().max()), 0)

  @staticmethod
  def _capstan_partial_block_xml(jacobian, solver_, omitted, full_second=False):
    pos_p = (
      ("0.3 0 1", "0.6 0 1", "0.9 0.25 1"),
      ("0.3 0.25 1", "0.6 0.25 1", "0.9 0.25 1"),
      ("0.3 0.25 1", "0.6 0 1", "0.9 0 1"),
    )[omitted]
    second_body = (
      '<body pos="0 2 1"><joint type="slide" axis="1 0 0"/><geom size="0.05" mass="1"/><site name="b0"/></body>'
      '<site name="bp0" pos="0.3 2.25 1"/><site name="bp1" pos="0.6 1.75 1"/>'
      '<body pos="0.9 2 1"><joint type="slide" axis="1 0 0"/><geom size="0.05" mass="1"/><site name="b1"/></body>'
      if full_second
      else ""
    )
    second_ten = (
      '<spatial name="full" stiffness="200" springlength="0.1">'
      '<site site="b0"/><site site="bp0" capstan="0.4"/><site site="bp1" capstan="0.4"/><site site="b1"/></spatial>'
      if full_second
      else ""
    )
    return f"""
    <mujoco>
      <option jacobian="{jacobian}" solver="{solver_}" integrator="Euler" tolerance="1e-10" iterations="100"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <body pos="2 0 0.04"><freejoint/><geom size="0.05" mass="0.5"/></body>
        <body pos="0 0 1"><joint type="slide" axis="1 0 0" frictionloss="0.2"/><geom size="0.05" mass="1"/><site name="s0"/></body>
        <site name="p0" pos="{pos_p[0]}"/>
        <body pos="{pos_p[1]}"><joint type="slide" axis="1 0 0"/><geom size="0.05" mass="1"/><site name="p1"/></body>
        <site name="p2" pos="{pos_p[2]}"/>
        <body pos="1.2 0 1"><joint type="slide" axis="1 0 0" range="-0.1 1.0" frictionloss="0.2"/><geom size="0.05" mass="1"/><site name="s1"/></body>
        {second_body}
      </worldbody>
      <tendon>
        <spatial name="rope" stiffness="200" springlength="0.1" tensionref="mean">
          <site site="s0"/><site site="p0" capstan="0.4"/><site site="p1" capstan="0.5"/>
          <site site="p2" capstan="0.3"/><site site="s1"/>
        </spatial>
        {second_ten}
      </tendon>
      <actuator><motor tendon="rope"/></actuator>
    </mujoco>
    """

  # TODO(team): remove version check once mujoco >= 4.1.1 is required
  @absltest.skipIf(not hasattr(mujoco.MjModel, "ncap"), "capstan friction requires mujoco>=4.1.1")
  @parameterized.product(jacobian=("dense", "sparse"), solver=("CG", "Newton"), omitted=(0, 1, 2))
  def test_capstan_put_data_partial_block(self, jacobian, solver, omitted):
    """put_data packs partial capstan blocks without padding so solve matches C."""
    xml = self._capstan_partial_block_xml(jacobian, solver, omitted, full_second=True)
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjd = mujoco.MjData(mjm)
    mjd.qpos[9] = -0.15
    mjd.qvel[6:9] = [0.6, -0.5, 0.8]
    mjd.qvel[9:11] = [0.5, -0.4]
    mjd.ctrl[0] = -8.0
    mujoco.mj_forward(mjm, mjd)
    cap_rows = np.flatnonzero(mjd.efc_type[: mjd.nefc] == int(types.ConstraintType.FRICTION_CAPSTAN))
    self.assertEqual(cap_rows.size, 4)  # 2/3 partial + 2/2 full
    self.assertNotIn(omitted, set(mjd.efc_id[cap_rows].tolist()))
    self.assertGreater(mjd.ncon, 0)
    self.assertGreater(mjd.nl, 0)

    with self.assertRaisesRegex(ValueError, "njmax overflow"):
      mjwarp.put_data(mjm, mjd, nworld=2, njmax=int(mjd.nefc) - 1)

    m = mjwarp.put_model(mjm)
    d = mjwarp.put_data(mjm, mjd, nworld=2, njmax=int(mjd.nefc))
    self.assertEqual((int(d.nf.numpy()[0]), int(d.nefc.numpy()[0])), (int(mjd.nf), int(mjd.nefc)))
    adr0, adr1 = d.capblock_efcadr.numpy()[1].tolist()
    self.assertEqual(adr1, adr0 + 2)
    self.assertEqual(d.capblock_num.numpy()[1].tolist(), [2, 2])
    kept = [k for k in range(3) if k != omitted]
    np.testing.assert_array_equal(d.efc.type.numpy()[0, adr0 : adr0 + 2], int(types.ConstraintType.FRICTION_CAPSTAN))
    np.testing.assert_array_equal(d.efc.id.numpy()[0, adr0 : adr0 + 2], kept)
    if mjd.nisland > 0:
      self.assertEqual(int(d.island_nefc.numpy()[0, : mjd.nisland].sum()), int(mjd.island_nefc[: mjd.nisland].sum()))
      self.assertEqual(int(d.island_nf.numpy()[0, : mjd.nisland].sum()), int(mjd.island_nf[: mjd.nisland].sum()))

    d.efc.force.zero_()
    d.qacc.zero_()
    mjwarp.solve(m, d)
    np.testing.assert_allclose(d.qacc.numpy()[1], mjd.qacc, rtol=1e-3, atol=1e-3)
    efc_f = d.efc.force.numpy()[1]
    c_by_id = {int(mjd.efc_id[r]): float(mjd.efc_force[r]) for r in cap_rows}
    for idx, k in enumerate(kept):
      self.assertGreater(abs(c_by_id[k]), 0.1)
      self.assertAlmostEqual(float(efc_f[adr0 + idx]), c_by_id[k], delta=5e-3)

    if omitted == 0 and solver == "Newton":
      mjm_z = mujoco.MjModel.from_xml_string(self._capstan_partial_block_xml(jacobian, solver, 2))
      mjm_z.wrap_capstan[1] = 0.0
      mjd_z = mujoco.MjData(mjm_z)
      mjd_z.qpos[9], mjd_z.qvel[6:9], mjd_z.ctrl[0] = -0.15, [0.6, -0.5, 0.8], -8.0
      mujoco.mj_forward(mjm_z, mjd_z)
      dz = mjwarp.put_data(mjm_z, mjd_z)
      dz.efc.force.zero_()
      dz.qacc.zero_()
      mjwarp.solve(mjwarp.put_model(mjm_z), dz)
      np.testing.assert_allclose(dz.qacc.numpy()[0], mjd_z.qacc, rtol=1e-3, atol=1e-3)

    mjd_out = mujoco.MjData(mjm)
    mjwarp.get_data_into(mjd_out, mjm, d, world_id=1)
    self.assertEqual((mjd_out.nefc, mjd_out.nf), (int(mjd.nefc), int(mjd.nf)))

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  @absltest.skipIf(not util_pkg.check_version("mujoco>=4.2.1"), "Requires MuJoCo >= 4.2.1")
  def test_actuator_gravcomp_put_model(self):
    """Tests put_model copies actuator_gravcomp and jnt_actuatorid."""
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <worldbody>
          <body gravcomp="1">
            <joint name="j0" axis="0 1 0"/>
            <geom size=".05" pos="0.5 0 0"/>
          </body>
          <body pos="0 1 0" gravcomp="1">
            <joint name="j1" axis="0 1 0"/>
            <geom size=".05" pos="0.5 0 0"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="j0"/>
          <motor joint="j1" gravcomp="true"/>
        </actuator>
      </mujoco>
    """)
    m = mjwarp.put_model(mjm)
    self.assertEqual(m.actuator_gravcomp.dtype, wp.bool)
    np.testing.assert_array_equal(m.actuator_gravcomp.numpy(), [False, True])
    np.testing.assert_array_equal(m.jnt_actuatorid.numpy(), mjm.jnt_actuatorid)

  # TODO(team): remove once mujoco >= 4.2.1 is required.
  def test_actuator_gravcomp_absent_older_mujoco(self):
    """Tests put_model defaults actuator_gravcomp to False when absent on MjModel."""
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco>
        <worldbody>
          <body gravcomp="1">
            <joint name="j0" axis="0 1 0"/>
            <geom size=".05" pos="0.5 0 0"/>
          </body>
        </worldbody>
        <actuator>
          <motor joint="j0"/>
        </actuator>
      </mujoco>
    """)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)

    def missing(self):
      raise AttributeError

    with mock.patch.object(mujoco.MjModel, "actuator_gravcomp", property(missing), create=True):
      m = mjwarp.put_model(mjm)
      d = mjwarp.put_data(mjm, mjd)
      d.qfrc_passive.fill_(wp.inf)
      d.actuator_force.fill_(wp.inf)
      mjwarp.forward(m, d)
    np.testing.assert_array_equal(m.actuator_gravcomp.numpy(), [False])
    np.testing.assert_allclose(d.qfrc_passive.numpy()[0], mjd.qfrc_passive, atol=1e-5)
    np.testing.assert_allclose(d.actuator_force.numpy()[0], mjd.actuator_force, atol=1e-5)


if __name__ == "__main__":
  wp.init()
  absltest.main()
