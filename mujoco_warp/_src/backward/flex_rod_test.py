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

"""Tests for the analytic backward of the discrete step with 1D rods.

Gradients are compared with central finite differences of MuJoCo C (float64) on the same model,
and with one-sided differences where a parameter sits on a kink of the step map.
"""

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp._src.backward.flex_test import _REL_TOL
from mujoco_warp._src.backward.flex_test import _central
from mujoco_warp._src.backward.flex_test import _Rollout
from mujoco_warp._src.backward.flex_test import _values
from mujoco_warp._src.types import FLEX_STIFFNESS_3D
from mujoco_warp._src.types import ROD_HINGE_SIZE
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import JointType

_ROD_PARAMS = ("flex_bending", "flex_damping")
_EQ_PARAMS = ("flexedge_length0", "eq_solref", "eq_solimp")

# Rod shapes: an open helix, a planar ring, a non-planar ring, a branched star and a line.
_HELIX = """type="direct" element="0 1  1 2  2 3  3 4  4 5"
  point="0.1 0 1  0.0765 0.0644 1.06  0.017 0.0985 1.12  -0.0505 0.0863 1.18  -0.0942 0.0335 1.24  -0.0936 -0.0351 1.3\""""
_RING = 'type="circle" count="6 1 1" spacing="0.1 0.1 0.1" pos="0 0 1"'
_RING_3D = """type="direct" element="0 1  1 2  2 3  3 4  4 5  5 0"
  point="0.12 0 1  0.06 0.1 1.04  -0.06 0.1 1.01  -0.12 0 1.06  -0.06 -0.1 1.02  0.06 -0.1 0.98\""""
_STAR = """type="direct" element="0 1  1 2  2 3  1 4  4 5"
  point="0 0 1  0.1 0 1  0.2 0.04 1.02  0.3 0.09 1.05  0.1 0.1 1.01  0.12 0.2 1.05\""""
_LINE = 'count="5 1 1" spacing="0.1 0.1 0.1" pos="0 0 1"'
_BOX = 'section="box" sectionsize="0.02 0.008"'


def _rod(shape=_HELIX, *, name="rod", section=_BOX, eq=False, pin="0"):
  """Returns a 1D flexcomp; DER chains (open rods) carry twist joints and plastic frames."""
  return f"""
      <flexcomp name="{name}" dim="1" radius="0.008" mass="0.1" {shape}>
        <elasticity young="1e5" poisson="0.3" damping="0.02" {section}/>
        {'<edge equality="true" solimp="0.8 0.95 0.05 0.5 2"/>' if eq else ""}
        <contact selfcollide="none"/>
        {f'<pin id="{pin}"/>' if pin else ""}
      </flexcomp>"""


def _xml(worldbody):
  return f"""
    <mujoco>
      <option integrator="discrete" timestep="0.005">
        <flag contact="disable"/>
      </option>
      <worldbody>{worldbody}
      </worldbody>
    </mujoco>
    """


# A rod clamped at both ends to a rotated static body.
_CLAMPED_XML = _xml(f'<body name="mount" pos="0.2 -0.1 0.5" quat="0.7 0.3 0.5 0.4">{_rod(pin="0 1 4 5")}</body>')

# An open rod of explicit bodies: rod edges without twist joints, bent per hinge.
_BODY_ROD_XML = """
  <mujoco>
    <option integrator="discrete" timestep="0.005">
      <flag contact="disable"/>
    </option>
    <worldbody>
      <body name="b0" pos="0 0 1"/>
      <body name="b1" pos="0.1 0.02 1.03">
        <joint type="slide" axis="1 0 0"/>
        <joint type="slide" axis="0 1 0"/>
        <joint type="slide"/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      </body>
      <body name="b2" pos="0.2 -0.01 1.08">
        <joint type="slide" axis="1 0 0"/>
        <joint type="slide" axis="0 1 0"/>
        <joint type="slide"/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      </body>
    </worldbody>
    <deformable>
      <flex name="rod" dim="1" body="b0 b1 b2" vertex="0 0 0  0 0 0  0 0 0" element="0 1  1 2" radius="0.01">
        <elasticity young="1e5" poisson="0.3" damping="0.02"/>
        <contact selfcollide="none"/>
      </flex>
    </deformable>
  </mujoco>
  """

# An open rod with one hinge and no twist, rooted at a world vertex.
_OPEN_HINGE_XML = """
  <mujoco>
    <option integrator="discrete" timestep="0.005">
      <flag contact="disable"/>
    </option>
    <worldbody>
      <body name="r1" pos="0.1 0 1">
        <joint type="slide" axis="1 0 0"/>
        <joint type="slide" axis="0 1 0"/>
        <joint type="slide"/>
        <inertial pos="0 0 0" mass="0.025" diaginertia="4e-7 4e-7 4e-7"/>
      </body>
      <body name="r2" pos="0.2 0.02 1.01">
        <joint type="slide" axis="1 0 0"/>
        <joint type="slide" axis="0 1 0"/>
        <joint type="slide"/>
        <inertial pos="0 0 0" mass="0.025" diaginertia="4e-7 4e-7 4e-7"/>
      </body>
    </worldbody>
    <deformable>
      <flex name="rod" dim="1" radius="0.008" body="world r1 r2" vertex="0 0 1  0 0 0  0 0 0" element="0 1  1 2">
        <elasticity young="1e5" poisson="0.3" damping="0.02"/>
        <contact selfcollide="none"/>
      </flex>
    </deformable>
  </mujoco>
  """


def _rod_fixture(
  xml,
  *,
  solver="CG",
  nworld=1,
  phase=0.5,
  qpos=None,
  qvel=None,
  anchor=True,
  edits=None,
  snh=False,
  deterministic=None,
):
  """Builds a 1D rod fixture whose worlds start from distinct deformed states.

  qpos and qvel (one row per world) replace the default states. With anchor, the plastic reference
  frames of DER chains come from one MuJoCo C step from the start state; without it they are zero,
  and the first step takes them from the rest shape. edits maps MjModel field names to
  {index: value} and applies before put_model, so C and mujoco_warp share the values.
  """
  spec = mujoco.MjSpec.from_string(xml)
  if snh:
    spec.flexes[0].elastic3d = 1
  mjm = spec.compile()
  mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG if solver == "CG" else mujoco.mjtSolver.mjSOL_NEWTON
  for name, values in (edits or {}).items():
    for index, value in values.items():
      getattr(mjm, name)[index] = value
  mjd = mujoco.MjData(mjm)
  if qpos is None:
    qpos = np.stack([mjm.qpos0 + _values((mjm.nq,), 0.015, phase + w) for w in range(nworld)])
  if qvel is None:
    qvel = np.stack([_values((mjm.nv,), 0.2, phase + w + 0.5) for w in range(nworld)])
  qpos, qvel = np.float32(qpos), np.float32(qvel)
  plastic = np.zeros((nworld, mjm.nplastic), dtype=np.float32)
  if anchor:
    for w in range(nworld):
      mujoco.mj_resetData(mjm, mjd)
      mjd.qpos[:], mjd.qvel[:] = qpos[w], qvel[w]
      mujoco.mj_step(mjm, mjd)
      plastic[w] = mjd.plastic
    mujoco.mj_resetData(mjm, mjd)
  m = mjw.put_model(mjm)
  # Override put_model's 1e-6 float32 clamp so CG converges to adjoint accuracy:
  m.opt.tolerance.fill_(1e-10)
  if deterministic is not None:
    m.opt.deterministic = deterministic
  d = mjw.put_data(mjm, mjd, nworld=nworld)
  d.qpos.assign(qpos)
  d.qvel.assign(qvel)
  d.plastic.assign(plastic)
  return mjm, mjd, m, d


def _bending_slots(mjm, m, chain_ok=None):
  """Returns masks of the differentiable and of the exactly zero flex_bending entries.

  Index, switch and box-size slots are not parameters. Slots at zero where the step map has a kink
  (dk, kt and the rest curvatures) are tested with one-sided differences instead. kb0 (slot 6) of
  a DER chain enters only where the chain falls back to centerline bending (chain_ok False).
  """
  bending = mjm.flex_bending
  param = np.zeros(bending.size, dtype=bool)
  zero = np.ones(bending.size, dtype=bool)
  is_chain = m.flex_rod_is_chain.numpy()
  for f in np.flatnonzero(mjm.flex_bendingadr >= 0):
    ok = np.ones(1, dtype=bool) if chain_ok is None else np.asarray(chain_ok)[..., f]
    for h in range(int(bending[mjm.flex_bendingadr[f]])):
      adr = mjm.flex_bendingadr[f] + 1 + ROD_HINGE_SIZE * h
      record = bending[adr : adr + ROD_HINGE_SIZE]
      if is_chain[f]:
        live = {4: True, 5: ok.any(), 6: (~ok).any() and record[6] > 0.0, 8: True}
        smooth = {4: True, 5: record[5] != 0.0 or record[6] > 0.0, 6: True, 8: record[8] > 0.0}
      elif record[3] < 0.0:
        live = smooth = {4: True, 6: record[6] > 0.0}
      else:
        live = {4: True, 5: True, 6: record[6] > 0.0, 7: record[7] > 0.0, 8: True, 9: True}
        smooth = live
      for slot, is_live in live.items():
        zero[adr + slot] = not is_live
        param[adr + slot] = is_live and smooth[slot]
  return param, zero


def _one_sided(rollout, name, index, eps=1e-6):
  """Second-order one-sided C difference of the loss in one Model entry, in the direction of eps."""
  array = getattr(rollout.mjc, name)
  base = array.copy()

  def loss(step):
    array.flat[index] = base.flat[index] + step
    return sum(rollout.loss(world) for world in range(rollout.nworld))

  grad = (-3.0 * loss(0.0) + 4.0 * loss(eps) - loss(2.0 * eps)) / (2.0 * eps)
  array[:] = base
  return grad


class FlexRodTest(parameterized.TestCase):
  def _assert_grad(self, name, value, reference):
    error = np.linalg.norm(value - reference) / np.linalg.norm(reference)
    self.assertLess(error, _REL_TOL, f"{name}: relative error {error}")

  def _check(self, rollout, inputs=("qpos", "qvel", "plastic"), masks=None, chain_ok=None, params=True):
    """Checks the forward against C and the gradients against C finite differences.

    masks maps (input name, world) to the entries to check; plastic is skipped without DER chains.
    """
    masks = masks or {}
    inputs = [name for name in inputs if vars(rollout.d[0])[name].size]
    outputs = {name: vars(rollout.d[-1])[name].numpy() for name in ("qpos", "qvel", "plastic")}
    grads = {name: vars(rollout.d[0])[name].grad.numpy().astype(np.float64) for name in inputs}
    for world in range(rollout.nworld):
      rollout.loss(world)
      # The float32 forward stops its solve at a residual of 1e-5 and C is converged to 1e-13:
      for name, value in outputs.items():
        np.testing.assert_allclose(value[world], getattr(rollout.mjd, name), rtol=1e-4, atol=1e-4)
      for name in inputs:
        mask = masks.get((name, world), np.ones(grads[name][world].shape, dtype=bool))
        fd = rollout.fd_input(name, world, mask)
        self._assert_grad(f"{name}[{world}]", grads[name][world][mask], fd[mask])
    # Gradients of the overwritten outputs are consumed:
    for name in ("qpos", "qvel", "plastic"):
      if vars(rollout.d[-1])[name].size:
        np.testing.assert_array_equal(vars(rollout.d[-1])[name].grad.numpy(), 0.0)

    for name in rollout.params if params else ():
      grad = rollout.grad_param(name)
      if name == "flex_bending":
        param, zero = _bending_slots(rollout.mjc, rollout.m, chain_ok)
        np.testing.assert_array_equal(grad[zero], 0.0)
        base = np.abs(rollout.mjc.flex_bending)
        fd = rollout.fd_param(name, mask=param, steps=1e-6 * np.where(base > 0.0, base, 1e-4))
        self._assert_grad(name, grad[param], fd[param])
      elif name == "flex_stiffness":
        # Entries 21 to 23 are not parameters of the default law (entry 21 is zero):
        stiffness = rollout.mjc.flex_stiffness.reshape(-1, FLEX_STIFFNESS_3D)
        mask = ~((np.arange(FLEX_STIFFNESS_3D) >= 21) & (stiffness[:, 21:22] == 0.0))
        grad = grad.reshape(stiffness.shape)
        fd = rollout.fd_param(name, mask=mask.ravel()).reshape(stiffness.shape)
        np.testing.assert_array_equal(grad[~mask], 0.0)
        self._assert_grad(name, grad[mask], fd[mask])
      else:
        # flex_damping enters the metric as h * damping; its step stays far below the timestep:
        fd = rollout.fd_param(name, 1e-7 if name == "flex_damping" else 1e-6)
        self._assert_grad(name, grad, fd)

  @parameterized.named_parameters(
    dict(testcase_name="helix_box", xml=_xml(_rod()), nworld=2),
    dict(testcase_name="helix_box_newton", xml=_xml(_rod()), solver="Newton"),
    dict(testcase_name="helix_circle", xml=_xml(_rod(section="")), nworld=2),
    dict(testcase_name="clamped", xml=_CLAMPED_XML, nworld=2),
    dict(testcase_name="helix_eq", xml=_xml(_rod(eq=True)), nworld=2),
    dict(testcase_name="helix_eq_newton", xml=_xml(_rod(eq=True)), solver="Newton"),
    # Twist increments unwrapped two turns away from zero:
    dict(testcase_name="unwrapped_twist", xml=_xml(_rod()), turns=2),
    dict(testcase_name="body_rod", xml=_BODY_ROD_XML, solver="Newton", nworld=2),
    dict(testcase_name="ring", xml=_xml(_rod(_RING, section="", pin="")), nworld=2, applied=True),
    dict(testcase_name="ring_3d", xml=_xml(_rod(_RING_3D, section="", pin=""))),
    dict(testcase_name="star_eq", xml=_xml(_rod(_STAR, section="", eq=True)), nworld=2),
    dict(testcase_name="star_eq_newton", xml=_xml(_rod(_STAR, section="", eq=True)), solver="Newton"),
  )
  def test_rod(self, xml, solver="CG", nworld=1, turns=0, applied=False):
    """State, plastic, flex_bending, flex_damping and edge equality gradients of 1D rods."""
    mjm, mjd, m, d = _rod_fixture(xml, solver=solver, nworld=nworld)
    nedge = int(m.flex_rod_edgenum.numpy()[0])
    if turns:
      plastic = d.plastic.numpy()
      plastic[:, 6 * nedge :] += 2.0 * np.pi * turns
      d.plastic.assign(plastic)
    inputs = ("qpos", "qvel", "plastic")
    if applied:
      d.qfrc_applied.assign(_values(d.qfrc_applied.shape, 0.05, 1.0))
      d.xfrc_applied.assign(_values((*d.xfrc_applied.shape, 6), 0.05, 2.0))
      inputs += ("qfrc_applied", "xfrc_applied")
    rollout = _Rollout(mjm, mjd, m, d, nstep=3, params=_ROD_PARAMS + (_EQ_PARAMS if mjm.neq else ()), perturb=False)
    rollout.backward()
    self._check(rollout, inputs)
    if turns:
      self.assertGreater(rollout.d[-1].plastic.numpy()[0, 6 * nedge :].min(), 2.0 * np.pi * turns - np.pi)
    if not mjm.nplastic:
      self.assertIsNone(rollout.d[0].plastic.grad)

  @parameterized.named_parameters(
    dict(testcase_name="helix_eq", xml=_xml(_rod(eq=True))),
    dict(testcase_name="ring", xml=_xml(_rod(_RING, section="", pin=""))),
    dict(testcase_name="star_eq", xml=_xml(_rod(_STAR, section="", eq=True)), solver="Newton"),
  )
  def test_perturbed_parameters(self, xml, solver="CG"):
    """Multi-step gradients away from the compiled flex_bending, flex_damping and length0."""
    mjm, mjd, m, d = _rod_fixture(xml, solver=solver, nworld=2, phase=1.5)
    # Scale the stiffness and rest curvature slots of every hinge; zero slots stay zero:
    bending = mjm.flex_bending.copy()
    record = bending[1:].reshape(-1, ROD_HINGE_SIZE)
    slots = np.zeros(record.shape, dtype=bool)
    slots[:, [4, 5, 6, 8]] = True
    slots[record[:, 3] >= 0.0, 7] = slots[record[:, 3] >= 0.0, 9] = True
    record[slots] *= 1.0 + _values(record[slots].shape, 0.3)
    params = {"flex_bending": bending, "flex_damping": 1.3 * mjm.flex_damping}
    if mjm.neq:
      params["flexedge_length0"] = mjm.flexedge_length0 * (1.0 + _values((mjm.nflexedge,), 0.05))
    for name, value in params.items():
      value = value.astype(np.float32)
      getattr(mjm, name)[:] = value
      vars(m)[name].assign(value)
    # The helix flex_damping gradient nearly cancels from 3 to 5 steps, near the float32 noise:
    rollout = _Rollout(mjm, mjd, m, d, nstep=6, params=_ROD_PARAMS + (_EQ_PARAMS if mjm.neq else ()), perturb=False)
    rollout.backward()
    self._check(rollout)

  @parameterized.named_parameters(
    dict(testcase_name="default_cg", snh=False, solver="CG"),
    dict(testcase_name="snh_newton", snh=True, solver="Newton"),
  )
  def test_mixed_3d(self, snh, solver):
    """A 3D solid beside a circular and a box DER chain with edge equalities."""
    solid = """
      <flexcomp name="cube" count="2 2 2" spacing="0.1 0.1 0.1" pos="0.5 0 1" dim="3" mass="0.5" radius="0.001">
        <elasticity young="5e3" poisson="0.3" damping="0.02"/>
        <contact selfcollide="none"/>
        <pin id="0"/>
      </flexcomp>"""
    rods = _rod(_LINE.replace('pos="0 0 1"', 'pos="-0.4 0 1"'), name="line", section="") + _rod(eq=True)
    mjm, mjd, m, d = _rod_fixture(_xml(solid + rods), solver=solver, nworld=2, snh=snh)
    self.assertGreater(int(m.flex_plasticadr.numpy()[2]), 0)
    params = ("flex_stiffness",) + _ROD_PARAMS + _EQ_PARAMS
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=params, perturb=False)
    rollout.backward()
    self._check(rollout)

  def test_twist_body_forces_and_outputs(self):
    """Applied forces on twist bodies, and xquat and site_xpos output gradients of a twist body."""
    xml = _xml('<site name="tip" pos="0.03 -0.02 0.04"/>' + _rod())
    mjm = mujoco.MjModel.from_xml_string(xml)
    twist_body = int(mjm.jnt_bodyid[mjm.jnt_type == mujoco.mjtJoint.mjJNT_HINGE][0])
    mjm, mjd, m, d = _rod_fixture(xml, edits={"site_bodyid": {0: twist_body}})
    d.qfrc_applied.assign(_values(d.qfrc_applied.shape, 0.05, 1.0))
    d.xfrc_applied.assign(_values((*d.xfrc_applied.shape, 6), 0.05, 2.0))
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=_ROD_PARAMS, perturb=False)
    rollout.backward()
    self._check(rollout, ("qpos", "qvel", "plastic", "qfrc_applied", "xfrc_applied"), params=False)
    self.assertGreater(np.linalg.norm(rollout.d[0].xfrc_applied.grad.numpy()[0, twist_body, 3:]), 1e-4)

    # The backward replays poses and rod frames from the input state, so refreshed outputs change
    # nothing:
    expected = rollout.grads()
    for d_out in rollout.d[1:]:
      mjw.fwd_kinematics(m, d_out)
    rollout.pullback()
    for actual, grad in zip(rollout.grads(), expected):
      np.testing.assert_allclose(actual, grad, rtol=1e-4, atol=1e-5 * np.abs(grad).max())

    seeds = {"xquat": _values((1, mjm.nbody, 4), 1.0, 6.0), "site_xpos": _values((1, mjm.nsite, 3), 1.0, 7.0)}
    rollout.pullback(**seeds)
    for name in seeds:
      np.testing.assert_array_equal(vars(rollout.d[-1])[name].grad.numpy(), 0.0)

    def loss(qpos, qvel):
      value = rollout.loss(0, qpos=qpos, qvel=qvel)
      return value + sum(np.sum(seed[0] * getattr(rollout.mjd, name)) for name, seed in seeds.items())

    qpos, qvel = rollout.inputs["qpos"][0], rollout.inputs["qvel"][0]
    fd_qpos = _central(lambda x: loss(x, qvel), qpos, np.full(mjm.nq, 1e-7))
    fd_qvel = _central(lambda x: loss(qpos, x), qvel, np.full(mjm.nv, 1e-7 / mjm.opt.timestep))
    self._assert_grad("qpos", rollout.d[0].qpos.grad.numpy()[0], fd_qpos)
    self._assert_grad("qvel", rollout.d[0].qvel.grad.numpy()[0], fd_qvel)

  @parameterized.parameters(1, 2)
  def test_unanchored(self, nstep):
    """Zero plastic frames are taken from the rest shape, so their gradient is exactly zero."""
    mjm, mjd, m, d = _rod_fixture(_xml(_rod()), anchor=False)
    rollout = _Rollout(mjm, mjd, m, d, nstep=nstep, params=_ROD_PARAMS, perturb=False)
    rollout.backward()
    self._check(rollout, ("qpos", "qvel"))
    np.testing.assert_array_equal(rollout.d[0].plastic.grad.numpy(), 0.0)

  def test_reversed_root_edge(self):
    """A root edge reversed against its rest direction takes the orthogonal-frame fallback."""
    xml = _xml(_rod(_LINE))
    mjm = mujoco.MjModel.from_xml_string(xml)
    # Reflect the moving vertices through x = 0, so edge 0 points along -x:
    qpos = mjm.qpos0 + _values((mjm.nq,), 0.015)
    qpos[:3] = mjm.qpos0[:3]
    qpos[0:12:3] -= 0.2 * np.arange(1, 5)
    mjm, mjd, m, d = _rod_fixture(xml, qpos=qpos[None], anchor=False)
    rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=("flex_damping",), perturb=False)
    rollout.backward()
    # The root vertex sits on the boundary of the fallback:
    mask = np.ones(mjm.nq, dtype=bool)
    mask[:3] = False
    self._check(rollout, ("qpos", "qvel"), masks={("qpos", 0): mask})

  def test_folded_chain(self):
    """A chain folded back onto its root falls back to centerline bending in one world."""
    xml = _xml(
      _rod(
        'type="direct" point="0 0 1  0.1 0 1  0.2 0.03 1.01  0.29 0.08 1.03  0.37 0.15 1.06" element="0 1  1 2  2 3  3 4"',
        section="",
      )
    )
    mjm = mujoco.MjModel.from_xml_string(xml)
    qpos = np.stack([mjm.qpos0 + _values((mjm.nq,), 0.015, w) for w in range(2)])
    # World 0 folds vertex 2 back onto the pinned vertex 0:
    qpos[0, :12] = [0.0, 0.0, 0.0, -0.2, -0.03, -0.01, -0.3, 0.02, -0.01, -0.33, 0.05, -0.01]
    mjm, mjd, m, d = _rod_fixture(xml, nworld=2, qpos=qpos)
    rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=_ROD_PARAMS, perturb=False)
    rollout.backward()
    chain_ok = rollout.d[1].flex_rod_chain_ok.numpy()
    np.testing.assert_array_equal(chain_ok[:, 0], [False, True])
    # The folded vertices sit on the fallback switch:
    mask = np.ones(mjm.nq, dtype=bool)
    mask[:6] = False
    self._check(rollout, masks={("qpos", 0): mask}, chain_ok=chain_ok)
    # The rest curvature (slot 6) of the unfolded hinges enters through the fallback world:
    slot6 = 1 + ROD_HINGE_SIZE * np.arange(1, 3) + 6
    mask = np.zeros(mjm.flex_bending.size, dtype=bool)
    mask[slot6] = True
    fd = rollout.fd_param("flex_bending", mask=mask)[slot6]
    self.assertGreater(np.linalg.norm(fd), 1e-4)
    self._assert_grad("flex_bending slot 6", rollout.grad_param("flex_bending")[slot6], fd)
    self.assertEqual(rollout.grad_param("flex_bending")[1 + 6], 0.0)

  @parameterized.named_parameters(
    dict(
      testcase_name="zero_damping",
      xml=_xml(_rod(_LINE, section="")),
      edits={"flex_damping": {0: 0.0}},
      name="flex_damping",
      index=(0,),
    ),
    dict(testcase_name="zero_kt", xml=_xml(_rod()), edits={"flex_bending": {9: 0.0}}, index=(9,)),
    # A circular section compiles to dk = 0:
    dict(testcase_name="zero_dk", xml=_xml(_rod(section="")), solver="Newton", index=(6, 16, 26, 36)),
    dict(
      testcase_name="zero_pair_weights",
      xml=_xml(_rod(_RING, section="", pin="")),
      edits={"flex_bending": {5: 0.0, 6: 0.0, 9: 0.0, 10: 0.0}},
      index=(5, 6),
    ),
    # A zero pair torsion has no right derivative; the gradient is the mean of the one-sided ones:
    dict(
      testcase_name="zero_pair_torsion",
      xml=_xml(_rod(_RING, section="", pin="")),
      edits={"flex_bending": {5: 0.0, 6: 0.0, 9: 0.0, 10: 0.0}},
      index=(9, 10),
      midpoint=True,
    ),
  )
  def test_one_sided(self, xml, index, name="flex_bending", solver="CG", edits=None, midpoint=False):
    """At zero, stiffness and damping gradients match the C difference into the admitted values."""
    mjm, mjd, m, d = _rod_fixture(xml, solver=solver, edits=edits)
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=(name,), perturb=False)
    rollout.backward()
    self._check(rollout, params=False)
    for i in index:
      self.assertEqual(getattr(mjm, name)[i], 0.0)
      fd = _one_sided(rollout, name, i)
      if midpoint:
        fd = 0.5 * (fd + _one_sided(rollout, name, i, -1e-6))
      self.assertGreater(abs(fd), 1e-4)
      self._assert_grad(f"{name}[{i}]", rollout.grad_param(name)[i], fd)

  @parameterized.parameters(-5e-11, 5e-11, 1e-10)
  def test_tiny_dk(self, dk):
    """A dk below an ulp of k1 keeps its sign: the gradient is the C slope on its side."""
    xml = _xml(_rod('type="direct" point="0 0 1  0.1 0 1  0.2 0 1  0.3 0 1" element="0 1  1 2  2 3"', section=""))
    mjm = mujoco.MjModel.from_xml_string(xml)
    qpos = mjm.qpos0 + _values((mjm.nq,), 0.02)
    twist = mjm.jnt_qposadr[mjm.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]
    qpos[twist] = _values(twist.shape, 0.4, 1.0)
    mjm, mjd, m, d = _rod_fixture(xml, qpos=qpos[None], edits={"flex_bending": {6: np.float32(dk)}})
    self.assertLess(abs(dk), np.spacing(np.float32(mjm.flex_bending[5])))
    rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=("flex_bending",), perturb=False)
    rollout.backward()
    self._check(rollout, params=False)
    # The slopes into either side of dk = 0 differ, so the side matters:
    rollout.mjc.flex_bending[6] = 0.0
    right, left = _one_sided(rollout, "flex_bending", 6, 1e-7), _one_sided(rollout, "flex_bending", 6, -1e-7)
    self.assertGreater(abs(right - left), 0.05 * abs(right))
    self._assert_grad("dk", rollout.grad_param("flex_bending")[6], right if dk > 0.0 else left)

  @parameterized.named_parameters(
    # Pair rest curvature r0a of a closed ring:
    *[dict(testcase_name=f"ring_{v:.0e}", xml=_xml(_rod(_RING, section="", pin="")), value=v) for v in (1e-4, 1e-8, 1e-16)],
    # Single-hinge rest curvature kb0 of a branched star:
    *[dict(testcase_name=f"star_{v:.0e}", xml=_xml(_rod(_STAR, section="")), value=v) for v in (1e-4, 1e-15, 1e-20)],
  )
  def test_small_rest_curvature(self, xml, value):
    """Small positive rest curvatures give finite gradients that match the C slope above them."""
    mjm, mjd, m, d = _rod_fixture(xml, solver="Newton", edits={"flex_bending": {7: value}})
    rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=("flex_bending",), perturb=False)
    rollout.backward()
    for grad in (rollout.d[0].qpos.grad, rollout.d[0].qvel.grad, m.flex_bending.grad):
      self.assertTrue(np.isfinite(grad.numpy()).all())
    self._assert_grad("rest curvature", rollout.grad_param("flex_bending")[7], _one_sided(rollout, "flex_bending", 7))

  @parameterized.named_parameters(
    # A stored tangent reversed against its edge, where 1 + t_s . t_e rounds to zero:
    dict(testcase_name="reversed_frame", solver="CG", reverse=True),
    dict(testcase_name="reversed_frame_newton", solver="Newton", reverse=True),
    # Straight rods with curvatures around MJ_MINVAL and cotangents of 1e18:
    *[dict(testcase_name=f"straight_{dy:.0e}", dy=dy, scale=1e18) for dy in (0.0, 1e-16, 1e-13, 1e-6)],
  )
  def test_degenerate_finite(self, solver="Newton", reverse=False, dy=None, scale=1.0):
    """Degenerate frames and curvatures give finite states and gradients."""
    if dy is None:
      mjm, mjd, m, d = _rod_fixture(_xml(_rod()), solver=solver)
    else:
      xml = _xml(_rod('type="direct" point="0 0 1  0.1 0 1  0.2 0 1  0.3 0 1" element="0 1  1 2  2 3"'))
      mjm = mujoco.MjModel.from_xml_string(xml)
      qpos, qvel = mjm.qpos0.copy(), np.zeros(mjm.nv)
      qpos[4] += dy
      qvel[4] = 0.2
      mjm, mjd, m, d = _rod_fixture(xml, solver=solver, qpos=qpos[None], qvel=qvel[None], anchor=False)
    if reverse:
      plastic = d.plastic.numpy()
      plastic[:, 6:9] *= -1.0
      d.plastic.assign(plastic)
    rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=_ROD_PARAMS, perturb=False)
    rollout.backward()
    rollout.tape.zero()
    for name in ("qpos", "qvel", "plastic"):
      vars(rollout.d[-1])[name].grad.fill_(scale)
    rollout.tape.backward()
    arrays = [rollout.d[-1].qpos, rollout.d[-1].plastic, m.flex_bending.grad, m.flex_damping.grad]
    arrays += [vars(rollout.d[0])[name].grad for name in ("qpos", "qvel", "plastic")]
    for array in arrays:
      self.assertTrue(np.isfinite(array.numpy()).all())

  @absltest.skipIf(not wp.get_device().is_cuda, "Requires concurrent floating-point atomics.")
  @parameterized.parameters("atomics", "all")
  def test_deterministic_atomics(self, mode):
    """ATOMICS gives bitwise-identical pullbacks; ALL gives bitwise-identical step + pullback."""
    xml = _xml(_rod(eq=True) + _rod(_RING, name="ring", section="", pin=""))
    mjm, mjd, m, d = _rod_fixture(
      xml, nworld=32, deterministic=DeterminismType.ATOMICS if mode == "atomics" else DeterminismType.ALL
    )
    rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=_ROD_PARAMS + _EQ_PARAMS, perturb=False)
    rollout.backward()
    expected = rollout.grads() + [rollout.d[0].plastic.grad.numpy().copy()]
    for grad in expected:
      self.assertGreater(np.linalg.norm(grad), 0.0)
    for _ in range(3):
      if mode == "atomics":
        rollout.pullback()
      else:
        rollout.backward()
      for actual, grad in zip(rollout.grads() + [rollout.d[0].plastic.grad.numpy()], expected):
        np.testing.assert_array_equal(actual, grad)

  @parameterized.product(solver=("CG", "Newton"), warm_up=(True, False))
  @absltest.skipIf(not wp.get_device().is_cuda, "CUDA graph capture requires a CUDA device.")
  def test_graph_capture(self, solver, warm_up):
    """A rollout and its backward replay from a CUDA graph match eager with or without warm-up."""
    xml = _xml(_rod(eq=True) + _rod(_RING, name="ring", section="", pin=""))

    def make_rollout():
      mjm, mjd, m, d = _rod_fixture(xml, solver=solver, nworld=2, deterministic=DeterminismType.ALL)
      return _Rollout(mjm, mjd, m, d, nstep=2, params=_ROD_PARAMS + _EQ_PARAMS, perturb=False)

    ref = make_rollout()
    ref.backward()
    expected = ref.grads() + [ref.d[0].plastic.grad.numpy()]
    for grad in expected:
      self.assertGreater(np.linalg.norm(grad), 0.0)

    rollout = make_rollout()
    if warm_up:
      rollout.backward()
    with wp.ScopedCapture() as capture:
      rollout.backward()
    # The captured tape.zero() keeps replays from accumulating:
    for _ in range(2):
      wp.capture_launch(capture.graph)
    wp.synchronize()
    for actual, grad in zip(rollout.grads() + [rollout.d[0].plastic.grad.numpy()], expected):
      np.testing.assert_allclose(actual, grad, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
    dict(
      # Clamped ends follow a body pose, which the reverse holds fixed. A moving clamp body is the
      # parent of the other vertex bodies, so the flex is not simple:
      testcase_name="moving_clamp",
      reason="flex vertices on bodies that are not 3-slider bodies",
      xml=_xml(f"""
        <body name="parent" pos="0 0 1">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="slide"/>
          <inertial pos="0 0 0" mass="1" diaginertia="1e-3 1e-3 1e-3"/>{_rod(pin="0 1")}
        </body>"""),
    ),
    dict(testcase_name="stretch", reason="1D flexes with stretch stiffness", edits={"flex_stiffnessadr": 0}),
    dict(
      testcase_name="ring_plasticity",
      reason="plasticity on flexes other than 1D DER chains",
      xml=_xml(_rod(_RING, section="", pin="")),
      edits={"flex_plasticadr": 0},
    ),
    dict(
      testcase_name="ring_twist",
      reason="1D rod twist outside an open DER chain",
      xml=_xml(_rod(_RING, section="", pin="")),
      edits={"flex_rod_has_twist": True},
    ),
    dict(testcase_name="joint_plasticity", reason="joint plasticity", edits={"jnt_plasticadr": 0}),
    dict(
      testcase_name="plastic_size",
      reason="plasticity other than 1D DER chain reference frames",
      xml=_xml(_rod(_RING, section="", pin="")),
      edits={"nplastic": 1},
    ),
    dict(testcase_name="plastic_layout", reason="overlapping plastic layout", edits={"flex_plasticadr": 1}),
    # Sharing a twist joint leaves another twist hinge unlisted:
    dict(
      testcase_name="shared_twist",
      reason="twist hinges of 1D rods",
      edit=lambda m: _set(m, "flex_rodedge_jnt", slice(None), 0),
    ),
    # A clamped end edge has no twist joint, so giving it the next edge's joint unlists none:
    dict(
      testcase_name="clamped_shared_twist",
      reason="twist joints shared between chain edges",
      xml=_CLAMPED_XML,
      edit=lambda m: _set(m, "flex_rodedge_jnt", 0, m.flex_rodedge_jnt.numpy()[1]),
    ),
    dict(
      testcase_name="reparented_twist",
      reason="centered hinges of a body attached",
      edit=lambda m: _edit_twist_body(m, "parent"),
    ),
    dict(
      testcase_name="offset_twist_axis",
      reason="centered hinges of a body attached",
      edit=lambda m: _edit_twist_body(m, "jnt_pos"),
    ),
    dict(
      testcase_name="offset_twist_com", reason="centered hinges of a body attached", edit=lambda m: _edit_twist_body(m, "ipos")
    ),
    dict(
      testcase_name="welded_to_twist",
      reason="bodies welded to a 1D rod twist body",
      world='<body name="extra" pos="0 0.2 1"/>',
      edit=lambda m: _edit_twist_body(m, "weld"),
    ),
    dict(testcase_name="nonfinite", reason="non-finite flex_bending", bending={1: np.nan}),
    dict(testcase_name="hinge_count", reason="hinge count or vertex index", bending={0: 99.0}),
    dict(testcase_name="chain_vertex", reason="hinge count or vertex index", bending={1: 2.0}),
    dict(testcase_name="chain_v3", reason="hinge count or vertex index", bending={4: 0.0}),
    dict(testcase_name="star_vertex", reason="hinge count or vertex index", star=True, bending={1: 1e20}),
    dict(testcase_name="star_fraction", reason="hinge count or vertex index", star=True, bending={4: -0.5}),
    # Moving hinge (1, 2, 3) to (4, 2, 3) couples vertices the compiled metric does not:
    dict(testcase_name="star_moved_hinge", reason="hinge count or vertex index", star=True, bending={1: 4.0}),
    # A weight decay step moves the index slots off integers:
    dict(
      testcase_name="decayed",
      reason="hinge count or vertex index",
      edit=lambda m: _set(m, "flex_bending", slice(None), 0.999 * m.flex_bending.numpy()),
    ),
    dict(testcase_name="twist_slot", reason="twist joint or box section slot", bending={8: -1.0}),
    dict(testcase_name="box_slot", reason="twist joint or box section slot", bending={10: 0.0}),
    dict(testcase_name="clamped_tail_slot", reason="twist joint or box section slot", xml=_CLAMPED_XML, bending={-3: -0.5}),
    dict(testcase_name="open_hinge_slot", reason="twist joint or box section slot", xml=_OPEN_HINGE_XML, bending={8: -0.5}),
    dict(testcase_name="zero_k1", reason=r"non-positive bending stiffness \(k1 <= 0", bending={5: 0.0}),
    dict(testcase_name="negative_k2", reason=r"non-positive bending stiffness \(k1 <= 0", bending={6: -1.0}),
    dict(testcase_name="negative_kt", reason="negative torsional stiffness", bending={9: -0.01}),
    dict(testcase_name="negative_kb0", reason="negative bending stiffness or rest curvature", bending={7: -0.01}),
    dict(
      testcase_name="ring_negative",
      reason="negative bending stiffness or rest curvature",
      xml=_xml(_rod(_RING, section="", pin="")),
      bending={5: -0.01},
    ),
  )
  def test_unsupported(self, reason, xml=None, world="", star=False, edits=None, bending=None, edit=None):
    """A recorded step after an in-place edit names the reason, and neither runs nor records."""
    if xml is None:
      xml = _xml(world + _rod(_STAR, section="") if star else world + _rod())
    mjm, mjd, m, d = _rod_fixture(xml)
    d_out = mjw.put_data(mjm, mjd)
    if edits or bending or edit:
      # The gate passes before the edit and is rerun on every recorded step:
      with wp.Tape():
        mjw.step(m, d, d_out)
    for name, value in (edits or {}).items():
      if isinstance(vars(m)[name], wp.array):
        vars(m)[name].fill_(value)
      else:
        vars(m)[name] = value
    for index, value in (bending or {}).items():
      _set(m, "flex_bending", index, value)
    if edit is not None:
      edit(m)
    qpos_before = d.qpos.numpy()
    d_out.qpos.fill_(wp.inf)
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, reason):
      mjw.step(m, d, d_out)
    self.assertEmpty(tape.launches)
    np.testing.assert_array_equal(d.qpos.numpy(), qpos_before)
    np.testing.assert_array_equal(d_out.qpos.numpy(), np.inf)


def _set(m, name, index, value):
  """Sets entries of a Model array in place."""
  array = vars(m)[name].numpy()
  array[index] = value
  vars(m)[name].assign(array)


def _edit_twist_body(m, what):
  """Moves the first twist hinge off a centered hinge of a world-attached body, or welds to it."""
  jnt = int(np.flatnonzero(m.jnt_type.numpy() == JointType.HINGE)[0])
  body = int(m.jnt_bodyid.numpy()[jnt])
  if what == "parent":
    _set(m, "body_parentid", body, 1)
    _set(m, "body_rootid", body, 1)
  elif what == "jnt_pos":
    _set(m, "jnt_pos", (slice(None), jnt, 0), 0.05)
  elif what == "ipos":
    _set(m, "body_ipos", (slice(None), body, 0), 0.05)
  else:
    # Body 1 is the static body ahead of the rod:
    _set(m, "body_weldid", 1, body)


if __name__ == "__main__":
  wp.init()
  absltest.main()
