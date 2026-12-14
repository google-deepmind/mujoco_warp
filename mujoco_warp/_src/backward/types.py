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
"""Data structures for the backward pass."""

import dataclasses
import weakref

import warp as wp

from mujoco_warp._src.types import Data
from mujoco_warp._src.types import InverseContext
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import SolverContext
from mujoco_warp._src.types import array
from mujoco_warp._src.types import mat66


@dataclasses.dataclass
class CollisionBackwardContext:
  """Reusable collision feature-recovery and replay workspace.

  Feature and heightfield arrays are empty when their corresponding pair types are absent.
  EPA scratch is allocated only for pair types that require it.
  Flex self-contact recovery reuses the same GJK/EPA buffers after rigid contact replay.

  For analytic heightfield replay, feature[0:2] are support IDs, feature[2] is the shared
  tangent dimension, and feature[3] packs three sampled cylinder IDs in two bits each.

  Attributes:
    normal: refined normal of a non-heightfield convex contact       (naconmax, 3)
    contact_feature: support features; [2] < 0 marks probe failure    (naconmax, 4)
                     capsule/cylinder clips use [2]=cap+1 and [3]=endpoint (-1/-2) or edge (0:16)
    case: packed replay tag, GJK dimension, and sign bits           (naconmax,)
    prism: heightfield simplex points or frozen witnesses, as rows  (naconmax, 3, 3)
    top: top vertices of the contact's heightfield prism, as rows   (naconmax, 3, 3)
    feature: simplex IDs or analytic support metadata               (naconmax, 4)
    direction: convex geom support directions per simplex vertex    (naconmax, 3, 3)
    reference: separation, penetration, or side-case witness vector (naconmax, 3)
    closest_prism: prism vertices of a distinct closest EPA face    (naconmax, 3, 3)
    closest_direction: corresponding convex geom support directions (naconmax, 3, 3)
    closest_feature: corresponding convex geom features             (naconmax, 4)
    epa_vert: vertices in EPA polytope                              (nprobe, nepavert, 3)
    epa_vert_index: vertex indices in EPA polytope                  (nprobe, nepavert)
    epa_face: faces of polytope represented by three indices        (nprobe, nepaface)
    epa_pr: projection of origin on polytope faces                  (nprobe, nepaface, 3)
    epa_norm2: epa_pr * epa_pr                                      (nprobe, nepaface)
    epa_horizon: index pair (i j) of edges on horizon               (nprobe, MJ_MAX_EPAHORIZON)
    probe_count: number of claimed scratch rows                     (1,)
    overflow: overflow bitmask (OverflowType)                       (nworld,)
    gjk_iterations: GJK iteration limit, from opt.ccd_iterations
    epa_iterations: EPA iteration limit, from opt.ccd_iterations
    flex_vertices: temporary element support points                    (nflexcontact * 8, 3)
    flex_feature0: first mesh/element's active support vertex indices   (nflexcontact, 3)
    flex_feature1: second element's active support vertex indices       (nflexcontact, 3)
    flex_weight0: first mesh/element's reference witness barycentrics   (nflexcontact, 4)
    flex_weight1: second element's reference witness barycentrics       (nflexcontact, 4)
    flex_valid: whether flex contact feature recovery succeeded        (nflexcontact,)
  """

  # Non-heightfield convex contact features.
  normal: wp.array[wp.vec3]
  contact_feature: wp.array[wp.vec4i]
  # Heightfield replay features.
  case: wp.array[int]
  prism: wp.array[wp.mat33]
  top: wp.array[wp.mat33]
  feature: wp.array[wp.vec4i]
  direction: wp.array[wp.mat33]
  reference: wp.array[wp.vec3]
  closest_prism: wp.array[wp.mat33]
  closest_direction: wp.array[wp.mat33]
  closest_feature: wp.array[wp.vec4i]
  # GJK/EPA probe scratch.
  epa_vert: wp.array2d[wp.vec3]
  epa_vert_index: wp.array2d[int]
  epa_face: wp.array2d[int]
  epa_pr: wp.array2d[wp.vec3]
  epa_norm2: wp.array2d[float]
  epa_horizon: wp.array2d[int]
  probe_count: wp.array[int]
  overflow: wp.array[int]
  gjk_iterations: int
  epa_iterations: int
  # Triangle self-contact features; GJK/EPA scratch above is shared with rigid contacts.
  flex_vertices: wp.array[wp.vec3]
  flex_feature0: wp.array[wp.vec3i]
  flex_feature1: wp.array[wp.vec3i]
  flex_weight0: wp.array[wp.vec4]
  flex_weight1: wp.array[wp.vec4]
  flex_valid: wp.array[bool]


@dataclasses.dataclass(frozen=True)
class ModelInfo:
  """Model indices shared by backward passes.

  Attributes:
    m_ref: weak reference to the model that owns the indices
    limitations: parameter gradients unavailable with this mass matrix layout
    actuator: servo id per joint, -1 if unactuated              (njnt,)
  """

  m_ref: weakref.ReferenceType[Model]
  limitations: frozenset[str]
  actuator: array("njnt", int) = None


@dataclasses.dataclass
class BackwardContext:
  """Internal solver, replay data, and array workspace for a backward stage.

  Fields unused by a backward stage are None.

  adj_* fields hold cotangents. res_* fields hold residual VJPs (dr/dx)^T lam, which enter input
  gradients with a minus sign. Cotangent arrays are named adj_x and local cotangent values x_bar.

  Attributes:
    solver_ctx: Newton workspace that factors H and solves H lam = adj_qacc
    lam: adjoint solution, sharing the Newton search buffer if present    (nworld, nv)
    collision_ctx: convex and flex collision feature recovery
    scratch: private replacements for Data fields overwritten during kinematic replay
    layout: model and array layout required to reuse this workspace
    model_info: shared indices and gradient limitations for the model
    qpos: position written by the integration reverse                      (nworld, nq)
    qvel: velocity written by the integration reverse                      (nworld, nv)
    efc_force: recomputed constraint forces                                (nworld, njmax)
    efc_state: recomputed constraint states                                (nworld, njmax_pad)
    adj_cinert: spatial inertia cotangent                            (nworld, nbody, 10)
    adj_cfrc_body: body force cotangent                              (nworld, nbody, 6)
    adj_qpos: qpos cotangent from integration and kinematics               (nworld, nq)
    adj_qvel: qvel cotangent from integration and smooth forces            (nworld, nv)
    adj_qacc_step: seed on the acceleration used to advance velocity        (nworld, nv)
    adj_qacc: right-hand side of the implicit constraint solve            (nworld, nv)
    adj_mocap_pos: mocap_pos cotangent                                     (nworld, nmocap, 3)
    adj_mocap_quat: mocap_quat cotangent                                   (nworld, nmocap, 4)
    res_qpos: qpos residual VJP                                            (nworld, nq)
    res_qvel: qvel residual VJP                                            (nworld, nv)
    res_ten_length: tendon length residual VJP                             (nworld, ntendon)
    res_ten_J: tendon Jacobian residual VJP                                (nworld, nJten)
    res_flexvert_xpos: flex vertex contact residual VJP                    (nworld, nflexvert, 3)
    adj_efc_pos: efc.pos cotangent from the contact residual               (nworld, njmax)
    adj_contact_pos: contact.pos cotangent from the contact residual       (naconmax, 3)
    adj_contact_frame: contact.frame cotangent from the contact residual   (naconmax, 3, 3)
    adj_xipos: xipos cotangent                                             (nworld, nbody, 3)
    adj_xiquat: xiquat cotangent                                           (nworld, nbody, 4)
    adj_subtree_com: subtree_com cotangent                                 (nworld, nbody, 3)
    adj_cvel: cvel cotangent                                               (nworld, nbody, 6)
    adj_cdof: cdof cotangent                                               (nworld, nv, 6)
    adj_cdof_dot: cdof_dot cotangent                                       (nworld, nv, 6)
    qLD: factor of Q                                                       (nworld, qld_total)
    qLDiagInv: reciprocal diagonal of the Q factor                         (nworld, nv)
    adj_efc_Ma: Q^-1 adj_qacc                                                 (nworld, nv)
    qacc_delta: qacc - qacc_step                                             (nworld, nv)
    res_geom_xpos: geom_xpos contact residual VJP                          (nworld, ngeom, 3)
    res_geom_xquat: geom_xquat contact residual VJP                        (nworld, ngeom, 4)
    kinematic_res_dof: temporary dof-space residual for kinematic VJPs     (nworld, nv)
    ceff: root COM cotangent for kinematic VJPs                            (nworld, nbody, 3)
    adj_dof: implicitfast free-body qpos cotangent in dof space            (nworld, nv)
    res_dof_frictionloss: dof_frictionloss residual VJP                    (*, nv)
    res_dof_solref: dof_solref residual VJP                                (*, nv, mjNREF)
    res_dof_solimp: dof_solimp residual VJP                                (*, nv, mjNIMP)
    res_eq_solref: eq_solref residual VJP                                  (*, neq, mjNREF)
    res_eq_solimp: eq_solimp residual VJP                                  (*, neq, mjNIMP)
    res_jnt_solref: jnt_solref residual VJP                                (*, njnt, mjNREF)
    res_jnt_solimp: jnt_solimp residual VJP                                (*, njnt, mjNIMP)
    smooth_children: child velocity cotangents for trees larger than a tile (nworld, nbody, 6)
  """

  solver_ctx: SolverContext | InverseContext | None = None
  lam: wp.array = None
  collision_ctx: CollisionBackwardContext | None = None
  scratch: dict[str, wp.array] = dataclasses.field(default_factory=dict)
  layout: tuple = ()
  model_info: ModelInfo | None = None
  qpos: array("nworld", "nq", float) = None
  qvel: array("nworld", "nv", float) = None
  efc_force: array("nworld", "njmax", float) = None
  efc_state: array("nworld", "njmax_pad", int) = None
  adj_cinert: wp.array = None
  adj_cfrc_body: wp.array = None
  adj_qpos: array("nworld", "nq", float) = None
  adj_qvel: array("nworld", "nv", float) = None
  adj_qacc_step: array("nworld", "nv", float) = None
  adj_qacc: array("nworld", "nv", float) = None
  adj_mocap_pos: array("nworld", "nmocap", wp.vec3) = None
  adj_mocap_quat: array("nworld", "nmocap", wp.quat) = None
  res_qpos: array("nworld", "nq", float) = None
  res_qvel: array("nworld", "nv", float) = None
  res_ten_length: array("nworld", "ntendon", float) = None
  res_ten_J: array("nworld", "nJten", float) = None
  res_flexvert_xpos: array("nworld", "nflexvert", wp.vec3) = None
  adj_efc_pos: array("nworld", "njmax", float) = None
  adj_contact_pos: array("naconmax", wp.vec3) = None
  adj_contact_frame: array("naconmax", wp.mat33) = None
  adj_xipos: array("nworld", "nbody", wp.vec3) = None
  adj_xiquat: array("nworld", "nbody", wp.quat) = None
  adj_subtree_com: array("nworld", "nbody", wp.vec3) = None
  adj_cvel: array("nworld", "nbody", wp.spatial_vector) = None
  adj_cdof: array("nworld", "nv", wp.spatial_vector) = None
  adj_cdof_dot: array("nworld", "nv", wp.spatial_vector) = None
  qLD: array("nworld", "qld_total", float) = None
  qLDiagInv: array("nworld", "nv", float) = None
  adj_efc_Ma: array("nworld", "nv", float) = None
  qacc_delta: array("nworld", "nv", float) = None
  res_geom_xpos: array("nworld", "ngeom", wp.vec3) = None
  res_geom_xquat: array("nworld", "ngeom", wp.quat) = None
  kinematic_res_dof: array("nworld", "nv", float) = None
  ceff: array("nworld", "nbody", wp.vec3) = None
  adj_dof: array("nworld", "nv", float) = None
  res_dof_frictionloss: wp.array = None
  res_dof_solref: wp.array = None
  res_dof_solimp: wp.array = None
  res_eq_solref: wp.array = None
  res_eq_solimp: wp.array = None
  res_jnt_solref: wp.array = None
  res_jnt_solimp: wp.array = None
  smooth_children: array("nworld", "nbody", wp.spatial_vector) = None


@dataclasses.dataclass
class SavedIntegration:
  """Arrays borrowed from the forward integrator.

  The velocity update is qvel_next = qvel + dt * qacc_step. For an explicit update,
  qacc_step is the solver's qacc and Q is None. Otherwise the integrator solves
  Q @ qacc_step = efc.Ma, where efc.Ma = M @ qacc. Q = M - dt * D, where D is the
  velocity derivative of the forces treated implicitly.

  For standalone free bodies, implicitfast resets their rows of Q to M and adds gyroscopic
  terms to each free_block for a separate 6x6 solve. Backward rebuilds the constraint Hessian H.

  Attributes:
    qacc_step: acceleration passed to advance                   (nworld, nv)
    Q: unfactored integration matrix in the CSR layout of M     (nworld, nC)
    free_block: free-body blocks before gyroscopic correction   (nworld, nbodyfree, 6, 6)
  """

  qacc_step: array("nworld", "nv", float)
  Q: array("nworld", "nC", float) = None
  free_block: array("nworld", "nbodyfree", mat66) = None


# eq=False lets replay distinguish step calls that share the same arrays.
@dataclasses.dataclass(eq=False)
class SavedStep:
  """Data retained for the backward pass of one step.

  d_in and d_out reference the caller's arrays. d_bwd combines them without copying.

  Attributes:
    m: model and parameter bindings at the start of the step
    d_in: input Data
    d_out: output Data
    d_bwd: Data read by backward, with inputs from d_in and results from d_out
    context: backward workspace shared by compatible steps
    integration: arrays used by the velocity update
    inactive: model parameters with gradients disabled when the step was recorded
    buffers: array bindings and byte ranges used to match a replay
    poses_used: whether to propagate gradients from the step's pose outputs
    replay_poses: whether a later kinematics call overwrote the step's poses
  """

  m: Model
  d_in: Data
  d_out: Data
  d_bwd: Data = dataclasses.field(init=False)

  context: BackwardContext
  integration: SavedIntegration
  inactive: tuple[wp.array, ...]
  buffers: tuple[tuple[int, int, str, wp.array], ...] = dataclasses.field(init=False)

  poses_used: bool = True
  replay_poses: bool = False


@dataclasses.dataclass
class SavedKinematics:
  """Data retained for the backward pass of fwd_kinematics.

  Attributes:
    m: model and parameter bindings at the time of the call
    d_out: Data that receives the pose outputs and their gradients
    context: shared scratch for tendon and flex derivatives
    d_bwd: Data with the configuration and poses used by the kinematics adjoint
    previous_step: step whose pose outputs this call overwrites, if any
    adjacent: whether the step immediately precedes this call on the tape
  """

  m: Model
  d_out: Data
  context: BackwardContext
  d_bwd: Data | None = None
  previous_step: SavedStep | None = None
  adjacent: bool = False
