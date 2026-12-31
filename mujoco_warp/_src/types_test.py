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

"""Tests for the core MuJoCo Warp types."""

import dataclasses
import os

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized
from mujoco import batch as mjbatch
from mujoco.introspect import ast_nodes
from mujoco.introspect import structs as mj_structs

from mujoco_warp._src.io import override_model
from mujoco_warp._src.io import put_model
from mujoco_warp._src.types import Constraint
from mujoco_warp._src.types import Contact
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import LaneSet
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import Option
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.types import TileSet


def _mj_fields(struct_name: str) -> list[str]:
  """Returns canonical C struct field names from mujoco.introspect.structs."""
  if struct_name == "mjConstraint":
    return [f.name.removeprefix("efc_") for f in mj_structs.STRUCTS["mjData"].fields if f.name.startswith("efc_")]
  fields = [f.name for f in mj_structs.STRUCTS[struct_name].fields]
  if struct_name == "mjData":
    return [f for f in fields if not f.startswith("efc_")]
  return fields


def _field_names(struct_cls) -> list[str]:
  return [f.name for f in dataclasses.fields(struct_cls)]


def _leading_dim(struct_cls, name: str):
  ann = struct_cls.__annotations__.get(name)
  return ann.shape[0] if isinstance(ann, wp.array) and ann.shape else None


def _is_batched(struct_cls, name: str, batch_dim: str) -> bool:
  return _leading_dim(struct_cls, name) == batch_dim


def _is_float_array(struct_cls, name: str) -> bool:
  ann = struct_cls.__annotations__.get(name)
  if not isinstance(ann, wp.array):
    return False
  scalar_type = ann.dtype._wp_scalar_type_ if wp.types.type_is_composite(ann.dtype) else ann.dtype
  return wp.types.type_is_float(scalar_type)


def _require_mujoco_parity(test_fn):
  """Enables strict MuJoCo HEAD parity checks when MJWARP_CHECK_MUJOCO_PARITY=1."""
  return absltest.skipUnless(
    os.environ.get("MJWARP_CHECK_MUJOCO_PARITY") == "1",
    "Set MJWARP_CHECK_MUJOCO_PARITY=1 to run strict MuJoCo HEAD parity checks",
  )(test_fn)


class TypesTest(parameterized.TestCase):
  # MjOption fields intentionally omitted from Warp Option.
  _OMITTED_MJOPTION_FIELDS = frozenset(
    {
      "jacobian",
      "impratio",  # Option stores impratio_invsqrt instead.
      "o_margin",
      "o_solref",
      "o_solimp",
      "o_friction",
    }
  )

  # Warp-only Option fields not present on MjOption.
  _WARP_ONLY_OPTION_FIELDS = frozenset(
    {
      "impratio_invsqrt",
      "broadphase",
      "broadphase_filter",
      "graph_conditional",
      "run_collision_detection",
      "run_rne_postconstraint",
      "run_qacc_smooth",
      "contact_sensor_maxmatch",
      "warn_overflow",
      "deterministic",
    }
  )

  # MjModel fields intentionally omitted from Warp Model.
  _OMITTED_MJMODEL_FIELDS = frozenset(
    {
      # Buffers, allocators, and nested sub-structs.
      "buffer",
      "nbuffer",
      "signature",
      "vis",
      "stat",
      "names",
      "nnames",
      "paths",
      "npaths",
      "nout",
      "narena",
      "nconmax",
      "njmax",
      "nemax",
      # Name tables and addresses.
      "names_map",
      "nnames_map",
      "name_actuatoradr",
      "name_bodyadr",
      "name_camadr",
      "name_eqadr",
      "name_excludeadr",
      "name_flexadr",
      "name_geomadr",
      "name_hfieldadr",
      "name_jntadr",
      "name_keyadr",
      "name_lightadr",
      "name_matadr",
      "name_meshadr",
      "name_numericadr",
      "name_pairadr",
      "name_pluginadr",
      "name_sensoradr",
      "name_siteadr",
      "name_skinadr",
      "name_tendonadr",
      "name_texadr",
      "name_textadr",
      "name_tupleadr",
      # Custom user metadata, text, numerics, tuples, and plugin state.
      "nuser_actuator",
      "nuser_body",
      "nuser_cam",
      "nuser_geom",
      "nuser_jnt",
      "nuser_sensor",
      "nuser_site",
      "nuser_tendon",
      "actuator_user",
      "body_user",
      "cam_user",
      "geom_user",
      "jnt_user",
      "sensor_user",
      "site_user",
      "tendon_user",
      "ntext",
      "ntextdata",
      "text_adr",
      "text_data",
      "text_size",
      "nnumeric",
      "nnumericdata",
      "numeric_adr",
      "numeric_data",
      "numeric_size",
      "ntuple",
      "ntupledata",
      "tuple_adr",
      "tuple_objid",
      "tuple_objprm",
      "tuple_objtype",
      "tuple_size",
      "npluginattr",
      "npluginstate",
      "plugin_attradr",
      "plugin_stateadr",
      "plugin_statenum",
      "actuator_plugin",
      "body_plugin",
      "geom_plugin",
      "sensor_plugin",
      # SetConst outputs, CPU BVH structures, and compiler frame/group tags.
      "dof_M0",
      "body_margin",
      "dof_simplenum",
      "efmC_perm",
      "nefmCvert",
      "oct_depth",
      "pair_signature",
      "bvh_depth",
      "body_bvhadr",
      "body_bvhnum",
      "mesh_bvhnum",
      "body_sameframe",
      "geom_sameframe",
      "site_sameframe",
      "flex_group",
      "jnt_group",
      "site_group",
      "skin_group",
      "tendon_group",
      # Static asset parameters, skins, textures, and flex render data.
      "mesh_scale",
      "mesh_facenum",
      "mesh_facenormal",
      "mesh_facetexcoord",
      "mesh_pathadr",
      "mesh_octnum",
      "mesh_texcoord",
      "mesh_texcoordadr",
      "mesh_texcoordnum",
      "hfield_pathadr",
      "nmeshtexcoord",
      "nflextexcoord",
      "flex_texcoord",
      "flex_texcoordadr",
      "flex_flatskin",
      "flex_matid",
      "flex_rgba",
      "flex_elemtexcoord",
      "nskin",
      "nskinbone",
      "nskinbonevert",
      "nskinface",
      "nskintexvert",
      "nskinvert",
      "skin_boneadr",
      "skin_bonebindpos",
      "skin_bonebindquat",
      "skin_bonebodyid",
      "skin_bonenum",
      "skin_bonevertadr",
      "skin_bonevertid",
      "skin_bonevertnum",
      "skin_bonevertweight",
      "skin_face",
      "skin_faceadr",
      "skin_facenum",
      "skin_inflate",
      "skin_matid",
      "skin_pathadr",
      "skin_rgba",
      "skin_texcoord",
      "skin_texcoordadr",
      "skin_vert",
      "skin_vertadr",
      "skin_vertnum",
      "ntex",
      "ntexdata",
      "tex_adr",
      "tex_colorspace",
      "tex_contenttypeadr",
      "tex_data",
      "tex_datanum",
      "tex_height",
      "tex_nchannel",
      "tex_pathadr",
      "tex_type",
      "tex_width",
      # Sparse B matrix and kinematic tree bookkeeping.
      "B_rowadr",
      "B_rownnz",
      "B_colind",
      "nB",
      "tree_bodyadr",
      "ngravcomp",
      # Actuator routing and sensor staging.
      "actuator_outadr",
      "actuator_outnum",
      "actuator_length0",
      "sensor_noise",
      "sensor_needstage",
      # Visual styling and PBR material properties.
      "geom_castshadow",
      "site_rgba",
      "site_matid",
      "site_dataid",
      "tendon_rgba",
      "tendon_matid",
      "tendon_width",
      "mat_metallic",
      "mat_roughness",
      "mat_reflectance",
      "cam_ipd",
      "cam_output",
      "light_bulbradius",
      "light_intensity",
      "light_range",
      "light_softness",
      "light_texid",
      # CPU-only AL-IPC flex contact parameters.
      "flex_adhesionside",
    }
  )

  # Warp-only Model fields not present on MjModel.
  _WARP_ONLY_MODEL_FIELDS = frozenset(
    {
      # Effective-metric sparsity and supernodal factorization metadata.
      "nefmK",
      "nefmdof",
      "nefmL",
      "nefmBT",
      "nefm_tree_blk",
      "nefm_tree_val",
      "efm_tree_row_off",
      "efm_K_rownnz",
      "efm_K_rowadr",
      "efm_K_colind",
      "efm_dofid",
      "efm_L_dofid",
      "efm_L_rownnz",
      "efm_L_rowadr",
      "efm_L_colind",
      "efm_BT_adr",
      "efm_BT_row",
      "efm_BT_off",
      "efm_L_M_src",
      "efm_L_K_src",
      "efm_L_comp_adr",
      "efm_tree_id",
      "efm_tree_off",
      "efm_dof2blk",
      "efm_general_csr",
      "efm_max_chain",
      # Callbacks, kernel launch configuration, and derived sizes/flags.
      "callback",
      "block_dim",
      "nbranch",
      "nv_pad",
      "nacttrnbody",
      "nsensorcollision",
      "nsensortaxel",
      "ntactileweld",
      "nrangefinder",
      "nmaxcondim",
      "nmaxpyramid",
      "nflexintcell",
      "is_sparse",
      "has_fluid",
      "has_sdf_geom",
      "has_flex_selfcollide",
      "has_flex_selfcollide_native",
      "has_flex_selfcollide_ipc",
      "has_flex_flex_collide",
      "has_flex_geom_contact",
      "has_flex_geom_contact_ipc",
      "has_flex_elem_geom_contact",
      "has_flex_elem_geom_contact_ipc",
      "has_flex_elem_geom_3d",
      "has_flex_elem_geom_3d_ipc",
      "has_flex_flex_contact",
      "has_flex_flex_contact_ipc",
      "has_flex_elasticity",
      "has_flex_2d_bending",
      "has_flex_rod_box",
      "has_flex_snh",
      "has_flex_stiff",
      "has_flex_viscosity",
      "has_flex_pressure",
      "flex_stiff_possible",
      "has_non_simple_flex",
      "has_flex_edge_stiff_damp",
      "has_tendon_stiffness",
      "has_tendon_damping",
      "has_efm_actuator",
      "has_actuator_wrap",
      "has_actuator_dcmotor",
      "efm_chol_active",
      "efm_all_covered_or_twist",
      "efm_prec_exact",
      "flex_interp_assemblable",
      "has_unsupported_flex_interp",
      "max_flex_interp_npc",
      "has_ellipsoid_geom",
      "has_cylinder_geom",
      "has_plane_geom",
      "has_0d_flex",
      "has_1d_flex",
      "has_2d_flex",
      "has_flex_ipc",
      "has_ipc_eligible_flex",
      "has_ipc_interp_flex",
      "has_flex_ipc_interp",
      "has_non_ipc_flex",
      "has_non_ipc_global_flex",
      "has_3d_flex",
      "has_reducible_flex",
      "has_reducible_flex_pair",
      "max_flex_dim",
      "ipc_flex_error",
      "ipc_fric_max_dof",
      "ipc_max_nge",
      "ipc_max_ngv",
      "ipc_max_pin_dofs",
      "has_h_perm",
      "has_sensor_delay",
      "has_sensor_history",
      "has_sensor_collision_interval",
      # Precomputed body, DOF, collision, equality, tendon, wrap, and actuator index tables.
      "body_tree",
      "body_subtreenum",
      "body_subtree_treeid",
      "body_branches",
      "body_branch_start",
      "kinematics_lanes",
      "island_tree_nv",
      "mocap_bodyid",
      "body_fluid_ellipsoid",
      "body_is_free",
      "body_fluid_ellipsoid_adr",
      "body_fluid_box_adr",
      "body_freeadr",
      "jnt_limited_slide_hinge_adr",
      "jnt_limited_ball_adr",
      "body_isdofancestor",
      "dof_subtreenum",
      "nxn_geom_pair",
      "nxn_geom_pair_filtered",
      "nxn_geom_pair_body",
      "nxn_pairid",
      "nxn_pairid_filtered",
      "nxn_treepair_adr",
      "nxn_treepair_body",
      "geom_pair_type_count",
      "geom_plugin_index",
      "mesh_graphvert",
      "eq_connect_adr",
      "eq_wld_adr",
      "eq_jnt_adr",
      "eq_ten_adr",
      "eq_flex_adr",
      "eq_flexstrain_adr",
      "tendon_jnt_adr",
      "tendon_site_pair_adr",
      "tendon_geom_adr",
      "tendon_limited_adr",
      "max_ten_J_rownnz",
      "max_efc_J_rownnz",
      "tendon_geom_wrapadr",
      "wrap_jnt_adr",
      "wrap_site_adr",
      "wrap_site_pair_adr",
      "wrap_site_pair_lca",
      "wrap_geom_adr",
      "wrap_geom_lca",
      "wrap_chain_adr",
      "max_wrap_chain",
      "wrap_pulley_adr",
      "actuator_trntype_body_adr",
      # Precomputed sensor and tactile dispatch tables.
      "sensor_pos_adr",
      "sensor_limitpos_adr",
      "sensor_vel_adr",
      "sensor_limitvel_adr",
      "sensor_acc_adr",
      "sensor_stage_pos_adr",
      "sensor_stage_vel_adr",
      "sensor_stage_acc_adr",
      "sensor_rangefinder_adr",
      "rangefinder_sensor_adr",
      "sensor_collision_start_adr",
      "collision_sensor_adr",
      "sensor_touch_adr",
      "sensor_limitfrc_adr",
      "sensor_e_potential",
      "sensor_e_kinetic",
      "sensor_tendonactfrc_adr",
      "sensor_subtree_vel",
      "sensor_contact_pos_adr",
      "sensor_contact_vel_adr",
      "sensor_contact_acc_adr",
      "nsensor_contact_sort_pos",
      "nsensor_contact_sort_vel",
      "nsensor_contact_sort_acc",
      "sensor_rne_postconstraint",
      "sensor_rangefinder_bodyid",
      "sensor_delayed_stages",
      "sensor_delayed_types",
      "sensor_history_stages",
      "sensor_maybe_plain_types",
      "sensor_plain_stages",
      "sensor_plain_types",
      "sensor_user_stages",
      "weld_tactile_id",
      "taxel_vertadr",
      "taxel_sensorid",
      # Inertia matrix tiling and factorization schedules.
      "M_tiles",
      "M_tile_size",
      "M_tile_colmask",
      "M_tile_full",
      "M_tile_offdiag",
      "M_tile_has_efmK",
      "h_perm",
      "h_invperm",
      "qLD_block_total",
      "qLD_block_adr",
      "qLD_fused_level_adr",
      "qLD_fused_pair_adr",
      "qLD_fused_pairs",
      "qLD_updates",
      "qLD_all_updates",
      "qLD_level_offsets",
      "Minv_block_adr",
      "Minv_block_dofmax",
      "Minv_block_total",
      "M_elemid",
      "M_hinit_i",
      "qD_fullm_i",
      "qD_fullm_j",
      "M_mulm_rowadr",
      "M_mulm_entry",
      # Flex topology, strain, bending, face, and 1D rod precomputation tables.
      "flex_bvh_tree",
      "flex_bvh_leaf",
      "flex_bvhflexid",
      "flex_geom_id",
      "flex_plane_id",
      "flex_elemflexid",
      "flex_edgeflexid",
      "flex_shellflexid",
      "flex_vertflexid",
      "flex_shelladr",
      "flex_simple",
      "flex_efcnum",
      "flex_efcnnz",
      "flexedge_efcadr",
      "flexedge_efcnnzadr",
      "flex_cell_map",
      "flexstrain_J_rownnz",
      "flexstrain_J_rowadr",
      "flexstrain_J_colind",
      "neq_flexstrain",
      "nJfs",
      "nflexrodhinge",
      "flex_rodhinge_map",
      "nflexrodedge",
      "flex_rod_is_chain",
      "flex_rod_has_twist",
      "flex_rod_is_box",
      "flex_rod_root_clamped",
      "flex_rod_tail_clamped",
      "flex_eff_possible",
      "flex_rod_box_size",
      "flex_rod_hingeadr",
      "flex_rod_edgeadr",
      "flex_rod_edgenum",
      "flex_rodedge_vert",
      "flex_rodedge_jnt",
      "flex_elem_rodedge",
      "flex_vert_rodelem",
      "nflexviscdof",
      "nflexviscdofvert",
      "flex_visc_dof_vertadr",
      "flex_visc_dof_vertnum",
      "flex_visc_dof_vert",
      "flex_nodeflexid",
      "ipc_tri_adr",
      "ipc_tri",
      "ipc_tri_edge",
      "ipc_edge",
      "ipc_edge_tri",
      "ipc_vert_is_surf",
      "ipc_tet_adr",
      "ipc_tet_tri",
      "ipc_vert_cell_lo",
      "ipc_vert_cell_hi",
      "ipc_vert_varea",
      "ipc_node_emass",
      "mesh_hullvert_max",
      "mesh_hullvert_p75",
      "nflexcageedge",
      "nflexcageelem",
      "flex_cageedge",
      "flex_cageedgeadr",
      "flex_cageedgeflap",
      "flex_cageedgeflexid",
      "flex_cageedgelen0",
      "flex_cageedgenum",
      "flex_cageelem",
      "flex_cageelemadr",
      "flex_cageelemedge",
      "flex_cageelemflexid",
      "flex_cageelemnum",
      # Capstan tendon block tables.
      "ncapblock",
      "capblock_tendonid",
    }
  )

  # MjData fields (excluding efc_*, covered by Constraint) intentionally omitted from Warp Data.
  _OMITTED_MJDATA_FIELDS = frozenset(
    {
      # Arena, buffer, stack, and threadpool state.
      "arena",
      "buffer",
      "narena",
      "nbuffer",
      "pstack",
      "pbase",
      "parena",
      "signature",
      "threadlock",
      "threadpool",
      "maxuse_stack",
      "maxuse_arena",
      "maxuse_con",
      "maxuse_efc",
      # Constraint and effective-metric scalar counters and CPU-only arena arrays.
      "ncon",  # Data uses nacon (total contacts across all worlds) instead of per-world ncon.
      "nJ",
      "nY",
      "nA",
      "efm_active",
      "nefmK",
      "nefmcon",
      "nefmconK",
      "nefmvisc",
      "nefmT",
      "nefmA",
      "nefmdof",
      "nefmL",
      "efm_K_colind",
      "efm_K_rowadr",
      "efm_K_rownnz",
      "efm_L",  # Data uses efm_L_val.
      "efm_aid",
      "efm_ak",
      "efm_ck",
      "efm_conK",
      "efm_con_ind",
      "efm_con_val",
      "efm_visc_ind",
      "efm_visc_val",
      "efm_dofid",
      "efm_sdiag",
      "efm_tid",
      "efm_tk",
      # Island-reordered CPU arena arrays.
      "tendon_efcadr",
      "island_ntree",
      "island_itreeadr",
      "map_itree2tree",
      "ifrc_smooth",
      "iacc_smooth",
      "iacc",
      "iefc_type",
      "iefc_id",
      "iefc_frictionloss",
      "iefc_D",
      "iefc_R",
      "iefc_aref",
      "iefc_state",
      "iefc_force",
      "ifrc_constraint",
      # Lazy evaluation flags, sleep bookkeeping, and solver/timer statistics.
      "nparent_awake",
      "parent_awake_ind",
      "flg_energypos",
      "flg_energyvel",
      "flg_subtreevel",
      "flg_rnepost",
      "solver",
      "solver_nnz",
      "solver_fwdinv",
      "warning",
      "timer",
      "qDeriv",
      # Plugin, BVH, and CPU flex collision state.
      "nplugin",
      "plugin",
      "plugin_data",
      "plugin_state",
      "bvh_aabb_dyn",
      "bvh_active",
      "flexelem_aabb",
      "flexelem_krot",
      # Orientation matrices (Data stores quaternions xquat, xiquat, geom_xquat, site_xquat).
      "xmat",
      "ximat",
      "geom_xmat",
      "site_xmat",
    }
  )

  # Warp-only Data fields not present on mjData.
  _WARP_ONLY_DATA_FIELDS = frozenset(
    {
      # Sub-struct grouping mjData's efc_* fields.
      "efc",
      # Warp-only solver factorization, friction, and island-id buffers.
      "efm_L_val",  # MuJoCo arena names this efm_L.
      "qHLD",
      "dof_frictionadr",
      "dof_islandid",
      "efc_islandid",
      "island_order",
      "island_groups",
      "nxn_awake_tp_count",
      "nxn_awake_tp_id",
      "nxn_awake_tp_prefix",
      # Batch dimensions, global counters, overflow status, and flex/rod scratch buffers.
      "nworld",
      "naconmax",
      "naccdmax",
      "njmax",
      "njmax_pad",
      "njmax_nnz",
      "nacon",
      "ncollision",
      "flex_aabb_min",
      "flex_aabb_max",
      "flexnode_xpos",
      "overflow",
      "flex_rod_chain_ok",
      "flex_rodhinge_g",
      "flex_rodhinge_Wk",
      "flex_rodhinge_Wd",
      "flex_rodedge_ktheta",
      "flex_rodedge_grad",
      "flex_rodedge_frc",
      "flex_rodedge_tridiag",
      "flex_rod_end_torque",
      "flex_rod_chain_valid",
      "flex_rod_ref_ok",
      "flex_rod_frame0_loc",
      "flex_rod_frame0_ref",
      "flex_rod_tail_loc",
      "flex_rodhinge_om0",
      # Capstan tendon block workspace.
      "capblock_efcadr",
      "capblock_num",
      "capblock_beta",
      "capblock_weight",
    }
  )

  # mjData efc_* fields (without efc_ prefix) intentionally omitted from Warp Constraint.
  _OMITTED_MJCONSTRAINT_FIELDS = frozenset(
    {
      "J_rowsuper",
      "diagA",
      "KBIP",
      "R",
      "Y_rownnz",
      "Y_rowadr",
      "Y_colind",
      "Y",
      "AR_rownnz",
      "AR_rowadr",
      "AR_colind",
      "AR",
      "b",
    }
  )

  # Warp-only Constraint fields not present as efc_* on mjData.
  _WARP_ONLY_CONSTRAINT_FIELDS = frozenset(
    {
      "jtdaj_adr",
      "jtdaj_nrow",
      "jtdaj_nblock",
      "Ma",
      "Jqvel",
    }
  )

  # MjContact fields intentionally omitted from Warp Contact.
  _OMITTED_MJCONTACT_FIELDS = frozenset(
    {
      "mu",
      "geom1",  # Deprecated in favor of geom.
      "geom2",  # Deprecated in favor of geom.
      "exclude",
    }
  )

  # Warp-only Contact fields not present on MjContact.
  _WARP_ONLY_CONTACT_FIELDS = frozenset(
    {
      "worldid",
      "type",
      "geomcollisionid",
    }
  )

  # Expandable Model fields typed as float arrays in Warp that remain unbatched
  # (plugin_attr is char in MjModel and vec_pluginattr in Warp Model).
  _UNBATCHED_MJMODEL_FLOAT_FIELDS = frozenset(
    {
      "bvh_aabb",
      "flex_adhesion",
      "flex_bending",
      "flex_damping",
      "flex_edgedamping",
      "flex_edgestiffness",
      "flex_friction",
      "flex_gap",
      "flex_margin",
      "flex_node",
      "flex_node0",
      "flex_radius",
      "flex_size",
      "flex_solimp",
      "flex_solref",
      "flex_stiffness",
      "flex_vert",
      "flex_vert0",
      "flex_vertweight",
      "flex_viscosity",
      "flex_restdensity",
      "flex_yield",
      "flexedge_invweight0",
      "flexedge_length0",
      "flexelem_weight0",
      "flexvert_weight0",
      "key_act",
      "key_ctrl",
      "key_mpos",
      "key_mquat",
      "key_plastic",
      "key_qpos",
      "key_qvel",
      "key_time",
      "plugin_attr",
    }
  )

  # Non-float Model fields that are batched with leading dimension "*".
  _BATCHED_MJMODEL_NONFLOAT_FIELDS = frozenset(
    {
      "geom_dataid",
      "geom_matid",
      "light_type",
      "light_castshadow",
      "light_active",
      "mat_texid",
      "mat_texuniform",
      "actuator_history",
      "actuator_historyadr",
      "sensor_history",
      "sensor_historyadr",
      "tree_sleep_policy",
    }
  )

  # Shared float Model fields that are not expandable in mujoco.batch.MODEL_FIELDS.
  _NON_EXPANDABLE_MJMODEL_FLOAT_FIELDS = frozenset(
    {
      "hfield_data",
      "hfield_size",
      "mesh_hulledge_vert",
      "mesh_normal",
      "mesh_polynormal",
      "mesh_pos",
      "mesh_quat",
      "mesh_vert",
      "oct_aabb",
      "oct_coeff",
    }
  )

  # Shared mjData fields absent from mujoco.batch.DATA_FIELDS (arena/derived buffers, awake counts).
  _NON_BATCH_MJDATA_FIELDS = frozenset(
    {
      "contact",
      "dof_island",
      "efm_K_val",
      "efm_as",
      "efm_c",
      "efm_ca",
      "efm_diag",
      "efm_fluid",
      "efm_ts",
      "island_dofadr",
      "island_idofadr",
      "island_iefcadr",
      "island_ne",
      "island_nefc",
      "island_nf",
      "island_nv",
      "map_dof2idof",
      "map_efc2iefc",
      "map_idof2dof",
      "map_iefc2efc",
      "nbody_awake",
      "ntree_awake",
      "nv_awake",
      "tree_island",
    }
  )

  # Warp Data fields without leading dimension "nworld" (sub-structs, scalars, global counters).
  _UNBATCHED_DATA_FIELDS = frozenset(
    {
      "contact",
      "efc",
      "nworld",
      "naconmax",
      "naccdmax",
      "njmax",
      "njmax_pad",
      "njmax_nnz",
      "nacon",
      "ncollision",
      "island_order",
      "island_groups",
    }
  )

  @parameterized.parameters(1, 3)
  def test_tileset_structural_equality_and_hash(self, count):
    tile_a = TileSet(wp.array(np.arange(count) * 6, dtype=int), 16)
    tile_b = TileSet(wp.array(np.arange(count) * 6, dtype=int), 16)
    tile_c = TileSet(wp.array(np.arange(count) * 6 + 1, dtype=int), 16)

    self.assertEqual(tile_a, tile_b)
    self.assertEqual(hash(tile_a), hash(tile_b))
    self.assertNotEqual(tile_a, tile_c)

  def test_laneset_structural_equality_and_hash(self):
    def laneset(parentid):
      lane = wp.array(np.array([[1, 0, 3, -1], [2, 1, 3, -1]]), dtype=wp.vec4i)
      return LaneSet(lane, wp.array(np.array([[-1, parentid]]), dtype=int), 2)

    lanes_a, lanes_b, lanes_c = laneset(0), laneset(0), laneset(-1)

    self.assertEqual(lanes_a, lanes_b)
    self.assertEqual(hash(lanes_a), hash(lanes_b))
    self.assertNotEqual(lanes_a, lanes_c)

  @parameterized.parameters((mujoco.MjOption, Option), (mujoco.MjModel, Model), (mujoco.MjData, Data))
  def test_field_order(self, mj_class, mjw_class):
    """Tests that MJW field order matches MuJoCo, and all warp-only fields are at the end."""
    self.maxDiff = None

    mj_fields = list(mj_class._all_fields)
    mjw_fields = _field_names(mjw_class)

    # _all_fields are missing struct fields
    if mjw_class is Model:
      mj_fields.insert(mj_fields.index("nbuffer") + 1, "opt")
      mj_fields.insert(mj_fields.index("nbuffer") + 2, "vis")
      mj_fields.insert(mj_fields.index("nbuffer") + 3, "stat")
      # TODO(team): remove once mujoco >= 4.1.1 is required.
      if "flex_adhesion" not in mj_fields:
        mj_fields.insert(mj_fields.index("flex_activelayers") + 1, "flex_adhesion")
      # TODO(team): remove once mujoco >= 4.1.1 is required.
      if "flexvert_weight0" not in mj_fields:
        mj_fields.insert(mj_fields.index("flex_radius"), "flexvert_weight0")
        mj_fields.insert(mj_fields.index("flex_radius"), "flexelem_weight0")
      # TODO(team): remove once mujoco >= 4.1.1 is required.
      if "mesh_hullvertadr" not in mj_fields:
        mj_fields.insert(mj_fields.index("nmeshgraph") + 1, "nmeshhullvert")
        mj_fields.insert(mj_fields.index("nmeshhullvert") + 1, "nmeshhullblk")
        mj_fields.insert(mj_fields.index("mesh_graphadr") + 1, "mesh_hullvertadr")
        mj_fields.insert(mj_fields.index("mesh_graph") + 1, "mesh_hullblk")
        mj_fields.insert(mj_fields.index("mesh_hullblk") + 1, "mesh_hulledge_vert")
        mj_fields.insert(mj_fields.index("mesh_hulledge_vert") + 1, "mesh_hulledge_id")
      # TODO(team): remove once mujoco >= 4.1.1 is required.
      if "flex_cagevertadr" not in mj_fields:
        mj_fields.insert(mj_fields.index("nflexcell") + 1, "nflexcagevert")
        mj_fields.insert(mj_fields.index("flex_celladr") + 1, "flex_cagevertadr")
        for idx, name in enumerate(("flex_cagediag", "flex_vertnode", "flex_vertweight"), 1):
          mj_fields.insert(mj_fields.index("flex_cellempty") + idx, name)
      # TODO(team): remove once mujoco >= 4.1.1 is required
      if "ncap" not in mj_fields:
        mj_fields.insert(mj_fields.index("nwrap") + 1, "ncap")
        mj_fields.insert(mj_fields.index("ncap") + 1, "nJtenslip")
        mj_fields.insert(mj_fields.index("tendon_type") + 1, "tendon_tensionref")
        mj_fields.insert(mj_fields.index("tendon_num") + 1, "tendon_capadr")
        mj_fields.insert(mj_fields.index("tendon_capadr") + 1, "tendon_capnum")
        mj_fields.insert(mj_fields.index("tendon_capnum") + 1, "tendon_slipadr")
        mj_fields.insert(mj_fields.index("wrap_prm") + 1, "wrap_capstan")
        mj_fields.insert(mj_fields.index("wrap_capstan") + 1, "cap_tendonid")
      if "flex_viscosity" not in mj_fields:
        mj_fields.insert(mj_fields.index("flex_damping") + 1, "flex_viscosity")
      if "flex_restdensity" not in mj_fields:
        mj_fields.insert(mj_fields.index("flex_viscosity") + 1, "flex_restdensity")
      # TODO(team): remove once mujoco >= 4.2.1 is required.
      if "actuator_gravcomp" not in mj_fields:
        mj_fields.insert(mj_fields.index("actuator_armature") + 1, "actuator_gravcomp")
      # TODO(team): remove once mujoco >= 4.2.1 is required.
      if "actuator_efficiency" not in mj_fields:
        mj_fields.insert(mj_fields.index("actuator_gravcomp") + 1, "actuator_efficiency")
    elif mjw_class is Data:
      # TODO(team): remove this reordering after MjData._all_fields order is fixed
      # there's a bug in _all_fields where solver_niter is in the wrong place
      mj_fields.insert(0, mj_fields.pop(mj_fields.index("solver_niter")))
      # TODO(team): remove once mujoco >= 4.1.1 is required
      if "ten_tref" not in mj_fields:
        mj_fields.insert(mj_fields.index("qacc_smooth") + 1, "ten_tref")
      if "ten_Jslip" not in mj_fields:
        mj_fields.insert(mj_fields.index("ten_J") + 1, "ten_Jslip")
        mj_fields.insert(mj_fields.index("wrap_xpos") + 1, "cap_beta")
        mj_fields.insert(mj_fields.index("cap_beta") + 1, "cap_weight")
    mj_set, mjw_set = set(mj_fields), set(mjw_fields)

    # Shared fields in MuJoCo order, followed by warp-only fields.
    desired_fields = [f for f in mj_fields if f in mjw_set]
    desired_fields.extend(f for f in mjw_fields if f not in mj_set)

    self.assertListEqual(mjw_fields, desired_fields)

  @parameterized.parameters(Option, Model, Data)
  def test_docstring_order(self, mjw_class):
    """Tests that docstring attribute order matches class attribute order."""
    self.maxDiff = None

    # Curiously, there's no ruff rule for this, so rely on a unit test.
    docstring_lines = [l.strip() for l in mjw_class.__doc__.splitlines()]
    attr_lines = docstring_lines[docstring_lines.index("Attributes:") + 1 :]
    attrs = []
    for line in attr_lines:
      if "warp only" in line:
        continue  # skip "warp only" section headers
      if ":" in line:
        attrs.append(line.split(":")[0].strip())

    self.assertListEqual(attrs, _field_names(mjw_class))

  def test_overflow_type_flags(self):
    self.assertEqual(int(OverflowType.NONE), 0)
    self.assertEqual(int(OverflowType.NEFC), 1 << 0)
    self.assertEqual(int(OverflowType.NJMAX_NNZ), 1 << 1)
    self.assertEqual(int(OverflowType.BROADPHASE), 1 << 2)
    self.assertEqual(int(OverflowType.NARROWPHASE), 1 << 3)
    self.assertEqual(int(OverflowType.CCD), 1 << 4)
    self.assertEqual(int(OverflowType.HFIELD), 1 << 5)
    self.assertEqual(int(OverflowType.CONTACT_MATCH), 1 << 6)
    self.assertEqual(int(OverflowType.NVMAX), 1 << 7)
    self.assertEqual(int(OverflowType.EPA_HORIZON), 1 << 8)
    self.assertEqual(int(OverflowType.ITERATIONS), 1 << 9)
    self.assertEqual(int(OverflowType.LS_ITERATIONS), 1 << 10)
    self.assertEqual(int(OverflowType.TACTILE), 1 << 11)
    self.assertEqual(int(OverflowType.BADQACC), 1 << 12)
    self.assertEqual(int(OverflowType.ALL), (1 << 13) - 1)

  def test_option_warn_overflow(self):
    mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    m = put_model(mjm)

    # Defaults to ALL.
    self.assertEqual(m.opt.warn_overflow, int(OverflowType.ALL))

    # Setting boolean False converts to 0.
    m.opt.warn_overflow = False
    self.assertEqual(m.opt.warn_overflow, 0)

    # Setting boolean True converts to OverflowType.ALL.
    m.opt.warn_overflow = True
    self.assertEqual(m.opt.warn_overflow, int(OverflowType.ALL))

    # Setting selective bitmask.
    m.opt.warn_overflow &= ~OverflowType.NEFC
    self.assertEqual(m.opt.warn_overflow, int(OverflowType.ALL) & ~OverflowType.NEFC)
    self.assertFalse(bool(m.opt.warn_overflow & OverflowType.NEFC))
    self.assertTrue(bool(m.opt.warn_overflow & OverflowType.CCD))

    # Test override_model support.
    override_model(m, {"opt.warn_overflow": 0})
    self.assertEqual(m.opt.warn_overflow, 0)

    override_model(m, {"opt.warn_overflow": "CCD"})
    self.assertEqual(m.opt.warn_overflow, int(OverflowType.CCD))

    m = put_model(mjm)
    override_model(m, ["opt.warn_overflow=~ITERATIONS|~LS_ITERATIONS"])
    expected = int(OverflowType.ALL) & ~OverflowType.ITERATIONS & ~OverflowType.LS_ITERATIONS
    self.assertEqual(m.opt.warn_overflow, expected)

  @_require_mujoco_parity
  @parameterized.named_parameters(
    ("option", "mjOption", Option, _OMITTED_MJOPTION_FIELDS, _WARP_ONLY_OPTION_FIELDS),
    ("model", "mjModel", Model, _OMITTED_MJMODEL_FIELDS, _WARP_ONLY_MODEL_FIELDS),
    ("data", "mjData", Data, _OMITTED_MJDATA_FIELDS, _WARP_ONLY_DATA_FIELDS),
    ("contact", "mjContact", Contact, _OMITTED_MJCONTACT_FIELDS, _WARP_ONLY_CONTACT_FIELDS),
    ("constraint", "mjConstraint", Constraint, _OMITTED_MJCONSTRAINT_FIELDS, _WARP_ONLY_CONSTRAINT_FIELDS),
  )
  def test_struct_parity(self, mj_struct_name, mjw_class, omitted_mj_fields, warp_only_fields):
    """Tests bidirectional field parity between MuJoCo and MuJoCo Warp structs."""
    mj_fields = set(_mj_fields(mj_struct_name))
    mjw_fields = set(_field_names(mjw_class))
    mj_only = mj_fields - mjw_fields
    mjw_only = mjw_fields - mj_fields

    # MuJoCo -> Warp: every MuJoCo field must be in Warp or explicitly omitted.
    missing_from_mjw = mj_only - omitted_mj_fields
    self.assertEmpty(
      missing_from_mjw,
      f"{mj_struct_name} fields missing from {mjw_class.__name__} "
      f"(implement in {mjw_class.__name__} or add to omitted set): {sorted(missing_from_mjw)}",
    )
    stale_omitted = omitted_mj_fields - mj_only
    self.assertEmpty(
      stale_omitted,
      f"Stale omitted {mj_struct_name} fields (now in {mjw_class.__name__} or removed from "
      f"{mj_struct_name}): {sorted(stale_omitted)}",
    )

    # Warp -> MuJoCo: every Warp field must be in MuJoCo or explicitly listed as warp-only.
    missing_from_mj = mjw_only - warp_only_fields
    self.assertEmpty(
      missing_from_mj,
      f"{mjw_class.__name__} fields missing from {mj_struct_name} "
      f"(add to {mj_struct_name} or warp-only set): {sorted(missing_from_mj)}",
    )
    stale_warp_only = warp_only_fields - mjw_only
    self.assertEmpty(
      stale_warp_only,
      f"Stale warp-only {mjw_class.__name__} fields (now in {mj_struct_name} or removed from "
      f"{mjw_class.__name__}): {sorted(stale_warp_only)}",
    )

  def test_array_annotations(self):
    """Tests Warp array annotations and batch dimensions independently of MuJoCo version."""
    self.maxDiff = None
    # All array annotations must use types.array(...) specs with valid dims and leading batch dim.
    for struct_cls, forbidden_dims in (
      (Option, ("nworld",)),
      (Model, ("nworld",)),
      (Data, ("*",)),
      (Constraint, ("*",)),
      (Contact, ("*", "nworld")),
    ):
      for name in _field_names(struct_cls):
        ann = struct_cls.__annotations__.get(name)
        self.assertNotEqual(
          type(ann).__name__,
          "_ArrayAnnotation",
          f"{struct_cls.__name__}.{name} must use types.array(...) rather than raw wp.array[...]",
        )
        self.assertFalse(
          isinstance(ann, type) and issubclass(ann, wp.array),
          f"{struct_cls.__name__}.{name} must use types.array(...) rather than bare {ann}",
        )
        if isinstance(ann, wp.array):
          self.assertTrue(
            bool(ann.shape) and all(isinstance(d, str) or (isinstance(d, int) and d > 0) for d in ann.shape),
            f"{struct_cls.__name__}.{name} has invalid array shape {ann.shape!r}",
          )
          self.assertNotIn(
            ann.shape[0],
            forbidden_dims,
            f"{struct_cls.__name__}.{name} has invalid leading batch dim {ann.shape[0]!r}",
          )
          self.assertEmpty(
            set(ann.shape[1:]) & {"*", "nworld"},
            f"{struct_cls.__name__}.{name} has batch dim outside leading axis: {ann.shape!r}",
          )

    # All Data fields except the explicit unbatched allowlist must be batched with "nworld".
    unbatched_data = {f for f in _field_names(Data) if not _is_batched(Data, f, "nworld")}
    self.assertSetEqual(
      unbatched_data,
      self._UNBATCHED_DATA_FIELDS,
      "Unbatched Data fields drifted from _UNBATCHED_DATA_FIELDS",
    )

    # Contact fields use leading dim "naconmax"; Constraint fields use "nworld".
    for name in _field_names(Contact):
      self.assertTrue(_is_batched(Contact, name, "naconmax"), f"Contact.{name} must have leading dim 'naconmax'")
    for name in _field_names(Constraint):
      self.assertTrue(_is_batched(Constraint, name, "nworld"), f"Constraint.{name} must have leading dim 'nworld'")

  @_require_mujoco_parity
  def test_option_fields(self):
    """Tests that float Option fields are batched and int Option fields are unbatched."""
    float_options = set(mujoco.MjOption._float_fields) | set(mujoco.MjOption._floatarray_fields)
    int_options = set(mujoco.MjOption._int_fields)
    self.assertEqual(float_options | int_options, set(mujoco.MjOption._all_fields))
    for name in sorted(set(_field_names(Option)) & set(mujoco.MjOption._all_fields)):
      if name in float_options:
        self.assertTrue(_is_batched(Option, name, "*"), f"Float Option.{name} must be batched with '*'")
        self.assertTrue(_is_float_array(Option, name), f"Float Option.{name} must have float dtype")
      elif name in int_options:
        self.assertFalse(_is_batched(Option, name, "*"), f"Int Option.{name} must not be batched")
        ann = Option.__annotations__.get(name)
        self.assertIs(ann, int, f"Option.{name} must be typed as int, got {ann}")

    # Pin which warp-only Option fields are batched and verify float dtype.
    batched_warp_only = {f for f in self._WARP_ONLY_OPTION_FIELDS if _is_batched(Option, f, "*")}
    self.assertEqual(batched_warp_only, {"impratio_invsqrt"})
    self.assertTrue(_is_float_array(Option, "impratio_invsqrt"))

  @_require_mujoco_parity
  def test_batch_fields(self):
    """Tests that batched Option, Model, and Data fields match mujoco.batch."""
    self.maxDiff = None
    # Every mujoco.batch field must correspond to an actual MuJoCo C struct field.
    mj_option_fields = set(_mj_fields("mjOption"))
    mj_model_fields = set(_mj_fields("mjModel"))
    mj_data_fields = set(_mj_fields("mjData"))

    opt_batch_fields = {f.removeprefix("opt.") for f in mjbatch.MODEL_FIELDS if f.startswith("opt.")}
    model_fields = {f for f in mjbatch.MODEL_FIELDS if not f.startswith("opt.")}
    self.assertEmpty(opt_batch_fields - mj_option_fields, "Unknown opt.* fields in mujoco.batch.MODEL_FIELDS")
    self.assertEmpty(mj_option_fields - opt_batch_fields, "mjOption fields missing from mujoco.batch.MODEL_FIELDS")
    self.assertEmpty(model_fields - mj_model_fields, "Unknown Model fields in mujoco.batch.MODEL_FIELDS")
    self.assertEmpty(mjbatch.DATA_FIELDS - mj_data_fields, "Unknown Data fields in mujoco.batch.DATA_FIELDS")

    # All batched Model fields must be expandable in mujoco.batch.MODEL_FIELDS.
    mjw_model_fields = set(_field_names(Model))
    batched_model_fields = {f for f in mjw_model_fields if _is_batched(Model, f, "*")}
    missing_model = batched_model_fields - model_fields
    self.assertEmpty(missing_model, f"Batched Model fields missing from mujoco.batch.MODEL_FIELDS: {sorted(missing_model)}")

    # Verify Warp float-array classification agrees with C mjModel float types (mjtNum/float).
    mj_model_float_fields = set()
    for field in mj_structs.STRUCTS["mjModel"].fields:
      t = field.type
      while isinstance(t, (ast_nodes.ArrayType, ast_nodes.PointerType)):
        t = t.inner_type
      if isinstance(t, ast_nodes.ValueType) and t.name in ("mjtNum", "float", "double"):
        mj_model_float_fields.add(field.name)
    c_float_mismatches = {
      f for f in (mj_model_fields & mjw_model_fields) if _is_float_array(Model, f) != (f in mj_model_float_fields)
    }
    self.assertSetEqual(
      c_float_mismatches,
      {"plugin_attr"},
      "Shared Model fields disagree between C float type and Warp float array dtype",
    )

    # Shared expandable Model fields must be arrays; pin unbatched float, batched non-float,
    # and non-expandable float sets.
    shared_expandable_model = model_fields & mjw_model_fields
    for name in sorted(shared_expandable_model):
      ann = Model.__annotations__.get(name)
      self.assertIsInstance(ann, wp.array, f"Expandable Model.{name} must be a wp.array, got {ann}")

    unbatched_float_model = {f for f in shared_expandable_model if _is_float_array(Model, f) and not _is_batched(Model, f, "*")}
    self.assertSetEqual(
      unbatched_float_model,
      self._UNBATCHED_MJMODEL_FLOAT_FIELDS,
      "Unbatched float Model fields drifted from _UNBATCHED_MJMODEL_FLOAT_FIELDS",
    )

    batched_nonfloat_model = {
      f for f in shared_expandable_model if not _is_float_array(Model, f) and _is_batched(Model, f, "*")
    }
    self.assertSetEqual(
      batched_nonfloat_model,
      self._BATCHED_MJMODEL_NONFLOAT_FIELDS,
      "Batched non-float Model fields drifted from _BATCHED_MJMODEL_NONFLOAT_FIELDS",
    )

    shared_float_model = {f for f in (mj_model_fields & mjw_model_fields) if _is_float_array(Model, f)}
    non_expandable_float_model = shared_float_model - model_fields
    self.assertSetEqual(
      non_expandable_float_model,
      self._NON_EXPANDABLE_MJMODEL_FLOAT_FIELDS,
      "Non-expandable float Model fields drifted from _NON_EXPANDABLE_MJMODEL_FLOAT_FIELDS",
    )

    # All shared Data fields in mujoco.batch.DATA_FIELDS must be batched with "nworld";
    # pin shared mjData fields absent from mujoco.batch.DATA_FIELDS.
    mjw_data_fields = set(_field_names(Data))
    for name in sorted(mjw_data_fields & mjbatch.DATA_FIELDS):
      self.assertTrue(_is_batched(Data, name, "nworld"), f"Data.{name} in mujoco.batch.DATA_FIELDS must be batched")
    non_batch_data = (mj_data_fields & mjw_data_fields) - mjbatch.DATA_FIELDS
    self.assertSetEqual(
      non_batch_data,
      self._NON_BATCH_MJDATA_FIELDS,
      "Shared mjData fields absent from mujoco.batch.DATA_FIELDS drifted from _NON_BATCH_MJDATA_FIELDS",
    )


if __name__ == "__main__":
  wp.init()
  absltest.main()
