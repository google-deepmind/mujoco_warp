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

"""Sensor pullbacks for a recorded step, with the forward reduction and solver branches fixed.

Set `d_out.sensordata.requires_grad = True` before recording a step that feeds a sensor loss.
State-only tapes skip sensor gradients and keep the fused dynamics kernels.
"""

import dataclasses

import warp as wp

from mujoco_warp._src import math
from mujoco_warp._src import sensor
from mujoco_warp._src import support
from mujoco_warp._src.backward import constraint as constraint_bwd
from mujoco_warp._src.backward import smooth as smooth_bwd
from mujoco_warp._src.backward.types import SavedStep
from mujoco_warp._src.backward.types import SensorInfo
from mujoco_warp._src.types import MJ_MINVAL
from mujoco_warp._src.types import ConDataField
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DataType
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import ObjType
from mujoco_warp._src.types import SensorType
from mujoco_warp._src.types import vec5
from mujoco_warp._src.warp_util import cache_kernel

wp.set_module_options({"enable_backward": False})

_INERTIAL = (SensorType.GYRO, SensorType.VELOCIMETER, SensorType.ACCELEROMETER, SensorType.SUBTREEANGMOM)
_AXES = (SensorType.FRAMEXAXIS, SensorType.FRAMEYAXIS, SensorType.FRAMEZAXIS)
_SUPPORTED = (*_INERTIAL, *_AXES, SensorType.CONTACT, SensorType.JOINTPOS, SensorType.JOINTVEL)


def model_info(m: Model) -> SensorInfo:
  """Inspect topology once, outside graph capture. State-only tapes accept every sensor."""
  if not m.nsensor:
    return SensorInfo()
  kinds = m.sensor_type.numpy()
  unsupported = {SensorType(k).name for k in kinds if k not in _SUPPORTED}
  if m.has_sensor_history:
    unsupported.add("history")
  if SensorType.SUBTREEANGMOM in kinds:
    roots = m.body_rootid.numpy()
    for body in m.sensor_objid.numpy()[kinds == SensorType.SUBTREEANGMOM]:
      if body == 0 or roots[body] != body:
        unsupported.add("non-root subtree angular momentum")
  if any(k in _AXES for k in kinds):
    for k, obj, ref in zip(kinds, m.sensor_objtype.numpy(), m.sensor_reftype.numpy()):
      if k in _AXES and (obj == ObjType.CAMERA or ref == ObjType.CAMERA):
        unsupported.add("camera frame axes")
  force, velocity = False, False
  if SensorType.CONTACT in kinds:
    for spec, reduce, _ in m.sensor_intprm.numpy()[kinds == SensorType.CONTACT]:
      force |= bool(spec & ((1 << ConDataField.FORCE) | (1 << ConDataField.TORQUE))) or reduce == 3
      velocity |= bool(spec & ((1 << ConDataField.LINVEL) | (1 << ConDataField.ANGVEL)))
  return SensorInfo(
    ncontact=int((kinds == SensorType.CONTACT).sum()),
    motion=velocity or any(k in _INERTIAL for k in kinds),
    force=force,
    unsupported=tuple(sorted(unsupported)),
  )


def check_supported(m: Model, info: SensorInfo):
  if info.unsupported:
    raise NotImplementedError("unsupported sensor gradients: " + ", ".join(info.unsupported))
  if m.opt.disableflags & DisableBit.SENSOR:
    raise NotImplementedError("sensordata gradients require enabled sensors")


def record_contacts(step: SavedStep, callbacks: dict):
  """Keep the exact signed, sorted IDs. Matching again can change which contact won."""
  m = step.m
  if step.sensors is None or not step.sensors.ncontact:
    return
  if not step.d_out.naconmax or (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT)):
    return
  stages = sum(a.size > 0 for a in (m.sensor_contact_pos_adr, m.sensor_contact_vel_adr, m.sensor_contact_acc_adr))
  step.matches.clear()

  def save(args):
    step.matches.append((args["sensor_contact_adr_in"], args["sensor_contact_nmatch_in"], args["sensor_contact_matchid_in"]))
    return len(step.matches) < stages

  callbacks[sensor._sensor_contact] = save


@wp.func
def _axis_body(
  # Model:
  geom_bodyid: wp.array[int],
  site_bodyid: wp.array[int],
  # In:
  kind: int,
  index: int,
) -> int:
  if kind == ObjType.SITE:
    return site_bodyid[index]
  if kind == ObjType.GEOM:
    return geom_bodyid[index]
  return index


@wp.func
def _axis_contract(q: wp.quat, local: wp.vec3, bar: wp.vec3) -> float:
  return wp.dot(math.rot_vec_quat(local, q), bar)


@wp.func
def _inertial_axis_vjp(
  # Data in:
  xquat_in: wp.array2d[wp.quat],
  xiquat_in: wp.array2d[wp.quat],
  # In:
  w: int,
  body: int,
  local: wp.vec3,
  bar: wp.vec3,
  # Out:
  body_iquat_grad_out: wp.array2d[wp.quat],
):
  # xiquat = xquat * body_iquat. Left multiplication transposes to its conjugate.
  q_bar = wp.grad(_axis_contract)(xiquat_in[w, body], local, bar)[0]
  local_bar = math.mul_quat(math.quat_inv(xquat_in[w, body]), q_bar)
  wp.atomic_add(body_iquat_grad_out, w % body_iquat_grad_out.shape[0], body, local_bar)


@cache_kernel
def _motion_vjp(nv: int, deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    module_options["deterministic_max_records"] = max(nv, 2)

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    body_parentid: wp.array[int],
    body_rootid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    jnt_qposadr: wp.array[int],
    jnt_dofadr: wp.array[int],
    geom_bodyid: wp.array[int],
    site_bodyid: wp.array[int],
    sensor_type: wp.array[int],
    sensor_datatype: wp.array[int],
    sensor_objtype: wp.array[int],
    sensor_objid: wp.array[int],
    sensor_reftype: wp.array[int],
    sensor_refid: wp.array[int],
    sensor_adr: wp.array[int],
    sensor_cutoff: wp.array2d[float],
    # Data in:
    sensordata_in: wp.array2d[float],
    xquat_in: wp.array2d[wp.quat],
    xiquat_in: wp.array2d[wp.quat],
    geom_xquat_in: wp.array2d[wp.quat],
    site_xpos_in: wp.array2d[wp.vec3],
    site_xquat_in: wp.array2d[wp.quat],
    cam_xmat_in: wp.array2d[wp.mat33],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    cvel_in: wp.array2d[wp.spatial_vector],
    cacc_in: wp.array2d[wp.spatial_vector],
    # In:
    sensor_grad: wp.array2d[float],
    # Out:
    qpos_grad_out: wp.array2d[float],
    qvel_grad_out: wp.array2d[float],
    qacc_grad_out: wp.array2d[float],
    xquat_grad_out: wp.array2d[wp.quat],
    site_xpos_grad_out: wp.array2d[wp.vec3],
    vel_bar_out: wp.array2d[wp.spatial_vector],
    acc_bar_out: wp.array2d[wp.spatial_vector],
    momentum_bar_out: wp.array2d[wp.vec3],
    body_iquat_grad_out: wp.array2d[wp.quat],
  ):
    w, s = wp.tid()
    kind = sensor_type[s]
    if kind == SensorType.CONTACT:
      return
    adr = sensor_adr[s]
    obj = sensor_objid[s]
    cutoff = sensor_cutoff[w % sensor_cutoff.shape[0], s]
    if kind == SensorType.JOINTPOS or kind == SensorType.JOINTVEL:
      if cutoff <= 0.0 or wp.abs(sensordata_in[w, adr]) < cutoff:
        if kind == SensorType.JOINTPOS:
          wp.atomic_add(qpos_grad_out, w, jnt_qposadr[obj], sensor_grad[w, adr])
        else:
          wp.atomic_add(qvel_grad_out, w, jnt_dofadr[obj], sensor_grad[w, adr])
      return
    bar = wp.vec3()
    for i in range(3):
      if cutoff <= 0.0 or sensor_datatype[s] != DataType.REAL or wp.abs(sensordata_in[w, adr + i]) < cutoff:
        bar[i] = sensor_grad[w, adr + i]
    if bar == wp.vec3():
      return

    if kind == SensorType.SUBTREEANGMOM:
      wp.atomic_add(momentum_bar_out, w, obj, bar)
      return
    if kind == SensorType.FRAMEXAXIS or kind == SensorType.FRAMEYAXIS or kind == SensorType.FRAMEZAXIS:
      objtype, reftype, ref = sensor_objtype[s], sensor_reftype[s], sensor_refid[s]
      rotation = sensor._get_mat(xquat_in, xiquat_in, geom_xquat_in, site_xquat_in, cam_xmat_in, w, objtype, obj)
      column = kind - int(SensorType.FRAMEXAXIS)
      axis = rotation[:, column]
      if ref >= 0:
        if reftype == ObjType.BODY and body_iquat_grad_out:
          _inertial_axis_vjp(xquat_in, xiquat_in, w, ref, bar, axis, body_iquat_grad_out)
        bar = sensor._get_mat(xquat_in, xiquat_in, geom_xquat_in, site_xquat_in, cam_xmat_in, w, reftype, ref) @ bar
        other = _axis_body(geom_bodyid, site_bodyid, reftype, ref)
        wp.atomic_add(xquat_grad_out, w, other, smooth_bwd.mocap_quat_vjp(xquat_in[w, other], wp.cross(bar, axis)))
      if objtype == ObjType.BODY and body_iquat_grad_out:
        basis = wp.vec3()
        basis[column] = 1.0
        _inertial_axis_vjp(xquat_in, xiquat_in, w, obj, basis, bar, body_iquat_grad_out)
      owner = _axis_body(geom_bodyid, site_bodyid, objtype, obj)
      wp.atomic_add(xquat_grad_out, w, owner, smooth_bwd.mocap_quat_vjp(xquat_in[w, owner], wp.cross(axis, bar)))
      return

    body = site_bodyid[obj]
    root = body_rootid[body]
    offset = site_xpos_in[w, obj] - subtree_com_in[w, root]
    world_bar = math.quat_to_mat(site_xquat_in[w, obj]) @ bar
    v = cvel_in[w, body]
    omega = wp.spatial_top(v)
    linear = sensor._transform_spatial(v, offset)
    omega_bar, linear_bar, offset_bar = wp.vec3(), wp.vec3(), wp.vec3()
    measurement = omega
    if kind == SensorType.GYRO:
      omega_bar = world_bar
    elif kind == SensorType.VELOCIMETER:
      measurement = linear
      linear_bar = world_bar
    else:
      acc = cacc_in[w, body]
      measurement = sensor._transform_spatial(acc, offset) + wp.cross(omega, linear)
      linear_bar = wp.cross(world_bar, omega)
      omega_bar = wp.cross(linear, world_bar)
      offset_bar = wp.cross(world_bar, wp.spatial_top(acc))
      acc_bar = wp.spatial_vector(wp.cross(offset, world_bar), world_bar)
      wp.atomic_add(acc_bar_out, w, body, acc_bar)
      # cacc is affine in qacc. Its other terms enter the reverse RNE pass.
      ancestor = body
      while ancestor > 0:
        start = body_dofadr[ancestor]
        for dof in range(start, start + body_dofnum[ancestor]):
          wp.atomic_add(qacc_grad_out, w, dof, wp.dot(cdof_in[w, dof], acc_bar))
        ancestor = body_parentid[ancestor]
    omega_bar += wp.cross(offset, linear_bar)
    offset_bar += wp.cross(linear_bar, omega)
    wp.atomic_add(vel_bar_out, w, body, wp.spatial_vector(omega_bar, linear_bar))
    wp.atomic_add(site_xpos_grad_out, w, obj, offset_bar)
    torque = wp.cross(world_bar, measurement)
    wp.atomic_add(xquat_grad_out, w, body, smooth_bwd.mocap_quat_vjp(xquat_in[w, body], torque))

  return kernel


def _motion_backward(step: SavedStep, d: Data):
  """Accumulate direct sensor seeds before integration consumes the qacc gradient."""
  m, d_in, out, bc = step.m, step.d_in, step.d_out, step.context
  wp.launch(
    _motion_vjp(m.nv, bool(m.opt.deterministic & DeterminismType.ATOMICS)),
    dim=(d.nworld, m.nsensor),
    inputs=[
      m.body_parentid,
      m.body_rootid,
      m.body_dofnum,
      m.body_dofadr,
      m.jnt_qposadr,
      m.jnt_dofadr,
      m.geom_bodyid,
      m.site_bodyid,
      m.sensor_type,
      m.sensor_datatype,
      m.sensor_objtype,
      m.sensor_objid,
      m.sensor_reftype,
      m.sensor_refid,
      m.sensor_adr,
      m.sensor_cutoff,
      d.sensordata,
      d.xquat,
      d.xiquat,
      d.geom_xquat,
      d.site_xpos,
      d.site_xquat,
      d.cam_xmat,
      d.subtree_com,
      d.cdof,
      d.cvel,
      d.cacc,
      out.sensordata.grad,
    ],
    outputs=[
      d_in.qpos.grad,
      d_in.qvel.grad,
      out.qacc.grad,
      out.xquat.grad,
      out.site_xpos.grad,
      bc.adj_cvel,
      bc.adj_cacc,
      bc.adj_subtree_angmom,
      m.body_iquat.grad,
    ],
  )


@wp.func
def _seed(data: wp.array2d[float], w: int, adr: int) -> wp.vec3:
  return wp.vec3(data[w, adr], data[w, adr + 1], data[w, adr + 2])


@wp.func
def _signed(seed: wp.vec3, direction: float) -> wp.vec3:
  # Reversing the sensor's geom order flips only the third local component.
  return wp.vec3(seed[0], seed[1], direction * seed[2])


@cache_kernel
def _contact_sensor_vjp(maxmatch: int, deterministic: bool = False):
  module_options = {"enable_backward": False}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN
    module_options["deterministic_max_records"] = 2 * maxmatch

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
    # Model:
    opt_cone: int,
    body_rootid: wp.array[int],
    geom_bodyid: wp.array[int],
    sensor_intprm: wp.array2d[int],
    sensor_dim: wp.array[int],
    sensor_adr: wp.array[int],
    # Data in:
    subtree_com_in: wp.array2d[wp.vec3],
    cvel_in: wp.array2d[wp.spatial_vector],
    contact_pos_in: wp.array[wp.vec3],
    contact_frame_in: wp.array[wp.mat33],
    contact_friction_in: wp.array[vec5],
    contact_dim_in: wp.array[int],
    contact_geom_in: wp.array[wp.vec2i],
    contact_efc_address_in: wp.array2d[int],
    contact_adhesion_in: wp.array[float],
    efc_force_in: wp.array2d[float],
    nacon_in: wp.array[int],
    # In:
    sensor_ids: wp.array[int],
    nmatch: wp.array2d[int],
    matchid: wp.array3d[int],
    seed: wp.array2d[float],
    # Out:
    vel_bar_out: wp.array2d[wp.spatial_vector],
    res_contact_pos_out: wp.array[wp.vec3],
    res_contact_frame_out: wp.array[wp.mat33],
    res_contact_dist_out: wp.array[float],
    force_bar_out: wp.array[wp.spatial_vector],
  ):
    """Scatter to the exact contacts chosen by the corresponding forward sensor stage."""
    w, index = wp.tid()
    count = wp.min(nmatch[w, index], matchid.shape[2])
    if not count:
      return
    s = sensor_ids[index]
    spec = sensor_intprm[s, 0]
    net = sensor_intprm[s, 1] == 3
    found = bool(spec & (1 << ConDataField.FOUND))
    force = bool(spec & (1 << ConDataField.FORCE))
    torque = bool(spec & (1 << ConDataField.TORQUE))
    dist = bool(spec & (1 << ConDataField.DIST))
    pos = bool(spec & (1 << ConDataField.POS))
    normal = bool(spec & (1 << ConDataField.NORMAL))
    tangent = bool(spec & (1 << ConDataField.TANGENT))
    linear = bool(spec & (1 << ConDataField.LINVEL))
    angular = bool(spec & (1 << ConDataField.ANGVEL))
    width = (
      int(found)
      + int(dist)
      + 3 * (int(force) + int(torque) + int(pos) + int(normal) + int(tangent) + int(linear) + int(angular))
    )
    base = sensor_adr[s] + int(found)
    net_force_bar, net_torque_bar, center_bar = wp.vec3(), wp.vec3(), wp.vec3()
    center, total = wp.vec3(), wp.vec3()
    weight_sum = float(0.0)
    if net:
      if force:
        net_force_bar = _seed(seed, w, base)
      if torque:
        net_torque_bar = _seed(seed, w, base + 3 * int(force))
      if pos:
        center_bar = _seed(seed, w, base + 3 * (int(force) + int(torque)) + int(dist))
      if pos or torque:
        # Torque is measured about the force-weighted centroid. Its translation
        # and its derivative through the unsigned force magnitudes both matter.
        for j in range(count):
          entry = matchid[w, index, j]
          contact = ~entry if entry < 0 else entry
          wrench = support.contact_force_fn(
            opt_cone,
            contact_frame_in,
            contact_friction_in,
            contact_dim_in,
            contact_efc_address_in,
            contact_adhesion_in,
            efc_force_in,
            nacon_in,
            w,
            contact,
            False,
          )
          local = wp.spatial_top(wrench)
          weight = wp.length(local)
          weight_sum += weight
          center += weight * contact_pos_in[contact]
          total += wp.transpose(contact_frame_in[contact]) @ (-local if entry < 0 else local)
        center /= wp.max(weight_sum, MJ_MINVAL)
        center_bar -= wp.cross(total, net_torque_bar)
    else:
      count = wp.min(count, sensor_dim[s] // width)
    for slot in range(count):
      mid = matchid[w, index, slot]
      cid = ~mid if mid < 0 else mid
      direction = -1.0 if mid < 0 else 1.0
      frame = contact_frame_in[cid]
      point = contact_pos_in[cid]
      frame_bar = wp.mat33()
      point_bar = wp.vec3()
      f_bar, t_bar = wp.vec3(), wp.vec3()
      if net:
        local_wrench = support.contact_force_fn(
          opt_cone,
          contact_frame_in,
          contact_friction_in,
          contact_dim_in,
          contact_efc_address_in,
          contact_adhesion_in,
          efc_force_in,
          nacon_in,
          w,
          cid,
          False,
        )
        f = wp.spatial_top(local_wrench)
        t = wp.spatial_bottom(local_wrench)
        world_force = wp.transpose(frame) @ (direction * f)
        world_bar = net_force_bar + wp.cross(net_torque_bar, point - center)
        frame_bar = wp.outer(f, direction * world_bar) + wp.outer(t, direction * net_torque_bar)
        f_bar = frame @ (direction * world_bar)
        t_bar = frame @ (direction * net_torque_bar)
        point_bar = wp.cross(world_force, net_torque_bar)
        if weight_sum > MJ_MINVAL:
          length = wp.length(f)
          point_bar += center_bar * (length / weight_sum)
          if length > 0.0:
            f_bar += f * (wp.dot(center_bar, point - center) / (length * weight_sum))
      else:
        adr = base + slot * width
        if force:
          f_bar = _signed(_seed(seed, w, adr), direction)
          adr += 3
        if torque:
          t_bar = _signed(_seed(seed, w, adr), direction)
          adr += 3
        if dist:
          wp.atomic_sub(res_contact_dist_out, cid, seed[w, adr])
          adr += 1
        if pos:
          point_bar = _seed(seed, w, adr)
          adr += 3
        if normal:
          frame_bar[0] = direction * _seed(seed, w, adr)
          adr += 3
        if tangent:
          frame_bar[1] = direction * _seed(seed, w, adr)
          adr += 3
        if linear or angular:
          lin_bar, ang_bar = wp.vec3(), wp.vec3()
          if linear:
            lin_bar = _signed(_seed(seed, w, adr), direction)
            adr += 3
          if angular:
            ang_bar = _signed(_seed(seed, w, adr), direction)
          for side in range(2):
            body = geom_bodyid[contact_geom_in[cid][side]]
            root = body_rootid[body]
            sign = 2.0 * float(side) - 1.0
            v = cvel_in[w, body]
            arm = point - subtree_com_in[w, root]
            omega = wp.spatial_top(v)
            frame_bar += sign * (wp.outer(lin_bar, sensor._transform_spatial(v, arm)) + wp.outer(ang_bar, omega))
            dl = sign * (wp.transpose(frame) @ lin_bar)
            dw = sign * (wp.transpose(frame) @ ang_bar) + wp.cross(arm, dl)
            wp.atomic_add(vel_bar_out, w, body, wp.spatial_vector(dw, dl))
            arm_bar = wp.cross(dl, omega)
            point_bar += arm_bar
      if net or force or torque:
        wp.atomic_add(force_bar_out, cid, wp.spatial_vector(f_bar, t_bar))
      # Geometry is accumulated in the residual buffers, subtracted at final writeback.
      wp.atomic_sub(res_contact_pos_out, cid, point_bar)
      wp.atomic_sub(res_contact_frame_out, cid, frame_bar)

  return kernel


def _contact_backward(step: SavedStep, d: Data):
  """Accumulate all sensor stages into the recorded contacts."""
  m, bc = step.m, step.context
  bc.adj_contact_dist.zero_()
  if bc.adj_contact_force is not None:
    bc.adj_contact_force.zero_()
  bc.adj_contact_pos.zero_()
  bc.adj_contact_frame.zero_()
  for ids, counts, matches in step.matches:
    wp.launch(
      _contact_sensor_vjp(m.opt.contact_sensor_maxmatch, bool(m.opt.deterministic & DeterminismType.ATOMICS)),
      dim=counts.shape,
      inputs=[
        m.opt.cone,
        m.body_rootid,
        m.geom_bodyid,
        m.sensor_intprm,
        m.sensor_dim,
        m.sensor_adr,
        d.subtree_com,
        d.cvel,
        d.contact.pos,
        d.contact.frame,
        d.contact.friction,
        d.contact.dim,
        d.contact.geom,
        d.contact.efc_address,
        d.contact.adhesion,
        d.efc.force,
        d.nacon,
        ids,
        counts,
        matches,
        step.d_out.sensordata.grad,
      ],
      outputs=[bc.adj_cvel, bc.adj_contact_pos, bc.adj_contact_frame, bc.adj_contact_dist, bc.adj_contact_force],
    )


def sensor_backward(step: SavedStep, d: Data, *, contacts: bool):
  """Accumulate sensor gradients before integration consumes the acceleration seed."""
  bc = step.context
  info = step.sensors
  if info.motion:
    bc.adj_cvel.zero_()
    if bc.adj_cacc is not None:
      bc.adj_cacc.zero_()
    if bc.adj_subtree_angmom is not None:
      bc.adj_subtree_angmom.zero_()
  if contacts:
    # The signed matches refer to the recorded row addresses, even after replay.
    measured = d if d.contact is step.d_bwd.contact else dataclasses.replace(d, contact=step.d_bwd.contact)
    _contact_backward(step, measured)
    constraint_bwd.contact_acceleration_backward(step.m, measured, bc, step.d_out.qacc.grad)
  if info.ncontact < step.m.nsensor:
    _motion_backward(step, d)
  step.d_out.sensordata.grad.zero_()
