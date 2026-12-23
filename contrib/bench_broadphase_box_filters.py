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
"""Reproducible microbenchmark for closed-form _aabb_filter and _obb_filter.

Broadphase microbenchmark improvement only; no end-to-end step-time claim.
"""

import platform
import time

import mujoco
import numpy as np
import warp as wp

import mujoco_warp as mjw
from mujoco_warp._src import collision_core
from mujoco_warp._src import collision_driver as cd
from mujoco_warp._src.math import quat_to_mat
from mujoco_warp._src.types import MJ_MAXVAL
from mujoco_warp._src.types import BroadphaseFilter
from mujoco_warp._src.types import BroadphaseType
from mujoco_warp._src.types import mat23
from mujoco_warp._src.types import mat63


@wp.func
def _ref_aabb_filter(
  center1: wp.vec3,
  center2: wp.vec3,
  size1: wp.vec3,
  size2: wp.vec3,
  margin1: float,
  margin2: float,
  xpos1: wp.vec3,
  xpos2: wp.vec3,
  xmat1: wp.mat33,
  xmat2: wp.mat33,
) -> bool:
  """Original 8-corner loop _aabb_filter baseline from upstream/main."""
  center1 = xmat1 @ center1 + xpos1
  center2 = xmat2 @ center2 + xpos2
  margin = margin1 + margin2
  max_x1 = -MJ_MAXVAL
  max_y1 = -MJ_MAXVAL
  max_z1 = -MJ_MAXVAL
  min_x1 = MJ_MAXVAL
  min_y1 = MJ_MAXVAL
  min_z1 = MJ_MAXVAL
  max_x2 = -MJ_MAXVAL
  max_y2 = -MJ_MAXVAL
  max_z2 = -MJ_MAXVAL
  min_x2 = MJ_MAXVAL
  min_y2 = MJ_MAXVAL
  min_z2 = MJ_MAXVAL
  sign = wp.vec2(-1.0, 1.0)
  for i in range(2):
    for j in range(2):
      for k in range(2):
        pos1 = xmat1 @ wp.vec3(sign[i] * size1[0], sign[j] * size1[1], sign[k] * size1[2])
        pos2 = xmat2 @ wp.vec3(sign[i] * size2[0], sign[j] * size2[1], sign[k] * size2[2])
        if pos1[0] > max_x1:
          max_x1 = pos1[0]
        if pos1[1] > max_y1:
          max_y1 = pos1[1]
        if pos1[2] > max_z1:
          max_z1 = pos1[2]
        if pos1[0] < min_x1:
          min_x1 = pos1[0]
        if pos1[1] < min_y1:
          min_y1 = pos1[1]
        if pos1[2] < min_z1:
          min_z1 = pos1[2]
        if pos2[0] > max_x2:
          max_x2 = pos2[0]
        if pos2[1] > max_y2:
          max_y2 = pos2[1]
        if pos2[2] > max_z2:
          max_z2 = pos2[2]
        if pos2[0] < min_x2:
          min_x2 = pos2[0]
        if pos2[1] < min_y2:
          min_y2 = pos2[1]
        if pos2[2] < min_z2:
          min_z2 = pos2[2]
  if center1[0] + max_x1 + margin < center2[0] + min_x2:
    return False
  if center1[1] + max_y1 + margin < center2[1] + min_y2:
    return False
  if center1[2] + max_z1 + margin < center2[2] + min_z2:
    return False
  if center2[0] + max_x2 + margin < center1[0] + min_x1:
    return False
  if center2[1] + max_y2 + margin < center1[1] + min_y1:
    return False
  if center2[2] + max_z2 + margin < center1[2] + min_z1:
    return False
  return True


@wp.func
def _ref_obb_filter(
  center1: wp.vec3,
  center2: wp.vec3,
  size1: wp.vec3,
  size2: wp.vec3,
  margin1: float,
  margin2: float,
  xpos1: wp.vec3,
  xpos2: wp.vec3,
  xmat1: wp.mat33,
  xmat2: wp.mat33,
) -> bool:
  """Original mat23/mat63 loop _obb_filter baseline from upstream/main."""
  margin = margin1 + margin2
  xcenter = mat23()
  normal = mat63()
  proj = wp.vec2()
  radius = wp.vec2()
  xcenter[0] = xmat1 @ center1 + xpos1
  xcenter[1] = xmat2 @ center2 + xpos2
  normal[0] = wp.vec3(xmat1[0, 0], xmat1[1, 0], xmat1[2, 0])
  normal[1] = wp.vec3(xmat1[0, 1], xmat1[1, 1], xmat1[2, 1])
  normal[2] = wp.vec3(xmat1[0, 2], xmat1[1, 2], xmat1[2, 2])
  normal[3] = wp.vec3(xmat2[0, 0], xmat2[1, 0], xmat2[2, 0])
  normal[4] = wp.vec3(xmat2[0, 1], xmat2[1, 1], xmat2[2, 1])
  normal[5] = wp.vec3(xmat2[0, 2], xmat2[1, 2], xmat2[2, 2])
  for j in range(2):
    for k in range(3):
      for i in range(2):
        proj[i] = wp.dot(xcenter[i], normal[3 * j + k])
        size = size1 if i == 0 else size2
        radius[i] = (
          wp.abs(size[0] * wp.dot(normal[3 * i + 0], normal[3 * j + k]))
          + wp.abs(size[1] * wp.dot(normal[3 * i + 1], normal[3 * j + k]))
          + wp.abs(size[2] * wp.dot(normal[3 * i + 2], normal[3 * j + k]))
        )
      if radius[0] + radius[1] + margin < wp.abs(proj[1] - proj[0]):
        return False
  return True


def _make_pair_kernel(fn):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    ngeom: int,
    pos: wp.array[wp.vec3],
    quat: wp.array[wp.quat],
    ctr: wp.array[wp.vec3],
    sz: wp.array[wp.vec3],
    mrg: wp.array[float],
    out: wp.array[int],
  ):
    i = wp.tid()
    hits = int(0)
    xm1 = quat_to_mat(quat[i])
    c1 = ctr[i]
    s1 = sz[i]
    p1 = pos[i]
    m1 = mrg[i]
    for j in range(ngeom):
      if j <= i:
        continue
      if fn(c1, ctr[j], s1, sz[j], m1, mrg[j], p1, pos[j], xm1, quat_to_mat(quat[j])):
        hits += 1
    out[i] = hits

  return kernel


def _time_fn(fn, is_cuda: bool, warmup: int = 5, iters: int = 25) -> tuple[float, float]:
  for _ in range(warmup):
    fn()
  wp.synchronize()
  ts = []
  if is_cuda:
    e0 = wp.Event(enable_timing=True)
    e1 = wp.Event(enable_timing=True)
    for _ in range(iters):
      wp.record_event(e0)
      fn()
      wp.record_event(e1)
      wp.synchronize_event(e1)
      ts.append(wp.get_event_elapsed_time(e0, e1))
  else:
    for _ in range(iters):
      t0 = time.perf_counter()
      fn()
      wp.synchronize()
      ts.append((time.perf_counter() - t0) * 1000.0)
  arr = np.asarray(ts, dtype=np.float64)
  return float(np.median(arr)), float(np.min(arr))


def main() -> None:
  wp.init()
  dev = wp.get_device()
  is_cuda = bool(dev.is_cuda)
  print("Broadphase microbenchmark improvement only; no end-to-end step-time claim.")
  print(f"device={dev} ({dev.name}) | warp={wp.__version__} | python={platform.python_version()}")

  ngeom = 4096
  npairs = ngeom * (ngeom - 1) // 2
  rng = np.random.default_rng(7)
  u = rng.random((ngeom, 3))
  q = np.stack(
    [
      np.sqrt(1.0 - u[:, 0]) * np.sin(2.0 * np.pi * u[:, 1]),
      np.sqrt(1.0 - u[:, 0]) * np.cos(2.0 * np.pi * u[:, 1]),
      np.sqrt(u[:, 0]) * np.sin(2.0 * np.pi * u[:, 2]),
      np.sqrt(u[:, 0]) * np.cos(2.0 * np.pi * u[:, 2]),
    ],
    axis=-1,
  ).astype(np.float32)

  pos = wp.array(rng.uniform(-0.8, 0.8, (ngeom, 3)).astype(np.float32), dtype=wp.vec3)
  quat = wp.array(q, dtype=wp.quat)
  ctr = wp.array(rng.uniform(-0.1, 0.1, (ngeom, 3)).astype(np.float32), dtype=wp.vec3)
  sz = wp.array(rng.uniform(0.05, 0.25, (ngeom, 3)).astype(np.float32), dtype=wp.vec3)
  mrg = wp.array(rng.uniform(0.0, 0.02, ngeom).astype(np.float32), dtype=float)
  out = wp.zeros(ngeom, dtype=int)

  print(f"\n1) L2-hot rotated box pairs ({ngeom} geoms, {npairs:,} unique pairs):")
  for name, old_fn, new_fn in (
    ("_aabb_filter", _ref_aabb_filter, cd._aabb_filter),
    ("_obb_filter", _ref_obb_filter, cd._obb_filter),
  ):
    k_old = _make_pair_kernel(old_fn)
    k_new = _make_pair_kernel(new_fn)
    med_old, min_old = _time_fn(
      lambda k=k_old: wp.launch(k, dim=ngeom, inputs=[ngeom, pos, quat, ctr, sz, mrg], outputs=[out]),
      is_cuda=is_cuda,
    )
    hits_old = int(out.numpy().sum())
    med_new, min_new = _time_fn(
      lambda k=k_new: wp.launch(k, dim=ngeom, inputs=[ngeom, pos, quat, ctr, sz, mrg], outputs=[out]),
      is_cuda=is_cuda,
    )
    hits_new = int(out.numpy().sum())
    assert hits_old == hits_new, f"{name} mismatch: {hits_old} vs {hits_new}"
    print(
      f"  {name:12s}: old={med_old:.3f} ms (min {min_old:.3f}) | "
      f"new={med_new:.3f} ms (min {min_new:.3f}) | "
      f"speedup={med_old / med_new:.2f}x | hits={hits_new}"
    )

  # Dense 32-box cluster broadphase check (reports current branch absolute GPU time).
  bodies = []
  for i in range(32):
    x = (i % 4) * 0.25 - 0.375
    y = ((i // 4) % 4) * 0.25 - 0.375
    z = (i // 16) * 0.25 + 0.5
    bodies.append(
      f'<body pos="{x:.3f} {y:.3f} {z:.3f}" euler="{(i * 37) % 180} {(i * 53) % 180} {(i * 71) % 180}">'
      '<freejoint/><geom type="box" size="0.22 0.14 0.08"/></body>'
    )
  mjm = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{''.join(bodies)}</worldbody></mujoco>")
  mjd = mujoco.MjData(mjm)
  mujoco.mj_fwdPosition(mjm, mjd)
  nworld = 256
  print(f"\n2) Dense 32-box broadphase ({nworld} worlds, current branch):")
  for bp_name, bp_type in (("NXN", BroadphaseType.NXN), ("SAP_TILE", BroadphaseType.SAP_TILE)):
    for flt_name, flt in (("AABB", BroadphaseFilter.AABB), ("OBB", BroadphaseFilter.OBB)):
      m = mjw.put_model(mjm)
      m.opt.broadphase = bp_type
      m.opt.broadphase_filter = BroadphaseFilter.SPHERE | flt
      d = mjw.make_data(mjm, nworld=nworld, nconmax=nworld * 64, njmax=16)
      d.qpos.assign(np.broadcast_to(mjd.qpos, (nworld, mjm.nq)).astype(np.float32))
      mjw.kinematics(m, d)
      mjw.com_pos(m, d)
      ctx = collision_core.create_collision_context(d.naconmax)
      fn = cd.nxn_broadphase if bp_type == BroadphaseType.NXN else cd.sap_broadphase
      fn(m, d, ctx)
      wp.synchronize()
      if is_cuda:
        with wp.ScopedCapture() as cap:
          d.ncollision.zero_()
          fn(m, d, ctx)
        med, mn = _time_fn(lambda c=cap.graph: wp.capture_launch(c), is_cuda=True, warmup=20, iters=100)
        del cap
      else:
        med, mn = _time_fn(lambda f=fn: (d.ncollision.zero_(), f(m, d, ctx)), is_cuda=False, warmup=3, iters=10)
      print(f"  {bp_name:8s} SPHERE|{flt_name:4s}: {med:.4f} ms (min {mn:.4f}) | ncoll={int(d.ncollision.numpy()[0])}")
      del ctx, d, m


if __name__ == "__main__":
  main()
