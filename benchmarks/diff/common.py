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

"""Full-rollout gradient checks and adjoint timing helpers."""

import functools
import time

import mujoco
import numpy as np
import warp as wp

import mujoco_warp as mjw
from mujoco_warp._src import diff
from mujoco_warp._src import forward
from mujoco_warp._src.backward import io as io_bwd
from mujoco_warp._src.backward import util as util_bwd
from mujoco_warp._src.backward.types import SavedStep
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.warp_util import EventTracer


def _capture(operation, device):
  """Capture on CUDA; run eagerly on CPU, where backward graphs are unsupported."""
  if not device.is_cuda:
    return operation
  with wp.ScopedCapture(device=device) as captured:
    operation()
  return functools.partial(wp.capture_launch, captured.graph)


def _flatten_trace(trace, steps, prefix=""):
  """Aggregate repeated event scopes into nanoseconds per world-step."""
  metrics = {}
  for name, (times, children) in trace.items():
    key = prefix + name
    metrics[key] = 1e6 * sum(times) / steps
    metrics.update(_flatten_trace(children, steps, key + "."))
  return metrics


class DiffValidationError(RuntimeError):
  """A rollout could not provide a valid gradient comparison."""


def _compare(metrics, prefix, adjoint, finite, worlds, epsilon, atol, rtol):
  """Accumulate counts and retain the worst comparison across perturbation sizes."""
  error = np.abs(adjoint - finite)
  tolerance = atol + rtol * np.maximum(np.abs(adjoint), np.abs(finite))
  valid = np.isfinite(adjoint) & np.isfinite(finite)
  passed = valid & (error <= tolerance)
  ratio = np.divide(error, tolerance, out=np.where(error == 0, 0.0, np.inf), where=tolerance > 0)
  ratio[~valid] = np.inf
  metrics[f"{prefix}.checks"] = metrics.get(f"{prefix}.checks", 0) + len(worlds)
  metrics[f"{prefix}.failed"] = metrics.get(f"{prefix}.failed", 0) + int(np.count_nonzero(~passed))
  metrics[f"{prefix}.max_error"] = max(metrics.get(f"{prefix}.max_error", 0.0), float(np.max(np.where(valid, error, np.inf))))
  worst = int(np.argmax(ratio))
  if ratio[worst] > metrics.get(f"{prefix}.worst_error_ratio", -1.0):
    result = dict(
      worst_world=int(worlds[worst]),
      worst_epsilon=epsilon,
      worst_adjoint=float(adjoint[worst]),
      worst_fd=float(finite[worst]),
      worst_error_ratio=float(ratio[worst]),
    )
    metrics.update({f"{prefix}.{key}": value for key, value in result.items()})


def _native_rollout(mjm, initial, controls, world):
  """Build a float64 reference that restores the same initial state for each trial."""
  data = mujoco.MjData(mjm)
  data.time = float(initial.time.numpy()[world])
  for name in (*forward._STEP_STATE_FIELDS, "qacc_warmstart"):
    if name != "time":
      getattr(data, name)[:] = getattr(initial, name).numpy()[world]
  spec = mujoco.mjtState.mjSTATE_INTEGRATION
  state = np.empty(mujoco.mj_stateSize(mjm, spec))
  mujoco.mj_getState(mjm, data, state, spec)

  def rollout(field=None, trial=None):
    mujoco.mj_resetData(mjm, data)
    mujoco.mj_setState(mjm, data, state, spec)
    if field is not None and field != "ctrl":
      getattr(data, field)[:] = trial[0]
    for control in trial[:, 0] if field == "ctrl" else controls[:, world]:
      data.ctrl[:] = control
      mujoco.mj_step(mjm, data)
    for warning in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC):
      if data.warning[warning].number:
        raise DiffValidationError(f"MuJoCo C rollout: {warning.name}")
    return data.qvel.copy()[None]

  return rollout


def check_gradients(mjm, m, initial, controls, backend, *, world_id=0, terminal_velocity=None, atol=1e-4, rtol=1e-2):
  """Compare full-rollout velocity VJPs using compact checkpoints and exact applied controls."""
  if not 0 <= world_id < initial.nworld:
    raise ValueError(f"diff_world={world_id} must be between 0 and {initial.nworld - 1}")
  source, output = (util_bwd.clone_nograd(initial) for _ in range(2))
  worlds = np.arange(initial.nworld) if backend == "warp" else np.array([world_id])
  selected = world_id if backend == "warp" else 0
  epsilons = (1e-2, 3e-3) if backend == "warp" else (1e-5, 3e-6)
  state_fields = tuple(name for name in ("qpos", "qvel", "act") if getattr(source, name).size)
  checkpoint_fields = (*state_fields, "qacc_warmstart", "time")
  if not m.opt.run_qacc_smooth:
    checkpoint_fields += ("qacc_smooth",)

  controls = np.asarray(controls, dtype=np.float32)
  if controls.ndim != 3 or controls.shape[1:] != initial.ctrl.shape or not len(controls):
    raise ValueError(f"controls must have shape (nstep, {initial.nworld}, {m.nu}) with nstep > 0")
  steps = len(controls)
  metrics = {"diff.world": world_id, "diff.rollout_steps": steps}
  rng = np.random.default_rng(0)
  seed = rng.normal(size=initial.qvel.shape).astype(np.float32)
  seed /= np.maximum(np.linalg.norm(seed, axis=1, keepdims=True), 1e-15)
  bars = {name: wp.zeros_like(getattr(source, name), requires_grad=False) for name in state_fields}
  bars["qvel"].assign(seed)

  def check_overflow(step):
    mask = int(np.bitwise_or.reduce(output.overflow.numpy()))
    if mask:
      raise DiffValidationError(f"diff rollout step {step}: {OverflowType(mask).name}")

  def forward_step():
    output.overflow.zero_()
    mjw.step(m, source, output)
    io_bwd.copy_state_step(m, output, source)

  # One replay buffer and one reusable step tape; no full Data per trajectory step.
  if m.nu:
    source.ctrl.assign(controls[0])
  output.overflow.zero_()
  with wp.Tape() as tape:
    mjw.step(m, source, output)
  bc = next(s.context for _, s in diff.recorded_states(tape) if isinstance(s, SavedStep))
  check_overflow(0)

  def backward_step():
    output.overflow.zero_()
    mjw.step(m, source, output)
    tape.zero()
    tape.backward(grads={getattr(output, name): bar for name, bar in bars.items()})

  backward_step()
  run_forward = _capture(forward_step, initial.qvel.device)
  run_backward = _capture(backward_step, initial.qvel.device)

  def snapshot():
    return {name: getattr(source, name).numpy().copy() for name in checkpoint_fields}

  def rollout(field=None, trial=None, checkpoints=None):
    io_bwd.copy_state_step(m, initial, source)
    if field is not None and field != "ctrl":
      getattr(source, field).assign(trial)
    if checkpoints is not None:
      checkpoints.append(snapshot())
    for step, control in enumerate(trial if field == "ctrl" else controls):
      if m.nu:
        source.ctrl.assign(control)
      run_forward()
      check_overflow(step)
      if checkpoints is not None:
        checkpoints.append(snapshot())
    return source.qvel.numpy().astype(float)

  checkpoints = []
  nominal = rollout(checkpoints=checkpoints)
  replay_error, replay_passed = 0.0, True
  if terminal_velocity is not None:
    replay_error = float(np.max(np.abs(nominal - terminal_velocity)))
    replay_passed = bool(np.allclose(nominal, terminal_velocity, atol=atol, rtol=rtol))
  ctrl_gradient = np.empty((steps, len(worlds), m.nu), dtype=float)
  for step in reversed(range(steps)):
    for name, value in checkpoints[step].items():
      getattr(source, name).assign(value)
    if m.nu:
      source.ctrl.assign(controls[step])
    if bc.collision_ctx is not None:
      bc.collision_ctx.overflow.zero_()
    run_backward()
    check_overflow(step)
    if bc.collision_ctx is not None and bc.collision_ctx.overflow.numpy().any():
      raise DiffValidationError(f"adjoint geometry replay failed at rollout step {step}")
    for name in state_fields:
      actual, expected = getattr(output, name).numpy(), checkpoints[step + 1][name]
      replay_error = float(np.maximum(replay_error, np.max(np.abs(actual - expected))))
      replay_passed &= bool(np.allclose(actual, expected, atol=atol, rtol=rtol))
      wp.copy(bars[name], getattr(source, name).grad)
    if m.nu:
      ctrl_gradient[step] = source.ctrl.grad.numpy()[worlds]
  gradients = {name: bar.numpy()[worlds].astype(float) for name, bar in bars.items()}
  if m.nu:
    gradients["ctrl"] = ctrl_gradient
  metrics.update({"diff.replay.max_error": replay_error, "diff.replay.passed": int(replay_passed)})
  del checkpoints

  reference = rollout
  if backend == "mujoco":
    reference = _native_rollout(mjm, initial, controls, world_id)
    metrics["diff.forward_error"] = float(np.max(np.abs(reference()[0] - nominal[world_id])))
  dtype = float if backend == "mujoco" else np.float32
  for name, gradient in gradients.items():
    base = controls[:, worlds] if name == "ctrl" else getattr(initial, name).numpy()[worlds]
    base = base.astype(dtype, copy=False)
    shape = (steps, initial.nworld, m.nu) if name == "ctrl" else (initial.nworld, mjm.nv if name == "qpos" else base.shape[-1])
    direction = rng.normal(size=shape)
    direction = direction[:, worlds] if name == "ctrl" else direction[worlds]
    axes = (0, 2) if name == "ctrl" else 1
    direction /= np.linalg.norm(direction, axis=axes, keepdims=True)
    if name == "ctrl":
      ranges = m.actuator_ctrlrange.numpy()
      ranges = ranges[worlds % len(ranges)]
      limited = m.actuator_ctrllimited.numpy() & (not (m.opt.disableflags & mjw.DisableBit.CLAMPCTRL))
    for epsilon in epsilons:
      trials = []
      for sign in (1, -1):
        trial = base.astype(float)
        if name == "qpos":
          for world in range(len(worlds)):
            mujoco.mj_integratePos(mjm, trial[world], direction[world], sign * epsilon)
        else:
          trial += sign * epsilon * direction
        if name == "ctrl":
          trial = np.where(limited, np.clip(trial, ranges[..., 0], ranges[..., 1]), trial)
        trials.append(trial.astype(base.dtype))
      plus, minus = trials
      values = [reference(name, trial) for trial in trials]
      actual = np.sum(gradient * (plus.astype(float) - minus), axis=axes) / (2 * epsilon)
      finite = np.sum((values[0] - values[1]) * seed[worlds], axis=1) / (2 * epsilon)
      for prefix, rows in ((f"diff.{name}", np.arange(len(worlds))), (f"diff.world{world_id}.{name}", np.array([selected]))):
        _compare(metrics, prefix, actual[rows], finite[rows], worlds[rows], epsilon, atol, rtol)
  tape.zero()
  return metrics


def benchmark_adjoints(m, d, *, steps=4, samples, trace=False, atol=1e-4, rtol=1e-2):
  """Time a fixed held-control window with retained states and independently captured operations."""
  device, total_steps = d.qvel.device, d.nworld * steps
  states = [util_bwd.clone_nograd(d) for _ in range(steps + 1)]
  started = time.perf_counter()

  def forward_window():
    for before, after in zip(states, states[1:]):
      mjw.step(m, before, after)

  with wp.Tape() as tape:
    forward_window()

  bc = next(s.context for _, s in diff.recorded_states(tape) if isinstance(s, SavedStep))

  def read(arrays):
    return np.concatenate([array.numpy().reshape(d.nworld, -1) for array in arrays if array.size], axis=1, dtype=np.float64)

  def error_norm(arrays, reference, scale=1.0):
    values = read(arrays)
    if scale != 1.0:
      values /= scale
    values -= reference
    return np.linalg.norm(values, axis=1)

  outputs = (states[-1].qpos, states[-1].qvel, states[-1].act)
  reference_output = read(outputs)
  rng = np.random.default_rng(190)
  seed_values = {
    array: rng.normal(size=array.shape).astype(np.float32) * scale
    for array, scale in zip(outputs, (1.0, 0.03, 0.01))
    if array.size
  }
  seeds = {field: wp.array(value, device=device) for field, value in seed_values.items()}

  def backward_window():
    tape.zero()
    tape.backward(grads=seeds)

  def full_window():
    forward_window()
    backward_window()

  backward_window()
  fields = ("qpos", "qvel", "act", "ctrl", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat")
  gradients = [getattr(states[0], name).grad for name in fields if getattr(states[0], name).size]
  reference = read(gradients)
  repeatability, passed = 0.0, np.ones(d.nworld, dtype=bool)
  metrics = dict.fromkeys(("jit_duration", "run_time", "steps_per_second", "converged_worlds", "step"))
  metrics.update(nstep=steps, samples=samples, nworld=d.nworld)
  jit_duration = time.perf_counter() - started
  norm = np.linalg.norm(reference, axis=1)
  gradient_limit, gradient_scale = atol + rtol * norm, np.maximum(norm, 1e-6)
  output_limit = atol + rtol * np.linalg.norm(reference_output, axis=1)
  for name, operation in (("forward", forward_window), ("backward", backward_window), ("full", full_window)):
    started = time.perf_counter()
    if not device.is_cuda:
      operation()
    run = _capture(operation, device)
    wp.synchronize_device(device)
    jit_duration += time.perf_counter() - started
    until = time.perf_counter() + 0.4
    while time.perf_counter() < until:
      run()
      wp.synchronize_device(device)
    times = []
    for _ in range(samples):
      started = time.perf_counter()
      run()
      wp.synchronize_device(device)
      times.append(time.perf_counter() - started)
    elapsed, p95 = map(float, np.percentile(times, (50, 95)))
    prefix = "" if name == "full" else f"{name}."
    metrics[f"{prefix}run_time"] = elapsed
    metrics[f"{prefix}steps_per_second"] = total_steps / elapsed
    metrics[f"{prefix}run_time_p95"] = p95
    metrics["step" if name == "full" else f"step.{name}"] = 1e9 * elapsed / total_steps
    if name != "forward":
      for scale in (1.0, 17.0):
        for field, value in seed_values.items():
          seeds[field].assign(value * scale)
        run()
        error = error_norm(gradients, reference, scale)
        repeatability = float(np.maximum(repeatability, np.max(error / gradient_scale)))
        passed &= np.isfinite(error) & (error <= gradient_limit)
      for field, value in seed_values.items():
        seeds[field].assign(value)
    error = error_norm(outputs, reference_output)
    passed &= np.isfinite(error) & (error <= output_limit)
    if trace and name != "full" and device.is_cuda:
      # Profile a separate graph so event instrumentation cannot affect wall-time samples.
      with EventTracer() as tracer:
        profile = _capture(operation, device)
        profile()
        wp.synchronize_device(device)
        for key, value in _flatten_trace(tracer.trace(), total_steps).items():
          if "." in key and key != "step.forward":
            child = key.split(".", 1)[1]
            if name == "forward":
              child = child.removeprefix("forward.")
            metrics[f"step.{name}.{child}"] = value
  overflow = np.bitwise_or.reduce([state.overflow.numpy() for state in states[1:]], axis=0)
  if bc.collision_ctx is not None:
    overflow |= bc.collision_ctx.overflow.numpy()
  capped = np.any([state.solver_niter.numpy() >= m.opt.iterations for state in states[1:]], axis=0)
  passed &= (overflow == 0) & ~capped
  metrics.update(
    jit_duration=jit_duration,
    backward_forward_ratio=metrics["backward.run_time"] / metrics["forward.run_time"],
    peak_pool_memory=wp.get_mempool_used_mem_high(device) if device.is_cuda else 0,
    repeatability_error=repeatability,
    overflow=int(np.bitwise_or.reduce(overflow)),
    solver_iteration_cap_worlds=int(capped.sum()),
    converged_worlds=int(passed.sum()),
    passed=int(passed.all()),
  )
  return {f"diff.{key}": value for key, value in metrics.items()}
