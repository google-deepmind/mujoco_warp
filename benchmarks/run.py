#!/usr/bin/python3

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

"""run.py: runs MuJoCo Warp benchmarks.

Usage: python benchmarks/run.py [flags]

Example:
  python benchmarks/run.py -f humanoid
  python benchmarks/run.py -f humanoid --view
  python benchmarks/run.py --input git@github.com:google-deepmind/mujoco_warp.git#abc123f
  python benchmarks/run.py --input .
"""

import argparse
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from common import clone_if_needed
from common import ensure_pinned_clone
from common import uv_run
from diff import DIFF_FLAGS

_ARGS = None  # module level variable that gets populated with argparse results

# Ensure the active virtual environment's bin directory is in PATH so 'uv' can be found
_venv_bin = Path(sys.executable).parent.as_posix()
if _venv_bin not in os.environ.get("PATH", ""):
  os.environ["PATH"] = f"{_venv_bin}{os.path.pathsep}{os.environ.get('PATH', '')}"

logging.basicConfig(format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)


# benchmark discovery, assembly, and execution


def _discover_benchmarks(input_dir: str):
  """Discover benchmarks from __init__.py modules under input_dir/benchmarks."""
  benchmarks_dir = Path(input_dir) / "benchmarks"

  if benchmarks_dir.as_posix() not in sys.path:
    sys.path.insert(0, benchmarks_dir.as_posix())

  importlib.invalidate_caches()
  diff_benchmarks = importlib.reload(importlib.import_module("diff")).DIFF_BENCHMARKS if _ARGS.diff else ()

  for benchmark in sorted(benchmarks_dir.iterdir()):
    if not (benchmark / "__init__.py").exists():
      continue
    if benchmark.name in sys.modules:
      module = importlib.reload(sys.modules[benchmark.name])
    else:
      module = importlib.import_module(benchmark.name)
    for bm in getattr(module, "BENCHMARKS", []):
      if re.match(_ARGS.filter, bm["name"]) and (not _ARGS.diff or bm["name"] in diff_benchmarks):
        bm["_dir"] = benchmark
        yield bm


def _assemble_benchmark(bm: dict):
  """Assemble benchmark files into assets root."""
  benchmark_dir = Path(_ARGS.assets_root) / bm["name"]
  if benchmark_dir.exists():
    shutil.rmtree(benchmark_dir)
  benchmark_dir.mkdir(parents=True)

  for asset_spec in bm.get("assets", []):
    repo, repo_path, dst_path = (asset_spec + ("",))[:3]

    # repo clones are stored in the format: <assets_root>/_git/<repo_source>/<repo_ref>
    repo_dir = Path(_ARGS.assets_root) / "_git" / Path(repo["source"]).stem / repo["ref"]
    ensure_pinned_clone(repo["source"], repo["ref"], repo_dir)

    if "*" in repo_path:
      parts = Path(repo_path).parts
      offset = parts.index("*") - len(parts)
      for path in sorted(repo_dir.glob(repo_path)):
        if not path.is_dir():
          continue
        dest = benchmark_dir / dst_path / path.parts[offset]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(path, dest, dirs_exist_ok=True)
    else:
      shutil.copytree(repo_dir / repo_path, benchmark_dir / dst_path, dirs_exist_ok=True)

  # copy benchmark module files on top
  shutil.copytree(bm["_dir"], benchmark_dir, dirs_exist_ok=True)


def _bm_flags(bm: dict, benchmark_root: Path, exclude: tuple = ()) -> list:
  """Build --flag=value CLI args from a benchmark dict, shared by testspeed and viewer."""
  skip = ("name", "assets", "mjcf", "_dir", *exclude)
  cmd = []
  for field, value in bm.items():
    if field in skip:
      continue
    if field == "replay":
      cmd.append(f"--replay={(benchmark_root / value)}")
    elif isinstance(value, (list, tuple)):
      for item in value:
        cmd.append(f"--{field}={item}")
    else:
      cmd.append(f"--{field}={value}")
  return cmd


def _run_benchmark(bm: dict, input_dir: Path) -> dict:
  """Run a single benchmark via uv, returning parsed JSON."""
  benchmark_root = Path(_ARGS.assets_root) / bm["name"]
  cmd = [
    "mjwarp-testspeed",
    (benchmark_root / bm["mjcf"]).as_posix(),
    f"--clear_warp_cache={_ARGS.clear_warp_cache}",
    "--format=short",
    "--event_trace=true",
    "--memory=true",
    "--measure_solver=true",
    "--measure_alloc=true",
  ]
  bm = bm.copy()
  for key in ("nworld", "nstep", "device", "atol", "rtol", "diff_steps", "diff_world"):
    value = getattr(_ARGS, key)
    if value is not None:
      bm[key] = value
  if _ARGS.diff:
    bm["diff"] = _ARGS.diff
    if _ARGS.diff != "speed" and _ARGS.nworld is None:
      bm["nworld"] = 1
  cmd += _bm_flags(bm, benchmark_root)

  commands = [[arg for arg in cmd if not (arg.startswith("--") and arg.split("=", 1)[0][2:] in DIFF_FLAGS)]]
  if any(arg.startswith("--diff=") for arg in cmd):
    commands.append(["benchmarks/run.py", "--diff_worker", *cmd[1:]])
  data = {}
  for command in commands:
    try:
      result = uv_run(*command, cwd=input_dir)
    except subprocess.CalledProcessError as e:
      if e.returncode == 1 and "diff.failed:" in (e.stdout or ""):
        result = e
      else:
        if e.stdout:
          log.error("Benchmark %s stdout:\n%s", bm["name"], e.stdout)
        if e.stderr:
          log.error("Benchmark %s stderr:\n%s", bm["name"], e.stderr)
        raise
    for line in result.stdout.splitlines():
      parts = line.split()
      if len(parts) >= 2:
        data[parts[0]] = " ".join(parts[1:])
  return data


def _view_benchmark(bm: dict, input_dir: Path):
  """Launch mjwarp-viewer for a single benchmark."""
  benchmark_root = Path(_ARGS.assets_root) / bm["name"]
  cmd = [
    "mjwarp-viewer",
    (benchmark_root / bm["mjcf"]).as_posix(),
    "--nworld=1",
  ]
  # nworld is forced to 1 above for interactive viewing; function selects an
  # alternate benchmark entry point (e.g. render) that mjwarp-viewer doesn't support.
  cmd += _bm_flags(bm, benchmark_root, exclude=("nworld", "function", *DIFF_FLAGS))

  log.info("Command: uv run --extra viewer %s", " ".join(cmd))
  subprocess.run(("uv", "run", "--extra", "viewer") + tuple(cmd), cwd=input_dir, check=True)


def main():
  global _ARGS
  parser = argparse.ArgumentParser(description="Run MuJoCo Warp benchmarks.")
  parser.add_argument("--input", default=".", help="git uri or path to mujoco_warp repo to benchmark")
  parser.add_argument("-f", "--filter", default=".*", help="filter benchmarks by name (regex)")
  parser.add_argument("--view", action="store_true", help="open the benchmark in mjwarp-viewer instead of running testspeed")
  parser.add_argument("--assets_root", default="/tmp/benchmark_assets", help="root directory to assemble benchmark assets")
  parser.add_argument(
    "--clear_warp_cache",
    default=True,
    type=lambda v: v.lower() not in ("false", "0"),
    help="clear warp caches (kernel, LTO, CUDA compute)",
  )
  parser.add_argument("--nworld", type=int, default=None, help="override number of parallel worlds")
  parser.add_argument("--nstep", type=int, default=None, help="override rollout length and timing repetitions")
  parser.add_argument("--device", default=None, help="override Warp device")
  parser.add_argument("--atol", type=float, default=None, help="absolute tolerance for --diff (default: 1e-4)")
  parser.add_argument("--rtol", type=float, default=None, help="relative tolerance for --diff (default: 1e-2)")
  parser.add_argument("--diff_steps", type=int, default=None, help="steps in the timing window (default: 4)")
  parser.add_argument("--diff_world", type=int, default=None, help="world for detailed checks and the C reference (default: 0)")
  parser.add_argument(
    "--diff",
    nargs="?",
    const="warp",
    choices=("warp", "mujoco", "speed"),
    help="benchmark adjoints; warp/mujoco also check finite differences",
  )

  _ARGS = parser.parse_args()
  if _ARGS.diff and _ARGS.view:
    parser.error("--diff cannot be combined with --view")

  input_dir = clone_if_needed(_ARGS.input, "mjwarp-run-")
  benchmarks = list(_discover_benchmarks(input_dir))
  if _ARGS.diff and not benchmarks:
    parser.error("no enabled adjoint benchmarks matched; see benchmarks/diff/__init__.py")

  failed = False
  if _ARGS.view:
    if len(benchmarks) > 1:
      log.warning("--view: multiple benchmarks matched, truncating to first match: %s", benchmarks[0]["name"])
    elif len(benchmarks) == 0:
      log.error("--view: no benchmarks matched the regex filter '%s'", _ARGS.filter)
      sys.exit(1)
    bm = benchmarks[0]
    _assemble_benchmark(bm)
    _view_benchmark(bm, input_dir)
  else:
    log.info("Discovered %d benchmarks: [%s]", len(benchmarks), ", ".join(bm["name"] for bm in benchmarks))
    for bm in benchmarks:
      _assemble_benchmark(bm)
      metrics = _run_benchmark(bm, input_dir)
      failed |= int(metrics.get("diff.failed:", 0)) > 0
      for key, value in metrics.items():
        print(f"{bm['name']}.{key} {value}")

  # clean up cloned temp dir on success
  if ":" in _ARGS.input:
    log.info("Cleaning up temp dir %s...", input_dir)
    shutil.rmtree(input_dir, ignore_errors=True)

  if failed:
    sys.exit(1)


def _run_diff(argv):
  """Run diff diagnostics in the benchmark checkout, isolated from forward timing."""
  import numpy as np
  import warp as wp
  from absl import flags
  from diff import common as diff
  from etils import epath

  import mujoco_warp as mjw
  from mujoco_warp import testspeed as forward_benchmark
  from mujoco_warp._src import adjoint_util
  from mujoco_warp._src import cli
  from mujoco_warp._src.types import OverflowType

  backend = flags.DEFINE_enum("diff", "speed", ("warp", "mujoco", "speed"), "adjoint timing and finite-difference reference")
  diff_steps = flags.DEFINE_integer("diff_steps", 4, "steps in the timing window", lower_bound=1)
  diff_world = flags.DEFINE_integer("diff_world", 0, "world for detailed checks and the MuJoCo C reference", lower_bound=0)
  atol = flags.DEFINE_float("atol", 1e-4, "absolute tolerance for gradient checks", lower_bound=0)
  rtol = flags.DEFINE_float("rtol", 1e-2, "relative tolerance for gradient checks", lower_bound=0)
  argv = flags.FLAGS(argv)
  if len(argv) != 2:
    raise ValueError("Expected one MJCF path")
  if forward_benchmark._FUNCTION.value != "step":
    raise ValueError("--diff requires --function=step")
  wp.config.log_level = wp.LOG_WARNING if flags.FLAGS["verbosity"].value < 1 else wp.LOG_INFO
  wp.init()
  metrics = {}
  try:
    if not hasattr(mjw, "create_backward_context"):
      raise NotImplementedError("adjoint support is not available in this checkout")
    with wp.ScopedDevice(wp.get_device(cli.DEVICE.value)):
      mjm = cli.load_model(epath.Path(argv[1]))
      m, d, _, ctrls = cli.init_structs(mjw.step, mjm)
      if cli.NSTEP.value < 1:
        raise ValueError("--diff requires positive nstep")
      if m.opt.solver != mjw.SolverType.NEWTON:
        raise NotImplementedError("adjoints require Newton; the benchmark's solver setting was preserved")
      tolerances = dict(atol=atol.value, rtol=rtol.value)
      warn_overflow = m.opt.warn_overflow
      strict = forward_benchmark._OVERFLOW_BEHAVIOR.value == "error"
      m.opt.warn_overflow = 0 if strict else warn_overflow
      initial = adjoint_util._clone_nograd(d) if backend.value != "speed" else None
      controls = []

      def record(step, _trace, _latency):
        if strict:
          mask = int(np.bitwise_or.reduce(d.overflow.numpy() & warn_overflow))
          if mask:
            raise diff.DiffValidationError(f"rollout step {step}: {OverflowType(mask).name}")
        if initial is not None:
          controls.append(d.ctrl.numpy().copy())

      # This rollout prepares diagnostics only; forward timings came from another process.
      trace = cli.EVENT_TRACE.value
      flags.FLAGS.event_trace = False
      try:
        cli.unroll(mjw.step, m, d, None, record, ctrls)
      finally:
        flags.FLAGS.event_trace = trace
      if initial is not None:
        try:
          metrics = diff.check_gradients(
            mjm, m, initial, controls, backend.value, world_id=diff_world.value, terminal_velocity=d.qvel.numpy(), **tolerances
          )
        except diff.DiffValidationError as error:
          metrics = {"diff.rollout.failed": 1, "diff.rollout.error": str(error)}
        initial = None
        controls.clear()
      metrics = (
        diff.benchmark_adjoints(m, d, steps=diff_steps.value, samples=cli.NSTEP.value, trace=trace, **tolerances) | metrics
      )
  except (NotImplementedError, diff.DiffValidationError) as error:
    metrics.update({"diff.rollout.failed": 1, "diff.rollout.error": str(error)})
  failed = sum(value for key, value in metrics.items() if key.endswith(".failed") and key.count(".") == 2)
  failed += sum(not value for key, value in metrics.items() if key.endswith(".passed"))
  metrics["diff.failed"] = failed
  metrics = {
    key: None if isinstance(value, (float, np.floating)) and not np.isfinite(value) else value for key, value in metrics.items()
  }
  if forward_benchmark._FORMAT.value == "json":
    print(json.dumps(metrics))
  else:
    for key, value in metrics.items():
      print(f"{key}: {value}")
  if failed:
    raise SystemExit(1)


if __name__ == "__main__":
  if sys.argv[1:2] != ["--diff_worker"]:
    main()
  else:
    _run_diff([sys.argv[0], *sys.argv[2:]])
