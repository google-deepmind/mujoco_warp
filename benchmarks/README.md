# MuJoCo Warp Benchmark Suite

MJWarp includes a collection of benchmarks for measuring performance across different robot models and scenarios.

## Installation

Make sure you have MuJoCo Warp installed for development:

```bash
uv venv
source .venv/bin/activate
uv pip install -e .[dev]
```

## Running Benchmarks

To execute all benchmarks, from the repository root run:

```bash
uv run python3 benchmarks/run.py
```

This will run all benchmarks and output metrics in a columnar format.

### Filtering Benchmarks

To run specific benchmarks, use the `-f` or `--filter` option with a regex pattern:

```bash
# Run only the humanoid benchmark
uv run python3 benchmarks/run.py -f humanoid

# Run all Unitree G1 variants
uv run python3 benchmarks/run.py -f unitree_g1

# Run all benchmarks with "cloth" in the name
uv run python3 benchmarks/run.py -f cloth
```

## Output Format

The benchmark script outputs metrics in a columnar format:

```
$ uv run python3 benchmarks/run.py -f humanoid
humanoid.jit_duration: 0.3430611090734601
humanoid.run_time 3.0016206190921366
humanoid.steps_per_second 2729192.3395961127
humanoid.converged_worlds 8192
humanoid.step 364.29383988433983
humanoid.step.forward 361.76275029720273
humanoid.step.forward.fwd_position 89.69937137590023
humanoid.step.forward.fwd_position.kinematics 16.32935900670418
...
```

With `--diff`, full-rollout comparisons follow the forward metrics. The two-world Warp example below checks each control direction at two perturbation sizes.

```
humanoid.diff.ctrl.checks: 4
humanoid.diff.ctrl.failed: 0
humanoid.diff.ctrl.max_error: 4.3256530480206834e-05
humanoid.diff.world0.ctrl.worst_adjoint: -2.111853521244263
humanoid.diff.world0.ctrl.worst_fd: -2.111896777774743
...
```

## Configuration

Benchmarks are configured using Python modules. Each benchmark directory (e.g., `benchmarks/humanoid/`) must contain an `__init__.py` file that defines `BENCHMARKS` and optionally `ASSETS`.

### `BENCHMARKS` List

The `BENCHMARKS` list contains dictionaries defining each benchmark variant.

Example from `benchmarks/humanoid/__init__.py`:

```python
BENCHMARKS = [
  {
    "name": "humanoid",
    "mjcf": "humanoid.xml",
    "nworld": 8192,
    "nconmax": 24,
    "njmax": 64,
  },
  {
    "name": "three_humanoids",
    "mjcf": "three_humanoids.xml",
    "nworld": 8192,
    "nconmax": 100,
    "njmax": 192,
  },
]
```

Fields:
- `name`: Unique identifier for the benchmark.
- `mjcf`: Path to the MJCF model file (relative to the benchmark directory).
- `nworld`: Number of parallel rollouts.
- `nconmax`: Maximum number of contacts per world.
- `njmax`: Maximum number of constraints per world.
- `nstep`: (Optional) Number of steps per rollout.
- `replay`: (Optional) NPZ file with ctrl sequence to replay.
- `diff`: (Optional) All three modes time the adjoints. Choose `warp` or `mujoco` to also check finite differences, or `speed` for timings alone.
- `assets`: (Optional) List of asset mappings (see below).

### `ASSETS` List

If a benchmark requires external assets (e.g., from MuJoCo Menagerie), they can be defined in the `ASSETS` list. `run.py` will automatically fetch them before running the benchmark.

Example:

```python
ASSETS = [
  {
    "source": "https://github.com/google-deepmind/mujoco_menagerie.git",
    "ref": "affef0836947b64cc06c4ab1cbf0152835693374",
  }
]
```

Each benchmark's `assets` field is a list of tuples mapping fetched assets into the benchmark workspace:

```python
"assets": [
  (ASSETS[0], "aloha"),                                        # copy aloha/ directory
  (ASSETS[1], "model/plugin/sdf/asset", "assets"),              # copy with rename
  (ASSETS[2], "aloha_sim/assets/ycb/*/google_64k", "assets/ycb"),  # glob pattern
]
```

Each tuple is `(asset, src_subpath[, dst_subpath])`. If `src_subpath` contains a `*`, it is expanded as a glob and each matching directory is copied into `dst_subpath` using the `*`-matched segment as the subdirectory name.

## Diff Checks

Use `--diff` to compare rigid-body adjoints with finite differences. For a short check on a smooth trajectory, start the humanoid at keyframe 2 (`no_efc`).

```bash
# Warp finite differences across parallel worlds
uv run benchmarks/run.py -f humanoid --diff --nworld 2 --nstep 3 --keyframe 2

# Float64 MuJoCo C finite differences for world 1, starting from the default squat pose
uv run benchmarks/run.py -f humanoid --diff mujoco --nworld 2 --nstep 3 --diff_world 1
```

Checks compare directional derivatives of a terminal velocity loss over all `--nstep` steps. The harness perturbs the initial positions, velocities, actuator activations and the complete recorded control sequence separately. It replays the integration state and applied controls using the benchmark's solver settings. See `DIFF_BENCHMARKS` in `benchmarks/diff/__init__.py` for the enabled benchmarks.

The checks run in a separate process after the forward benchmark. By default, finite-difference checks use one world. Set `--nworld` to check a batch. For benchmarks with a replay file, the recorded initial state takes precedence over `--keyframe`.

`--diff_world` selects the world for detailed results and the MuJoCo C reference (default `0`). Warp summaries cover all worlds. The selected world's results appear under keys such as `diff.world0.ctrl.worst_fd`.

Set `--atol` (default `1e-4`) and `--rtol` (default `1e-2`) to adjust tolerances. A nonzero `diff.failed` causes the command to exit with status 1. Check `diff.replay.max_error` first. Even with exact replay, finite differences may cross a contact or constraint boundary that the adjoint holds fixed. The float64 reference uses smaller perturbations than Warp and can help diagnose these mismatches.

Run `uv run --extra dev pytest benchmarks/diff/common_test.py` to check the harness on a small model with a stateful actuator.

### Adjoint Speed

Use `--diff speed` to measure forward, backward and full-call time and the backward-to-forward ratio at the benchmark's configured world count, without finite differences or per-world output.

```bash
uv run benchmarks/run.py -f humanoid --diff speed
```

Timing uses `--diff_steps=4` retained steps per window and `--nstep` repetitions, with held controls. Use `--nworld 4096` or `--nworld 8192` to override the batch size. The harness warms up CUDA graphs before timing and collects traces separately.

The timing metrics include `diff.jit_duration`, `diff.run_time`, `diff.steps_per_second` and `diff.step`. Here, `diff.run_time` measures the full forward/backward window. Breakdowns use `diff.step.*`. Add `"diff": "speed"` to a benchmark configuration to include these measurements in nightly sweeps.

## Adding New Benchmarks

To add a new benchmark:

1. Create a new directory under `benchmarks/` (e.g., `benchmarks/my_robot/`).
2. Place your MJCF model and any local assets in that directory.
3. Create an `__init__.py` file in that directory defining `BENCHMARKS` (and `ASSETS` if needed).
4. Run `uv run python3 benchmarks/run.py -f my_robot` to test it.

## Direct Usage of mjwarp-testspeed

You can also run `mjwarp-testspeed` directly for more control:

```bash
uv run mjwarp-testspeed benchmarks/humanoid/humanoid.xml \
  --nworld=8192 \
  --nconmax=24 \
  --njmax=64 \
  --format=short \
  --event_trace=true
```

See `mjwarp-testspeed --help` for all available options.
