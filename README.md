[![GitHub Actions](https://img.shields.io/github/actions/workflow/status/google-deepmind/mujoco_warp/ci.yml?branch=main)](https://github.com/google-deepmind/mujoco_warp/actions/workflows/ci.yml?query=branch%3Amain)
[![Documentation](https://readthedocs.org/projects/mujoco/badge/?version=latest)](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html)
[![License](https://img.shields.io/github/license/google-deepmind/mujoco_warp)](https://github.com/google-deepmind/mujoco_warp/blob/main/LICENSE)
[![Nightly Benchmarks](https://img.shields.io/badge/Nightly-Benchmarks-blue)](https://google-deepmind.github.io/mujoco_warp/nightly/)

# MuJoCo Warp (MJWarp)

MJWarp is a GPU-accelerated version of the [MuJoCo](https://github.com/google-deepmind/mujoco) physics simulator, designed for NVIDIA hardware. MJWarp delivers high-throughput, accurate simulation for robotics research.

MJWarp is maintained by [Google DeepMind](https://deepmind.google/) and [NVIDIA](https://www.nvidia.com/) as part of the [Newton](https://github.com/newton-physics/newton) project.

# Getting started

MuJoCo Warp requires an NVIDIA GPU for fast simulation but supports CPU for development and debugging.

**Try it now:** view a simulation of a dancing humanoid robot locally on your machine:

```bash
git clone https://github.com/google-deepmind/mujoco_warp.git && cd mujoco_warp
python benchmarks/run.py -f unitree_g1_flat --view
```

Or try out [a tutorial in your browser](https://colab.research.google.com/github/google-deepmind/mujoco_warp/blob/main/notebooks/tutorial.ipynb) (no local setup required).

MJWarp is also available via PyPI:

```bash
pip install mujoco-warp
```

MJWarp depends only on the core MuJoCo bindings (`mujoco-core`). The `mjwarp-viewer` and `mjwarp-record` tools need the `viewer` extra:

```bash
pip install "mujoco-warp[viewer]"
```

# Examples

MuJoCo Warp simulates many kinds of physical systems, from rigid bodies with contacts to soft bodies, cloth, signed distance fields, and more. Here are a few examples of what it can do:

<table>
  <tr>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/unitree_g1/rollout_flat.webp" alt="Unitree G1">
      <br><b>python benchmarks/run.py -f unitree_g1_flat --view</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/unitree_g1/rollout_hfield.webp" alt="Unitree G1 Heightfield">
      <br><b>python benchmarks/run.py -f unitree_g1_hfield --view</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/myosim/rollout.webp" alt="MyoArm">
      <br><b>python benchmarks/run.py -f myoarm --view</b>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/aloha/rollout_clutter.webp" alt="ALOHA Clutter">
      <br><b>python benchmarks/run.py -f aloha_clutter --view</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/aloha/rollout_pot.webp" alt="ALOHA Pot">
      <br><b>python benchmarks/run.py -f aloha_pot --view</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/aloha/rollout_sdf.webp" alt="ALOHA SDF">
      <br><b>python benchmarks/run.py -f aloha_sdf --view</b>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/aloha/rollout_cloth.webp" alt="ALOHA Cloth">
      <br><b>python benchmarks/run.py -f aloha_cloth --view</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/humanoid/rollout_three_humanoids.webp" alt="Three Humanoids">
      <br><b>python benchmarks/run.py -f three_humanoids --view</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="benchmarks/cloth/rollout.webp" alt="Cloth">
      <br><b>python benchmarks/run.py -f cloth --view</b>
    </td>
  </tr>
</table>

Each of these scenes is benchmarked nightly and the [results are published nightly](https://google-deepmind.github.io/mujoco_warp/nightly/).

# Tips for developers

To set up MJWarp for development:

```bash
git clone https://github.com/google-deepmind/mujoco_warp.git && cd mujoco_warp
uv sync --all-extras  # install all optional dependencies for development
uv run pre-commit install  # enables ruff, uv-lock, and kernel-analyzer checks on commit
uv run pytest -n 8  # run all tests, verify everything works
```

If you plan to write Warp kernels for MJWarp, please use the `kernel_analyzer` vscode plugin located in [`contrib/kernel_analyzer`](https://github.com/google-deepmind/mujoco_warp/tree/main/contrib/kernel_analyzer).
See the [README](https://github.com/google-deepmind/mujoco_warp/blob/main/contrib/kernel_analyzer/README.md) there for details on how to install it and use it.  The same kernel analyzer will run on any PR
you open, so it's important to fix any issues it reports.

For performance profiling MJWarp, use the `--event_trace` flag on `mjwarp-testspeed` to get a full trace on a test scene of your choice:

```bash
mjwarp-testspeed benchmarks/humanoid/humanoid.xml --event_trace
```

`mjwarp-testspeed` has many configuration options, see ```mjwarp-testspeed --help``` for details.  For more details and advanced topics on using MJWarp, see the [MuJoCo Warp documentation](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html).

# Integrating MuJoCo Warp

There are many ways to use MuJoCo Warp in your projects. In many cases, you can directly install and use MJWarp as a drop-in replacement for MuJoCo.

If you prefer [PyTorch](https://pytorch.org/), consider one of these options:

* [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) and [reaf-sim](https://github.com/google-deepmind/reaf-sim) are the official first-party PyTorch simulation frameworks built by the MuJoCo team, supporting GPU-accelerated RL training, single-threaded sim eval execution, and end-to-end sim-to-real workflows.
* [Isaac Lab](https://github.com/isaac-sim/IsaacLab) integrates MJWarp via [Newton](https://github.com/newton-physics/newton).  This setup enables powerful, highly extensible multi-physics simulation with deep NVIDIA ecosystem integration.
* [mjlab](https://github.com/mujocolab/mjlab) exposes the [Isaac Lab](https://github.com/isaac-sim/IsaacLab) manager-based API directly on top of MJWarp rather than Newton.

If you prefer the [JAX](https://github.com/jax-ml/jax) ecosystem, you can use MJWarp via [MJX](https://mujoco.readthedocs.io/en/stable/mjx.html) and the legacy MJX environments in Playground's [`rss2025`](https://github.com/google-deepmind/mujoco_playground/tree/main/rss2025) directory.

# MuJoCo API Compatibility

MuJoCo Warp supports the same features as MuJoCo with the following exceptions:

- **Integrator**: `IMPLICITFAST` midpoint integrator feature is not supported
- **Solver**: `PGS` not yet supported (dual `noslip` post-pass not supported with `discrete` integrator or with capstan friction; opt-in `primalnoslip` works with `Newton` and `CG` across all integrators)
- **Actuator / Sensors**: `PLUGIN` types and sites in collision sensors (`distance`, `normal`, `fromto`) not yet supported
- **Flex**: experimental — not all features are implemented or optimized yet

# Differentiability

Use a [Warp tape](https://nvidia.github.io/warp/stable/user_guide/differentiability.html) to differentiate `mjw.step` and `mjw.fwd_kinematics`. For example, seed the final velocity with its own value to differentiate half its squared norm with respect to the initial state and control.

```python
m = mjw.put_model(mjm)
data = [mjw.make_data(mjm) for _ in range(5)]
with wp.Tape() as tape:
  for d, d_out in zip(data, data[1:]):
    mjw.step(m, d, d_out)

v = data[-1].qvel
tape.backward(grads={v: wp.clone(v, requires_grad=False)})
ctrl_grad = data[0].ctrl.grad
```

Pass a separate `Data` output for each recorded step and preserve its contents until backward. For a loss on the final body or site poses, call `mjw.fwd_kinematics(m, data[-1])` inside the tape after the last step.

To differentiate a contact solver parameter, enable its gradient before recording, for example `m.geom_solref.requires_grad = True`. After `tape.backward`, read `m.geom_solref.grad`. Contacts use `geom_solref` and `geom_solimp` according to geom priority and the solver mixing rule. Explicit contact pairs use `pair_solref` and `pair_solimp` instead. A nonzero `pair_solreffriction` overrides the elliptic friction reference and stays fixed during differentiation.

[Experimental step gradients](https://github.com/google-deepmind/mujoco_warp/issues/500) support rigid bodies, selected flex and tendon models, and muscle actuators. Capstan friction is supported in the forward pass only. Use the Newton solver, Euler or implicitfast integration, and pyramidal or elliptic friction cones. Disable sleeping. The derivative assumes a converged solution and holds contact features and constraint branches fixed. If Newton or line search stops early, the gradient at the recorded acceleration can differ from the derivative of those finite iterations.

# Batch Rendering

MJWarp includes a **high-throughput** GPU batch renderer designed for simultaneous rendering of cameras across many parallel simulation worlds. The renderer uses ray-tracing to render MuJoCo scenes at millions of frames per second on NVIDIA GPUs.

Key capabilities:
- Mesh rendering
- Texture support
- Heightfield rendering
- Flex deformable rendering
- Gaussian splat rendering
- Heterogeneous multi-camera support (different resolutions/FOV/intrinsics for each camera)
- Fisheye camera projection and lens distortion, including fields of view of 180° or more
- Lighting and shadow support

The renderer can optionally use OptiX hardware ray tracing in place of Warp's BVH: install it with `pip install mujoco-warp[optix]` (Python 3.12) and pass `backend="optix"` to `create_render_context`. OptiX rendering cannot be recorded into CUDA graphs.

See the [announcement PR](https://github.com/google-deepmind/mujoco_warp/pull/1113) for more details.

# License

MJWarp is released under the Apache 2.0 license. See [LICENSE](LICENSE) for details.
