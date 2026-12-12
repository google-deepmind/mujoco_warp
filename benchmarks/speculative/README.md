# Speculative Contacts

## Description

Rigid-body continuous collision detection benchmarks sourced from [MuJoCo `model/speculative`](https://github.com/google-deepmind/mujoco/tree/640ad090bf739e1d8688a55ae111906f4d3b64f4/model/speculative), exercising [speculative contacts](https://mujoco.readthedocs.io/en/latest/computation/speculative.html) (`<flag speculative="enable"/>`) across thin plates, interlocking capsule links, and high-speed linear and rotational sweeps.

### speculative_newton

Five 3 mm thick steel plates suspended on twin wires; the first plate swings from 58° at ~3 m/s (4× plate thickness per step) and transfers momentum elastically without tunneling.

| Property | Value |
|----------|-------|
| Bodies | 6 |
| DoFs | 5 |
| Actuators | 0 |
| Geoms | 22 |
| Timestep | 0.004s |
| Solver | Newton |
| Friction | Elliptic |
| Integrator | Euler |
| Matrix Format | Dense |

![speculative_newton](rollout_newton.webp)

### speculative_chain

Four free-jointed rectangular links built from 6 mm radius capsules drop with 13 cm of slack onto a fixed horizontal catch bar, arresting in sequence as the chain pulls taut.

| Property | Value |
|----------|-------|
| Bodies | 5 |
| DoFs | 24 |
| Actuators | 0 |
| Geoms | 19 |
| Timestep | 0.006s |
| Solver | Newton |
| Friction | Pyramidal |
| Integrator | Euler |
| Matrix Format | Dense |

![speculative_chain](rollout_chain.webp)

### speculative_flipper

A spring-loaded plunger launches a 4 cm sphere into a 1.2 cm thick hinged bat whipping through the impact zone, combining linear and rotational sweeps exceeding geom thicknesses.

| Property | Value |
|----------|-------|
| Bodies | 4 |
| DoFs | 8 |
| Actuators | 1 |
| Geoms | 5 |
| Timestep | 0.01s |
| Solver | Newton |
| Friction | Pyramidal |
| Integrator | Euler |
| Matrix Format | Dense |

![speculative_flipper](rollout_flipper.webp)

## Creation steps

1. Each benchmark assembles the upstream [`model/speculative`](https://github.com/google-deepmind/mujoco/tree/640ad090bf739e1d8688a55ae111906f4d3b64f4/model/speculative) directory directly from the pinned [`google-deepmind/mujoco`](https://github.com/google-deepmind/mujoco) revision in `__init__.py` without duplicating MJCF assets in this repository.
2. `speculative_chain` and `speculative_flipper` run unmodified with their upstream XML options; `speculative_newton` overrides `opt.cone=elliptic` to avoid `float32` pyramidal Cholesky `NaN` with `friction="0"`.

## License

[LICENSE](LICENSE) contains the upstream Apache-2.0 license for [MuJoCo speculative contact model assets (`model/speculative/`)](https://github.com/google-deepmind/mujoco/tree/main/model/speculative).
