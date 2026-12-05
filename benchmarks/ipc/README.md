# Incremental Potential Contact (IPC)

## Description

Deformable contact benchmarks sourced from [MuJoCo `model/flex`](https://github.com/google-deepmind/mujoco/tree/56548fb170e0c1cc9d3837e77e4e300b4be29205/model/flex), exercising barrier-free augmented-Lagrangian IPC (`<flag ipc="enable"/>` with `integrator="discrete"`) across thin 2D shells, sliding drawstring sleeves, rigid flexes, static primitive hoops, and dynamic rigid contents.

### ipc_bag

A liner bag resting inside a rigid-flex trash bin with six free spheres inside and a ribbon drawstring running through a stitched sleeve (`bag.npz` smoothly pulls the drawstring actuator to gather the mouth shut).

| Property | Value |
|----------|-------|
| Bodies | 679 |
| DoFs | 2049 |
| Actuators | 1 |
| Geoms | 10 |
| Flexes | 3 |
| Timestep | 0.002s |
| Solver | Newton |
| Friction | Pyramidal |
| Integrator | Discrete |
| Matrix Format | Sparse |

![ipc_bag](rollout_bag.webp)

### ipc_bag_hoop

Variant of `ipc_bag` where the bin is replaced by a ring of 48 static capsules so the bag hangs free; `bag_hoop.npz` pulls the drawstring actuator to gather the mouth shut and lift the spheres inside.

| Property | Value |
|----------|-------|
| Bodies | 679 |
| DoFs | 2049 |
| Actuators | 1 |
| Geoms | 60 |
| Flexes | 2 |
| Timestep | 0.002s |
| Solver | Newton |
| Friction | Pyramidal |
| Integrator | Discrete |
| Matrix Format | Sparse |

![ipc_bag_hoop](rollout_bag_hoop.webp)

## Creation steps

1. Each benchmark assembles the upstream [`model/flex`](https://github.com/google-deepmind/mujoco/tree/56548fb170e0c1cc9d3837e77e4e300b4be29205/model/flex) directory directly from the pinned [`google-deepmind/mujoco`](https://github.com/google-deepmind/mujoco) revision in `__init__.py` without duplicating MJCF assets in this repository.
2. All scenes run unmodified with their upstream XML options (`integrator="discrete"`, `<flag ipc="enable"/>`).
3. Open-loop control trajectories (`bag.npz` and `bag_hoop.npz`) hold the actuators at zero for 0.05s while the scene settles, then smoothly ramp each position actuator across its `ctrlrange` over 0.70s and hold for 0.25s.

## License

[LICENSE](LICENSE) contains the upstream Apache-2.0 license for [MuJoCo flex model assets (`model/flex/`)](https://github.com/google-deepmind/mujoco/tree/main/model/flex).
