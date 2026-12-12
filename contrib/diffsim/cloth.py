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
"""Fit a cloth's initial velocities to a terminal position and shape using Euler adjoints.

Run `uv run python contrib/diffsim/cloth.py --view` to animate the learned throw.
The contact-free example includes a shape objective: a center-of-mass target alone would not
exercise internal elastic forces on freely falling cloth.
"""

import argparse

import mujoco
import numpy as np
import warp as wp

import mujoco_warp as mjw


@wp.kernel
def _loss(
  # Model:
  body_dofadr: wp.array[int],
  flex_vertbodyid: wp.array[int],
  # Data in:
  qpos_in: wp.array2d[float],
  # In:
  rest_pos: wp.array[wp.vec3],
  target: wp.array[wp.vec3],
  scale: float,
  # Out:
  loss_out: wp.array[float],
):
  value = float(0.0)
  for vertex in range(target.shape[0]):
    dof = body_dofadr[flex_vertbodyid[vertex]]
    position = rest_pos[vertex] + wp.vec3(qpos_in[0, dof], qpos_in[0, dof + 1], qpos_in[0, dof + 2])
    delta = position - target[vertex]
    value += scale * wp.dot(delta, delta)
  loss_out[0] = value


@wp.kernel(enable_backward=False)
def _update(
  # In:
  gradient: wp.array2d[float],
  rate: float,
  # Data out:
  qvel_out: wp.array2d[float],
):
  w, dof = wp.tid()
  qvel_out[w, dof] -= rate * gradient[w, dof]


def optimize(size=8, steps=100, iterations=20, timestep=0.001, view=False, graph=True):
  """Optimizes a free cloth's launch velocities and returns the terminal loss history."""
  model = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option integrator="Euler" solver="Newton" timestep="{timestep}">
        <flag contact="disable"/>
      </option>
      <worldbody>
        <light pos="0 -2 4"/>
        <flexcomp name="cloth" type="grid" dim="2" count="{size} {size} 1"
                  spacing=".1 .1 .1" pos="0 0 1" mass="1" radius=".005">
          <elasticity young="100" poisson=".2" thickness=".01" damping=".002" elastic2d="both"/>
          <contact selfcollide="none"/>
        </flexcomp>
      </worldbody>
    </mujoco>
  """)
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  m = mjw.put_model(model)
  states = [mjw.put_data(model, data, nconmax=0, njmax=0) for _ in range(steps + 1)]
  target = data.flexvert_xpos.copy() + [0.3, 0.15, 0.2]
  # A non-rigid target makes the optimization depend on the flex force adjoints.
  target[:, 2] += 0.025 * np.cos(8 * target[:, 0]) * np.sin(6 * target[:, 1])
  rest_device = wp.array(data.flexvert_xpos, dtype=wp.vec3)
  target_device = wp.array(target, dtype=wp.vec3)
  loss = wp.zeros(1, requires_grad=True)
  rate = 0.25 * model.nflexvert / (steps * timestep) ** 2

  def rollout():
    for before, after in zip(states, states[1:]):
      mjw.step(m, before, after)
    wp.launch(
      _loss,
      dim=1,
      inputs=[m.body_dofadr, m.flex_vertbodyid, states[-1].qpos, rest_device, target_device, 1 / m.nflexvert],
      outputs=[loss],
    )

  # Each iteration uses the same state buffers, with a new initial velocity.
  with wp.Tape() as tape:
    rollout()
  tape.backward(loss)

  def replay():
    tape.zero()
    rollout()
    tape.backward(loss)

  captured = None
  if graph and iterations > 0 and wp.get_device().is_cuda:
    wp.synchronize()
    with wp.ScopedCapture() as capture:
      replay()
    captured = capture.graph

  history = []
  for iteration in range(iterations + 1):
    if iteration:
      if captured is None:
        replay()
      else:
        wp.capture_launch(captured)
    value = float(loss.numpy()[0])
    history.append(value)
    print(f"Iteration {iteration:3d}: loss={value:.8f}")
    if not np.isfinite(value):
      raise RuntimeError("The rollout became non-finite; reduce the Euler timestep or learning rate.")
    if iteration < iterations:
      wp.launch(_update, dim=states[0].qvel.shape, inputs=[states[0].qvel.grad, rate], outputs=[states[0].qvel])
  if view:
    import time

    from mujoco import viewer as mjviewer

    positions = [state.qpos.numpy()[0] for state in states]
    with mjviewer.launch_passive(model, data) as viewer:
      while viewer.is_running():
        for position in positions:
          if not viewer.is_running():
            break
          data.qpos[:] = position
          mujoco.mj_forward(model, data)
          viewer.sync()
          time.sleep(timestep)
  return history


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--size", type=int, default=8)
  parser.add_argument("--steps", type=int, default=100)
  parser.add_argument("--iterations", type=int, default=20)
  parser.add_argument("--timestep", type=float, default=0.001)
  parser.add_argument("--device", default=None)
  parser.add_argument("--kernel-cache-dir", default=None)
  parser.add_argument("--view", action="store_true")
  parser.add_argument(
    "--graph", action=argparse.BooleanOptionalAction, default=True, help="capture the rollout and backward on CUDA"
  )
  args = parser.parse_args()
  if args.kernel_cache_dir:
    wp.config.kernel_cache_dir = args.kernel_cache_dir
  wp.init()
  if args.device:
    wp.set_device(args.device)
  optimize(args.size, args.steps, args.iterations, args.timestep, args.view, args.graph)
