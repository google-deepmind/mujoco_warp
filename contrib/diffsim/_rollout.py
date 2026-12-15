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
"""One-step gradient checkpointing for differentiable simulation demos."""

import warp as wp

import mujoco_warp as mjw


@wp.kernel(enable_backward=False)
def _seed_loss(
  # In:
  loss_grad: wp.array[float],
  # Out:
  terms_grad_out: wp.array2d[float],
):
  worldid, term = wp.tid()
  terms_grad_out[worldid, term] = loss_grad[0]


@wp.kernel(enable_backward=False)
def _accumulate_grad(
  # In:
  grad: wp.array[float],
  # Out:
  total_out: wp.array[float],
):
  i = wp.tid()
  total_out[i] += grad[i]


def _can_replay_step(m: mjw.Model) -> bool:
  """Whether the demo checkpoints contain all state needed by the rigid step adjoint."""
  return not (
    m.na
    or m.ntendon
    or m.nflex
    or m.nmocap
    or m.nhistory
    or m.opt.enableflags & mjw.EnableBit.SLEEP
    or m.opt.disableflags & mjw.DisableBit.WARMSTART
    or not m.opt.run_collision_detection
  )


class Rollout:
  """Save checkpoints and replay one physics step at a time in reverse order."""

  _FIELDS = ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "time")

  def __init__(self, demo, horizon):
    self.demo = demo
    d = demo.datas[0]
    self._restore_solution = _can_replay_step(demo.m)
    # Newton updates Ma incrementally. Recomputing it as M @ qacc can change the velocity update.
    if self._restore_solution:
      self.efc_Ma = wp.empty((horizon, *d.efc.Ma.shape), dtype=d.efc.Ma.dtype)

    # Only primal values need a history. The state cotangents pass directly between steps.
    for name in self._FIELDS:
      field = getattr(d, name)
      setattr(self, name, wp.empty((horizon + 1, *field.shape), dtype=field.dtype))
    self.state_grads = {
      name: wp.zeros_like(getattr(d, name), requires_grad=False) for name in ("qpos", "qvel", "act") if getattr(d, name).size
    }
    self.param_grads = []
    self.step_tape = None
    self.forward_graph = None
    self.backward_graph = None

  def prepare(self, graph):
    self.param_grads = [wp.zeros_like(param, requires_grad=False) for param in self.demo.params]
    if self._restore_solution:
      # Record the step and its output loss once. Replay refreshes the integrator's
      # temporary arrays and any output poses used by the loss.
      d, d_out = self.demo.datas
      self.demo.reset()
      self.demo.step_index.zero_()
      self.demo.loss_terms.zero_()
      self.demo.prepare_step(d)
      with wp.Tape() as self.step_tape:
        mjw.step(self.demo.m, d, d_out)
        self.demo.step_loss(d, d_out)
    if graph and wp.get_device().is_cuda:
      self._capture()

  def save(self, step, d):
    for name in self._FIELDS:
      field = getattr(d, name)
      wp.copy(getattr(self, name), field, dest_offset=step * field.size)

  def restore(self, step, d):
    for name in self._FIELDS:
      field = getattr(d, name)
      wp.copy(field, getattr(self, name), src_offset=step * field.size, count=field.size)

  def _forward_step(self):
    self.demo._physics_step()
    d, d_out = self.demo.datas
    for name in (*self._FIELDS, "overflow"):
      if getattr(d, name).size:
        wp.copy(getattr(d, name), getattr(d_out, name))

  def forward(self, tape):
    """Record the whole checkpointed loop as one operation on the outer tape."""
    d, d_out = self.demo.datas
    self.demo.loss_terms.zero_()
    self.save(0, d)
    for step in range(self.demo.horizon):
      self.demo.step_index.fill_(step)
      if self.forward_graph is None:
        self._forward_step()
      else:
        wp.capture_launch(self.forward_graph)
      self.save(step + 1, d)
      if self._restore_solution:
        wp.copy(self.efc_Ma, d_out.efc.Ma, dest_offset=step * d_out.efc.Ma.size)
    # Each thread accumulates one term through time. Sum them once per rollout.
    wp.utils.array_sum(self.demo.loss_terms, out=self.demo.loss)
    tape.record_func(self._backward, [self.demo.loss, *self.demo.params, *self.demo.model_params])

  def _backward(self):
    """Walk checkpoints in reverse, dropping the state cotangents at truncation boundaries."""
    for grad in self.param_grads:
      grad.zero_()
    tbptt = self.demo.args.tbptt
    for step in reversed(range(self.demo.horizon)):
      if step + 1 == self.demo.horizon or (tbptt is not None and (step + 1) % tbptt == 0):
        for grad in self.state_grads.values():
          grad.zero_()
      self.demo.step_index.fill_(step)
      self.restore(step, self.demo.datas[0])
      if self._restore_solution:
        # advance() copied step t's Newton solution into the warm start at t + 1.
        # Restore it directly, including for worlds that exhausted the solver budget.
        out = self.demo.datas[1]
        wp.copy(out.qacc, self.qacc_warmstart, src_offset=(step + 1) * out.qacc.size, count=out.qacc.size)
        wp.copy(out.efc.Ma, self.efc_Ma, src_offset=step * out.efc.Ma.size, count=out.efc.Ma.size)
      if self.backward_graph is None:
        self._backward_step()
      else:
        wp.capture_launch(self.backward_graph)
    for param, grad in zip(self.demo.params, self.param_grads):
      wp.copy(param.grad, grad)

  def _integrate_solution(self):
    """Rebuild the rigid step at the restored qacc and efc.Ma without rerunning Newton."""
    m = self.demo.m
    d, d_out = self.demo.datas
    for name in ("time", "qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied", "eq_active"):
      if getattr(d, name).size:
        wp.copy(getattr(d_out, name), getattr(d, name))
    mjw.step1(m, d_out)
    mjw.fwd_actuation(m, d_out)
    if m.opt.integrator == mjw.IntegratorType.EULER:
      mjw.euler(m, d_out)
    else:
      mjw.implicit(m, d_out)
    self.demo.step_loss(d, d_out)

  def _backward_step(self):
    d, d_out = self.demo.datas
    tape = self.step_tape
    if tape is None:
      with wp.Tape() as tape:
        self.demo._physics_step()
    else:
      # Input poses and commands depend on the current checkpoint.
      with wp.Tape() as inputs:
        self.demo.prepare_step(d)
      self._integrate_solution()
      inputs.zero()
    tape.zero()
    for param in (*self.demo.params, *self.demo.model_params):
      param.grad.zero_()
    wp.launch(_seed_loss, dim=self.demo.loss_terms.shape, inputs=[self.demo.loss.grad], outputs=[self.demo.loss_terms.grad])
    for name, grad in self.state_grads.items():
      wp.copy(getattr(d_out, name).grad, grad)
    tape.backward()
    if self.step_tape is not None:
      inputs.backward()
    for name, grad in self.state_grads.items():
      wp.copy(grad, getattr(d, name).grad)
    for param, grad in zip(self.demo.params, self.param_grads):
      wp.launch(_accumulate_grad, dim=param.size, inputs=[param.grad], outputs=[grad])

  def _capture(self):
    demo = self.demo

    def reset():
      demo.reset()
      demo.loss_terms.zero_()
      demo.step_index.zero_()
      for grad in (*self.state_grads.values(), *self.param_grads):
        grad.zero_()

    reset()
    self._backward_step()
    wp.synchronize()

    reset()
    with wp.ScopedCapture() as capture:
      self._forward_step()
    self.forward_graph = capture.graph

    with wp.ScopedCapture() as capture:
      self._backward_step()
    self.backward_graph = capture.graph
