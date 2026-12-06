# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A DFlash training step's forward and backward, captured once as CUDA graphs and replayed.

An offline or streaming DFlash step issues several hundred kernels from Python -- anchor
sampling, the block mask, the compiled draft body, the fused loss and the backward of each --
and the host issues them more slowly than the GPU runs them. With the anchor count fixed, every
step has the same shapes, so one capture serves the whole run and a step launches as two
replays.
"""

import torch

__all__ = ["StepGraph"]


class _Replay(torch.autograd.Function):
    """Replays the captured forward; its backward replays the captured gradient pass."""

    @staticmethod
    def forward(ctx, graph, *params):
        ctx.graph = graph
        graph.forward_graph.replay()
        return graph.loss.detach()

    @staticmethod
    def backward(ctx, grad_loss):
        graph = ctx.graph
        graph.grad_loss.copy_(grad_loss)
        graph.backward_graph.replay()
        return (None, *graph.grads)


class StepGraph:
    """``run``'s forward and its gradient with respect to ``params``, as two CUDA graphs.

    ``run(params, **inputs)`` computes ``(loss, *extras)`` with the module's parameters taken
    from ``params`` and must not sync with the host. A call copies the batch into the
    captured inputs, replays, and returns the loss -- whose backward replays the gradient pass
    and hands the gradients to the real parameters, so DDP's hooks see them -- and clones of
    the extras, which the next replay overwrites.
    """

    def __init__(self, run, inputs, named_params, warmup_steps=3):
        """Warm ``run`` up on ``inputs``, then capture its forward and its backward."""
        self.params = list(named_params.values())
        self.inputs = {key: value.clone() for key, value in inputs.items()}
        # Leaves sharing the parameters' storage, without their autograd history: DDP holds
        # the parameters' gradient accumulators from its construction on the default stream,
        # and a capture whose backward reaches them would wait on that stream. These get
        # fresh accumulators on the capture stream; replays still read the live weights.
        leaves = {name: p.detach().requires_grad_() for name, p in named_params.items()}
        # Compilation, autotuning and the allocator's first requests cannot happen inside a
        # capture, so they happen here, on a side stream as torch.cuda.graph requires.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup_steps):
                loss, *_ = run(leaves, **self.inputs)
                torch.autograd.grad(loss, list(leaves.values()), allow_unused=True)
                del loss  # its graph would keep the warmup's accumulators alive into the capture
        torch.cuda.current_stream().wait_stream(stream)
        pool = torch.cuda.graph_pool_handle()
        # thread_local: the DataLoader's pin-memory thread keeps calling CUDA meanwhile.
        self.forward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.forward_graph, pool=pool, capture_error_mode="thread_local"):
            self.loss, *self.extras = run(leaves, **self.inputs)
        self.grad_loss = torch.empty_like(self.loss)
        self.backward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.backward_graph, pool=pool, capture_error_mode="thread_local"):
            self.grads = torch.autograd.grad(
                self.loss, list(leaves.values()), grad_outputs=self.grad_loss, allow_unused=True
            )

    def accepts(self, inputs):
        """Whether ``inputs`` fit the captured buffers."""
        return inputs.keys() == self.inputs.keys() and all(
            value.shape == self.inputs[key].shape and value.dtype == self.inputs[key].dtype
            for key, value in inputs.items()
        )

    def __call__(self, inputs):
        """Replay on ``inputs``: the loss, whose backward replays the gradients, and the extras."""
        for key, value in inputs.items():
            self.inputs[key].copy_(value)
        loss = _Replay.apply(self, *self.params)
        return loss, [extra.clone() for extra in self.extras]
