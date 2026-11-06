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

"""CUDA graphs of SoloSpec's draft and verify passes.

These passes run the decoder over a few dozen rows per window, so a step spends most of its time
launching kernels. Each pass replays from CUDA graphs instead: one for the decoder's forward and, in
draft passes, one for its backward. The graphs' inputs keep fixed shapes. The windows are padded to
the micro-batch's capacity; a padding window reads one prefix key and starts from zero states, and
its rows are dropped. The sequences' prefix K/V are copied once per micro-batch into buffers of the
longest sequence the data holds. The attention is the packed flash attention of fixed-size plans,
sized for the micro-batch's prefix length rounded up to a bucket, two per octave. A pass captures
the graphs of every bucket when first used, so a run captures in its first update, on every process
alike, and never again.

A draft pass's activations live until the backward, which follows every pass, so each draft pass has
its own memory pool; the verify passes, which run without gradients, share one. A micro-batch runs
one bucket per pass, so a pass's buckets share its pool and its static inputs.
"""

import weakref

import torch

from ...utils import print_rank_0
from .solospec_draft import _ATTENTION, CleanContext, _packed_plan, _run_decoder

__all__ = ["DraftGraphs"]


class _Prefix:
    """The sequences' prefix K/V in buffers of a fixed length, which the graphs read."""

    def __init__(self, ctx: CleanContext, length: int):
        self.length = length
        self.keys, self.values = {}, {}
        for i, key in ctx.keys.items():
            batch, heads, _, dim = key.shape
            # [B, heads, length, dim] views of row-major storage: the packed attention flattens rows.
            self.keys[i] = key.new_zeros(batch, length, heads, dim).transpose(1, 2)
            self.values[i] = key.new_zeros(batch, length, heads, dim).transpose(1, 2)
        # The context loaded last, by a weak reference to a key tensor: its K/V may then be freed.
        self._source: weakref.ref | None = None

    def fits(self, ctx: CleanContext) -> bool:
        """Whether ``ctx``'s prefix K/V fit the buffers."""
        return len(ctx.keys) == len(self.keys) and all(
            i in self.keys
            and k.shape[:2] == self.keys[i].shape[:2]
            and k.shape[3] == self.keys[i].shape[3]
            and k.shape[2] <= self.length
            for i, k in ctx.keys.items()
        )

    def load(self, ctx: CleanContext):
        """Copy ``ctx``'s prefix K/V into the buffers, unless they hold them already.

        The passes of a micro-batch share its prefix K/V, so the copy runs once per micro-batch.
        """
        first = next(iter(ctx.keys.values()))
        if self._source is not None and self._source() is first:
            return
        for i, key in ctx.keys.items():
            self.keys[i][:, :, : key.shape[2]].copy_(key)
            self.values[i][:, :, : key.shape[2]].copy_(ctx.values[i])
        self._source = weakref.ref(first)


class _Aliases:
    """The trainable parameters as the graphs read them, with one set of gradient buffers.

    The aliases share the parameters' memory, so replays see every update, but the captures
    differentiate the aliases and never touch the autograd nodes that a training step builds for the
    parameters themselves. Every backward graph accumulates into the same gradient buffers, from
    zero, and its replay hands copies on.
    """

    def __init__(self, decoder):
        trainable = [(n, p) for n, p in decoder.named_parameters() if p.requires_grad]
        self.params = [p for _, p in trainable]
        self.tensors = {n: p.detach().requires_grad_() for n, p in trainable}
        for alias in self.tensors.values():
            alias.grad = torch.zeros_like(alias)


# Prefixes up to this length share the smallest bucket's graphs.
_MIN_BUCKET = 1024


def _lengths(max_length: int) -> list[int]:
    """Prefix-length buckets up to ``max_length``: two per octave, from :data:`_MIN_BUCKET`."""
    lengths, size = [], _MIN_BUCKET
    while not lengths or lengths[-1] < max_length:
        lengths += [size, size * 3 // 2]
        size *= 2
    return [n for i, n in enumerate(lengths) if i == 0 or lengths[i - 1] < max_length]


class _Inputs:
    """A pass's static inputs, which the graphs of all its buckets read."""

    def __init__(self, ctx: CleanContext, inputs_embeds, width: int):
        block_len = inputs_embeds.shape[1]
        self.rows = inputs_embeds.new_zeros(width, *inputs_embeds.shape[1:])
        self.anchors = ctx.anchors.new_ones(width)
        self.sequence = ctx.sequence.new_zeros(width)
        self.valid = ctx.anchors.new_full((width,), block_len)
        self.conv = {i: c.new_zeros(width, *c.shape[1:]) for i, c in ctx.conv.items()}
        self.recurrent = {i: r.new_zeros(width, *r.shape[1:]) for i, r in ctx.recurrent.items()}

    def load(self, ctx: CleanContext, inputs_embeds, valid_rows: torch.Tensor):
        """Copy a pass's windows in, padding the rest."""
        for states, static in ((ctx.conv, self.conv), (ctx.recurrent, self.recurrent)):
            # A layer left out would replay from the last pass's state.
            if states.keys() != static.keys():
                raise ValueError(
                    f"The context holds the recurrent states of layers {sorted(states)}, but the "
                    f"graphs read those of layers {sorted(static)}."
                )
        num_windows, block_len, _ = inputs_embeds.shape
        self.rows[:num_windows].copy_(inputs_embeds)
        self.rows[num_windows:].zero_()
        self.anchors[:num_windows].copy_(ctx.anchors)
        self.anchors[num_windows:].fill_(1)
        self.sequence[:num_windows].copy_(ctx.sequence)
        self.sequence[num_windows:].zero_()
        self.valid[:num_windows].copy_(valid_rows)
        self.valid[num_windows:].fill_(block_len)
        for states, static in ((ctx.conv, self.conv), (ctx.recurrent, self.recurrent)):
            for i, state in states.items():
                static[i][:num_windows].copy_(state)
                static[i][num_windows:].zero_()


class _PassGraph:
    """A pass's decoder forward, and backward with gradients, for one prefix-length bucket."""

    fwd: torch.cuda.CUDAGraph
    bwd: torch.cuda.CUDAGraph
    out: torch.Tensor
    mixer_inputs: dict[int, torch.Tensor]
    grad_out: torch.Tensor
    grads: tuple

    def __init__(
        self, model, prefix: _Prefix, aliases, inputs: _Inputs, causal, length, pool, record
    ):
        self.model, self.prefix, self.inputs, self.causal = model, prefix, inputs, causal
        self.record = record
        width, block_len = inputs.rows.shape[:2]
        # A window's keys are its prefix, shorter than the micro-batch's, and its block rows.
        self.max_k = length + block_len
        self.total_rows = width * self.max_k
        # None without gradients: the verify passes read the parameters themselves.
        self.params = aliases.params if aliases else []
        self.aliases = aliases.tensors if aliases else {}
        self._capture(pool)

    def run(self):
        """The captured computation: the decoder over the static inputs, and its mixer inputs."""
        inputs = self.inputs
        ctx = CleanContext(
            anchors=inputs.anchors,
            # A placeholder, not [B, S, hidden]: the draft forward reads no hidden states.
            hidden=inputs.rows,
            keys=self.prefix.keys,
            values=self.prefix.values,
            conv=inputs.conv,
            recurrent=inputs.recurrent,
            sequence=inputs.sequence,
        )
        block_len = inputs.rows.shape[1]
        plan = _packed_plan(ctx, block_len, inputs.valid, self.causal, self.total_rows, self.max_k)
        # Draft hooks read the static valid rows, so every replay routes by its own windows.
        return _run_decoder(
            self.model,
            ctx,
            inputs.rows,
            self.causal,
            inputs.valid,
            _ATTENTION,
            plan,
            self.record,
            self.aliases,
        )

    def _capture(self, pool):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        # Warm-up: lazy initialization and kernel autotuning must not happen during a capture.
        with torch.cuda.stream(side):
            out = self.run()[0]
            if self.aliases:
                torch.autograd.grad(
                    out, list(self.aliases.values()), torch.ones_like(out), allow_unused=True
                )
            del out
        torch.cuda.current_stream().wait_stream(side)
        self.fwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.fwd, pool=pool, capture_error_mode="thread_local"):
            # The recorded mixer inputs are static outputs as well.
            self.out, self.mixer_inputs = self.run()
        if self.aliases:
            aliases = list(self.aliases.values())
            self.grad_out = torch.empty_like(self.out)
            self.bwd = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.bwd, pool=pool, capture_error_mode="thread_local"):
                for alias in aliases:
                    alias.grad.zero_()
                torch.autograd.backward(self.out, self.grad_out, inputs=aliases)
            self.grads = tuple(alias.grad for alias in aliases)
            # Drop the captured autograd graph: it would keep the aliases' nodes alive.
            self.out = self.out.detach()

    def replay(self, num_windows: int):
        """The hidden states and mixer inputs of the first ``num_windows`` windows, after a replay."""
        if self.aliases:
            out = _Replay.apply(self, *self.params)
        else:
            self.fwd.replay()
            out = self.out
        return out[:num_windows], {i: x[:num_windows] for i, x in self.mixer_inputs.items()}


class _Replay(torch.autograd.Function):
    """A pass graph's forward, with its backward graph as the gradient of the parameters."""

    @staticmethod
    def forward(ctx, graph, *params):
        graph.fwd.replay()
        ctx.graph = graph
        return graph.out.detach()

    @staticmethod
    def backward(ctx, grad):
        graph = ctx.graph
        graph.grad_out.copy_(grad)
        graph.bwd.replay()
        # Copies: the next pass's backward replay rewrites the static gradients, and autograd sums
        # the passes' gradients of a parameter in a buffer that keeps the first by reference.
        return (None, *(None if g is None else g.clone() for g in graph.grads))


class DraftGraphs:
    """CUDA graphs of a model's draft and verify passes, per pass slot and prefix-length bucket.

    ``slot`` names a pass: draft passes by their index, verify passes by ``"verify"``. A replayed
    pass returns views of its graphs' static outputs, valid until that slot's next replay. The
    longest record of the data sizes the prefix buffers and the buckets.
    """

    def __init__(self, model, windows_per_sequence: int, max_length: int):
        """Graph ``model``'s passes over sequences of up to ``max_length`` tokens.

        A micro-batch of B sequences has up to ``windows_per_sequence`` windows each.
        """
        self.model = model
        self.windows_per_sequence = windows_per_sequence
        self.max_length = max_length
        self.lengths = _lengths(max_length)
        self.passes: dict = {}  # (slot, causal, grad, width, recorded layers) -> {bucket: graph}
        self.pools: dict = {}
        self.prefix: _Prefix | None = None
        self.aliases: _Aliases | None = None
        self._logged_eager = False
        print_rank_0(
            f"SoloSpec CUDA graphs for sequences of up to {max_length} tokens, in prefix-length "
            f"buckets {self.lengths}."
        )

    def run(
        self, slot, ctx: CleanContext, inputs_embeds, causal: bool, valid_rows, record, packed_types
    ):
        """The pass's hidden states and mixer inputs, or None if the graphs cannot run it.

        The hidden states [W, block_len, hidden] and, by layer index, the input rows of the
        ``record`` mixers, as :func:`~.solospec_draft.draft_forward` returns them. The graphs run
        a pass only if every attention layer packs, its type being in ``packed_types``.
        """
        layer_types = self.model.config.get_text_config(decoder=True).layer_types
        masked = sorted({layer_types[i] for i in ctx.keys} - packed_types)
        if masked:
            if not self._logged_eager:
                print_rank_0(
                    "SoloSpec runs the draft and verify passes without CUDA graphs: they need "
                    f"packed flash attention, and the {', '.join(masked)} layers take masks."
                )
                self._logged_eager = True
            return None
        num_windows = inputs_embeds.shape[0]
        width = ctx.hidden.shape[0] * self.windows_per_sequence
        seq_len = next(iter(ctx.keys.values())).shape[2]
        if num_windows > width or seq_len > self.max_length:
            return None
        if self.prefix is None or not self.prefix.fits(ctx):
            # Another micro-batch size: new buffers, which every graph reads, so new graphs. They
            # hold the data's longest sequence, as a plan reads no prefix row past its anchor.
            self.prefix = _Prefix(ctx, self.max_length)
            self.passes.clear()
            self.pools.clear()
        self.prefix.load(ctx)
        grad = torch.is_grad_enabled()
        key = (slot, causal, grad, width, frozenset(record or ()))
        if key not in self.passes:
            pool = self.pools.setdefault((slot, grad), torch.cuda.graph_pool_handle())
            if grad and self.aliases is None:
                self.aliases = _Aliases(self.model.get_decoder())
            inputs = _Inputs(ctx, inputs_embeds, width)
            aliases = self.aliases if grad else None
            # Largest first: the smaller buckets' captures then reuse its blocks of the pool.
            self.passes[key] = {
                length: _PassGraph(
                    self.model, self.prefix, aliases, inputs, causal, length, pool, record
                )
                for length in reversed(self.lengths)
            }
        graphs = self.passes[key]
        graph = graphs[next(n for n in self.lengths if n >= seq_len)]
        graph.inputs.load(ctx, inputs_embeds, valid_rows)
        return graph.replay(num_windows)
