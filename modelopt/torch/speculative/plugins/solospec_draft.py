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

"""SoloSpec draft mode on transformers' stock decoder forward.

The drafter is the base model with its LoRA enabled. It never re-encodes the prefix: block rows read
the verifier's (LoRA-off) committed context. Attention rows see the verifier K/V of the prefix (on
sliding-window layers, the part within the sliding window) plus the block's own rows; recurrent rows
run a causal chain from the verifier state at the window anchor and write nothing back; MoE and MLP
layers keep no state.

The stock forward does all of this when given a read-only cache over that context and a
per-layer-type mask dict, as transformers supports from 5.18 on. That relies on transformers
internals, to re-check before raising the version cap: the fields of DynamicLayer and
LinearAttentionLayer, the decoder reading its masks from a dict by layer type, recurrent mixers
scanning a block of rows from a cached state and finding their cache layer by ``layer_idx``, and
config._attn_implementation.
"""

from collections.abc import Collection
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch
import torch.nn.functional as F
import transformers
from packaging.version import Version
from torch import nn
from transformers import AttentionInterface
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer, LinearAttentionLayer
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from modelopt.torch.quantization.qtensor.nvfp4_tensor import NVFP4QTensor

__all__ = [
    "CleanContext",
    "DraftWeights",
    "MixerInputRecorder",
    "check_draftable",
    "clean_pass",
    "draft_attention_mask",
    "draft_forward",
    "draft_valid_rows",
    "drafting_rows",
    "nvfp4_fake_quant",
    "recurrent_mixers",
    "replay_advance",
]

MIN_TRANSFORMERS_VERSION = "5.18"
# The layer types draft mode runs: attention layers read the prefix K/V, recurrent layers start
# from the anchor state, and MoE and MLP layers keep no state.
_ATTENTION = ("full_attention", "sliding_attention")
_LAYER_TYPES = frozenset({*_ATTENTION, "linear_attention", "moe", "mlp"})


def _check_transformers():
    if Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION):
        raise RuntimeError(
            f"SoloSpec needs transformers>={MIN_TRANSFORMERS_VERSION}, found "
            f"{transformers.__version__}: older recurrent mixers cannot draft a block of rows from "
            "a cached state, and every model family shares one floor."
        )


def _layer_ids(config, layer_type: str) -> list[int]:
    """Indices of the layers of ``layer_type`` in the text config ``config``."""
    return [i for i, t in enumerate(config.layer_types) if t == layer_type]


def check_draftable(config, block_len: int):
    """Refuse a text ``config`` whose decoder draft mode cannot run with ``block_len`` rows."""
    layer_types = set(config.layer_types)
    if layer_types - _LAYER_TYPES:
        raise NotImplementedError(
            f"SoloSpec cannot draft through {sorted(layer_types - _LAYER_TYPES)} layers, only "
            f"through {sorted(_LAYER_TYPES)}."
        )
    # Fields that only some configs have. "vision" makes only image tokens bidirectional, so text
    # stays causal. "all" also narrows the sliding window, so it is refused before that is checked.
    if getattr(config, "use_bidirectional_attention", None) == "all":
        raise NotImplementedError("SoloSpec needs a causal verifier, not bidirectional attention.")
    if getattr(config, "hidden_size_per_layer_input", 0):
        raise NotImplementedError(
            "SoloSpec cannot draft with per-layer embeddings: they take token ids, which soft-carry "
            "rows lack."
        )
    if getattr(config, "num_kv_shared_layers", 0):
        raise NotImplementedError(
            "SoloSpec captures the K/V of each attention layer and cannot draft through layers that "
            "reuse another layer's."
        )
    if "sliding_attention" in layer_types and config.sliding_window < block_len:
        raise NotImplementedError(
            f"SoloSpec needs a sliding window of at least the {block_len} block rows, which see "
            f"each other, not {config.sliding_window}."
        )


def _check_runtime(model):
    """Refuse a model that no longer computes like the served verifier, as a cast can make it."""
    if model.use_kernels:
        raise ValueError(
            "SoloSpec drives transformers' own modules, which hub kernels replace: load the model "
            "without use_kernels."
        )
    for name, buffer in model.named_buffers():
        if name.endswith("inv_freq") and buffer.dtype != torch.float32:
            raise ValueError(
                f"{name} is {buffer.dtype}: casting the model rounded its RoPE frequencies, which "
                "moves every position. Load it with dtype= instead of casting it with .to()."
            )


@dataclass
class CleanContext:
    """Verifier context of the windows of a batch of sequences.

    Window ``w`` drafts the rows at positions ``[anchors[w], anchors[w] + block_len)`` of sequence
    ``sequence[w]``; its committed prefix is ``[0, anchors[w])`` of that sequence.
    """

    anchors: torch.Tensor  # [W] int64
    hidden: torch.Tensor  # [B, S, hidden] final (post-norm) hidden states
    keys: dict[int, torch.Tensor]  # attention layer -> [B, kv_heads, S, head_dim]
    values: dict[int, torch.Tensor]  # attention layer -> [B, kv_heads, S, head_dim]
    conv: dict[int, torch.Tensor]  # recurrent layer -> [W, conv_dim, conv_kernel] conv window
    recurrent: dict[int, torch.Tensor]  # recurrent layer -> [W, ...] recurrent state
    sequence: torch.Tensor  # [W] int64, the batch row of each window


@torch.no_grad()
def clean_pass(
    model,
    input_ids: torch.Tensor,
    anchors: torch.Tensor,
    recurrent_mixer=None,
    sequence: torch.Tensor | None = None,
    lengths: torch.Tensor | None = None,
) -> CleanContext:
    """Run the verifier over ``input_ids`` [B, S] and capture the context of each anchor.

    Anchor ``w`` lies in batch row ``sequence[w]`` (row 0 if ``sequence`` is None), whose first
    ``lengths[b]`` tokens are its sequence (all S if ``lengths`` is None). The rows are right-padded,
    which no position of a sequence reads, and the anchors of a sequence are strictly increasing.

    ``recurrent_mixer`` is the family's :class:`RecurrentMixer`, if it has recurrent layers. With its
    ``anchor_states``, one forward records the mixer inputs, from which the states after the rows
    before each anchor follow. Otherwise the batch is fed in segments that end at the anchors, so
    after each segment the stock cache holds the states of the windows anchored there. Attention K/V
    accumulate across segments. The caller must disable LoRA: this pass is the verifier.
    """
    _check_transformers()
    _check_runtime(model)
    batch, width = input_ids.shape
    device = input_ids.device
    if sequence is None:
        sequence = torch.zeros(len(anchors), dtype=torch.long, device=device)
    if lengths is None:
        lengths = torch.full((batch,), width, dtype=torch.long, device=device)
    anchor_list, sequence_list, length_list = anchors.tolist(), sequence.tolist(), lengths.tolist()
    for b in range(batch):
        own = [a for a, q in zip(anchor_list, sequence_list) if q == b]
        if not own or own != sorted(set(own)) or not all(0 < a <= length_list[b] for a in own):
            raise ValueError(
                f"the anchors of sequence {b} must be non-empty, strictly increasing and in "
                f"[1, {length_list[b]}]."
            )
    if sequence_list != sorted(sequence_list):
        raise ValueError("windows must come grouped by sequence, in batch order.")

    config = model.config.get_text_config(decoder=True)
    recurrent_ids = _layer_ids(config, "linear_attention")
    attention_ids = [i for i, t in enumerate(config.layer_types) if t in _ATTENTION]
    decoder = model.get_decoder()
    cache = DynamicCache(config=config)
    for i in _layer_ids(config, "sliding_attention"):
        # Keep the whole prefix, as the rows at every anchor read their own part of it.
        cache.layers[i] = DynamicLayer()
    conv: dict[int, list[torch.Tensor]] = {i: [] for i in recurrent_ids}
    recurrent: dict[int, list[torch.Tensor]] = {i: [] for i in recurrent_ids}
    taken: list[int] = []  # windows in the order their states were taken
    hidden = []
    start = 0
    anchor_states = getattr(recurrent_mixer, "anchor_states", None) if recurrent_ids else None
    # Without recurrent states to read at the anchors, or with their closed form, one forward serves.
    ends = sorted(set(anchor_list)) if recurrent_ids and anchor_states is None else []
    mixers = recurrent_mixers(model, recurrent_mixer.attr) if anchor_states is not None else {}
    with MixerInputRecorder(mixers) as recorder:
        for k, end in enumerate([*ends, width]):
            if end > start:
                out = decoder(
                    input_ids=input_ids[:, start:end],
                    past_key_values=cache,
                    position_ids=torch.arange(start, end, device=device)[None].expand(batch, -1),
                    use_cache=True,
                )
                hidden.append(out.last_hidden_state)
                start = end
            if k < len(ends):
                here = [w for w, a in enumerate(anchor_list) if a == end]
                rows = torch.tensor([sequence_list[w] for w in here], device=device)
                for i in recurrent_ids:
                    conv[i].append(cache.layers[i].conv_states[0][rows])
                    recurrent[i].append(cache.layers[i].recurrent_states[0][rows])
                taken += here

    if anchor_states is not None:
        conv_at, recurrent_at = anchor_states(mixers, recorder.inputs, anchors, sequence)
    else:
        order = torch.tensor(taken, device=device).argsort()
        conv_at = {i: torch.cat(v)[order] for i, v in conv.items()}
        recurrent_at = {i: torch.cat(v)[order] for i, v in recurrent.items()}
    return CleanContext(
        anchors=anchors.to(device=device, dtype=torch.long),
        hidden=torch.cat(hidden, dim=1),
        keys={i: cache.layers[i].keys for i in attention_ids},
        values={i: cache.layers[i].values for i in attention_ids},
        conv=conv_at,
        recurrent=recurrent_at,
        sequence=sequence,
    )


class _PrefixLayer(DynamicLayer):
    """Attention cache view: the verifier K/V of the prefix, never extended.

    With ``packed``, the attention reads the prefix from its plan, and gets the block's own K/V.
    """

    def __init__(self, keys: torch.Tensor, values: torch.Tensor, packed: bool = False):
        super().__init__()
        self.keys, self.values, self.packed = keys, values, packed
        self.dtype, self.device = keys.dtype, keys.device
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if self.packed:
            return key_states, value_states
        return (
            torch.cat([self.keys, key_states], dim=-2),
            torch.cat([self.values, value_states], dim=-2),
        )


def _seed(layer: LinearAttentionLayer, conv: torch.Tensor, recurrent: torch.Tensor):
    """Make ``layer`` hold the recurrent state ``conv``, ``recurrent`` of a processed prefix."""
    layer.conv_states[0], layer.recurrent_states[0] = conv, recurrent
    layer.conv_kernel_size[0] = conv.shape[-1]
    layer.is_conv_states_initialized[0] = layer.is_recurrent_states_initialized[0] = True
    layer.has_previous_state[0] = True
    layer.dtype, layer.device = conv.dtype, conv.device
    return layer


class _AnchorStateLayer(LinearAttentionLayer):
    """Recurrent cache view: the verifier state at each window's anchor, never written.

    Writing in place would also bump the version of the initial state that the scan kernel saves
    for backward.
    """

    def __init__(self, conv: torch.Tensor, recurrent: torch.Tensor):
        super().__init__()
        _seed(self, conv, recurrent)

    def update_conv_state(self, conv_states, state_idx=0, **kwargs):
        return torch.cat([self.conv_states[state_idx], conv_states], dim=-1)

    def update_recurrent_state(self, recurrent_states, state_idx=0, **kwargs):
        return recurrent_states


class _SoloSpecDraftCache(Cache):
    """Read-only cache that makes the stock decoder forward run in draft mode.

    The batch dimension of the draft forward indexes the windows of ``ctx``, which read the prefix
    K/V of their own sequences.
    """

    def __init__(
        self,
        config,
        ctx: CleanContext,
        packed: frozenset[int] = frozenset(),
        block_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ):
        """Build the per-layer views of ``ctx`` for the layers of the text config ``config``.

        The attention layers in ``packed`` read their prefix from a :class:`_PackedPlan`. A
        ``block_kv`` dict receives each attention layer's K/V of the block rows.
        """
        self.block_kv = block_kv
        num_windows = len(ctx.anchors)
        layers = []
        for i in range(len(config.layer_types)):
            if i in packed:
                layers.append(_PrefixLayer(ctx.keys[i], ctx.values[i], packed=True))
            elif i in ctx.keys:
                keys, values = ctx.keys[i], ctx.values[i]
                if keys.shape[0] == 1:  # windows of one sequence share its K/V without a copy
                    keys = keys.expand(num_windows, -1, -1, -1)
                    values = values.expand(num_windows, -1, -1, -1)
                else:
                    keys, values = keys[ctx.sequence], values[ctx.sequence]
                layers.append(_PrefixLayer(keys, values))
            elif i in ctx.conv:
                layers.append(_AnchorStateLayer(ctx.conv[i], ctx.recurrent[i]))
            elif config.layer_types[i] == "linear_attention":
                # A fresh state would draft the layer as if the prefix were empty.
                raise ValueError(f"The context holds no recurrent state of layer {i}.")
            else:
                # MoE/MLP layers keep no state; DynamicCache uses the same placeholder for them.
                layers.append(LinearAttentionLayer())
        super().__init__(layers=layers)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if self.block_kv is not None:
            self.block_kv[layer_idx] = (key_states, value_states)
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)


@dataclass
class _PackedPlan:
    """Every window's visible keys back to back, for varlen flash attention.

    Window ``w`` queries with its first ``valid_rows[w]`` block rows and sees its sequence's prefix
    before its anchor, then those block rows. Positions keep their offsets, so flash attention's
    bottom-right causal alignment and sliding windows match the draft masks. The attention layers of
    a draft call share one plan.

    Flash attention leaves the outputs and gradients of the rows it does not use unwritten: the
    padding query rows, and the keys of block rows past a sequence's end, which go to a last spare
    row. They are masked out, never multiplied by zero.
    """

    ctx: CleanContext
    causal: bool
    q_index: torch.Tensor  # [W * L] the block rows, valid ones first in packed order
    q_live: torch.Tensor  # [W * L] the packed query rows in use
    key_src: torch.Tensor  # [total_k] the prefix row each packed key copies (any, if none)
    block_live: torch.Tensor  # [W * L] the block rows whose keys are packed
    block_dst: torch.Tensor  # [W * L] their packed positions
    cu_q: torch.Tensor  # [W + 1] int32
    cu_k: torch.Tensor  # [W + 1] int32
    max_q: int
    max_k: int
    total_k: int  # rows of the packed keys


def _packed_plan(
    ctx: CleanContext,
    block_len: int,
    valid_rows: torch.Tensor,
    causal: bool,
    total_rows: int | None = None,
    max_k: int | None = None,
) -> _PackedPlan:
    """The :class:`_PackedPlan` of ``ctx``'s windows.

    ``total_rows`` (at least the windows' keys) and ``max_k`` (at least a window's) fix the sizes,
    so that a CUDA graph can capture the plan; else one device sync takes the exact sizes.
    """
    anchors, sequence = ctx.anchors, ctx.sequence
    num_windows, device = len(anchors), anchors.device
    valid = valid_rows.long()
    k_len = anchors + valid
    if total_rows is None or max_k is None:
        total_rows, max_k = torch.stack([k_len.sum(), k_len.max()]).tolist()
    cu_q, cu_k = F.pad(valid.cumsum(0), (1, 0)), F.pad(k_len.cumsum(0), (1, 0))
    rows = torch.arange(block_len, device=device)
    live = (rows[None, :] < valid[:, None]).flatten()
    flat = torch.arange(num_windows * block_len, device=device)
    # Sorting puts each valid row at its packed position, the rest after them.
    order = torch.where(live, (cu_q[:-1, None] + rows).flatten(), len(flat) + flat)
    block_dst = (cu_k[:-1, None] + anchors[:, None] + rows).flatten()
    packed = torch.arange(total_rows + 1, device=device)
    window = torch.searchsorted(cu_k[1:], packed, right=True).clamp(max=num_windows - 1)
    position = packed - cu_k[window]
    in_prefix = (packed < cu_k[-1]) & (position < anchors[window])
    seq_len = next(iter(ctx.keys.values())).shape[-2]
    return _PackedPlan(
        ctx=ctx,
        causal=causal,
        q_index=order.argsort(),
        q_live=flat < cu_q[-1],
        key_src=torch.where(in_prefix, sequence[window] * seq_len + position, 0),
        block_live=live,
        block_dst=torch.where(live, block_dst, total_rows),
        cu_q=cu_q.int(),
        cu_k=cu_k.int(),
        max_q=block_len,
        max_k=max_k,
        total_k=total_rows + 1,
    )


def _packed_attention(
    module,
    query,
    key,
    value,
    attention_mask,
    dropout=0.0,
    scaling=None,
    sliding_window=None,
    **kwargs,
):
    """Draft attention of a :class:`_PackedPlan`, passed as the mask: transformers' "solospec_packed".

    Keeps the KV heads as they are, and computes no masked-out key. A layer type past flash
    attention's head dims gets its boolean mask instead, which SDPA takes.
    """
    if not isinstance(attention_mask, _PackedPlan):
        # The mask holds the sliding window.
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
        )
    plan = attention_mask
    num_windows, heads, rows, dim = query.shape
    kv_heads = key.shape[1]
    flat_rows = num_windows * rows
    q = query.transpose(1, 2).reshape(flat_rows, heads, dim).index_select(0, plan.q_index)
    q = torch.where(plan.q_live[:, None, None], q, 0)

    def pack(prefix, block):
        # Every packed row takes a prefix row, the block rows then overwrite theirs.
        prefix = prefix.transpose(1, 2).reshape(-1, kv_heads, dim)
        block = block.transpose(1, 2).reshape(flat_rows, kv_heads, dim)
        block = torch.where(plan.block_live[:, None, None], block, 0)
        return prefix.index_select(0, plan.key_src).index_copy(0, plan.block_dst, block)

    k = pack(plan.ctx.keys[module.layer_idx], key)
    v = pack(plan.ctx.values[module.layer_idx], value)
    # Sliding windows as in draft_attention_mask: draft rows see one more prefix key than verify rows.
    left, right = -1, -1
    if sliding_window is not None:
        left, right = (sliding_window - 1, 0) if plan.causal else (sliding_window, -1)
    out = torch.ops.aten._flash_attention_forward(
        q,
        k,
        v,
        plan.cu_q,
        plan.cu_k,
        plan.max_q,
        plan.max_k,
        dropout,
        plan.causal,
        return_debug_mask=False,
        scale=scaling,
        window_size_left=left,
        window_size_right=right,
    )[0]
    out = torch.where(plan.q_live[:, None, None], out, 0)
    full = out.new_zeros(flat_rows, heads, dim).index_copy(0, plan.q_index, out)
    return full.view(num_windows, rows, heads, dim), None


AttentionInterface.register("solospec_packed", _packed_attention)
# Flash attention's kernels are built for head dims up to this.
_FLASH_MAX_HEAD_DIM = 256


def _packed_types(config, attn_impl: str, ctx: CleanContext, inputs_embeds) -> frozenset[str]:
    """The attention layer types whose draft attention takes the packed flash path.

    The others take masks, with SDPA or eager. Gemma-4's global layers have a head dim of 512, past
    flash attention's 256, and its sliding layers 256.
    """
    # Flash attention needs its kernels in the torch build and an sm80 or later GPU to run them.
    if not (
        attn_impl == "sdpa"
        and inputs_embeds.is_cuda
        and torch.backends.cuda.is_flash_attention_available()
        and torch.cuda.get_device_capability(inputs_embeds.device) >= (8, 0)
    ):
        return frozenset()
    fits: dict[str, bool] = {}
    for i, k in ctx.keys.items():
        ok = k.dtype in (torch.bfloat16, torch.float16) and k.shape[-1] % 8 == 0
        layer_type = config.layer_types[i]
        fits[layer_type] = fits.get(layer_type, True) and ok and k.shape[-1] <= _FLASH_MAX_HEAD_DIM
    return frozenset(t for t, ok in fits.items() if ok)


@contextmanager
def _attention_implementation(config, name: str | None):
    """Run the attention layers of ``config`` with implementation ``name`` (None: unchanged)."""
    if name is None:
        yield
        return
    before = config._attn_implementation
    config._attn_implementation = name
    try:
        yield
    finally:
        config._attn_implementation = before


def draft_attention_mask(
    anchors: torch.Tensor,
    ctx_len: int,
    block_len: int,
    causal: bool = False,
    valid_rows: torch.Tensor | None = None,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Boolean ``[W, 1, block_len, ctx_len + block_len]`` mask, True where attention is allowed.

    Row ``r`` of window ``w`` sees the prefix keys before ``anchors[w]`` and the block's own rows:
    all of them (draft mode) or only rows ``<= r`` (``causal``, which reproduces the verifier).
    Rows at or past ``valid_rows[w]`` lie beyond the end of the sequence: they are padding and are
    never visible. With a ``sliding_window``, which must be at least ``block_len``, rows see only the
    prefix keys fewer than ``sliding_window`` positions back (``causal``, as the verifier) or at most
    that far back (draft mode, as a bidirectional sliding window).
    """
    device = anchors.device
    keys = torch.arange(ctx_len, device=device)
    prefix = keys[None, :] < anchors[:, None]
    if sliding_window is not None:
        positions = anchors[:, None] + torch.arange(block_len, device=device)
        back = positions[:, :, None] - keys
        prefix = prefix[:, None, :] & (back < sliding_window if causal else back <= sliding_window)
    else:
        prefix = prefix[:, None, :].expand(-1, block_len, -1)
    block = torch.ones(block_len, block_len, dtype=torch.bool, device=device)
    if causal:
        block = block.tril()
    block = block[None].expand(len(anchors), -1, -1)
    if valid_rows is not None:
        rows = torch.arange(block_len, device=device)
        block = block & (rows[None, None, :] < valid_rows[:, None, None])
    mask = torch.cat([prefix, block], dim=-1)
    return mask[:, None]


# The valid rows of the draft forward in flight, for the hooks it runs.
_VALID_ROWS: list = [None]


def draft_valid_rows() -> torch.Tensor | None:
    """Each window's block rows inside its sequence [W], in the draft forward in flight."""
    return _VALID_ROWS[0]


@contextmanager
def drafting_rows(valid_rows: torch.Tensor):
    """Make :func:`draft_valid_rows` return ``valid_rows`` until exit."""
    saved, _VALID_ROWS[0] = _VALID_ROWS[0], valid_rows
    try:
        yield
    finally:
        _VALID_ROWS[0] = saved


def _run_decoder(
    model,
    ctx: CleanContext,
    inputs_embeds: torch.Tensor,
    causal: bool,
    valid_rows: torch.Tensor,
    packed_types: Collection[str],
    plan: _PackedPlan | None,
    record: dict[int, nn.Module] | None,
    params: dict[str, torch.Tensor] | None = None,
    block_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """The decoder's forward in draft mode, eager or in a CUDA graph capture.

    The attention layer types in ``packed_types`` read ``plan``, the others their masks. Returns the
    final hidden states and the input rows of the ``record`` mixers. ``params`` replace the
    decoder's parameters of the same names; ``block_kv`` receives the block rows' K/V.
    """
    config = model.config.get_text_config(decoder=True)
    attn_impl = config._attn_implementation
    anchors = ctx.anchors
    block_len = inputs_embeds.shape[1]
    ctx_len = next(iter(ctx.keys.values())).shape[-2]

    def layer_mask(span=None):
        mask = draft_attention_mask(
            anchors, ctx_len, block_len, causal=causal, valid_rows=valid_rows, sliding_window=span
        )
        if attn_impl != "eager":
            return mask
        # The eager path adds the mask to the scores.
        return torch.zeros(mask.shape, dtype=inputs_embeds.dtype, device=mask.device).masked_fill(
            ~mask, torch.finfo(inputs_embeds.dtype).min
        )

    masks = {"linear_attention": None}
    for layer_type in _ATTENTION:
        if layer_type in packed_types:
            masks[layer_type] = plan
        elif layer_type in config.layer_types:
            sliding = layer_type == "sliding_attention"
            masks[layer_type] = layer_mask(config.sliding_window if sliding else None)
    packed = frozenset(i for i in ctx.keys if config.layer_types[i] in packed_types)
    kwargs = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": masks,
        "past_key_values": _SoloSpecDraftCache(config, ctx, packed=packed, block_kv=block_kv),
        "position_ids": anchors[:, None] + torch.arange(block_len, device=anchors.device),
        "use_cache": True,
    }
    implementation = "solospec_packed" if packed else None
    decoder = model.get_decoder()
    with (
        drafting_rows(valid_rows),
        _attention_implementation(config, implementation),
        MixerInputRecorder(record or {}) as recorder,
    ):
        if params:
            out = torch.func.functional_call(decoder, params, (), kwargs)
        else:
            out = decoder(**kwargs)
    return out.last_hidden_state, recorder.inputs


def draft_forward(
    model,
    ctx: CleanContext,
    inputs_embeds: torch.Tensor,
    causal: bool = False,
    valid_rows: torch.Tensor | None = None,
    graph_slot: int | Literal["verify"] | None = None,
    record: dict[int, nn.Module] | None = None,
    block_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
):
    """Run block rows ``inputs_embeds`` [W, block_len, hidden] in draft mode.

    Returns the final (post-norm) hidden states [W, block_len, hidden] and, given the mixers
    ``record`` by layer index, their input rows [W, block_len, hidden] by layer index as well. LoRA
    state is the caller's choice; SoloSpec drafts with LoRA on. With CUDA graphs enabled on the
    model, ``graph_slot`` names the pass whose graphs replay (see
    :class:`~.solospec_graphs.DraftGraphs`); None runs eagerly. A ``block_kv`` dict receives each
    attention layer's K/V of the block rows [W, kv_heads, block_len, head_dim], by layer index; the
    pass then runs eagerly.
    """
    config = model.config.get_text_config(decoder=True)
    # Checked on every call: the attention implementation can change after convert.
    attn_impl = config._attn_implementation
    if attn_impl not in ("sdpa", "eager"):
        raise ValueError(f"draft_forward needs an arbitrary attention mask; got {attn_impl!r}.")
    num_windows, block_len, _ = inputs_embeds.shape
    if num_windows != len(ctx.anchors):
        raise ValueError(f"{num_windows} block rows for {len(ctx.anchors)} windows.")
    if valid_rows is None:
        valid_rows = ctx.anchors.new_full((num_windows,), block_len)
    packed_types = _packed_types(config, attn_impl, ctx, inputs_embeds)
    out = None
    # The graphs keep no K/V of the block rows.
    graphs = model._solospec_graphs if graph_slot is not None and block_kv is None else None
    if graphs is not None:
        out = graphs.run(graph_slot, ctx, inputs_embeds, causal, valid_rows, record, packed_types)
    if out is None:
        plan = _packed_plan(ctx, block_len, valid_rows, causal) if packed_types else None
        out = _run_decoder(
            model,
            ctx,
            inputs_embeds,
            causal,
            valid_rows,
            packed_types,
            plan,
            record,
            block_kv=block_kv,
        )
    hidden, inputs = out
    return hidden if record is None else (hidden, inputs)


def recurrent_mixers(model, attr: str) -> dict[int, torch.nn.Module]:
    """The mixers of the recurrent (``linear_attention``) layers, by layer index.

    ``attr`` is the decoder-layer attribute that holds the mixer.
    """
    layers = model.get_decoder().layers
    config = model.config.get_text_config(decoder=True)
    return {i: getattr(layers[i], attr) for i in _layer_ids(config, "linear_attention")}


class MixerInputRecorder:
    """Record the (normed) input rows of the given mixers during the next forward.

    Used as a context: exiting removes the hooks and, after a forward that did not raise, raises
    unless every mixer recorded its rows: the states that follow from them would be missing.
    """

    def __init__(self, mixers: dict[int, torch.nn.Module]):
        """Hook ``mixers``, by layer index."""
        self.inputs: dict[int, torch.Tensor] = {}
        self._layers = sorted(mixers)
        self._handles = [
            m.register_forward_pre_hook(self._hook(i), with_kwargs=True) for i, m in mixers.items()
        ]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        for handle in self._handles:
            handle.remove()
        missing = [i for i in self._layers if i not in self.inputs]
        if exc_type is None and missing:
            raise RuntimeError(
                f"The forward recorded no input of the recurrent mixers of layers {missing}: their "
                "states cannot advance."
            )

    def _hook(self, layer: int):
        # Decoder layers pass the rows positionally or as hidden_states.
        def hook(_module, args, kwargs):
            self.inputs[layer] = (args[0] if args else kwargs["hidden_states"]).detach()

        return hook


@torch.no_grad()
def replay_advance(mixers, conv, recurrent, inputs, lengths):
    """Recurrent states after the first ``lengths[w]`` recorded rows of each window, by replay.

    Runs each mixer's own forward over those rows from a copy of the anchor state, once per distinct
    length, so the states follow the mixer's arithmetic and kernels. ``mixers``, ``conv``,
    ``recurrent`` and ``inputs`` are by layer index, as :class:`MixerInputRecorder` records them;
    none of them changes.
    """
    # These groups depend only on the commit lengths and are shared by every mixer.
    groups = [(n, (lengths == n).nonzero().squeeze(-1)) for n in lengths.unique().tolist()]
    new_conv, new_recurrent = {}, {}
    for i, rows in inputs.items():
        mixer = mixers[i]
        new_conv[i], new_recurrent[i] = torch.empty_like(conv[i]), torch.empty_like(recurrent[i])
        for n, idx in groups:
            # Indexing copies, so the replay writes no anchor state.
            layer = _seed(LinearAttentionLayer(), conv[i][idx], recurrent[i][idx])
            # The mixer finds its cache layer by its index.
            cache = Cache(layers=[LinearAttentionLayer() for _ in range(mixer.layer_idx)] + [layer])
            mixer(hidden_states=rows[idx, :n], cache_params=cache)
            new_conv[i][idx] = layer.conv_states[0]
            new_recurrent[i][idx] = layer.recurrent_states[0]
    return new_conv, new_recurrent


_NVFP4_BLOCK = 16


def nvfp4_fake_quant(weight: torch.Tensor) -> torch.Tensor:
    """``weight`` [..., in] quantized to NVFP4 and back, in its own dtype.

    NVFP4 holds E2M1 values in blocks of 16 inputs with FP8 scales under one FP32 scale, as
    ModelOpt quantizes for export.
    """
    # Its global scale would be 0, which NVFP4QTensor divides by.
    if not weight.any():
        return torch.zeros_like(weight)
    qtensor, scale, double_scale = NVFP4QTensor.quantize(weight, _NVFP4_BLOCK)
    out = qtensor.dequantize(
        dtype=torch.float32,
        scale=scale,
        double_scale=double_scale,
        block_sizes={-1: _NVFP4_BLOCK},
    )
    return out.reshape(weight.shape).to(weight.dtype)


def _quantize_draft_weight(module: nn.Linear):
    with torch.no_grad():
        # HF restores the mode on meta before loading checkpoint tensors.
        draft = None if module.weight.is_meta else nvfp4_fake_quant(module.weight)
    module.register_buffer("solospec_draft_weight", draft, persistent=False)


class DraftWeights:
    """Fake-quantized weights that the draft pass's linear layers read; the verifier reads its own.

    Every ``nn.Linear`` of ``decoder`` and the output ``head`` gets the non-persistent buffer
    ``solospec_draft_weight``, which its forward reads while :meth:`active` and which loading a
    state dict rebuilds. Built before the LoRA is added, so the adapter's own layers stay exact.
    Weights outside ``nn.Linear`` layers, such as fused MoE experts, stay as loaded.
    """

    def __init__(self, decoder: nn.Module, head: nn.Linear):
        """Give the linear layers of ``decoder`` and ``head`` their draft weights.

        Raises, changing nothing, if :meth:`check` refuses them.
        """
        self.check(decoder, head)
        self._active = False
        for module in [*decoder.modules(), head]:
            if isinstance(module, nn.Linear):
                _quantize_draft_weight(module)
                # Restoring a checkpoint converts a fresh model, then loads its weights.
                module.register_load_state_dict_post_hook(
                    lambda module, _: _quantize_draft_weight(module)
                )
                module.forward = partial(self._forward, module, module.forward)

    @staticmethod
    def check(decoder: nn.Module, head: nn.Linear):
        """Refuse ``decoder`` and ``head`` if :meth:`__init__` cannot fake-quantize them.

        It cannot fake-quantize a linear layer whose input width the block does not divide.
        """
        odd = {
            name: module.in_features
            for name, module in [*decoder.named_modules(), ("output head", head)]
            if isinstance(module, nn.Linear) and module.in_features % _NVFP4_BLOCK
        }
        if odd:
            raise NotImplementedError(
                f"SoloSpec cannot fake-quantize the linear layers {odd} to NVFP4, as their input "
                f"widths are not multiples of its {_NVFP4_BLOCK}-input blocks: unset "
                "solospec_draft_weight_quant."
            )

    @staticmethod
    def weight(module: nn.Linear) -> torch.Tensor:
        """Return the draft weight, building it after HF has materialized a meta-initialized layer."""
        if module.solospec_draft_weight is None:
            _quantize_draft_weight(module)
        return module.solospec_draft_weight

    def _forward(self, module, forward, x):
        if self._active:
            return F.linear(x, self.weight(module), module.bias)
        return forward(x)

    @contextmanager
    def active(self):
        """Switch every layer to its fake-quantized weight, and back on exit."""
        self._active = True
        try:
            yield
        finally:
            self._active = False
