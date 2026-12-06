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

"""NemotronH specifics of SoloSpec: serving numerics, Mamba state advance and draft routing."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from transformers.activations import ACT2FN

from modelopt.torch.speculative.plugins.solospec_draft import recurrent_mixers
from modelopt.torch.speculative.plugins.solospec_families import overriding, register_modeling

# Registers on import; exports nothing.
__all__: list[str] = []


@contextmanager
def use_fp32_mamba_dt(_model):
    """Compute the Mamba step size in FP32 in transformers' NemotronH chunk scan, until exit.

    Without the mamba_ssm kernels, transformers adds dt_bias and applies softplus in the
    activation dtype (BF16); the serving kernels work in FP32. While the context lasts, the patch
    applies to every NemotronH model in this process.
    """
    # Imported on use, so that importing SoloSpec does not load every family's modeling code.
    from transformers.models.nemotron_h import modeling_nemotron_h

    original = modeling_nemotron_h.mamba2_chunk_scan

    def scan(hidden_states, dt, *args, **kwargs):
        return original(hidden_states, dt.float(), *args, **kwargs)

    modeling_nemotron_h.mamba2_chunk_scan = scan
    try:
        yield
    finally:
        modeling_nemotron_h.mamba2_chunk_scan = original


def match_serving_dt_limit(model):
    """Drop HF's ``dt >= time_step_min`` clamp in every Mamba mixer.

    transformers 5.18 clamps the Mamba step size at ``config.time_step_min``; vLLM and SGLang use
    ``(0, inf)``. Training against the clamped teacher would fit a verifier that is never served.
    The NemotronH recipe keeps the clamp, as the reference training did; dropping it is not yet
    validated in training.
    """
    for mixer in recurrent_mixers(model, "mixer").values():
        mixer.time_step_limit = (0.0, float("inf"))


def match_nemotron_h_serving(model):
    """Make transformers' NemotronH compute like the served verifier.

    Drops the dt clamp unless ``model.solospec_serving_dt_limit`` is off. The model's forward
    computes the Mamba step size in FP32 under :func:`use_fp32_mamba_dt`.
    """
    if model.solospec_serving_dt_limit:
        match_serving_dt_limit(model)


def _mixer_terms(mixer, hidden, conv_state=None):
    """``(raw, x, b, dt, a)``: what HF's NemotronH ``mixer`` scans over the rows ``hidden`` [N, L, D].

    ``raw`` [N, conv_dim, K + L] is the conv input: the K columns of ``conv_state`` (none if None),
    then the rows' projections. ``x`` and ``b`` are the rows' activated conv outputs, ``dt``
    [N, L, H] their FP32 step sizes, clamped as the mixer clamps them, and ``a`` [H] the FP32
    decay rates.
    """
    projected = mixer.in_proj(hidden)
    _, xbc, dt = projected.split([mixer.intermediate_size, mixer.conv_dim, mixer.num_heads], dim=-1)
    raw = xbc.transpose(1, 2)
    if conv_state is not None:
        raw = torch.cat([conv_state, raw], dim=-1)
    xbc = F.conv1d(
        raw.to(mixer.conv1d.weight.dtype),
        mixer.conv1d.weight,
        mixer.conv1d.bias,
        padding=mixer.conv_kernel_size - 1,
        groups=mixer.conv_dim,
    )[:, :, : raw.shape[-1]][:, :, -hidden.shape[1] :]
    xbc = ACT2FN[mixer.activation](xbc).transpose(1, 2)
    group_size = mixer.n_groups * mixer.ssm_state_size
    x, b, _ = xbc.split([mixer.intermediate_size, group_size, group_size], dim=-1)
    dt = torch.clamp(F.softplus(dt.float() + mixer.dt_bias.float()), *mixer.time_step_limit)
    return raw, x, b, dt, -torch.exp(mixer.A_log.float())


@torch.no_grad()
def advance_mamba_states(mixers, conv, ssm, inputs, lengths):
    """Mamba states after the first ``lengths[w]`` rows of a recorded chain, per window.

    ``mixers`` are the Mamba mixers by layer index, ``conv``/``ssm`` the per-layer states the chain
    started from, ``inputs`` the per-layer mixer inputs recorded with
    :class:`~modelopt.torch.speculative.plugins.solospec_draft.MixerInputRecorder` (LoRA off: these
    are verifier states). Rows past ``lengths[w]`` get a zero step, so one closed-form scan serves
    every window. Mirrors the arithmetic of HF's NemotronH mixer.
    """
    new_conv, new_ssm = {}, {}
    for i, hidden in inputs.items():
        mixer = mixers[i]
        num_windows, rows, _ = hidden.shape
        valid = torch.arange(rows, device=hidden.device)[None, :] < lengths[:, None]  # [W, R]

        raw, x, b, dt, a = _mixer_terms(mixer, hidden, conv[i])  # raw [W, conv_dim, k + R]
        k = conv[i].shape[-1]
        idx = lengths[:, None] + torch.arange(k, device=hidden.device)
        new_conv[i] = raw.gather(-1, idx[:, None, :].expand(-1, raw.shape[1], -1))

        dt = dt * valid[..., None]  # [W, R, H]
        heads, head_dim = mixer.num_heads, mixer.head_dim
        x = x.float().view(num_windows, rows, heads, head_dim) * dt[..., None]
        b = b.float().view(num_windows, rows, mixer.n_groups, mixer.ssm_state_size)
        b = b.repeat_interleave(heads // mixer.n_groups, dim=2)
        log_decay = dt * a  # [W, R, H]
        total = log_decay.sum(1)  # [W, H]
        tail = torch.exp(total[:, None] - log_decay.cumsum(1))  # decay from row r to the end
        new_ssm[i] = ssm[i].float() * torch.exp(total)[..., None, None] + torch.einsum(
            "wrh,wrhn,wrhp->whpn", tail, b, x
        )
        new_ssm[i] = new_ssm[i].to(ssm[i].dtype)
    return new_conv, new_ssm


# Rows per chunk of the closed-form anchor states; a module attribute, so that tests can shrink it.
STATE_CHUNK = 128


def _layer_anchor_states(mixer, hidden, anchors, row, slot, slots):
    """Conv [W, conv_dim, k] and SSM [W, H, P, N] states at the anchors of one layer's inputs [B, S, hidden].

    The SSM state is computed by chunks, as the SSD scan does: each chunk's own state at its end, the
    chunks before an anchor's chunk decayed to its start, and the rows of that chunk before the anchor.
    Window ``w`` takes slot ``slot[w]`` of the ``slots`` per batch row ``row[w]``.
    """
    batch, seq_len, _ = hidden.shape
    device = hidden.device
    raw, x, b, dt, a = _mixer_terms(mixer, hidden)  # raw [B, conv_dim, S], dt [B, S, H]
    k = mixer.conv_kernel_size
    # The cache keeps the last k rows, zero-padded in front: padded[..., a : a + k] = raw[..., a - k : a].
    padded = F.pad(raw, (k, 0))
    idx = anchors[:, None] + torch.arange(k, device=device)
    conv_state = padded[row[:, None], :, idx].transpose(1, 2).contiguous()

    # Whole chunks, with room for an anchor at S; the padding rows have dt 0: no decay, no input.
    width = STATE_CHUNK
    chunks = seq_len // width + 1
    pad = chunks * width - seq_len
    heads = mixer.num_heads
    dt = F.pad(dt, (0, 0, 0, pad)).view(batch, chunks, width, heads)
    x = F.pad(x.float(), (0, 0, 0, pad)).view(batch, chunks, width, heads, mixer.head_dim)
    b = F.pad(b.float(), (0, 0, 0, pad)).view(batch, chunks, width, mixer.n_groups, -1)
    b = b.repeat_interleave(heads // mixer.n_groups, dim=3)  # [B, C, Q, H, N]
    # Decay sums in FP64: their differences, taken far from the start of a long sequence, set the
    # weights of the rows next to an anchor. Scanned along the last dimension, where it is fast.
    log_decay = (dt * a).double()
    within = log_decay.transpose(2, 3).cumsum(-1).transpose(2, 3)  # [B, C, Q, H], up to each row
    total = within[:, :, -1]  # [B, C, H]
    starts = F.pad(total.cumsum(1), (0, 0, 1, 0))  # [B, C + 1, H], before each chunk
    to_end = (total[:, :, None] - within).float().exp() * dt
    chunk_states = torch.einsum("bcqh,bcqhp,bcqhn->bchpn", to_end, x, b)

    # The chunks before each anchor's chunk, decayed to that chunk's start.
    chunk, offset = anchors // width, anchors % width
    decay = (starts[row, chunk][:, None] - starts[row, 1:]).float()  # [W, C, H]
    before = torch.arange(chunks, device=device)[None, :, None] < chunk[:, None, None]
    grid = decay.new_zeros(batch, slots, chunks, heads)
    grid[row, slot] = torch.where(before, decay.exp(), 0.0)
    start_state = torch.einsum("bwch,bchpn->bwhpn", grid, chunk_states)[row, slot]

    # The rows of the anchor's own chunk before it; lead is the decay from the chunk start to the anchor.
    own = within[row, chunk]  # [W, Q, H]
    lead = own.gather(1, (offset - 1).clamp(min=0)[:, None, None].expand(-1, 1, heads))
    lead = torch.where(offset[:, None, None] > 0, lead, 0.0)  # [W, 1, H]
    rows_before = torch.arange(width, device=device)[None, :, None] < offset[:, None, None]
    weights = torch.where(rows_before, (lead - own).float().exp(), 0.0) * dt[row, chunk]
    partial = torch.einsum("wqh,wqhp,wqhn->whpn", weights, x[row, chunk], b[row, chunk])
    return conv_state, lead[:, 0].float().exp()[..., None, None] * start_state + partial


@torch.no_grad()
def mamba_anchor_states(mixers, inputs, anchors, sequence):
    """Mamba states after the rows before each of ``anchors`` [W], from one forward's mixer inputs.

    ``inputs`` are the per-layer mixer inputs [B, S, hidden] of the clean pass, recorded with
    :class:`~modelopt.torch.speculative.plugins.solospec_draft.MixerInputRecorder`, and window ``w``
    lies in batch row ``sequence[w]``; windows come grouped by row. From zero states, the conv state at
    ``a`` is the last conv-kernel rows of the projection before ``a``, and the SSM state is the sum of
    their decayed contributions. Mirrors the arithmetic of HF's NemotronH mixer, as
    :func:`advance_mamba_states` does.
    """
    batch = next(iter(inputs.values())).shape[0]
    counts = torch.bincount(sequence, minlength=batch)
    slot = torch.arange(len(anchors), device=anchors.device) - (counts.cumsum(0) - counts)[sequence]
    slots = int(counts.max())
    new_conv, new_ssm = {}, {}
    for i, hidden in inputs.items():
        new_conv[i], new_ssm[i] = _layer_anchor_states(
            mixers[i], hidden, anchors, sequence, slot, slots
        )
    return new_conv, new_ssm


def draft_topk(model, k: int):
    """Route each token of a draft forward to its top k experts, within the groups it picks."""
    # Imported on use, so that importing SoloSpec does not load every family's modeling code.
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHTopkRouter

    routers = [m for m in model.modules() if isinstance(m, NemotronHTopkRouter)]
    if not routers:
        raise NotImplementedError("This NemotronH has no MoE layers to route.")
    native = min(r.top_k for r in routers)
    if k > native:
        raise ValueError(
            f"solospec_draft_moe_topk {k} exceeds the model's {native} experts per token."
        )
    return overriding(routers, "top_k", k)


register_modeling(
    "nemotron_h",
    advance=advance_mamba_states,
    anchor_states=mamba_anchor_states,
    match_serving_numerics=match_nemotron_h_serving,
    serving_context=use_fp32_mamba_dt,
    draft_topk=draft_topk,
)
