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

"""Differentiable recurrent state quantization for QAT."""

from contextvars import ContextVar

import torch

from ._vllm_autograd import normalized
from .utils import _state_qdq

__all__ = []


_compile_recurrent_decode = ContextVar("compile_gdn_decode", default=False)


def _fused_window_decode(suffixes, initial_states, gate_inputs, use_qk_l2norm_in_kernel, scale):
    """Run valid suffixes in a single differentiable K128 window."""
    from ...kernels.quantization.linear_attention.decode_window import decode_window

    if _compile_recurrent_decode.get():
        from ._compiled_decode import compiled_window

        decode_window = compiled_window(suffixes[0][0].device)
    lengths = [len(s[0]) for s in suffixes]
    q, k, v, g, beta, *raw = (
        torch.nn.utils.rnn.pad_sequence(parts, batch_first=True)
        for parts in zip(*suffixes, strict=True)
    )
    # GDN reconstructs gates from BF16 projections. KDA uses the prepared FP32 gates.
    with torch.no_grad():
        read_q, read_k, read_v = (x.bfloat16().float() for x in (q, k, v))
        if use_qk_l2norm_in_kernel:
            read_q, read_k = normalized(read_q), normalized(read_k)
        if gate_inputs is None:
            read_g, read_beta = g.detach(), beta.detach()
        else:
            rate, bias = gate_inputs
            raw_g, raw_beta = raw
            read_g = -rate.float().exp() * torch.nn.functional.softplus(
                raw_g.bfloat16().float() + bias.float()
            )
            read_beta = raw_beta.bfloat16().float().sigmoid()
    if use_qk_l2norm_in_kernel:
        q, k = normalized(q), normalized(k)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    # These lengths come from static tensor shapes. During graph capture a
    # temporary host list cannot back a replayable CPU-to-CUDA copy.
    if torch.cuda.is_current_stream_capturing():
        device_lengths = q.new_empty(len(lengths), dtype=torch.int32)
        for i, length in enumerate(lengths):
            device_lengths[i].fill_(length)
    else:
        device_lengths = torch.tensor(lengths, dtype=torch.int32, device=q.device)
    with torch.autocast(device_type=q.device.type, enabled=False):
        out = decode_window(
            q, k, v, g, beta, torch.stack(initial_states), device_lengths, scale,
            read=(read_q, read_k, read_v, read_g, read_beta),
        )  # fmt: skip
    return [out[i, :length] for i, length in enumerate(lengths)]


def _recurrent_decode(
    q,
    k,
    v,
    g,
    beta,
    *,
    config,
    state_quantizer,
    initial_state,
    output_final_state=False,
    scale=None,
    use_qk_l2norm_in_kernel=False,
    gate_inputs=None,
):
    """Run one training suffix and optionally return its dense final state.

    The caller validates shapes, policy and quantizer, and supplies FP32 inputs and prefill state.
    Empty suffixes preserve that state without a handoff QDQ or native launch.
    """
    if len(q) == 0:
        # Keep empty input gradients defined without introducing a state write.
        zero = (q.sum() + k.sum() + v.sum() + g.sum() + beta.sum()) * 0
        return v + zero, initial_state if output_final_state else None
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    # Import the optional native backend only for the ordinary state-QDQ path.
    from ._vllm_autograd import step

    state = _state_qdq(initial_state, state_quantizer, config.state_block_v)
    with torch.autocast(device_type=q.device.type, enabled=False):
        outputs = []
        for t in range(len(q)):
            # The output reads the working state before QDQ writes the next token's cache.
            output, working = step(
                q[t],
                k[t],
                v[t],
                g[t],
                beta[t],
                state,
                scale,
                use_qk_l2norm_in_kernel,
                precision=config.precision,
                gate_inputs=(gate_inputs[0][t], gate_inputs[1][t], *gate_inputs[2:])
                if gate_inputs is not None
                else None,
            )
            outputs.append(output)
            # A new tensor preserves the state saved by earlier tokens' backward passes.
            state = _state_qdq(working, state_quantizer, config.state_block_v)
    return torch.stack(outputs), state if output_final_state else None
