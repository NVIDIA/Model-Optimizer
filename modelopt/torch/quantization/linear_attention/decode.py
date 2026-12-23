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

__all__ = []


_compile_recurrent_decode = ContextVar("compile_gdn_decode", default=False)


def normalized(value):
    return value / (value.square().sum(-1, keepdim=True) + 1e-6).sqrt()


def _fused_window_decode(
    suffixes, initial_states, gate_inputs, use_qk_l2norm_in_kernel, scale, rounding="rne_norm"
):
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
            read_g = -rate.flatten().float().exp() * torch.nn.functional.softplus(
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
            read=(read_q, read_k, read_v, read_g, read_beta), rounding=rounding,
        )  # fmt: skip
    return [out[i, :length] for i, length in enumerate(lengths)]
