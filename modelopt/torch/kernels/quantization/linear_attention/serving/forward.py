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

"""Native vLLM 0.30 Triton prefill for a private, differentiable training state."""

from functools import cache, lru_cache

import torch
from packaging.version import Version

_VLLM_VERSION = "0.30.0"
_INSTALL_HINT = (
    "In a container with its own torch, install only the package, cbor2, which its kernels import, "
    "and a Triton release that still compiles them: "
    f"python -m pip install --no-deps vllm=={_VLLM_VERSION} cbor2 triton==3.8.0"
)


@cache
def _kernels(precision):
    # Defer optional serving/model dependencies until their explicit profile is selected.
    try:
        import vllm
    except ImportError as error:
        raise ImportError(
            f"Linear-attention vLLM profiles require vllm=={_VLLM_VERSION}. {_INSTALL_HINT}"
        ) from error

    # A local label such as +cu134 names a build of the same release.
    if Version(vllm.__version__).public != _VLLM_VERSION:
        raise ImportError(
            f"Linear-attention vLLM profiles require vllm=={_VLLM_VERSION}, found "
            f"{vllm.__version__}. {_INSTALL_HINT}"
        )
    from vllm.third_party.flash_linear_attention import ops as gdn_ops
    from vllm.third_party.flash_linear_attention.ops import kda as kda_ops

    return gdn_ops, kda_ops


def _state_layout(state):
    # ModelOpt uses [..., K, V]; both supported native backends store [..., V, K].
    return state.transpose(-1, -2).contiguous()


def prefill(q, k, v, g, beta, state, scale, normalize=False, gate_inputs=None, *, precision="vllm"):
    """Run native chunk prefill, including the selected profile's raw-gate preparation."""
    # Match BF16 projection outputs; A_log and bias retain their parameter precision.
    gdn, kda = _kernels(precision)
    channel = g.ndim == 3
    if not channel and gate_inputs is not None:
        raw_g, raw_beta, rate, bias = gate_inputs
        q, k, v, g, beta = gdn.fused_post_conv_prep(
            torch.cat([x.flatten(1) for x in (q, k, v)], dim=-1),
            raw_g.flatten(0, -2).bfloat16().contiguous(),
            raw_beta.flatten(0, -2).bfloat16().contiguous(),
            rate.reshape(-1).contiguous(),
            bias.contiguous(),
            q.shape[-2],
            q.shape[-1],
            v.shape[-1],
            apply_l2norm=normalize,
        )
        normalize = False
    q, k, v, g, beta = [x.unsqueeze(0).contiguous() for x in (q, k, v, g, beta)]
    # Native chunk implementations may reuse V as their output buffer.
    v = v.clone()
    kwargs = {
        "scale": scale,
        "initial_state": _state_layout(state.unsqueeze(0)),
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": normalize,
        "cu_seqlens": _prefill_metadata(q.device, q.shape[1]),
    }
    if channel and gate_inputs is not None:
        raw_g, raw_beta, rate, bias = gate_inputs
        out, final = kda.chunk_kda_with_fused_gate(
            q,
            k,
            v,
            raw_g=raw_g[None].bfloat16().contiguous(),
            A_log=rate.reshape(-1).contiguous(),
            g_bias=bias.contiguous() if bias is not None else None,
            beta=beta,
            **kwargs,
        )
    elif channel:
        out, final = kda.chunk_kda(q, k, v, g, beta, **kwargs)
    else:
        out, final = gdn.chunk_gated_delta_rule(q, k, v, g, beta, **kwargs)
    return out[0], _state_layout(final[0])


@lru_cache(maxsize=128)
def _prefill_metadata(device, length):
    # Native kernels only read these boundaries; reuse them across equal-length layers.
    return torch.arange(2, device=device, dtype=torch.int32) * length
