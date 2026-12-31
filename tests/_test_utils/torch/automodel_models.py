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

"""Tiny NeMo AutoModel MoE experts and routed inputs for them."""

import torch
import torch.nn.functional as F
from nemo_automodel.components.models.common.utils import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP

from modelopt.torch.quantization.qtensor import NVFP4QTensor


def get_tiny_grouped_experts(
    num_experts=4,
    hidden=32,
    inter=48,
    top_k=2,
    experts_backend="torch_mm",
    apply_router_weight_after_down=True,
    dtype=torch.float32,
    device="cpu",
    deepep=False,
    expert_activation="swiglu",
    expert_bias=False,
):
    """A ``GroupedExperts``, or with ``deepep`` a ``GroupedExpertsDeepEP``, of random experts."""
    config = MoEConfig(
        n_routed_experts=num_experts,
        n_shared_experts=0,
        n_activated_experts=top_k,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=hidden,
        inter_dim=inter,
        moe_inter_dim=inter,
        norm_topk_prob=False,
        apply_router_weight_after_down=apply_router_weight_after_down,
        dtype=dtype,
        expert_activation=expert_activation,
        expert_bias=expert_bias,
    )
    if deepep:
        experts = GroupedExpertsDeepEP(config)
    else:
        experts = GroupedExperts(config, BackendConfig(experts=experts_backend, dispatcher="torch"))
    with torch.no_grad():
        experts.gate_and_up_projs.normal_(0, 0.1)
        experts.down_projs.normal_(0, 0.1)
    return experts.to(device)


def get_routed_inputs(experts, num_tokens=24):
    """``(x, token_mask, weights, indices)`` routing every token to ``top_k`` distinct experts."""
    config = experts.config
    device, dtype = experts.gate_and_up_projs.device, experts.gate_and_up_projs.dtype
    x = torch.randn(num_tokens, config.dim, device=device, dtype=dtype)
    token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
    indices = torch.stack(
        [torch.randperm(config.n_routed_experts)[: config.n_activated_experts] for _ in x]
    ).to(device)
    weights = torch.rand(num_tokens, config.n_activated_experts, device=device)
    return x, token_mask, weights, indices


@torch.no_grad()
def repack_with_halved_block_scales(experts, checkpoint, prefix):
    """Make a non-max NVFP4 checkpoint by repacking the masters with smaller block scales."""
    result = checkpoint.copy()
    for e, (gate_up, down) in enumerate(
        zip(experts.gate_and_up_projs, experts.down_projs, strict=True)
    ):
        for name, weight in zip(
            ("gate_proj", "up_proj", "down_proj"), (*gate_up.T.chunk(2), down.T), strict=True
        ):
            key = f"{prefix}.{e}.{name}."
            scale = checkpoint[key + "weight_scale"]
            scale = (scale.float() / 2).to(scale.dtype)
            packed, _, _ = NVFP4QTensor.quantize(
                weight.contiguous(), 16, scale, checkpoint[key + "weight_scale_2"]
            )
            result[key + "weight_scale"] = scale
            result[key + "weight"] = packed._quantized_data
    return result


def reference_quantized_forward(experts, x, weights, indices, qdq):
    """A per-token loop over the routed experts, each projection fake-quantized by ``qdq(t, amax)``."""
    gate_up_in = experts.gate_up_proj_input_quantizer.amax
    down_in = experts.down_proj_input_quantizer.amax
    out = torch.zeros_like(x, dtype=torch.float32)
    for token, slot in torch.cartesian_prod(torch.arange(len(x)), torch.arange(indices.shape[1])):
        e = indices[token, slot]
        gate_up_w = qdq(
            experts.gate_and_up_projs[e].T, experts.gate_up_proj_weight_quantizers[e].amax
        )
        down_w = qdq(experts.down_projs[e].T, experts.down_proj_weight_quantizers[e].amax)
        gate, up = (qdq(x[token], gate_up_in) @ gate_up_w.T).chunk(2)
        expert_out = qdq(F.silu(gate) * up, down_in) @ down_w.T
        out[token] += weights[token, slot] * expert_out.float()
    return out.to(x.dtype)
