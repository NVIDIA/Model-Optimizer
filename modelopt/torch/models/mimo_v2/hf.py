# Reference: https://github.com/huggingface/transformers/blob/084b1fd1b9983dca2ce12441aec4478371b9fe8f/src/transformers/models/mimo_v2_flash/modular_mimo_v2_flash.py
# Copyright 2026 Xiaomi Corporation and the HuggingFace Inc. team. All rights reserved.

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


"""MiMo-V2.6 release metadata on the upstream differentiable MiMo implementation."""

import copy
import math
import re
from itertools import pairwise

import torch
from torch.distributed.tensor import DTensor
from transformers import MiMoV2FlashConfig, MiMoV2FlashForCausalLM
from transformers.integrations import use_experts_implementation
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.models.mimo_v2_flash.modeling_mimo_v2_flash import (
    MiMoV2FlashAttention,
    MiMoV2FlashExperts,
)

__all__ = ["MiMoV2Config", "MiMoV2ForCausalLM"]


@use_experts_implementation
class _MiMoV26Experts(MiMoV2FlashExperts):
    """Keep the release's FP32 routing accumulator in the eager fallback too."""

    def forward(self, hidden_states, top_k_index, top_k_weights):
        output = torch.zeros_like(hidden_states, dtype=torch.float32)
        routes, order = top_k_index.flatten().sort(stable=True)
        # Copy one table of group boundaries, including empty groups; per-expert
        # nonzero() would synchronize CUDA with the host once for every expert.
        boundaries = torch.searchsorted(
            routes, torch.arange(self.num_experts + 1, device=routes.device, dtype=routes.dtype)
        ).tolist()
        tokens = order // top_k_index.shape[-1]
        weights = top_k_weights.flatten()[order].float()
        distributed = (
            getattr(self, "_is_expert_parallel", False)
            or getattr(self, "_modelopt_expert_parallel_mode", None)
            or any(isinstance(weight, DTensor) for weight in self.parameters(recurse=False))
        )
        empty_batch = boundaries[0] == boundaries[-1]
        for expert, (start, end) in enumerate(pairwise(boundaries)):
            # Distributed owners enter every projection. One empty local projection
            # keeps both banks in the autograd graph for an all-sentinel batch.
            if start == end and not (distributed or (empty_batch and expert == 0)):
                continue
            selected = tokens[start:end]
            gate, up = torch.nn.functional.linear(
                hidden_states[selected], self.gate_up_proj[expert]
            ).chunk(2, -1)
            values = torch.nn.functional.linear(self.act_fn(gate) * up, self.down_proj[expert])
            output.index_add_(0, selected, values.float() * weights[start:end, None])
        return output.to(hidden_states.dtype)


class MiMoV2Config(MiMoV2FlashConfig):
    """Normalize the released Pro/Flash patterns without changing their geometry."""

    model_type = "mimo_v2"
    base_model_ep_plan = {
        "layers.*.mlp.experts.gate_up_proj": "grouped_gemm",
        "layers.*.mlp.experts.down_proj": "grouped_gemm",
        "layers.*.mlp.experts": "ep_dispatch_experts",
    }

    def __init__(self, **kwargs):
        """Translate released layer patterns and per-attention rotary metadata."""
        self.checkpoint_quantization_config = copy.deepcopy(
            kwargs.pop("quantization_config", kwargs.pop("checkpoint_quantization_config", None))
        )
        patterns = kwargs.get("hybrid_layer_pattern")
        if patterns is not None and "layer_types" not in kwargs:
            kwargs["layer_types"] = [
                "sliding_attention" if kind else "full_attention" for kind in patterns
            ]
        moe = kwargs.get("moe_layer_freq")
        if isinstance(moe, list) and "mlp_layer_types" not in kwargs:
            kwargs["mlp_layer_types"] = ["sparse" if active else "dense" for active in moe]
        scaling = kwargs.pop("rope_scaling", None)
        scaling = copy.deepcopy(
            scaling if scaling is not None else kwargs.get("rope_parameters") or {}
        )
        if any(kind in scaling for kind in ("full_attention", "sliding_attention")):
            kwargs["rope_parameters"] = scaling
        else:
            factor = kwargs.get(
                "partial_rotary_factor", scaling.get("partial_rotary_factor", 0.334)
            )
            kwargs["rope_parameters"] = {
                kind: {
                    **scaling,
                    "rope_theta": theta,
                    "partial_rotary_factor": factor,
                }
                for kind, theta in (
                    (
                        "full_attention",
                        kwargs.get("rope_theta", scaling.get("rope_theta", 5_000_000.0)),
                    ),
                    ("sliding_attention", kwargs.get("swa_rope_theta", 10_000.0)),
                )
            }
        for parameters in kwargs["rope_parameters"].values():
            rope_type = parameters.setdefault("rope_type", parameters.pop("type", "default"))
            parameters.setdefault(
                "partial_rotary_factor", kwargs.get("partial_rotary_factor", 0.334)
            )
            if rope_type != "default" and rope_type not in ROPE_INIT_FUNCTIONS:
                raise ValueError(f"Unsupported MiMo rope_type {rope_type!r}.")
        if "layernorm_epsilon" in kwargs:
            kwargs.setdefault("rms_norm_eps", kwargs["layernorm_epsilon"])
        super().__init__(**kwargs)
        for parameters in self.rope_parameters.values():
            factor = parameters["partial_rotary_factor"]
            if not math.isfinite(factor) or not 0 <= factor <= 1:
                raise ValueError("MiMo partial rotary factor must be finite and lie in [0, 1].")
            width = int(self.head_dim * factor)
            if width % 2:
                raise ValueError("MiMo release rotary dimension must be even.")


class MiMoV2ForCausalLM(MiMoV2FlashForCausalLM):
    """Use native fused experts while preserving each release's SWA KV-head count.

    This class accepts reconstructed floating weights. Raw MXFP4 bytes and fused
    release checkpoint projections require their explicit importer first.
    """

    config_class = MiMoV2Config

    def __init__(self, config):
        """Build upstream modules with the release's per-layer KV geometry."""
        if (
            config.num_key_value_heads <= 0
            or config.num_attention_heads % config.num_key_value_heads
        ):
            raise ValueError(
                "MiMo full-attention KV-head count must be positive and divide attention heads."
            )
        wanted = getattr(config, "swa_num_key_value_heads", None)
        wanted = config.num_key_value_heads * 2 if wanted is None else wanted
        if "sliding_attention" in config.layer_types and (
            wanted <= 0 or wanted % 2 or config.num_attention_heads % wanted
        ):
            raise ValueError(
                "MiMo SWA KV-head count must be positive, even and divide attention heads."
            )
        super().__init__(config)
        for index, layer in enumerate(self.model.layers):
            gate = getattr(layer.mlp, "gate", None)
            if gate is not None and hasattr(gate, "e_score_correction_bias"):
                # Native construction, unlike checkpoint loading, does not apply buffer dtype plans.
                gate.e_score_correction_bias = gate.e_score_correction_bias.float()
            if hasattr(layer.mlp, "experts"):
                layer.mlp.experts.__class__ = _MiMoV26Experts
            sliding = config.layer_types[index] == "sliding_attention"
            if sliding and wanted != config.num_key_value_heads * 2:
                local = copy.copy(config)
                # Upstream doubles num_key_value_heads on sliding layers.
                local.num_key_value_heads = wanted // 2
                layer.self_attn = MiMoV2FlashAttention(local, index)
                # Upstream _init_weights handles the attention module's sinks as well as projections.
                layer.self_attn.apply(self._init_weights)
                # Only construction needs local KV geometry; backend switches use shared config.
                layer.self_attn.config = config
            sink = (
                getattr(config, "add_swa_attention_sink_bias", True)
                if sliding
                else getattr(config, "add_full_attention_sink_bias", False)
            )
            if not sink:
                layer.self_attn.sinks = None
            elif layer.self_attn.sinks is None:
                layer.self_attn.sinks = torch.nn.Parameter(
                    layer.self_attn.q_proj.weight.new_empty(config.num_attention_heads)
                )
                torch.nn.init.normal_(layer.self_attn.sinks, std=config.initializer_range)

    def load_published_state_dict(self, state_dict, *, strict=True, assign=False):
        """Load reconstructed floating text tensors from the release's fused-QKV layout.

        Packed MXFP4 and block-FP8 tensors need explicit weight reconstruction first;
        this method does not claim original quantized-kernel/activation parity.
        """
        expected, converted, experts = self.state_dict(), {}, {}

        def put(name, tensor):
            if name in converted:
                raise ValueError(f"Duplicate MiMo checkpoint mapping for {name!r}.")
            converted[name] = tensor

        for name, tensor in state_dict.items():
            if tensor.layout != torch.strided:
                raise ValueError(
                    f"MiMo checkpoint tensors must use a strided layout; got {tensor.layout} for {name!r}."
                )
            if tensor.is_meta:
                raise ValueError(f"MiMo checkpoint tensors must be materialized; {name!r} is meta.")
            if tensor.dtype not in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float64,
            ) or name.endswith(("weight_scale", "weight_scale_inv", "weight_packed")):
                raise ValueError(
                    f"MiMo loading requires reconstructed floating text weights; {name!r} has dtype {tensor.dtype}."
                )
            match = re.fullmatch(r"(.+\.self_attn)\.qkv_proj\.(weight|bias)", name)
            if match:
                owner, kind = match.groups()
                keys = [owner + "." + part + "_proj." + kind for part in ("q", "k", "v")]
                if any(key not in expected for key in keys):
                    raise ValueError(f"Unexpected MiMo fused attention tensor {name!r}.")
                shapes = [expected[key].shape for key in keys]
                if tensor.shape != (sum(shape[0] for shape in shapes), *shapes[0][1:]):
                    raise ValueError(f"MiMo fused QKV shape mismatch for {name!r}.")
                for key, value in zip(
                    keys, tensor.split([shape[0] for shape in shapes], 0), strict=True
                ):
                    put(key, value)
                continue
            match = re.fullmatch(
                r"(.+\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight", name
            )
            if match:
                owner, expert, part = match.groups()
                weights = experts.setdefault(owner, {})
                key = (int(expert), part)
                if key in weights:
                    raise ValueError(f"Duplicate MiMo normalized expert mapping for {name!r}.")
                weights[key] = tensor
            else:
                put(name.replace(".attention_sink_bias", ".sinks"), tensor)
        for owner, weights in experts.items():
            gate_up = owner + ".gate_up_proj"
            down = owner + ".down_proj"
            if gate_up not in expected or down not in expected:
                raise ValueError(f"Unexpected MiMo expert owner {owner!r}.")
            count, width, hidden = expected[gate_up].shape
            keys = {
                (i, part) for i in range(count) for part in ("gate_proj", "up_proj", "down_proj")
            }
            if weights.keys() != keys:
                raise ValueError(f"Incomplete or unexpected MiMo expert tensors for {owner!r}.")
            for (_, part), value in weights.items():
                shape = (hidden, width // 2) if part == "down_proj" else (width // 2, hidden)
                if tuple(value.shape) != shape:
                    raise ValueError(f"MiMo expert {part} must have shape {shape}.")
            if gate_up in converted or down in converted:
                raise ValueError(f"Duplicate MiMo expert mapping for {owner!r}.")
        provided = converted.keys() | {
            owner + suffix for owner in experts for suffix in (".gate_up_proj", ".down_proj")
        }
        if strict and expected.keys() != provided:
            missing, extra = expected.keys() - provided, provided - expected.keys()
            raise ValueError(
                f"MiMo checkpoint keys differ: missing={sorted(missing)}, extra={sorted(extra)}"
            )
        for name, tensor in converted.items():
            if name in expected and tensor.shape != expected[name].shape:
                raise ValueError(f"MiMo checkpoint shape mismatch for {name!r}.")
        for owner, weights in experts.items():
            gate_up, down = owner + ".gate_up_proj", owner + ".down_proj"
            count, width, _ = expected[gate_up].shape
            combined, projected = expected[gate_up], expected[down]
            if assign:
                gate_dtype, down_dtype = (
                    weights[0, "gate_proj"].dtype,
                    weights[0, "down_proj"].dtype,
                )
                for i in range(count):
                    gate_dtype = torch.promote_types(gate_dtype, weights[i, "gate_proj"].dtype)
                    gate_dtype = torch.promote_types(gate_dtype, weights[i, "up_proj"].dtype)
                    down_dtype = torch.promote_types(down_dtype, weights[i, "down_proj"].dtype)
                combined = weights[0, "gate_proj"].new_empty(combined.shape, dtype=gate_dtype)
                projected = weights[0, "down_proj"].new_empty(projected.shape, dtype=down_dtype)
            # Dtype/materialization and shapes are validated before writing live destinations.
            # assign=False reuses parameter storage; strict=False follows load_state_dict's
            # partial-load semantics and reports missing/unexpected keys instead of refusing.
            with torch.no_grad():
                for i in range(count):
                    combined[i, : width // 2].copy_(weights[i, "gate_proj"])
                    combined[i, width // 2 :].copy_(weights[i, "up_proj"])
                    projected[i].copy_(weights[i, "down_proj"])
            put(gate_up, combined)
            put(down, projected)
        return self.load_state_dict(converted, strict=strict, assign=assign)
