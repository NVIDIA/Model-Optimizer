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

"""Export mappings for DeepSeek-V4's native Hugging Face checkpoint layout.

Each logical layer has an attention and a MoE physical layer in Megatron's
HybridModel. Routed expert ids are global; FC1 stores the gate before the up
projection. Hyper-connection tensors keep their individual source dtypes.
"""

import re

import torch

from .mcore_custom import GatedMLPSlicing, NameRemapping

__all__ = ["deepseek_v4_causal_lm_export"]

_FC1_NAMES = {"gate_proj_name": "w1", "up_proj_name": "w3"}


def _prepare_config(exporter):
    """Describe the native main model while preserving source attention dimensions."""
    physical_layers = exporter.model.config.num_layers
    if physical_layers % 2:
        raise ValueError("DeepSeek-V4 requires paired attention and MoE physical layers.")
    config = exporter._hf_text_config
    config.num_hidden_layers = physical_layers // 2
    config.hidden_size = exporter.model.config.hidden_size
    config.expert_dtype = "bf16"
    config.dtype = torch.bfloat16
    config.torch_dtype = torch.bfloat16
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    for name in ("compress_ratios", "layer_types", "mlp_layer_types"):
        values = getattr(config, name, None)
        if isinstance(values, (list, tuple)):
            setattr(config, name, list(values[: config.num_hidden_layers]))


def _required_source_keys(source, exported, config, export_mtp):
    """Discard only excluded MTP/depth and native scales with an exported weight."""
    required = set()
    for key in source:
        if key.startswith("mtp.") and not export_mtp:
            continue
        layer = re.match(r"layers\.(\d+)\.", key)
        if layer and int(layer.group(1)) >= config.num_hidden_layers:
            continue
        if key.endswith(".scale") and key.removesuffix("scale") + "weight" in exported:
            continue
        required.add(key)
    return required


def _export_decoder_layer(exporter, layer, layer_id):
    """Write one physical DSV4 layer in the native HF namespace."""
    inner = layer.inner_layer
    attention = inner.self_attention
    kind = "attn" if hasattr(attention, "linear_kv_proj") else "ffn"
    exporter._get_hyper_connection_state_dict(layer, layer_id, kind=kind)

    def compressor_state(compressor, prefix):
        if compressor is None:
            return
        for name in ("linear_wkv", "linear_wgate", "ape", "norm"):
            value = getattr(compressor, name)
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu()
            exporter.rules[f"{prefix}.{name}"](value, layer_id)

    if kind == "attn":
        exporter.rules["input_layernorm"](inner.input_layernorm, layer_id)
        for name, attr in (
            ("linear_q_down_proj", "linear_q_down_proj"),
            ("linear_q_layernorm", "q_layernorm"),
            ("linear_q_up_proj", "linear_q_up_proj"),
            ("linear_kv_proj", "linear_kv_proj"),
            ("linear_kv_layernorm", "kv_layernorm"),
            ("linear_proj", "linear_proj"),
        ):
            exporter.rules[name](getattr(attention, attr), layer_id)
        grouped = attention.linear_o_group_proj
        if isinstance(grouped, torch.Tensor):
            exporter.rules["linear_o_group_weight"](grouped.detach().cpu(), layer_id)
        else:
            exporter.rules["linear_o_group_proj"](grouped, layer_id)
        core = attention.core_attention
        exporter.rules["attn_sink"](core.attn_sink.detach().cpu(), layer_id)
        compressor_state(getattr(core, "compressor", None), "compressor")
        indexer = getattr(core, "indexer", None)
        if indexer is not None:
            exporter.rules["indexer.linear_wq_b"](indexer.linear_wq_b, layer_id)
            scorer = f"layers.{layer_id}.attn.indexer.scorer.weights_proj."
            if scorer + "weight" in exporter._source_checkpoint_keys:
                exporter._name_remapping(indexer.linear_weights_proj, scorer)
            else:
                exporter.rules["indexer.linear_weights_proj"](indexer.linear_weights_proj, layer_id)
            compressor_state(getattr(indexer, "compressor", None), "indexer.compressor")
        return

    mlp = inner.mlp
    exporter.rules["pre_mlp_layernorm"](inner.pre_mlp_layernorm, layer_id)
    exporter.rules["router"](mlp.router, layer_id, dtype=exporter.moe_router_dtype)
    bias_key = f"layers.{layer_id}.ffn.gate.bias"
    if exporter._source_checkpoint_keys and bias_key not in exporter._source_checkpoint_keys:
        bias = exporter._state_dict.pop(bias_key, None)
        if bias is not None and torch.count_nonzero(bias).item():
            raise ValueError("A nonzero synthetic router bias has no native DSV4 counterpart.")
    lookup = getattr(mlp.router, "tid2eid", None)
    if lookup is not None and lookup.numel():
        exporter.rules["router.tid2eid"](lookup.detach().cpu(), layer_id)
    exporter._get_moe_state_dict(mlp, layer_id, export_router=False)


deepseek_v4_causal_lm_export: dict = {
    "prepare_config": _prepare_config,
    "export_decoder_layer": _export_decoder_layer,
    "required_source_keys": _required_source_keys,
    "main_model_only": True,
    "unsharded_weights_only": True,
    "sequential_experts_only": True,
    "require_empty_output": True,
    "per_layer_quantization_config": True,
    "weight_only": True,
    "supported_weight_formats": ("iq2_xxs",),
    "quantized_module_patterns": (
        "*.mlp.experts.local_experts.*.linear_fc1",
        "*.mlp.experts.local_experts.*.linear_fc2",
    ),
    "fold_attn_mlp_layer_pairs": True,
    "preserve_parameter_dtype": True,
    "word_embeddings": NameRemapping("embed."),
    "final_norm": NameRemapping("norm."),
    "output_layer": NameRemapping("head."),
    "hc_head_fn": NameRemapping("hc_head_fn"),
    "hc_head_base": NameRemapping("hc_head_base"),
    "hc_head_scale": NameRemapping("hc_head_scale"),
    "hc_fn": NameRemapping("layers.{}.hc_{}_fn"),
    "hc_base": NameRemapping("layers.{}.hc_{}_base"),
    "hc_scale": NameRemapping("layers.{}.hc_{}_scale"),
    "input_layernorm": NameRemapping("layers.{}.attn_norm."),
    "pre_mlp_layernorm": NameRemapping("layers.{}.ffn_norm."),
    "linear_q_down_proj": NameRemapping("layers.{}.attn.wq_a."),
    "linear_q_layernorm": NameRemapping("layers.{}.attn.q_norm."),
    "linear_q_up_proj": NameRemapping("layers.{}.attn.wq_b."),
    "linear_kv_proj": NameRemapping("layers.{}.attn.wkv."),
    "linear_kv_layernorm": NameRemapping("layers.{}.attn.kv_norm."),
    "linear_o_group_proj": NameRemapping("layers.{}.attn.wo_a."),
    "linear_o_group_weight": NameRemapping("layers.{}.attn.wo_a.weight"),
    "linear_proj": NameRemapping("layers.{}.attn.wo_b."),
    "attn_sink": NameRemapping("layers.{}.attn.attn_sink"),
    "compressor.linear_wkv": NameRemapping("layers.{}.attn.compressor.wkv."),
    "compressor.linear_wgate": NameRemapping("layers.{}.attn.compressor.wgate."),
    "compressor.ape": NameRemapping("layers.{}.attn.compressor.ape"),
    "compressor.norm": NameRemapping("layers.{}.attn.compressor.norm."),
    "indexer.linear_wq_b": NameRemapping("layers.{}.attn.indexer.wq_b."),
    "indexer.linear_weights_proj": NameRemapping("layers.{}.attn.indexer.weights_proj."),
    "indexer.compressor.linear_wkv": NameRemapping("layers.{}.attn.indexer.compressor.wkv."),
    "indexer.compressor.linear_wgate": NameRemapping("layers.{}.attn.indexer.compressor.wgate."),
    "indexer.compressor.ape": NameRemapping("layers.{}.attn.indexer.compressor.ape"),
    "indexer.compressor.norm": NameRemapping("layers.{}.attn.indexer.compressor.norm."),
    "router": NameRemapping("layers.{}.ffn.gate.", {"mapping": {"expert_bias": "bias"}}),
    "router.tid2eid": NameRemapping("layers.{}.ffn.gate.tid2eid"),
    "shared_experts.linear_fc1": GatedMLPSlicing("layers.{}.ffn.shared_experts.", _FC1_NAMES),
    "shared_experts.linear_fc2": NameRemapping("layers.{}.ffn.shared_experts.w2."),
    "local_experts.linear_fc1": GatedMLPSlicing("layers.{}.ffn.experts.{}.", _FC1_NAMES),
    "local_experts.linear_fc2": NameRemapping("layers.{}.ffn.experts.{}.w2."),
}
