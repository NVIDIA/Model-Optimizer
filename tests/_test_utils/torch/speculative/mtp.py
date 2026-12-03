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

"""Tiny native DSV4 checkpoint shared by adapter tests."""

import json

import torch
from safetensors.torch import save_file


def write_dsv4_mtp_checkpoint(path, *, tied=False, sharded=True, scale_dtype=torch.float8_e8m0fnu):
    """Write a tiny native checkpoint and return its independently decoded weights."""
    config = {
        "model_type": "deepseek_v4",
        "num_hidden_layers": 1,
        "num_nextn_predict_layers": 1,
        "compress_ratios": [128, 0],
        "num_hash_layers": 0,
        "hidden_size": 128,
        "vocab_size": 16,
        "moe_intermediate_size": 96,
        "n_routed_experts": 2,
        "n_shared_experts": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "qk_rope_head_dim": 16,
        "q_lora_rank": 32,
        "o_groups": 2,
        "o_lora_rank": 16,
        "num_experts_per_tok": 1,
        "hc_mult": 2,
        "hc_sinkhorn_iters": 3,
        "max_position_embeddings": 1024,
        "sliding_window": 4,
        "tie_word_embeddings": tied,
        "quantization_config": {
            "quant_method": "fp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [128, 128],
        },
    }
    (path / "config.json").write_text(json.dumps(config))
    shapes = {
        "e_proj.weight": (128, 128),
        "h_proj.weight": (128, 128),
        "enorm.weight": (128,),
        "hnorm.weight": (128,),
        "norm.weight": (128,),
        "attn.attn_sink": (4,),
        "attn.q_norm.weight": (32,),
        "attn.kv_norm.weight": (32,),
        "attn.wq_a.weight": (32, 128),
        "attn.wq_b.weight": (128, 32),
        "attn.wkv.weight": (32, 128),
        "attn.wo_a.weight": (32, 64),
        "attn.wo_b.weight": (128, 32),
        "attn_norm.weight": (128,),
        "ffn_norm.weight": (128,),
        "ffn.gate.weight": (2, 128),
        "ffn.gate.bias": (2,),
        "hc_attn_fn": (8, 256),
        "hc_attn_base": (8,),
        "hc_attn_scale": (3,),
        "hc_ffn_fn": (8, 256),
        "hc_ffn_base": (8,),
        "hc_ffn_scale": (3,),
        "hc_head_fn": (2, 256),
        "hc_head_base": (2,),
        "hc_head_scale": (1,),
    }
    for expert in ["shared_experts", "experts.0", "experts.1"]:
        for proj, shape in [("w1", (96, 128)), ("w2", (128, 96)), ("w3", (96, 128))]:
            shapes[f"ffn.{expert}.{proj}.weight"] = shape
    gen = torch.Generator().manual_seed(2026)
    native, expected = {}, {}
    for suffix, shape in shapes.items():
        key = "mtp.0." + suffix
        if suffix.startswith("ffn.experts."):
            packed = torch.randint(
                0, 256, (shape[0], shape[1] // 2), generator=gen, dtype=torch.uint8
            )
            codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
            magnitudes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
            value = (
                magnitudes[(codes & 7).long()] * (1 - 2 * (codes >> 3).float()) / 128
            ).bfloat16()
            native[key] = packed.view(torch.int8)
            native[key.removesuffix(".weight") + ".scale"] = torch.full(
                (shape[0], shape[1] // 32), 120, dtype=torch.uint8
            ).view(scale_dtype)
        elif len(shape) == 2 and not suffix.startswith("hc_") and suffix != "ffn.gate.weight":
            codes = torch.randint(-16, 17, shape, generator=gen).float().to(torch.float8_e4m3fn)
            value = (codes.float() / 128).bfloat16()
            native[key] = codes
            native[key.removesuffix(".weight") + ".scale"] = torch.full(
                ((shape[0] + 127) // 128, (shape[1] + 127) // 128), 120, dtype=torch.uint8
            ).view(scale_dtype)
        else:
            value = torch.randn(shape, generator=gen) * 0.01
            if "norm.weight" in suffix or suffix.endswith("_scale"):
                value = torch.ones(shape)
            if suffix == "ffn.gate.bias":
                value = torch.tensor([0.1000, 0.1001])
            native[key] = (
                value
                if suffix.startswith("hc_") or suffix in ("attn.attn_sink", "ffn.gate.bias")
                else value.bfloat16()
            )
            value = native[key]
        expected[key] = value
    endpoints = {
        key: torch.randn(shape, generator=gen).bfloat16()
        for key, shape in [("embed.weight", (16, 128)), ("norm.weight", (128,))]
    }
    if not tied:
        endpoints["head.weight"] = torch.randn(16, 128, generator=gen).bfloat16()
    expected.update(endpoints)
    if sharded:
        save_file(native, path / "mtp.safetensors")
        save_file(endpoints, path / "target.safetensors")
        weight_map = {
            **dict.fromkeys(native, "mtp.safetensors"),
            **dict.fromkeys(endpoints, "target.safetensors"),
        }
        # Selective loading must never try to open a backbone shard.
        weight_map["layers.0.attn.wq_a.weight"] = "unavailable-backbone.safetensors"
        (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    else:
        save_file({**native, **endpoints}, path / "model.safetensors")
    return expected
