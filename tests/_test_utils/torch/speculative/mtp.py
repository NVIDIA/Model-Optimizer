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

"""Tiny native-MTP adapter and checkpoint shared by loader and launcher tests."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import LlamaConfig

from modelopt.torch.speculative.mtp import NativeMTPAdapter
from modelopt.torch.speculative.plugins.modeling_mtp import MTPModule, MTPModuleOutput


class TinyMTPModule(MTPModule):
    def __init__(self, config):
        state_shape = (
            (config.streams, config.hidden_size) if config.streams > 1 else (config.hidden_size,)
        )
        super().__init__(config, state_shape=state_shape)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.register_buffer("route_bias", torch.zeros(config.hidden_size))

    def _forward(
        self,
        hidden_states,
        inputs_embeds,
        attention_mask,
        position_ids,
        past_key_values,
        use_cache,
        input_ids,
    ):
        projected = self.proj(hidden_states)
        query = projected.mean(2) if self.config.streams > 1 else projected
        query = query.unsqueeze(1)
        # Include tokens and positions so missing/misaligned adapter inputs change the result.
        key = query + input_ids[:, None, :, None].to(query.dtype) / self.config.vocab_size
        value = query + position_ids[:, None, :, None].to(query.dtype) / 100
        if past_key_values is not None:
            key, value = past_key_values.update(key, value, 0)
        context = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask)
        inputs_embeds = inputs_embeds + context.squeeze(1)
        if self.config.streams > 1:
            inputs_embeds = inputs_embeds.unsqueeze(2)
        state = torch.tanh(projected + inputs_embeds + self.route_bias)
        hidden = state.mean(2) if self.config.streams > 1 else state
        return MTPModuleOutput(hidden, state, past_key_values)


class TinyMTPAdapter(NativeMTPAdapter):
    name = "tiny_native_mtp"

    @classmethod
    def supports(cls, model_path):
        path = Path(model_path) / "config.json"
        return path.is_file() and json.loads(path.read_text()).get("native_mtp") is True

    @classmethod
    def load_mtp(cls, model_path, *, dtype, device):
        architecture = LlamaConfig(**json.loads((Path(model_path) / "config.json").read_text()))
        mtp = TinyMTPModule(architecture).to(device=device, dtype=dtype)
        weights = load_file(Path(model_path) / "model.safetensors")
        mtp.load_state_dict(
            {k.removeprefix("mtp."): v for k, v in weights.items() if k.startswith("mtp.")}
        )
        return mtp


def write_native_mtp_checkpoint(path, streams=1, tied=True, **config_kwargs):
    torch.manual_seed(7)
    architecture = LlamaConfig(
        vocab_size=config_kwargs.pop("vocab_size", 11),
        hidden_size=4,
        streams=streams,
        native_mtp=True,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        intermediate_size=8,
        max_position_embeddings=512,
        tie_word_embeddings=tied,
        dtype="float32",
        **config_kwargs,
    )
    (path / "config.json").write_text(architecture.to_json_string())
    mtp = TinyMTPModule(architecture)
    weights = {
        "model.embed_tokens.weight": torch.randn(architecture.vocab_size, 4),
        "model.norm.weight": torch.linspace(0.7, 1.3, 4),
        **{f"mtp.{key}": value for key, value in mtp.state_dict().items()},
    }
    if not tied:
        weights["lm_head.weight"] = torch.randn(architecture.vocab_size, 4)
    save_file(weights, path / "model.safetensors")
    return path


def write_dsv4_mtp_checkpoint(
    path, *, tied=False, sharded=True, scale_dtype=torch.float8_e8m0fnu, vocab_size=16
):
    """Write a tiny native DSV4 checkpoint with real FP8/MXFP4 weights and FP32 controls."""
    config = {
        "model_type": "deepseek_v4",
        "num_hidden_layers": 1,
        "num_nextn_predict_layers": 1,
        "compress_ratios": [128, 0],
        "num_hash_layers": 0,
        "hidden_size": 128,
        "vocab_size": vocab_size,
        "moe_intermediate_size": 64,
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
        for proj, shape in [("w1", (64, 128)), ("w2", (128, 64)), ("w3", (64, 128))]:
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
        for key, shape in [("embed.weight", (vocab_size, 128)), ("norm.weight", (128,))]
    }
    if not tied:
        endpoints["head.weight"] = torch.randn(vocab_size, 128, generator=gen).bfloat16()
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
