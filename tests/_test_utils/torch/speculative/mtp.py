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
