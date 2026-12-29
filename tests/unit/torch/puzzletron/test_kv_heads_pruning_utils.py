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

from types import SimpleNamespace

import pytest
import torch

from modelopt.torch.puzzletron.anymodel.models.llama import LlamaKVHeadsLayerDescriptor
from modelopt.torch.puzzletron.pruning import pruning_utils
from modelopt.torch.puzzletron.pruning.kv_heads_pruning_mixin import (
    KVHeadsLayerDescriptor,
    KVHeadsPruningMixIn,
)
from modelopt.torch.puzzletron.pruning.pruning_utils import GQAInitMode, LinearInitMode, MlpInitMode
from modelopt.torch.puzzletron.tools.bypassed_training.child_init import _process_single_layer

ATTN_PREFIX = "model.layers.0.self_attn"
QKVO_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj"]


class DecoderConfigDescriptor:
    @staticmethod
    def get_language_model_config(config):
        return config.decoder_config


def _make_config():
    return SimpleNamespace(
        decoder_config=SimpleNamespace(head_dim=2, hidden_size=4, num_attention_heads=2),
        block_configs=[
            SimpleNamespace(
                attention=SimpleNamespace(num_key_value_heads=2),
                ffn=SimpleNamespace(is_moe=False),
            )
        ],
        attention_bias=True,
        o_proj_bias=True,
    )


def _make_attention_state_dict(fill_value: float):
    state_dict = {}
    for proj_idx, name in enumerate(QKVO_NAMES):
        weight_key = f"{ATTN_PREFIX}.{name}.weight"
        bias_key = f"{ATTN_PREFIX}.{name}.bias"
        state_dict[weight_key] = torch.full((4, 4), fill_value + proj_idx)
        state_dict[bias_key] = torch.full((4,), fill_value + proj_idx)
    return state_dict


def _assert_attention_state_dict_matches(actual, expected):
    assert set(actual) == set(expected)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])


def test_kv_heads_pruning_mixin_uses_descriptor_selected_config_for_attention_init():
    original_config = _make_config()
    new_config = _make_config()
    original_state_dict = _make_attention_state_dict(fill_value=1.0)
    new_state_dict = _make_attention_state_dict(fill_value=10.0)
    keys_to_remove = {}

    mixin = KVHeadsPruningMixIn(
        KVHeadsLayerDescriptor(
            o_proj_name="o_proj",
            attn_prefix_name="model.layers.{layer_idx}.self_attn",
            qkvo_weight_names=QKVO_NAMES,
        )
    )

    layer_state_dict = mixin.prune_single_layer(
        layer_idx=0,
        parent_state_dict=original_state_dict,
        new_state_dict=new_state_dict,
        original_config=original_config,
        new_config=new_config,
        descriptor=DecoderConfigDescriptor,
        gqa_init_mode=GQAInitMode.CopyAsIs,
        mlp_init_config=None,
        is_original_mha=True,
        keys={key: key for key in original_state_dict},
        keys_to_remove=keys_to_remove,
    )

    _assert_attention_state_dict_matches(layer_state_dict, original_state_dict)
    assert keys_to_remove == {key: key for key in original_state_dict}


def test_legacy_process_single_layer_uses_descriptor_selected_config_for_attention_init():
    original_config = _make_config()
    new_config = _make_config()
    original_state_dict = _make_attention_state_dict(fill_value=1.0)
    new_state_dict = _make_attention_state_dict(fill_value=10.0)

    layer_state_dict, keys_to_remove = _process_single_layer(
        layer_idx=0,
        pruning_mixin=None,
        descriptor=DecoderConfigDescriptor,
        parent_state_dict=original_state_dict,
        new_state_dict=new_state_dict,
        original_config=original_config,
        new_config=new_config,
        gqa_init_mode=GQAInitMode.CopyAsIs,
        mlp_init_mode=MlpInitMode.CopyAsIs,
        mlp_init_config=None,
        linear_init_mode=LinearInitMode.Random,
        ignored_keys=set(),
        keys={key: key for key in original_state_dict},
        is_original_mha=True,
        head_size=2,
        hidden_size=4,
    )

    _assert_attention_state_dict_matches(layer_state_dict, original_state_dict)
    assert keys_to_remove == {key: key for key in original_state_dict}


def _prune_attention(parent, child, mode, *, hidden_size, kv_heads, attention_bias):
    original_config = _make_config()
    new_config = _make_config()
    for config in (original_config, new_config):
        config.decoder_config.num_attention_heads = 4
        config.decoder_config.hidden_size = hidden_size
        config.attention_bias = attention_bias
    new_config.block_configs[0].attention.num_key_value_heads = kv_heads
    return KVHeadsPruningMixIn(LlamaKVHeadsLayerDescriptor()).prune_single_layer(
        layer_idx=0,
        parent_state_dict=parent,
        new_state_dict=child,
        original_config=original_config,
        new_config=new_config,
        descriptor=DecoderConfigDescriptor,
        gqa_init_mode=mode,
        mlp_init_config={},
        is_original_mha=False,
        keys={key: key for key in parent},
        keys_to_remove={},
    )


@pytest.mark.parametrize("hidden_size", [8, 4])
def test_prune_kv_heads_preserves_output_bias(monkeypatch, hidden_size):
    """Keep the output bias when selecting the second of two KV groups.

    Args:
        monkeypatch: Fixture isolating activation scores.
        hidden_size: Output width of the square or rectangular projection.

    Returns:
        None.

    Raises:
        AssertionError: If pruning changes the wrong channels.
    """
    q, k, v, o = [f"{ATTN_PREFIX}.{name}" for name in QKVO_NAMES]
    monkeypatch.setattr(pruning_utils, "ACTIVATIONS_LOG", {o: {"score": torch.tensor([1.0, 2.0])}})
    bias = torch.arange(1, hidden_size + 1, dtype=torch.float32)
    weight = torch.arange(1, hidden_size * 8 + 1, dtype=torch.float32).reshape(hidden_size, 8)
    parent = {
        f"{q}.weight": torch.ones(8, hidden_size),
        f"{k}.weight": torch.ones(4, hidden_size),
        f"{v}.weight": torch.ones(4, hidden_size),
        f"{o}.weight": weight.clone(),
        f"{q}.bias": torch.arange(1.0, 9.0),
        f"{k}.bias": torch.arange(11.0, 15.0),
        f"{v}.bias": torch.arange(21.0, 25.0),
        f"{o}.bias": bias.clone(),
    }
    child = {key: torch.zeros_like(value) for key, value in parent.items()}
    for proj in (k, v):
        child[f"{proj}.weight"] = torch.zeros(2, hidden_size)
        child[f"{proj}.bias"] = torch.zeros(2)

    result = _prune_attention(
        parent,
        child,
        GQAInitMode.PruneKVHeads,
        hidden_size=hidden_size,
        kv_heads=1,
        attention_bias=True,
    )

    torch.testing.assert_close(result[f"{o}.bias"], bias, rtol=0, atol=0)
    assert torch.equal(parent[f"{o}.bias"], bias)
    assert torch.equal(parent[f"{o}.weight"], weight)
    assert torch.equal(result[f"{q}.bias"], torch.tensor([5, 6, 7, 8, 1, 2, 3, 4]))
    assert torch.equal(result[f"{k}.bias"], torch.tensor([13, 14]))
    assert torch.equal(result[f"{v}.bias"], torch.tensor([23, 24]))
    assert torch.equal(result[f"{o}.weight"][:, :4], weight[:, 4:])
    assert torch.count_nonzero(result[f"{o}.weight"][:, 4:]) == 0
    zeros = torch.zeros(8)
    output = torch.nn.functional.linear(zeros, result[f"{o}.weight"], result[f"{o}.bias"])
    assert torch.equal(output, torch.nn.functional.linear(zeros, weight, bias))


@pytest.mark.parametrize("mode", list(GQAInitMode))
def test_output_bias_only_needs_no_scores(monkeypatch, mode):
    """Initialize an output-only bias without loading head scores.

    Args:
        monkeypatch: Fixture isolating the empty activation cache.
        mode: KV initialization mode.

    Returns:
        None.

    Raises:
        AssertionError: If the parent bias is not preserved.
    """
    monkeypatch.setattr(pruning_utils, "ACTIVATIONS_LOG", {})
    key = f"{ATTN_PREFIX}.o_proj.bias"
    bias = torch.arange(1.0, 5.0)
    kv_heads = {GQAInitMode.CopyAsIs: 2, GQAInitMode.Degrouping: 4}.get(mode, 1)
    result = _prune_attention(
        {key: bias.clone()},
        {key: torch.zeros_like(bias)},
        mode,
        hidden_size=4,
        kv_heads=kv_heads,
        attention_bias=False,
    )
    torch.testing.assert_close(result, {key: bias}, rtol=0, atol=0)
