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


"""Test translation against global Megatron layer and expert indices."""

import fnmatch

import pytest

from modelopt.torch.quantization.hf_to_megatron import (
    WeightCounterpart,
    quantizer_counterparts,
    translate_quant_cfg_to_megatron,
)


def test_global_expert_selector_only_matches_the_expert_on_this_rank():
    weights = [
        WeightCounterpart(
            f"decoder.layers.0.mlp.experts.local_experts.{local}.linear_fc1.weight",
            ("model.layers.0.mlp.experts.gate_up_proj",),
            expert=global_index,
            global_name=f"decoder.layers.0.mlp.experts.local_experts.{global_index}.linear_fc1.weight",
        )
        for local, global_index in enumerate((2, 3))
    ]
    counterparts = quantizer_counterparts(weights)
    entries = translate_quant_cfg_to_megatron(
        [{"quantizer_name": "*gate_up_proj_weight_quantizers.3", "enable": True}],
        counterparts,
    )
    enabled = {
        name
        for name in counterparts
        if any(fnmatch.fnmatchcase(name, entry.quantizer_name) for entry in entries)
    }
    assert enabled == {"decoder.layers.0.mlp.experts.local_experts.1.linear_fc1.weight_quantizer"}

    off_rank = [{"quantizer_name": "*local_experts.0.linear_fc1.weight_quantizer", "enable": True}]
    assert translate_quant_cfg_to_megatron(off_rank, counterparts) == []


def test_partial_qkv_selection_is_rejected():
    weights = [
        WeightCounterpart(
            "decoder.layers.0.self_attention.linear_qkv.weight",
            tuple(f"model.layers.0.self_attn.{piece}_proj.weight" for piece in ("q", "k", "v")),
        )
    ]
    with pytest.raises(ValueError, match=r"linear_qkv\.weight_quantizer"):
        translate_quant_cfg_to_megatron(
            [{"quantizer_name": "*q_proj.weight_quantizer", "enable": True}],
            quantizer_counterparts(weights),
        )
