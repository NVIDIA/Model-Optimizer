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


"""Exercise Megatron-LM AutoQuantize selectors and score reuse on synthetic inputs."""

import fnmatch

import pytest
import torch
from _test_utils.examples.megatron_example_runner import _load_example_module
from torch import nn

import modelopt.torch.quantization as mtq
from modelopt.recipe import ModelOptAutoQuantizeRecipe
from modelopt.torch.quantization.algorithms import QuantRecipe
from modelopt.torch.quantization.ggml.common import pinned_importance, pinned_packed_weight
from modelopt.torch.utils import safe_save


@pytest.fixture(scope="module")
def autoquant():
    return _load_example_module("megatron_autoquant.py", "megatron_lm")


def _recipe(patterns):
    return ModelOptAutoQuantizeRecipe.model_validate(
        {
            "quantize": {"quant_cfg": [{"quantizer_name": "*", "enable": False}]},
            "auto_quantize": {
                "constraints": {"effective_bits": 8},
                "module_search_spaces": [
                    {
                        "module_name_patterns": patterns,
                        "candidate_formats": [
                            {
                                "quant_cfg": [
                                    {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8}}
                                ]
                            }
                        ],
                    }
                ],
            },
        }
    )


def test_native_expert_selector_uses_global_numbering(autoquant):
    routed = nn.Module()
    routed.experts = nn.Module()
    routed.experts.local_experts = nn.ModuleList([nn.Module(), nn.Module()])
    routed.local_expert_indices = [2, 3]
    for expert in routed.experts.local_experts:
        expert.linear_fc1 = nn.Linear(8, 8)
    model = nn.Module()
    model.mlp = routed
    # A real decoder gives the MoELayer a parent so its dotted prefix matches the checkpoint.
    decoder = nn.Module()
    decoder.layer = model
    recipe = _recipe(["*local_experts.2.*"])
    inputs = autoquant._search_inputs(recipe, autoquant._counterparts(decoder, bridge=None))
    patterns = inputs["module_search_spaces"][0]["module_name_patterns"]
    selected = {
        name
        for name, _ in decoder.named_modules()
        if any(fnmatch.fnmatchcase(name, p) for p in patterns)
    }
    assert "layer.mlp.experts.local_experts.0.linear_fc1" in selected
    assert "layer.mlp.experts.local_experts.1.linear_fc1" not in selected


def test_scores_are_bound_to_source_and_real_calibration_batches(tmp_path, autoquant):
    source = tmp_path / "iter_0000001"
    source.mkdir()
    for filename in (".metadata", "run_config.yaml", "__0_0.distcp"):
        (source / filename).write_bytes(b"source checkpoint")
    loader = [
        {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}
    ]
    inputs = {
        "constraints": {"effective_bits": 8.0},
        "quantization_formats": [{"block_sizes": {-1: 16, "type": "dynamic"}}],
    }
    topology = {"world_size": 1, "tp": 1, "ep": 1}
    signature = autoquant._signature(source, loader, inputs, topology, 1)
    root = tmp_path / "scores"
    assert autoquant._saved_scores(root, signature) is None
    state = {
        "candidate_stats": {"module": {}},
        "checkpoint_rank": 0,
        "checkpoint_world_size": 1,
        "search_id": "synthetic",
    }
    safe_save(state, root / "rank0.pth")
    inputs["constraints"]["effective_bits"] = 6.0
    assert (
        autoquant._saved_scores(root, autoquant._signature(source, loader, inputs, topology, 1))
        == state
    )
    loader[0]["input_ids"][0, 0] = 3
    with pytest.raises(ValueError, match="source, layout, recipe or calibration set"):
        autoquant._saved_scores(root, autoquant._signature(source, loader, inputs, topology, 1))
    loader[0]["input_ids"][0, 0] = 1
    (source / "__0_0.distcp").write_bytes(b"mutated checkpoint")
    with pytest.raises(ValueError, match="source, layout, recipe or calibration set"):
        autoquant._saved_scores(root, autoquant._signature(source, loader, inputs, topology, 1))


def test_frozen_iq_recipe_preserves_constant_amax_and_fp32_importance():
    dtype = torch.bfloat16
    generator = torch.Generator().manual_seed(1234)
    model = nn.Sequential(nn.Linear(256, 8, bias=False, dtype=dtype))
    batch = torch.randn(8, 256, dtype=dtype, generator=generator)
    iq = QuantRecipe(
        {
            "quant_cfg": [
                {"quantizer_name": "*", "enable": False},
                {
                    "quantizer_name": "*weight_quantizer",
                    "cfg": {
                        "num_bits": "iq2_xxs",
                        "backend": "ggml",
                        "block_sizes": {-1: 256},
                        "effective_bits": 2.0625,
                        "constant_amax": 1.0,
                    },
                },
            ]
        },
        name="IQ2_XXS",
    )
    state = {
        "best": {"recipe": {"0.quant_recipe": iq}},
        "candidate_stats": {"0.quant_recipe": {"module_names": ["0"]}},
    }
    config = mtq.get_auto_quantize_config(
        state,
        algorithm=[
            {"method": "gptq", "block_size": 256, "importance_weighted": True},
            {"method": "imatrix"},
        ],
    )
    mtq.quantize(model, config, lambda module: module(batch))
    quantizer = model[0].weight_quantizer
    torch.testing.assert_close(quantizer.amax, torch.ones_like(quantizer.amax))
    assert pinned_packed_weight(quantizer, "iq2_xxs") is not None
    assert pinned_importance(quantizer, "iq2_xxs").dtype == torch.float32
