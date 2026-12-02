# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import copy

import pytest
import torch
from _test_utils.torch.transformers_models import (
    get_tiny_llama,
    get_tiny_mixtral,
    get_tiny_nemotron_h,
)

import modelopt.torch.quantization as mtq
from modelopt.torch.export.quant_utils import fuse_prequant_to_linear, get_quant_config
from modelopt.torch.quantization.conversion import set_quantizer_by_cfg_context

# Wider than the shared defaults (AWQ block sizes need larger weight dims) and fp32 rather than
# the shared bf16 default, which the post-fusion allclose tolerances below are calibrated for.
_LLAMA_KWARGS = {
    "dtype": torch.float32,
    "hidden_size": 64,
    "intermediate_size": 128,
    "max_position_embeddings": 128,
    "vocab_size": 256,
}


@pytest.mark.parametrize(
    "quant_config",
    [
        mtq.INT4_AWQ_CFG,
        mtq.NVFP4_AWQ_LITE_CFG,
    ],
)
@pytest.mark.parametrize(
    "attention_kv_heads_pair",
    [
        (4, 4),  # MHA
        (4, 2),  # GQA
        (4, 1),  # MQA
    ],
)
def test_pattern_fuse_prequant(quant_config, attention_kv_heads_pair):
    """Test pattern_fuse_prequant on modules from a tiny Llama model."""
    num_attention_heads, num_key_value_heads = attention_kv_heads_pair
    model = get_tiny_llama(
        **_LLAMA_KWARGS,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
    ).to("cuda")

    # Quantize the model
    dummy_input = torch.randint(0, 256, (1, 16), device="cuda")
    mtq.quantize(model, quant_config, lambda m: m(dummy_input))

    # Run forward pass before fusion
    model.eval()
    with torch.no_grad():
        output_before_fuse = model(dummy_input)

    traget_module_name_list = [
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.1.self_attn.o_proj",
        "model.layers.1.mlp.down_proj",
    ]

    # Apply fusion
    fuse_prequant_to_linear(model, fuse_grouped_heads=True)

    # Check if pre_quant_scale and fused_with_prequant flag are removed correctly
    for target_module_name in traget_module_name_list:
        target_module = model.get_submodule(target_module_name)

        # Verify pre_quant_scale was removed
        assert not hasattr(target_module.input_quantizer, "_pre_quant_scale"), (
            f"{target_module_name}: pre_quant_scale should be removed after fusion"
        )

        # Verify fused_with_prequant flag was set
        assert (
            hasattr(target_module, "fused_with_prequant") and target_module.fused_with_prequant
        ), f"{target_module_name}: fused_with_prequant flag should be set"

    # Verify output is close to the original output
    with torch.no_grad():
        output_after_fuse = model(dummy_input)
    # There will be some small difference due to quantization errors after pre_quant_scale fusion to the weights
    assert torch.allclose(
        output_before_fuse.logits, output_after_fuse.logits, rtol=1e-1, atol=5e-1
    ), "Output should be the same before and after fusion"


@pytest.mark.parametrize(
    "get_model",
    [
        # Mamba (norm, gated norm), GQA attention, ReLU² shared expert, router and fused experts.
        get_tiny_nemotron_h,
        # GQA attention, router and gated fused experts.
        get_tiny_mixtral,
    ],
)
def test_nvfp4_awq_exports_plain_nvfp4(get_model):
    """Every AWQ scale of these models folds into the layer producing its input, the router and
    experts beside a shared expert compensated, so the checkpoint is plain NVFP4."""
    model = get_model(dtype=torch.float32).to("cuda")
    dummy_input = torch.randint(0, model.config.vocab_size, (2, 16), device="cuda")
    mtq.quantize(model, copy.deepcopy(mtq.NVFP4_AWQ_LITE_CFG), lambda m: m(dummy_input))

    def full_precision_logits():
        with (
            set_quantizer_by_cfg_context(model, [{"quantizer_name": "*", "enable": False}]),
            torch.no_grad(),
        ):
            return model(dummy_input).logits

    before = full_precision_logits()
    fuse_prequant_to_linear(model, fuse_grouped_heads=True)

    assert get_quant_config(model)["quantization"]["quant_algo"] == "NVFP4"
    torch.testing.assert_close(full_precision_logits(), before, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("cast", [False, True])
def test_nvfp4_awq_fold_keeps_the_value_cache_range(cast):
    """Folding o_proj's scale into v_proj's rows rescales the cached values: a calibrated FP8 value
    cache would clip them with its stale range, so o_proj keeps its scale; an FP8 cast
    (``fp8_cast``) has no range to go stale, so the fold proceeds."""
    model = get_tiny_llama(**_LLAMA_KWARGS, num_attention_heads=4, num_key_value_heads=2)
    model = model.to("cuda")
    dummy_input = torch.randint(0, model.config.vocab_size, (2, 16), device="cuda")
    quant_cfg = copy.deepcopy(mtq.NVFP4_AWQ_LITE_CFG)
    kv_cfg = {"num_bits": (4, 3), "axis": None, **({"use_constant_amax": True} if cast else {})}
    quant_cfg["quant_cfg"].append({"quantizer_name": "*[kv]_bmm_quantizer", "cfg": kv_cfg})
    mtq.quantize(model, quant_cfg, lambda m: m(dummy_input))
    o_projs = [m for name, m in model.named_modules() if name.endswith("o_proj")]
    for o_proj in o_projs:  # a power of two the FP8 cast scales exactly
        o_proj.input_quantizer.pre_quant_scale = torch.full_like(
            o_proj.input_quantizer.pre_quant_scale, 4.0
        )

    def kv_quantized_logits():
        only_kv = [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*[kv]_bmm_quantizer", "enable": True},
        ]
        with set_quantizer_by_cfg_context(model, only_kv), torch.no_grad():
            return model(dummy_input).logits

    before = kv_quantized_logits()
    fuse_prequant_to_linear(model, fuse_grouped_heads=True)

    assert all(hasattr(m.input_quantizer, "_pre_quant_scale") != cast for m in o_projs)
    # FP8 rounds the other folds' float-level changes differently; a stale range clips by ~0.2.
    torch.testing.assert_close(kv_quantized_logits(), before, rtol=0, atol=1e-2)
