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

import pytest
import torch
from _test_utils.torch.transformers_models import (
    get_tiny_gpt_oss,
    get_tiny_llama,
    get_tiny_mixtral,
    tf_output_tester,
)

pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from peft.tuners.lora.layer import ParamWrapper

import modelopt.torch.quantization as mtq


def test_convert_loralinear():
    lora_config = LoraConfig(
        r=1,
        lora_alpha=4,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model_ref = get_tiny_llama()
    model_ref = get_peft_model(model_ref, lora_config)
    model_test = get_tiny_llama()
    model_test = get_peft_model(model_test, lora_config)
    model_test.load_state_dict(model_ref.state_dict())

    mtq.replace_quant_module(model_test)
    for _, module in model_test.named_modules():
        if isinstance(module, LoraLinear):
            assert hasattr(module, "input_quantizer")
            assert hasattr(module, "weight_quantizer")
            assert hasattr(module, "output_quantizer")

    mtq.set_quantizer_attributes_partial(model_test, "*", {"enable": False})

    tf_output_tester(model_ref, model_test)


# gpt-oss experts have one weight quantizer per projection, generic fused experts one per expert.
@pytest.mark.parametrize("get_model", [get_tiny_gpt_oss, get_tiny_mixtral])
def test_lora_weight_amax_covers_the_adapter_delta(get_model):
    """LoRA quantizes the base weight plus the adapter delta, so its weight calibrates in the forward."""
    config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj"],
        target_parameters=["0.mlp.experts.gate_up_proj"],
    )
    model = get_peft_model(get_model(num_hidden_layers=1), config)
    lora_layers = [m for m in model.modules() if isinstance(m, (LoraLinear, ParamWrapper))]
    assert {type(m) for m in lora_layers} >= {LoraLinear, ParamWrapper}
    with torch.no_grad():
        for module in lora_layers:  # a trained adapter, larger than the base weight
            module.lora_B["default"].weight.normal_(std=10.0)
    input_ids = torch.randint(0, model.config.vocab_size, (1, 4))
    mtq.quantize(model, mtq.INT8_DEFAULT_CFG, lambda m: m(input_ids))

    for module in lora_layers:
        if isinstance(module, ParamWrapper):
            # The weight pass sees the base experts, the forward base plus delta: one amax per expert.
            base = module.get_param()
            merged = base + module.get_delta_weight("default")
            expected = torch.maximum(base.abs(), merged.abs()).amax(dim=(1, 2))
            experts, name = module.get_base_layer(), module.parameter_name
            if hasattr(experts, f"{name}_weight_quantizer"):
                amax = getattr(experts, f"{name}_weight_quantizer").amax.flatten()
            else:
                quantizers = getattr(experts, f"{name}_weight_quantizers")
                amax = torch.stack([quantizer.amax.amax() for quantizer in quantizers])
            torch.testing.assert_close(amax, expected)
            continue
        lora_b, lora_a = module.lora_B["default"].weight, module.lora_A["default"].weight
        weight = module.base_layer.weight
        merged = weight + ((module.scaling["default"] * lora_b) @ lora_a).to(weight.dtype)
        torch.testing.assert_close(
            module.weight_quantizer.amax, merged.abs().amax(dim=1, keepdim=True)
        )


def test_peft_flow(tmp_path):
    model_original = get_tiny_gpt_oss(num_hidden_layers=1)

    model_full = get_tiny_gpt_oss(num_hidden_layers=1)
    model_full.load_state_dict(model_original.state_dict())

    model_base_lora = get_tiny_gpt_oss(num_hidden_layers=1)
    model_base_lora.load_state_dict(model_original.state_dict())

    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules="all-linear",
        target_parameters=[
            "0.mlp.experts.gate_up_proj",
            "0.mlp.experts.down_proj",
        ],
    )

    peft_model = get_peft_model(model_base_lora, peft_config)

    input_ids = torch.randint(0, model_original.config.vocab_size, (1, 4))

    def forward_loop(model):
        return model(input_ids)

    mtq.quantize(peft_model, mtq.INT8_DEFAULT_CFG, forward_loop)
    mtq.quantize(model_full, mtq.INT8_DEFAULT_CFG, forward_loop)

    outputs_peft = peft_model(input_ids).logits
    outputs_full = model_full(input_ids).logits
    assert torch.allclose(outputs_peft, outputs_full, atol=1e-2, rtol=1e-2)

    outputs_peft.sum().backward()
    for name, param in peft_model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None

    from peft.tuners.lora.layer import Linear as LoraLinear

    for name, module in peft_model.named_modules():
        if not isinstance(module, LoraLinear):
            continue
        with torch.no_grad():
            # Lora_B weights are initialized to 0, lets change it
            module.lora_B["default"].weight.copy_(torch.randn_like(module.lora_B["default"].weight))
            lora_total = (
                module.scaling["default"] * module.lora_B["default"].weight
            ) @ module.lora_A["default"].weight.data
            module_full = model_full.get_submodule(name.replace("base_model.model.", ""))
            module_full.weight.data += lora_total

    outputs_peft = peft_model(input_ids).logits
    outputs_full = model_full(input_ids).logits
    # The full model quantizes the merged weight, PEFT only the base one: allow for that INT8 gap.
    tol = {"atol": 3e-2, "rtol": 1e-2}
    assert torch.allclose(outputs_peft, outputs_full, **tol)

    peft_model.save_pretrained(tmp_path / "peft_model")

    peft_loaded = PeftModel.from_pretrained(model_original, tmp_path / "peft_model")
    outputs_peft_loaded = peft_loaded(input_ids).logits
    assert torch.allclose(outputs_peft_loaded, outputs_full, **tol)

    model_after_peft_merge = peft_loaded.merge_and_unload()
    outputs_after_peft_merge = model_after_peft_merge(input_ids).logits
    assert torch.allclose(outputs_after_peft_merge, outputs_full, **tol)
