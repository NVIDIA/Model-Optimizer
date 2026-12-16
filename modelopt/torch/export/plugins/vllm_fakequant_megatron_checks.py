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
"""Validate Megatron fake-quant export without importing a checkpoint writer."""

import re

import torch
import yaml

from modelopt.torch.quantization.nn import SequentialQuantizer, TensorQuantizer
from modelopt.torch.utils import get_unwrapped_name
from modelopt.torch.utils.distributed import DistributedProcessGroup

__all__ = [
    "check_mcore_vllm_fakequant_quantizers",
    "get_gdn_state_export_recipe",
]


def get_gdn_state_export_recipe(model: torch.nn.Module) -> str | None:
    """Serialize a uniform, state-only K128 policy for the vLLM fake-quant worker.

    Older checkpoints used a dynamic NVFP4 quantizer to enable the K128 kernel.
    Only the explicit layer policy distinguishes those checkpoints from NVFP4.
    """
    from modelopt.recipe import load_recipe
    from modelopt.torch.quantization.plugins.linear_attention import (
        _linear_attention_modules,
        _validate_gdn_norm_recipe,
    )

    layers = _linear_attention_modules(model)
    if not any(
        layer.linear_attention_config.state_codec == "e2m1_k128_fp32_rne_norm"
        for layer in layers.values()
    ):
        return None

    recipe = load_recipe("general/ptq/gdn_state_e2m1_k128_rne_norm")
    states = _validate_gdn_norm_recipe(model, recipe.quantize)
    for name, q in model.named_modules():
        if isinstance(q, TensorQuantizer) and (
            (q.is_enabled and q not in states)
            or q.rotate_is_enabled
            or q.pre_quant_scale is not None
        ):
            raise ValueError(f"K128 state-only export cannot preserve {name}")

    # Keep integer block axes in YAML. JSON serialization would stringify them.
    data = recipe.model_dump(exclude_unset=True)
    data["metadata"]["recipe_type"] = recipe.recipe_type.value
    return yaml.safe_dump(data, sort_keys=False)


def _quantizer_configs(module: torch.nn.Module) -> tuple[dict[str, dict], str]:
    """Return quantizer recipes and an unsupported-settings error, if any."""
    configs = {}
    for name, quantizer in module.named_modules():
        if (
            isinstance(quantizer, SequentialQuantizer)
            and "weight_quantizer" not in name
            and any(q.is_enabled and q._if_quant for q in quantizer)
        ):
            return {}, (
                f"Unsupported vLLM fakequant quantizer settings for {name or '<root>'}: "
                "sequential activation quantization"
            )
        if not isinstance(quantizer, TensorQuantizer):
            continue
        is_weight_quantizer = "weight_quantizer" in name
        is_quantizing = quantizer.is_enabled and quantizer._if_quant
        is_activation_quantizing = is_quantizing and not is_weight_quantizer
        is_integer_quantizing = is_activation_quantizing and isinstance(quantizer.num_bits, int)
        amax = getattr(quantizer, "_amax", None)
        # Weight transforms are folded; activation transforms also run when quantization is off.
        unsupported = [
            setting
            for setting, invalid in {
                "rotate": not is_weight_quantizer and quantizer.rotate_is_enabled,
                "pre_quant_scale": not is_weight_quantizer
                and quantizer.pre_quant_scale is not None,
                "fake_quant": is_quantizing and not quantizer.fake_quant,
                "unsigned": is_integer_quantizing and quantizer.unsigned,
                "narrow_range": is_integer_quantizing and quantizer.narrow_range,
                "dynamic_amax": is_activation_quantizing
                and not (
                    quantizer.is_mx_format or quantizer._use_constant_amax or amax is not None
                ),
                "channel-wise activation quantization": is_activation_quantizing
                and (
                    quantizer.axis is not None
                    or quantizer.is_static_block_quant
                    or (amax is not None and amax.numel() > 1)
                ),
                "bias": is_activation_quantizing and quantizer.bias is not None,
            }.items()
            if invalid
        ]
        if unsupported:
            return {}, (
                f"Unsupported vLLM fakequant quantizer settings for {name or '<root>'}: "
                f"{', '.join(unsupported)}"
            )
        recipe = {"_disabled": is_weight_quantizer or not is_quantizing}
        if not recipe["_disabled"]:
            attributes = ("num_bits", "axis", "block_sizes")
            if quantizer.backend is not None:
                attributes += ("backend", "backend_extra_args")
            recipe.update({"_" + name: getattr(quantizer, name) for name in attributes})
        configs[get_unwrapped_name(name, module)] = recipe
    return configs, ""


def check_mcore_vllm_fakequant_quantizers(model: torch.nn.Module) -> None:
    """Raise if vLLM fake-quant reload cannot reproduce a quantizer of a Megatron model.

    Checks the settings the vLLM fake-quant export and reload support, with weight quantizers
    folded into the weights. Collective: a failure on any rank raises on every rank.
    """
    failure = ""
    tied = any(getattr(m, "share_embeddings_and_output_weights", False) for m in model.modules())
    # MTP and lm_head quantizers are rejected outright, before their individual settings.
    for name, quantizer in model.named_modules():
        if not isinstance(quantizer, TensorQuantizer):
            continue
        active = quantizer.is_enabled and quantizer._if_quant
        transform = quantizer.rotate_is_enabled or quantizer.pre_quant_scale is not None
        if re.search(r"(^|\.)mtp\.", name) and (active or transform):
            failure = f"MTP quantization is not supported by vLLM fakequant export/reload: {name}"
        elif re.search(r"(^|\.)output_layer\.", name) and (
            (active and (tied or "weight_quantizer" not in name)) or (tied and transform)
        ):
            failure = f"Unsupported lm_head quantization for vLLM fakequant: {name}"
        if failure:
            break
    if not failure:
        _, failure = _quantizer_configs(model)
    failure = DistributedProcessGroup.get_dist_syncd_obj(
        failure,
        DistributedProcessGroup(None),
        lambda failures: next((message for message in failures if message), ""),
    )
    if failure:
        raise ValueError(failure)
