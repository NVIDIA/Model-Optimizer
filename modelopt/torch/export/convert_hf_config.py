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

"""Convert modelopt quantization export config to align with llm-compressor config format."""

import warnings
from collections import defaultdict
from collections.abc import Collection
from typing import Any

from modelopt.torch.quantization.ggml import GGML_FORMAT_REGISTRY

from .quant_format import GGML_FORMATS, PRQ_FORMATS


def exclude_mtp_from_hf_config(config) -> None:
    """Omit MTP metadata from owned HF/text configs for Bridge or native export in place."""
    fields = ("num_nextn_predict_layers", "mtp_num_hidden_layers", "mtp_num_layers")
    text_config = (
        config.get("text_config")
        if isinstance(config, dict)
        else getattr(config, "text_config", None)
    )
    for target in (config, text_config):
        if target is None:
            continue
        read = (
            target.get if isinstance(target, dict) else lambda field: getattr(target, field, None)
        )
        count = next(
            (value for field in fields if isinstance(value := read(field), int) and value > 0),
            0,
        )
        depth = read("num_hidden_layers")
        for field in ("layer_types", "compress_ratios"):
            values = read(field)
            if (
                count > 0
                and isinstance(depth, int)
                and isinstance(values, list)
                and len(values) == depth + count
            ):
                if isinstance(target, dict):
                    target[field] = values[:depth]
                else:
                    setattr(target, field, values[:depth])
        for field in fields:
            if isinstance(target, dict):
                if field in target:
                    target[field] = 0
            elif hasattr(target, field):
                setattr(target, field, 0)


def _quant_algo_to_group_config(
    quant_algo: str, group_size: int | None = None, input_quant_algo: str | None = None
) -> dict[str, Any]:
    """Map a per-layer quant_algo string to compressed-tensors config group details.

    Args:
        quant_algo: The quantization algorithm name (e.g. "FP8", "NVFP4").
        group_size: Optional group size for block-wise quantization algorithms.
        input_quant_algo: The activation format of a weight-format algorithm (PRQ), if any.

    Returns:
        Dictionary with ``input_activations`` and ``weights`` entries suitable for
        a compressed-tensors ``config_groups`` entry, or ModelOpt-owned metadata for
        self-contained GGML payloads.
    """
    if quant_algo == "FP8":
        return {
            "input_activations": {"dynamic": False, "num_bits": 8, "type": "float"},
            "weights": {"dynamic": False, "num_bits": 8, "type": "float"},
        }
    elif quant_algo == "FP8_PER_CHANNEL_PER_TOKEN":
        return {
            "input_activations": {
                "dynamic": True,
                "num_bits": 8,
                "type": "float",
                "strategy": "token",
            },
            "weights": {"dynamic": False, "num_bits": 8, "type": "float", "strategy": "channel"},
        }
    elif quant_algo == "FP8_PB_WO":
        block_size = group_size or 128
        return {
            "weights": {
                "dynamic": False,
                "num_bits": 8,
                "type": "float",
                "strategy": "block",
                "block_structure": [block_size, block_size],
            },
        }
    elif quant_algo == "NVFP4":
        gs = group_size or 16
        return {
            "input_activations": {
                "dynamic": False,
                "num_bits": 4,
                "type": "float",
                "group_size": gs,
            },
            "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": gs},
        }
    elif quant_algo == "W4A16_AWQ":
        gs = group_size or 128
        return {
            "weights": {"dynamic": False, "num_bits": 4, "type": "int", "group_size": gs},
        }
    elif quant_algo == "W4A16_NVFP4":
        gs = group_size or 16
        return {
            "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": gs},
        }
    elif quant_algo == "NVFP4_SVD":
        gs = group_size or 16
        return {
            "input_activations": {
                "dynamic": False,
                "num_bits": 4,
                "type": "float",
                "group_size": gs,
            },
            "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": gs},
            "has_zero_point": False,
            "pre_quant_scale": True,
        }
    elif quant_algo in ("NVFP4_AWQ", "W4A8_AWQ"):
        gs = group_size or 128
        return {
            "input_activations": {
                "dynamic": False,
                "num_bits": 8,
                "type": "float",
                "group_size": gs,
            },
            "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": gs},
        }
    elif quant_algo == "W8A16":
        return {
            "weights": {"dynamic": False, "num_bits": 8, "type": "int"},
        }
    elif quant_algo == "INT8_PB_WO":
        # INT8 weight-only with one scale per group of input columns.
        if group_size is None:
            raise ValueError("INT8_PB_WO requires a group size.")
        return {
            "weights": {"dynamic": False, "num_bits": 8, "type": "int", "group_size": group_size},
        }
    elif quant_algo == "W8A8_SQ_PER_CHANNEL":
        return {
            "input_activations": {"dynamic": False, "num_bits": 8, "type": "int"},
            "weights": {
                "dynamic": False,
                "num_bits": 8,
                "type": "int",
                "strategy": "channel",
            },
        }
    elif quant_algo in ("W4A8_NVFP4_FP8", "W4A8_MXFP4_FP8"):
        gs = group_size or 16
        return {
            "input_activations": {"dynamic": False, "num_bits": 8, "type": "float"},
            "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": gs},
        }
    elif quant_algo == "MXFP8":
        gs = group_size or 32
        return {
            "input_activations": {
                "dynamic": True,
                "num_bits": 8,
                "type": "float",
                "group_size": gs,
                "strategy": "group",
            },
            "weights": {
                "dynamic": False,
                "num_bits": 8,
                "type": "float",
                "group_size": gs,
                "strategy": "group",
            },
        }
    elif quant_algo in ("MXFP4", "W4A16_MXFP4"):
        gs = group_size or 32
        config = {
            "weights": {
                "dynamic": False,
                "num_bits": 4,
                "type": "float",
                "group_size": gs,
                "strategy": "group",
            },
        }
        if quant_algo == "MXFP4":
            config["input_activations"] = {
                "dynamic": True,
                "num_bits": 4,
                "type": "float",
                "group_size": gs,
                "strategy": "group",
            }
        return config
    elif quant_algo.lower() in GGML_FORMATS:
        ggml_format = GGML_FORMAT_REGISTRY[quant_algo.lower()]
        block_size, payload_bytes = ggml_format.block_size, ggml_format.block_bytes
        effective_bits = ggml_format.effective_bits
        if group_size not in (None, block_size):
            raise ValueError(f"{quant_algo} requires group size {block_size}, got {group_size}")
        # GGML payloads are self-contained blocks, not compressed-tensors integer groups.
        # Keep their format marker outside a ``weights`` quantization scheme.
        return {
            "quant_algo": quant_algo,
            "effective_bits": effective_bits,
            "group_size": block_size,
            "packing": "ggml",
            "block_payload_bytes": payload_bytes,
        }
    elif quant_algo.lower() in PRQ_FORMATS:
        prq_config: dict[str, Any] = {"quant_algo": quant_algo, "group_size": group_size}
        if input_quant_algo is not None:
            prq_config["input_activations"] = _quant_algo_to_group_config(input_quant_algo)[
                "input_activations"
            ]
        return prq_config
    else:
        warnings.warn(
            f"Unsupported quantization algorithm '{quant_algo}' in "
            f"_quant_algo_to_group_config. The resulting config group will not contain "
            f"'input_activations' or 'weights' keys and may not be compatible with "
            f"compressed-tensors consumers. Please add explicit support for this algorithm."
        )
        return {"quant_algo": quant_algo}


def convert_hf_quant_config_format(
    input_config: dict[str, Any],
    *,
    target_types: Collection[str] | None = None,
) -> dict[str, Any]:
    """Converts modelopt quantization config dictionary to align with llm-compressor config format.

    Args:
        input_config: The original quantization config dictionary.
        target_types: Optional stable PyTorch module type names for homogeneous
            config groups. ``None`` retains the historical Linear-only target.

    Note:
        The "targets" field specifies which PyTorch module types to quantize. Compressed-tensors
        works with any PyTorch module type and uses dynamic matching against module.__class__.__name__.
        Typically this includes "Linear" modules, but can also include "Embedding" and other types.

        See: https://github.com/neuralmagic/compressed-tensors/blob/fa6a48f1da6b47106912bcd25eba7171ba7cfec7/src/sparsetensors/quantization/quant_scheme.py#L29
        Example usage: https://github.com/neuralmagic/compressed-tensors/blob/9938a6ec6e10498d39a3071dfd1c40e3939ee80b/tests/test_quantization/lifecycle/test_apply.py#L118

    Example:

        .. code-block:: python

            {
                "producer": {"name": "modelopt", "version": "0.19.0"},
                "quantization": {
                    "quant_algo": "FP8",
                    "kv_cache_quant_algo": "FP8",
                    "exclude_modules": ["lm_head"],
                },
            }

    Returns:
        A new dictionary in the target format.

        Example (for FP8 input):

        .. code-block:: python

            {
                "config_groups": {
                    "group_0": {
                        "input_activations": {"dynamic": False, "num_bits": 8, "type": "float"},
                        "weights": {"dynamic": False, "num_bits": 8, "type": "float"},
                    }
                },
                "ignore": ["lm_head"],
                "quant_algo": "FP8",
                "kv_cache_scheme": "FP8",
                "producer": {"name": "modelopt", "version": "0.29.0"},
            }
    """
    new_config: dict[str, Any] = {}

    original_quantization_details = input_config.get("quantization", {})
    quant_algo_value = original_quantization_details.get("quant_algo")

    # This structure is derived based on the example for "FP8" and "NVFP4"
    # TODO: Handle other quantization algorithms
    if quant_algo_value == "FP8":
        config_group_details: dict[str, Any] = {
            "input_activations": {"dynamic": False, "num_bits": 8, "type": "float"},
            "weights": {"dynamic": False, "num_bits": 8, "type": "float"},
            "targets": ["Linear"],
        }
        new_config["config_groups"] = {"group_0": config_group_details}
    elif quant_algo_value == "NVFP4":
        group_size = original_quantization_details.get("group_size", 16)
        config_group_details = {
            "input_activations": {
                "dynamic": False,
                "num_bits": 4,
                "type": "float",
                "group_size": group_size,
            },
            "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": group_size},
            "targets": sorted(set(target_types)) if target_types else ["Linear"],
        }
        new_config["config_groups"] = {"group_0": config_group_details}
    elif quant_algo_value == "W4A16_NVFP4":
        # Weight-only FP4
        group_size = original_quantization_details.get("group_size", 16)
        config_group_details = {
            "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": group_size},
            "targets": ["Linear"],
        }
        new_config["config_groups"] = {"group_0": config_group_details}
    elif str(quant_algo_value).lower() in GGML_FORMATS:
        # Forward the caller's group size so a mismatched one is rejected rather than rewritten
        # to the format's block size.
        ggml_metadata = _quant_algo_to_group_config(
            quant_algo_value, original_quantization_details.get("group_size")
        )
        new_config.update(ggml_metadata)
    elif str(quant_algo_value).lower() in PRQ_FORMATS:
        # PRQ weights are packed seeds with E4M3 block scales, not compressed-tensors groups:
        # keep the format marker outside a ``weights`` scheme, as GGML does.
        new_config.update(
            _quant_algo_to_group_config(
                quant_algo_value,
                original_quantization_details.get("group_size"),
                original_quantization_details.get("input_quant_algo"),
            )
        )
    elif quant_algo_value == "NVFP4_SVD":
        # NVFP4 + SVDQuant: NVFP4 weights/activations plus an AWQ-style
        # pre_quant_scale and a low-rank residual (svdquant_lora_a/b) stored as
        # <module>.pre_quant_scale / <module>.svdquant_lora_{a,b} in the
        # safetensors. The config mirrors NVFP4 with a pre_quant_scale flag and
        # the LoRA rank so consumers can reconstruct
        # ``y = NVFP4_GEMM(x) + (x @ lora_a^T) @ lora_b^T``.
        group_size = original_quantization_details.get("group_size", 16)
        config_group_details = {
            "input_activations": {
                "dynamic": False,
                "num_bits": 4,
                "type": "float",
                "group_size": group_size,
            },
            "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": group_size},
            "has_zero_point": False,
            "pre_quant_scale": True,
            "targets": ["Linear"],
        }
        lora_rank = original_quantization_details.get("lora_rank")
        if lora_rank is not None:
            config_group_details["lora_rank"] = lora_rank
        new_config["config_groups"] = {"group_0": config_group_details}
    elif quant_algo_value in {
        "FP8_PER_CHANNEL_PER_TOKEN",
        "FP8_PB_WO",
        "INT8_PB_WO",
        "MXFP4",
        "W4A16_MXFP4",
        "MXFP8",
        "W4A8_MXFP4_FP8",
        "W4A8_NVFP4_FP8",
    }:
        group_size = original_quantization_details.get("group_size")
        config_group_details = _quant_algo_to_group_config(quant_algo_value, group_size)
        config_group_details["targets"] = ["Linear"]
        new_config["config_groups"] = {"group_0": config_group_details}
    elif quant_algo_value == "MIXED_PRECISION":
        quantized_layers = original_quantization_details.get("quantized_layers", {})

        # Group layers by their unique quantization config so each distinct
        # (quant_algo, group_size, ...) combination becomes one config_group.
        algo_to_layers: dict[tuple, list[str]] = defaultdict(list)
        for layer_name, layer_cfg in quantized_layers.items():
            # Create a hashable key from the layer config
            key = tuple(sorted(layer_cfg.items()))
            algo_to_layers[key].append(layer_name)

        config_groups: dict[str, Any] = {}
        for idx, (config_key, layer_names) in enumerate(algo_to_layers.items()):
            layer_cfg = dict(config_key)
            algo = layer_cfg.get("quant_algo", "")
            layer_group_size = layer_cfg.get("group_size")

            group_config = _quant_algo_to_group_config(
                algo, layer_group_size, layer_cfg.get("input_quant_algo")
            )
            group_config["targets"] = sorted(layer_names)
            config_groups[f"group_{idx}"] = group_config

        new_config["config_groups"] = config_groups
        # Preserve the full per-layer detail for consumers that need it.
        new_config["quantized_layers"] = quantized_layers

    exclude_modules = original_quantization_details.get("exclude_modules")

    new_config["ignore"] = exclude_modules if exclude_modules is not None else []

    if quant_algo_value:
        new_config["quant_algo"] = quant_algo_value

    group_size = original_quantization_details.get("group_size")
    if group_size is not None:
        # ModelOpt consumers use this top-level value to size block scales.
        new_config["group_size"] = group_size

    kv_cache_quant_algo = original_quantization_details.get("kv_cache_quant_algo")
    if kv_cache_quant_algo:
        if kv_cache_quant_algo == "FP8":
            new_config["kv_cache_scheme"] = {"dynamic": False, "num_bits": 8, "type": "float"}
        elif kv_cache_quant_algo in ("MIXED_PRECISION", "FP8_K_NVFP4_V"):
            new_config["kv_cache_quant_algo"] = kv_cache_quant_algo
        else:
            # TODO: Handle other kv cache quantization algorithms
            new_config["kv_cache_scheme"] = kv_cache_quant_algo
        if "kv_cache_quantized_layers" in original_quantization_details:
            new_config["kv_cache_quantized_layers"] = original_quantization_details[
                "kv_cache_quantized_layers"
            ]
            new_config["kv_cache_schema_version"] = original_quantization_details.get(
                "kv_cache_schema_version", 1
            )
            if "kv_cache_deployment_supported" in original_quantization_details:
                new_config["kv_cache_deployment_supported"] = original_quantization_details[
                    "kv_cache_deployment_supported"
                ]

    producer_info = input_config.get("producer")
    if producer_info:
        new_config["producer"] = producer_info

    new_config["quant_method"] = "modelopt"

    return new_config
