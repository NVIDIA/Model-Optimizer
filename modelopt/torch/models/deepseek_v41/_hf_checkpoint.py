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


"""Explicit conversion of published V4.1 text tensors to the native fused layout."""

import copy
import re

import torch

from ._hf_engram import V41NgramHash
from .configuration_hf import DeepseekV41Config
from .moe import _decode_weight

__all__ = []

_CHECKPOINT_CHUNK_ELEMENTS = 1 << 20


def _canonical_key(name):
    name = name.removeprefix("model.")
    name = name.replace("self_attn", "attn").replace(".mlp.", ".ffn.")
    name = name.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")
    if name.startswith("embed_tokens."):
        name = name.replace("embed_tokens.", "embed.", 1)
    if name.startswith(("head.", "lm_head.")):
        return "lm_head." + name.split(".", 1)[1]
    return "model." + name


def load_published_text_checkpoint(
    cls, config, source, *, tokenizer, dtype, device, allow_auxiliary
):
    config = (
        copy.deepcopy(config)
        if isinstance(config, DeepseekV41Config)
        else DeepseekV41Config(**config)
    )
    canonical, auxiliary = {}, []
    for name, tensor in source.items():
        raw = name.removeprefix("model.")
        if raw.startswith(("vision.", "aligner.", "image_", "mtp.")):
            auxiliary.append(name)
            continue
        key = _canonical_key(name)
        if key in canonical:
            raise ValueError(f"Duplicate V4.1 checkpoint mapping for {key!r}.")
        canonical[key] = tensor
    if auxiliary and not allow_auxiliary:
        raise ValueError(
            "Source checkpoint contains auxiliary vision/DSpark tensors; "
            "explicitly set allow_auxiliary=True to discard them."
        )
    with torch.device("meta"):
        model = cls(config)
    target_device = torch.device(device or "cpu")
    decoded, consumed, quantized = {}, set(), []

    def read(name, shape, *, table=False):
        if name not in canonical:
            raise ValueError(f"Missing V4.1 text checkpoint tensor {name!r}.")
        consumed.add(name)
        weight = canonical[name]
        scale_name = name.removesuffix("weight") + "scale"
        scale = canonical.get(scale_name) if name.endswith("weight") else None
        if scale is not None:
            consumed.add(scale_name)
        if name.endswith(".ffn.gate.weight") and scale is not None:
            raise ValueError("V4.1 router weights must be floating and unquantized.")
        if table and weight.dtype == torch.float8_e4m3fn:
            if weight.shape != shape or scale is None or scale.shape != (shape[0], shape[1] // 32):
                raise ValueError(
                    "Engram FP8 tables require one scale per row and group of 32 columns."
                )
            value = torch.empty(shape, device=target_device, dtype=dtype)
            rows = max(1, _CHECKPOINT_CHUNK_ELEMENTS // shape[1])
            for start in range(0, shape[0], rows):
                stop = start + rows
                chunk = weight[start:stop].to(target_device).float().unflatten(-1, (-1, 32))
                chunk.mul_(scale[start:stop].to(target_device).float().unsqueeze(-1))
                value[start:stop].copy_(chunk.flatten(-2))
            return value, False
        if len(shape) == 3:
            if (
                weight.shape != shape
                or scale is not None
                or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            ):
                raise ValueError(
                    "A native fused checkpoint tensor must be floating and have its full logical shape."
                )
            return weight, False
        return _decode_weight(weight, scale, shape)

    tied = config.tie_word_embeddings
    shared = "model.embed.weight"
    head = "lm_head.weight"
    if tied and shared not in canonical and head in canonical:
        canonical[shared] = canonical[head]
        scale = head.removesuffix("weight") + "scale"
        if scale in canonical:
            canonical[shared.removesuffix("weight") + "scale"] = canonical[scale]
    for name, parameter in model.named_parameters():
        fused = re.fullmatch(r"(.+\.experts)\.(gate_up_proj|down_proj)", name)
        if fused:
            prefix, projection = fused.groups()
            if name in canonical:
                native, _ = read(name, parameter.shape)
                value = native.detach().to(device=target_device, dtype=dtype, copy=True)
            else:
                value = torch.empty(parameter.shape, device=target_device, dtype=dtype)
                for expert in range(parameter.shape[0]):
                    if projection == "gate_up_proj":
                        width = config.moe_intermediate_size
                        gate, q_gate = read(
                            f"{prefix}.{expert}.w1.weight", (width, config.hidden_size)
                        )
                        up, q_up = read(f"{prefix}.{expert}.w3.weight", (width, config.hidden_size))
                        if q_gate != q_up:
                            raise ValueError(
                                "Fusing source experts requires matching gate/up activation precision."
                            )
                        value[expert, :width].copy_(gate)
                        value[expert, width:].copy_(up)
                        if q_gate:
                            quantized.extend((f"{prefix}.{expert}.w1", f"{prefix}.{expert}.w3"))
                    else:
                        down, q_down = read(
                            f"{prefix}.{expert}.w2.weight",
                            (config.hidden_size, config.moe_intermediate_size),
                        )
                        value[expert].copy_(down)
                        if q_down:
                            quantized.append(f"{prefix}.{expert}.w2")
            decoded[name] = value
        else:
            value, rounded = read(name, parameter.shape, table=".engram.embed." in name)
            if tied and name == shared:
                shared_value, shared_rounded = value, rounded
            fp32 = any(
                part.startswith("hc_") or part == "gate" for part in name.split(".")
            ) or name.endswith("attn_sink")
            if ".compressor.wgate." in name:
                fp32 = True
            if ".compressor.wkv." in name:
                layer_id = int(name.split(".")[2])
                fp32 = config.compress_ratios[layer_id] > 1
            if ".engram.embed." in name and canonical[name].dtype == torch.float8_e4m3fn:
                # The row decoder already owns the final destination allocation.
                decoded[name] = value.detach()
            else:
                decoded[name] = value.detach().to(
                    device=target_device, dtype=torch.float32 if fp32 else dtype, copy=True
                )
            if rounded and name != shared:
                quantized.append(name.removesuffix(".weight"))
    if tied:
        head_rounded = shared_rounded
        if head in canonical:
            if canonical[head] is canonical[shared] and canonical.get(
                "lm_head.scale"
            ) is canonical.get("model.embed.scale"):
                consumed.add(head)
                scale = head.removesuffix("weight") + "scale"
                if scale in canonical:
                    consumed.add(scale)
            else:
                value, head_rounded = read(head, model.model.embed.weight.shape)
                # Validate before dtype conversion can round distinct source values to the same number.
                if not torch.equal(value.to(shared_value.device), shared_value):
                    raise ValueError("Tied V4.1 embedding and head checkpoint weights disagree.")
        if head_rounded:
            quantized.append("lm_head")
        decoded[head] = decoded[shared]
    if model.model.engram_hash is not None:
        model.model.engram_hash = V41NgramHash(config).to(target_device)
        if tokenizer is not None:
            model.set_engram_tokenizer(tokenizer)
        if not model.model.engram_hash.ready:
            raise ValueError(
                "A published Engram checkpoint requires its tokenizer or an exact engram_token_map."
            )
        key = "model.engram_hash.token_map"
        decoded[key] = model.model.engram_hash.token_map
        if key in canonical:
            consumed.add(key)
            if not torch.equal(canonical[key].to(target_device), decoded[key]):
                raise ValueError("Checkpoint Engram token map disagrees with its configuration.")
    unexpected = set(canonical) - consumed
    if unexpected:
        raise ValueError(f"Unexpected V4.1 text checkpoint tensors: {sorted(unexpected)}")
    model.load_state_dict(decoded, assign=True)
    if tied:
        model.lm_head.weight = model.model.embed.weight
    config.checkpoint_quantized_projections = sorted(
        set(quantized) | set(config.checkpoint_quantized_projections)
    )
    model._apply_checkpoint_precision()
    model.discarded_auxiliary_checkpoint_keys = tuple(auxiliary)
    return model
