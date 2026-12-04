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

"""A BF16 checkpoint whose quantized tensors take their values from a ModelOpt checkpoint of it.

SoloSpec's NemotronH, Qwen3.6-35B-A3B and Gemma-4-26B-A4B recipes train on such bases: the model
as its NVFP4 checkpoint serves it, in BF16. The output is the BF16 checkpoint, in its own layout and
with its config, tokenizer and other files, where every tensor that the ModelOpt checkpoint stores
quantized holds the dequantized value, computed in FP32 and cast once to the base's dtype:

* NVFP4 (E2M1 ``weight``, an FP8 ``weight_scale`` per 16 inputs and an FP32 ``weight_scale_2``),
  dequantized by ModelOpt's ``NVFP4QTensor``;
* FP8 with one ``weight_scale`` per tensor: value x scale.

Routed experts that the ModelOpt checkpoint stores per expert fill the base's fused
``experts.gate_up_proj`` (each expert's gate rows before its up rows) and ``experts.down_proj``.
Every tensor that the ModelOpt checkpoint keeps unquantized must equal the base's, and every
quantized weight must fill a base tensor of its shape. The scales, and the KV-cache scales
(``k_scale``, ``v_scale``) that only a serving engine reads, are not written. Works shard by shard,
holding one output shard in memory::

    python dequantize_base.py --base <BF16 checkpoint> --quantized <ModelOpt checkpoint> \\
        --output <new directory>
"""

import argparse
import functools
import math
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from modelopt.torch.quantization.qtensor import FP8QTensor, NVFP4QTensor
from modelopt.torch.utils.plugins.hf_checkpoint_utils import (
    copy_non_safetensor_files_from_ckpt,
    indexed_weight_map,
)

_INDEX = "model.safetensors.index.json"
_NVFP4_BLOCK = 16
# Tensors of a ModelOpt checkpoint that quantize the weights or activations they sit next to.
_SCALES = {"weight_scale", "weight_scale_2", "input_scale", "k_scale", "v_scale"}
_FUSED_EXPERTS = re.compile(r"(?P<experts>.+\.experts)\.(?P<proj>gate_up_proj|down_proj)")
# The per-expert weights of a fused expert tensor, in the order of its rows.
_EXPERT_WEIGHTS = {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)}


class _Checkpoint:
    """A safetensors checkpoint directory, read one tensor at a time."""

    def __init__(self, path):
        self.path = Path(path)
        self.weight_map = indexed_weight_map(self.path)
        if not self.weight_map:
            raise FileNotFoundError(f"{path} holds neither {_INDEX} nor model.safetensors")
        self._shards = {
            name: safe_open(self.path / name, "pt") for name in set(self.weight_map.values())
        }

    def __contains__(self, key):
        return key in self.weight_map

    def __getitem__(self, key):
        return self._shards[self.weight_map[key]].get_tensor(key)

    def header(self, key):
        """The dtype name and shape of a tensor, read without its data."""
        tensor = self._shards[self.weight_map[key]].get_slice(key)
        return tensor.get_dtype(), tensor.get_shape()


def _is_nvfp4(quantized, key):
    """Whether a quantized weight is NVFP4 rather than per-tensor FP8, refusing other formats."""
    dtype, shape = quantized.header(key)
    scale_dtype, scale_shape = quantized.header(f"{key}_scale")
    block_scales = [*shape[:-1], shape[-1] * 2 // _NVFP4_BLOCK]  # two E2M1 values per byte
    if dtype == "U8" and (scale_dtype, scale_shape) == ("F8_E4M3", block_scales):
        if f"{key}_scale_2" in quantized:
            return True
    elif dtype == "F8_E4M3" and math.prod(scale_shape) == 1:
        return False
    raise ValueError(
        f"--quantized stores {key} as {dtype} with a {scale_dtype} scale of shape {scale_shape}; "
        "this script dequantizes NVFP4 and per-tensor FP8 only"
    )


def _dequantized_shape(quantized, key):
    shape = quantized.header(key)[1]
    return [*shape[:-1], shape[-1] * 2] if _is_nvfp4(quantized, key) else shape


def _dequantize(quantized, key):
    """A quantized weight's value in FP32."""
    weight, scale = quantized[key], quantized[f"{key}_scale"]
    if _is_nvfp4(quantized, key):
        shape = tuple(_dequantized_shape(quantized, key))
        return NVFP4QTensor(shape, torch.float32, weight).dequantize(
            scale=scale, double_scale=quantized[f"{key}_scale_2"], block_sizes={-1: _NVFP4_BLOCK}
        )
    return FP8QTensor(weight.shape, torch.float32, weight).dequantize(scale=scale)


def _assemble(key, experts, read):
    """A replaced base tensor from its quantized weights, each read by ``read``."""
    if key not in experts:
        return read(key)
    return torch.stack([torch.cat([read(k) for k in weights]) for weights in experts[key]])


def _plan(base, quantized):
    """The base tensors to replace, and the weights of each expert of the fused ones.

    Refuses checkpoints of two models: an unquantized tensor that the base lacks or holds with
    other values, a quantized weight that fills no base tensor, or a replacement of another shape.
    """
    quantized_weights = {
        k for k in quantized.weight_map if k.endswith(".weight") and f"{k}_scale" in quantized
    }
    unquantized = [
        k
        for k in quantized.weight_map
        if k not in quantized_weights and k.rsplit(".", 1)[-1] not in _SCALES
    ]
    differ = [k for k in unquantized if k not in base or not torch.equal(base[k], quantized[k])]
    if differ:
        raise ValueError(
            f"--base lacks, or holds other values of, {len(differ)} tensors that --quantized keeps "
            f"unquantized, e.g. {differ[:3]}: pass the checkpoint that --quantized was made from"
        )

    experts = {}
    for key in base.weight_map:
        match = _FUSED_EXPERTS.fullmatch(key)
        if not match:
            continue
        weights = [
            [f"{match['experts']}.{e}.{name}.weight" for name in _EXPERT_WEIGHTS[match["proj"]]]
            for e in range(base.header(key)[1][0])
        ]
        # --quantized may keep fused experts unquantized, as Qwen3.6's does in its MTP layer.
        if weights[0][0] in quantized_weights:
            experts[key] = weights
    direct = quantized_weights & set(base.weight_map)
    sources = direct | {k for per_expert in experts.values() for ws in per_expert for k in ws}
    if sources - quantized_weights:
        raise ValueError(
            f"--quantized lacks the expert weights {sorted(sources - quantized_weights)[:3]} of "
            "fused --base experts: pass the checkpoint that --quantized was made from"
        )
    if quantized_weights - sources:
        unused = sorted(quantized_weights - sources)
        raise ValueError(
            f"--quantized holds {len(unused)} quantized weights that fill no --base tensor, e.g. "
            f"{unused[:3]}: pass the checkpoint that --quantized was made from"
        )
    replaced = direct | set(experts)

    def meta(k):
        return torch.empty(_dequantized_shape(quantized, k), device="meta")

    mismatched = [
        k for k in replaced if list(_assemble(k, experts, meta).shape) != base.header(k)[1]
    ]
    if mismatched:
        raise ValueError(
            f"--quantized dequantizes to other shapes than --base holds for {mismatched[:3]}: "
            "pass the checkpoint that --quantized was made from"
        )
    return replaced, experts


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", required=True, help="The BF16 checkpoint directory.")
    parser.add_argument("--quantized", required=True, help="Its ModelOpt checkpoint directory.")
    parser.add_argument("--output", required=True, help="A new directory for the checkpoint.")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        parser.error(f"--output {output} exists; pass a new directory")

    base, quantized = _Checkpoint(args.base), _Checkpoint(args.quantized)
    replaced, experts = _plan(base, quantized)

    output.mkdir(parents=True)
    copy_non_safetensor_files_from_ckpt(base.path, output)
    if (base.path / _INDEX).exists():
        shutil.copy(base.path / _INDEX, output / _INDEX)
    dequantize = functools.partial(_dequantize, quantized)
    differences = []
    for shard in sorted(set(base.weight_map.values())):
        tensors = {k: base[k] for k, name in base.weight_map.items() if name == shard}
        for key in replaced & tensors.keys():
            value = _assemble(key, experts, dequantize).to(tensors[key].dtype)
            base_value = tensors[key].float()
            differences.append(((value.float() - base_value).norm() / base_value.norm()).item())
            tensors[key] = value
        save_file(tensors, output / shard, metadata={"format": "pt"})
        print(f"wrote {shard}", flush=True)
    print(
        f"{len(differences)} tensors dequantized into {output}; their relative difference to the "
        f"base is {sum(differences) / max(len(differences), 1):.4f} on average"
    )


if __name__ == "__main__":
    main()
