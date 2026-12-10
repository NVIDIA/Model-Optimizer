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

"""Packed export of PRQ weights to unified Hugging Face checkpoints.

The checkpoint holds weight-only seeds and scales of each linear's float weight along its last
dim. ``weight_scale_2`` comes from the weight quantizer's scalar amax, which export unifies across
the weights a serving engine fuses (q/k/v, gate/up) as it does NVFP4's global amax.
"""

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from modelopt.torch.quantization.nn import SequentialQuantizer, TensorQuantizer
from modelopt.torch.quantization.prq import check_packable, encode_weight
from modelopt.torch.quantization.utils import quantizer_attr_names

from .layer_utils import is_quantlinear

__all__ = ["assert_prq_exportable", "export_prq_weight", "is_prq_quantizer", "set_prq_weight_amax"]


def is_prq_quantizer(quantizer) -> bool:
    """Whether ``quantizer`` is an enabled PRQ quantizer."""
    return (
        isinstance(quantizer, TensorQuantizer)
        and quantizer.is_enabled
        and getattr(quantizer, "backend", None) == "prq"
    )


def _prq_weight_quantizers(module: nn.Module):
    """Yield ``(attr, quantizers, weight attr)`` for each PRQ weight quantizer group of ``module``.

    The weight attr is ``None`` for weights the export cannot pack.
    """
    for attr, child in module.named_children():
        if not attr.endswith(("weight_quantizer", "weight_quantizers")):
            continue
        quantizers = list(child) if isinstance(child, nn.ModuleList) else [child]
        if not any(is_prq_quantizer(q) for q in quantizers):
            continue
        if attr.endswith("weight_quantizers"):  # fused experts: one quantizer per expert
            proj = attr.removesuffix("_weight_quantizers")
            # Legacy non-gated experts name their up_proj quantizers gate_up_proj_*.
            if attr == getattr(module, "_first_proj_weight_quantizers_attr", None):
                proj = module._first_proj_attr
        elif attr == "weight_quantizer" and is_quantlinear(module):
            proj = "weight"
        else:
            # e.g. convolutions, or Llama4 and GPT-OSS 3-D experts that store K first.
            proj = None
        yield attr, quantizers, proj


def assert_prq_exportable(model: nn.Module) -> None:
    """Refuse, before export changes anything, PRQ weights that the packed export cannot write."""
    for name, module in model.named_modules():
        where = name or type(module).__name__
        has_prq_experts = False
        for attr, quantizers, proj in _prq_weight_quantizers(module):
            if proj is None:
                raise NotImplementedError(f"{where}.{attr}: PRQ export packs only linear weights.")
            has_prq_experts |= attr.endswith("s")
            weight = getattr(module, proj, None)
            if not (
                isinstance(weight, torch.Tensor)
                and weight.dtype in (torch.float32, torch.float16, torch.bfloat16)
            ):
                raise NotImplementedError(
                    f"{where}.{attr}: PRQ export needs a float weight, not a packed or FP8 one."
                )
            input_attr = "input_quantizer" if proj == "weight" else f"{proj}_input_quantizer"
            input_q = getattr(module, input_attr, None)
            inputs = list(input_q) if isinstance(input_q, SequentialQuantizer) else [input_q]
            if any(isinstance(q, TensorQuantizer) and q.is_enabled for q in inputs):
                raise NotImplementedError(f"{where}.{attr}: PRQ export is weight-only.")
            # Even a disabled quantizer applies these, and the checkpoint does not record them.
            if any(
                getattr(q, "pre_quant_scale", None) is not None
                or getattr(q, "rotate_is_enabled", False)
                for q in [*quantizers, *inputs]
            ):
                raise NotImplementedError(
                    f"{where}.{attr}: PRQ export does not support pre-scaled or rotated tensors."
                )
            for q in quantizers:
                if is_prq_quantizer(q):
                    try:
                        check_packable(q.num_bits, weight.shape[-1], q.block_sizes[-1])
                    except ValueError as e:
                        raise NotImplementedError(f"{where}.{attr}: {e}") from e
        if has_prq_experts:
            experts = [
                q
                for attr, child in module.named_children()
                if attr.endswith("weight_quantizers")
                for q in child
            ]
            if len({(q.is_enabled, q.num_bits, str(q.block_sizes)) for q in experts}) > 1:
                raise NotImplementedError(
                    f"{where}: PRQ export needs one format and block size for every expert "
                    "projection, as the quant config lists one recipe per experts module."
                )


def set_prq_weight_amax(model: nn.Module) -> None:
    """Set each PRQ weight quantizer's amax to its weight's amax, the anchor of its scale grid.

    The fake quantizer anchors on the weight's own amax and keeps no amax. A fused-experts
    gate_up quantizer is anchored on the whole fused weight, so gate and up share weight_scale_2.
    """
    for module in model.modules():
        for attr, quantizers, proj in _prq_weight_quantizers(module):
            for idx, quantizer in enumerate(quantizers):
                if proj is None or not is_prq_quantizer(quantizer):
                    continue
                weight = (
                    module.get_expert_weight(proj, idx, None)
                    if attr.endswith("s")
                    else getattr(module, proj)
                )
                amax = torch.linalg.vector_norm(weight.detach(), float("inf")).float()
                if isinstance(amax, DTensor):
                    amax = amax.full_tensor()
                # Calibration may have left a per-block amax, which PRQ does not use.
                quantizer.reset_amax()
                quantizer.amax = amax


def export_prq_weight(sub_module: nn.Module, weight_name: str, fmt: str, block_size: int) -> None:
    """Replace ``sub_module``'s weight with its packed seeds and register its scales."""
    attrs = quantizer_attr_names(weight_name)
    quantizer = getattr(sub_module, attrs.weight_quantizer)
    amax = quantizer.amax
    if amax is None or amax.numel() != 1:
        raise RuntimeError(f"PRQ weight of {type(sub_module).__name__} has no scalar amax")
    packed = encode_weight(
        getattr(sub_module, weight_name).detach(),
        fmt,
        block_size,
        sign_scale=(quantizer.backend_extra_args or {}).get("sign_scale", True),
        global_amax=float(amax),
    )
    setattr(sub_module, weight_name, nn.Parameter(packed["weight"], requires_grad=False))
    sub_module.register_buffer(attrs.weight_scale, packed["weight_scale"])
    sub_module.register_buffer(attrs.weight_scale_2, packed["weight_scale_2"])
