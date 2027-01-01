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

"""Router weighting placement for Megatron expert calibration and training.

ModelOpt keeps this adapter for existing Megatron versions. Replace it with a native
Megatron router-placement API when the supported versions provide one.
"""

from typing import Any

import torch

from modelopt.torch.opt.dynamic import DynamicModule

from ..nn import QuantModuleRegistry

__all__ = []


def _router_weighting(model: torch.nn.Module) -> bool | None:
    """Return the shared post-FC2 placement, or None when there are no Megatron experts."""
    experts = [m for m in model.modules() if isinstance(m, _PostFC2RouterWeightingMixin)]
    if not experts:
        return None
    enabled = experts[0]._modelopt_router_weight_after_fc2
    _validate_router_weighting(model, enabled)
    return enabled


def _set_router_weighting(model: torch.nn.Module, enabled: bool) -> None:
    for module in model.modules():
        if isinstance(module, _PostFC2RouterWeightingMixin):
            if enabled:
                module._validate_post_fc2_router_weighting()
            module._modelopt_router_weight_after_fc2 = enabled


def _validate_router_weighting(model: torch.nn.Module, enabled: bool) -> None:
    for module in model.modules():
        # Registry lookup must not build another wrapper around an already converted class.
        module_cls = (
            module.get_original_cls_by_level(0)
            if isinstance(module, DynamicModule)
            else type(module)
        )
        quant_cls = (
            type(module)
            if isinstance(module, _PostFC2RouterWeightingMixin)
            else QuantModuleRegistry.get(module_cls)
        )
        if (
            quant_cls is not None
            and issubclass(quant_cls, _PostFC2RouterWeightingMixin)
            and (
                not isinstance(module, _PostFC2RouterWeightingMixin)
                or module._modelopt_router_weight_after_fc2 != enabled
            )
        ):
            raise ValueError(
                "moe_router_weight_after_fc2 mismatch with the converted model. "
                "Build an unquantized model and run fresh PTQ to change router weighting."
            )


class _PostFC2RouterWeightingMixin:
    """Move router weighting outside the native Megatron expert forward."""

    config: Any
    _modelopt_router_weight_after_fc2 = False

    def _supports_post_fc2_router_weighting(self):
        return not (
            getattr(self.config, "moe_apply_probs_on_input", False)
            or getattr(self, "_with_fused_impl", False)
        )

    def _validate_post_fc2_router_weighting(self):
        if getattr(self.config, "moe_apply_probs_on_input", False):
            raise ValueError(
                "Post-FC2 router weighting is incompatible with moe_apply_probs_on_input."
            )
        if getattr(self, "_with_fused_impl", False):
            raise ValueError(
                "Post-FC2 router weighting requires the TE operation fuser to be disabled."
            )

    def forward(
        self, permuted_local_hidden_states, tokens_per_expert, permuted_probs, *args, **kwargs
    ):
        if not self._modelopt_router_weight_after_fc2:
            return super().forward(  # type: ignore[misc]  # Native expert supplies forward.
                permuted_local_hidden_states, tokens_per_expert, permuted_probs, *args, **kwargs
            )
        self._validate_post_fc2_router_weighting()
        if any(arg is not None for arg in args) or any(
            kwargs.get(key) is not None for key in ("output_buffer", "grad_input_buffer")
        ):
            raise ValueError("Post-FC2 router weighting does not support zero-copy expert buffers.")
        # Unit probabilities preserve native activation/padding/bias handling, but keep the
        # real probabilities out of FC2's quantizer and its calibration collectors.
        output, bias = super().forward(  # type: ignore[misc]  # Native expert supplies forward.
            permuted_local_hidden_states,
            tokens_per_expert,
            torch.ones_like(permuted_probs),
            *args,
            **kwargs,
        )
        if bias is not None:
            raise RuntimeError("Expected Megatron experts to add their FC2 bias before returning.")
        return (output * permuted_probs.reshape(-1, 1)).to(output.dtype), None
