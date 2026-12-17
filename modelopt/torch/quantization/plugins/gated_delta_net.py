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

"""Fake quantization of the GatedDeltaNet (GDN) recurrent state.

The chunked gated-delta-rule kernel keeps each head's ``[K, V]`` recurrent state in fp32 inside
one Triton launch and carries it from chunk to chunk. To emulate a deployment that stores that
state in FP8, ModelOpt runs an adapted copy of the kernel
(:mod:`modelopt.torch.kernels.quantization.linear_attention`) that fake-quantizes the state to
E4M3 at the end of every chunk, with a scale computed inside the kernel from the state itself.
The backward pass recomputes the same quantized states and passes the state gradient straight
through the quantization, so QAT and QAD train against the quantized recurrence. A second
quantizer covers ``w``, the WY-transformed keys that multiply the state; ``w`` is a regular tensor,
so it is fake-quantized by the ``TensorQuantizer`` itself before the kernel reads it.
"""

from collections.abc import Callable
from functools import partial
from typing import Any

import torch

from ..linear_attention.gdn import gdn_state_qat
from ..linear_attention.utils import validate_gdn_quantizer
from .linear_attention import _LinearAttentionQuantMixin

__all__ = ["GatedDeltaNetStateQuantMixin"]

GatedDeltaRuleFn = Callable[..., tuple[torch.Tensor, torch.Tensor | None]]


def _fla_chunk_gated_delta_rule() -> GatedDeltaRuleFn:
    # FLA is an optional, heavy dependency needed only when quantization is enabled.
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule


def _state_qdq_chunk_gated_delta_rule() -> GatedDeltaRuleFn:
    # Imported on first use: flash-linear-attention is a heavy optional dependency that only the
    # enabled quantizer needs, and importing it warns on machines without a GPU.
    try:
        from modelopt.torch.kernels.quantization.linear_attention.fla_chunk_gated_delta_rule import (
            chunk_gated_delta_rule,
        )
    except ImportError as e:
        raise RuntimeError(
            "GDN fake quantization needs Triton and fla-core 0.5.x or 0.6.x on a CUDA "
            f"device; importing the state-quantizing kernel failed with {e!r}."
        ) from e
    return chunk_gated_delta_rule


class GatedDeltaNetStateQuantMixin(_LinearAttentionQuantMixin):
    """Adds ``gdn_state_quantizer`` and ``gdn_w_quantizer`` to a GatedDeltaNet module.

    Subclasses route the module's chunked gated-delta-rule call through
    :meth:`_state_quantized_chunk_gated_delta_rule`. Both quantizers start disabled; enable them
    with ``quant_cfg`` entries on ``*gdn_state_quantizer`` / ``*gdn_w_quantizer`` such as the
    ``configs/ptq/units/gdn_state_fp8_dynamic`` and ``gdn_w_fp8_dynamic`` recipe units. The state
    quantizer carries the fused QDQ configuration. A serving policy selects per-token
    K128 FP4 rounding. Existing FLA recipes keep their E4M3 behavior.
    """

    linear_attention_quantizer_names = ("gdn_state_quantizer", "gdn_w_quantizer")

    def validate_linear_attention(self) -> None:
        """Reject numerical settings that the fused training path cannot implement."""
        if self.linear_attention_config.rounding:
            return super().validate_linear_attention()
        for name in self.linear_attention_quantizer_names:
            quantizer = getattr(self, name)
            if quantizer.is_enabled:
                validate_gdn_quantizer(quantizer, name=name)
        # The state handle configures fused QDQ; W's grouping is executed by TensorQuantizer.
        if self.gdn_state_quantizer.is_enabled and self.gdn_state_quantizer.axis != (0, 1):
            raise ValueError(
                "gdn_state_quantizer supports only axis=(0, 1) with 64-column value tiling"
            )

    def _state_quantized_chunk_gated_delta_rule(
        self, gated_delta_rule: GatedDeltaRuleFn, *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Call ``gated_delta_rule`` or, if a quantizer is on, the vendored quantizing copy."""
        self.validate_linear_attention()
        quantize_state = self.gdn_state_quantizer.is_enabled and self.gdn_state_quantizer._if_quant
        quantize_w = self.gdn_w_quantizer.is_enabled
        if not self.linear_attention_is_enabled or (
            not self.linear_attention_config.rounding and not (quantize_state or quantize_w)
        ):
            return gated_delta_rule(*args, **kwargs)
        while isinstance(gated_delta_rule, partial):
            args = (*gated_delta_rule.args, *args)
            kwargs = {**gated_delta_rule.keywords, **kwargs}
            gated_delta_rule = gated_delta_rule.func
        if gated_delta_rule is not _fla_chunk_gated_delta_rule():
            raise NotImplementedError(
                "GatedDeltaNet quantization supports only FLA's chunk_gated_delta_rule "
                f"callable or a functools.partial of it; got {gated_delta_rule!r}."
            )
        chunk_size = kwargs.pop("chunk_size", 64)
        if chunk_size != 64:
            raise ValueError("GDN fake quantization supports only chunk_size=64")
        if self.linear_attention_config.rounding and self._linear_attention_cu_seqlens is not None:
            kwargs["cu_seqlens_cpu"] = self._linear_attention_cu_seqlens
        if self.linear_attention_config.rounding:
            return gdn_state_qat(
                *args,
                policy=self.linear_attention_config,
                state_quantizer=self.gdn_state_quantizer,
                chunk_size=chunk_size,
                prefill_lengths=self._linear_attention_prefill_lengths,
                sequence_lengths=self._linear_attention_sequence_lengths,
                **kwargs,
            )
        return _state_qdq_chunk_gated_delta_rule()(
            *args,
            chunk_size=chunk_size,
            state_qdq=int(quantize_state),
            state_qdq_block_v=64,
            w_quantizer=self.gdn_w_quantizer if quantize_w else None,
            **kwargs,
        )
