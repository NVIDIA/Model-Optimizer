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

"""Recurrent-state QDQ at native vLLM prefill and decode call boundaries."""

import torch
import vllm
from packaging.version import Version
from vllm.forward_context import get_forward_context

from ..linear_attention.utils import _state_qdq, state_quantizer_config
from ..nn import QuantModuleRegistry
from .custom import CUSTOM_MODEL_PLUGINS
from .linear_attention import _LinearAttentionQuantMixin
from .vllm import create_parallel_state

__all__ = ["bind_vllm_linear_attention"]


def _state_indices_to_quantize(metadata):
    """Return active cache slots whose recurrent state will be read by this call."""
    count = metadata.num_decodes + metadata.num_prefills
    indices = metadata.non_spec_state_indices_tensor[:count].long()
    if metadata.has_initial_state is not None:
        # Fresh prefill starts from zero in vLLM; do not touch its recycled cache slot.
        indices = indices[metadata.has_initial_state[:count]]
    return indices


def bind_vllm_linear_attention(model, model_runner):
    """Validate state-only adapters before calibration or generation."""
    layers = [m for m in model.modules() if isinstance(m, _QuantVllmLinearAttention)]
    for layer in layers:
        layer.validate_linear_attention()
    if any(layer.linear_attention_is_enabled for layer in layers):
        enabled = [layer for layer in layers if layer.linear_attention_is_enabled]
        norm_flags = [
            layer.linear_attention_config.experimental_state_format == "e2m1_k128_fp32_rne_norm"
            for layer in enabled
        ]
        if any(norm_flags) and not all(norm_flags):
            raise ValueError("Do not mix norm-preserving and plain state policies in one runtime")
        _validate_runtime(model_runner, norm_state=all(norm_flags))
    return layers


def _validate_runtime(runner, *, norm_state=False):
    version = Version(vllm.__version__)
    if version.release[:2] != (0, 30):
        raise NotImplementedError("Linear-attention fakequant currently requires vLLM 0.30.x")
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator

    shape = MambaStateShapeCalculator.gated_delta_net_state_shape(1, 2, 2, 32, 64, 4)[-1]
    if shape[-2:] != (64, 32):
        raise NotImplementedError(
            "Linear-attention fakequant requires the value-first vLLM state ABI"
        )
    config = runner.vllm_config
    if norm_state:
        from vllm.config import CUDAGraphMode

        if config.model_config.enforce_eager or config.compilation_config.cudagraph_mode not in (
            CUDAGraphMode.FULL_DECODE_ONLY,
            CUDAGraphMode.FULL_AND_PIECEWISE,
        ):
            raise ValueError("Norm-preserving state QDQ requires full decode CUDA graphs")
    elif not config.model_config.enforce_eager:
        raise ValueError("Plain state fakequant requires --enforce-eager")
    if config.scheduler_config.async_scheduling:
        raise ValueError("State fakequant requires --no-async-scheduling")
    if config.speculative_config is not None or config.cache_config.enable_prefix_caching:
        raise ValueError("Disable speculative decoding and prefix caching for state fakequant")
    if config.cache_config.mamba_cache_mode != "none":
        raise ValueError("State fakequant requires mamba_cache_mode='none'")
    if config.kv_transfer_config is not None or config.ec_transfer_config is not None:
        raise ValueError("State fakequant does not support state transfer")
    parallel = config.parallel_config
    if any(
        getattr(parallel, name, 1) != 1
        for name in (
            "pipeline_parallel_size",
            "data_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
        )
    ):
        raise ValueError("State fakequant supports TP with PP=1, DP=1, and CP=1")


class _QuantVllmLinearAttention(_LinearAttentionQuantMixin):
    linear_attention_quantizer_names = ("gdn_state_quantizer", "gdn_w_quantizer")
    _supported_precisions = frozenset({"vllm"})

    def _setup(self):
        super()._setup()
        self.parallel_state = create_parallel_state()

    def validate_linear_attention(self):
        if (
            any(
                getattr(self, name).is_enabled for name in self.linear_attention_quantizer_names[1:]
            )
            or self.linear_attention_config.precision not in self._supported_precisions
        ):
            raise ValueError(
                "vLLM state fakequant supports only plain state QDQ with precision in "
                f"{sorted(self._supported_precisions)}; W, read-state, ReplaySSM, and other "
                "multi-precision policies are unsupported"
            )
        if self._norm_state and not hasattr(self, "gdn_state_quantizer"):
            raise ValueError("Norm-preserving K128 state policy currently supports GDN only")
        # vLLM owns execution and phase boundaries; validate only the state-QDQ policy.
        if self._linear_attn_state.is_enabled:
            state_quantizer_config(
                self._linear_attn_state, state_codec=self.linear_attention_config.state_codec
            )

    def warn_linear_attention_profile(self):
        """Native vLLM selects the kernels; training profiles do not override them."""

    def _quantize_cache(self, metadata):
        if metadata.spec_sequence_masks is not None:
            raise ValueError("Speculative metadata is unsupported for state fakequant")
        indices = _state_indices_to_quantize(metadata)
        if indices.numel() == 0:
            return
        state = self.kv_cache[1]
        if state.dtype != torch.float32:
            raise ValueError("State fakequant requires an FP32 recurrent cache")
        # vLLM stores [slot, head, V, K]; ModelOpt groups along the value dimension.
        selected = state.index_select(0, indices).transpose(-1, -2).contiguous()
        rounded = _state_qdq(
            selected, self._linear_attn_state, block_v=self.linear_attention_config.state_block_v
        )
        state.index_copy_(0, indices, rounded.transpose(-1, -2))

    @property
    def _norm_state(self):
        return self.linear_attention_config.experimental_state_format == "e2m1_k128_fp32_rne_norm"

    def _round_after_decode(self):
        if not self._norm_state or not self._linear_attn_state.is_enabled:
            return
        metadata = get_forward_context().attn_metadata
        metadata = metadata.get(self.prefix) if isinstance(metadata, dict) else metadata
        if metadata is None or metadata.num_decodes == 0:
            return
        if metadata.spec_sequence_masks is not None:
            raise ValueError("Norm-preserving QDQ does not support speculative decode")
        # Optional Triton dependency: the containing native custom op owns graph capture.
        from ...kernels.quantization.linear_attention.reference_k128 import norm_k128_cache_qdq_

        norm_k128_cache_qdq_(
            self.kv_cache[1], metadata.non_spec_state_indices_tensor[: metadata.num_decodes]
        )

    def _forward_core(self, *args, **kwargs):
        output = super()._forward_core(*args, **kwargs)
        self._round_after_decode()
        return output

    def _forward_core_fused_norm_packed(self, *args, **kwargs):
        output = super()._forward_core_fused_norm_packed(*args, **kwargs)
        self._round_after_decode()
        return output

    def forward(self, *args, **kwargs):
        if self._linear_attn_state.is_enabled and not self._norm_state:
            metadata = get_forward_context().attn_metadata
            if metadata is not None and (layer_metadata := metadata.get(self.prefix)) is not None:
                self._quantize_cache(layer_metadata)
        return super().forward(*args, **kwargs)


class _QuantVllmKDA(_QuantVllmLinearAttention):
    linear_attention_quantizer_names = ("kda_state_quantizer",)
    _supported_precisions = frozenset({"vllm", "vllm_kimi_k3"})


def _register_vllm_linear_attention(model):
    adapters = {
        ("vllm.models.kimi_k3.nvidia.kda", "KimiK3DeltaAttention"): _QuantVllmKDA,
        (
            "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
            "QwenGatedDeltaNetAttention",
        ): _QuantVllmLinearAttention,
        (
            "vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn",
            "KimiGatedDeltaNetAttention",
        ): _QuantVllmKDA,
    }
    for module in model.modules():
        cls = type(module)
        adapter = adapters.get((cls.__module__, cls.__name__))
        if adapter is not None and cls not in QuantModuleRegistry:
            QuantModuleRegistry.register({cls: f"vllm_{cls.__name__}"})(adapter)


CUSTOM_MODEL_PLUGINS.add(_register_vllm_linear_attention)
