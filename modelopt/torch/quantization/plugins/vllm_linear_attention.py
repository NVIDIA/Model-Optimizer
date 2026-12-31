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

"""Apply FP4 state rounding once, after vLLM produces each decode output."""

from functools import wraps

from packaging.version import Version

from ..nn import QuantModuleRegistry
from .custom import CUSTOM_MODEL_PLUGINS
from .linear_attention import _LinearAttentionQuantMixin

__all__ = ["bind_vllm_linear_attention"]


def _reset_single_token_prompts(layers, slots, prefill, lengths):
    """Clear only fresh prompts routed to the recurrent kernel before graph replay."""
    # With synchronous scheduling and no speculation the CPU sequence length
    # is exact. A one-token tail already has history and must retain it.
    if lengths is None or lengths.numel() < slots.numel():
        raise ValueError("K128 state QDQ requires CPU sequence lengths")
    rows = (prefill & (lengths[: slots.numel()] == 1)).nonzero(as_tuple=True)[0]
    if rows.numel():
        reset = slots.index_select(0, rows.to(slots.device, non_blocking=True)).long()
        for layer in layers:
            for cache in layer.kv_cache:
                # Invalid padded slots must never clear a live request via a negative index.
                # Slot zero is vLLM's reserved padding page.
                valid = (reset > 0) & (reset < cache.shape[0])
                cache.index_fill_(0, reset.masked_fill(~valid, 0), 0)


def _bind_decode_slots(builder, max_num_seqs, layers=()):
    """Keep a graph-stable view of the slots that actually finished a decode step.

    vLLM 0.30 sends one-token prompt chunks through the recurrent kernel. Only
    the common metadata retains their scheduler phase. Stage the QDQ slots once
    per batch, leaving the native kernel's cache indices intact.
    """
    builder._modelopt_state_layers = tuple(layers)
    if hasattr(builder, "_modelopt_decode_slots"):
        return
    slots = builder.non_spec_state_indices_tensor.new_empty(max_num_seqs)
    build = builder.build

    @wraps(build)
    def build_with_phase(common_prefix_len, common_attn_metadata, *args, **kwargs):
        metadata = build(common_prefix_len, common_attn_metadata, *args, **kwargs)
        count = metadata.num_decodes
        if count:
            prefill = common_attn_metadata.is_prefilling
            if prefill is None or prefill.numel() < count:
                raise ValueError(
                    "K128 state QDQ requires the scheduler's per-request prefill flags"
                )
            if count > slots.numel():
                raise ValueError("Decode batch exceeds the reserved FP4 metadata buffer")
            active = slots[:count]
            active.copy_(metadata.non_spec_state_indices_tensor[:count])
            # The scheduler supplies CPU flags in batch order. Slot zero is
            # reserved by vLLM and skipped by the K128 kernel.
            if prefill[:count].any():
                if builder._modelopt_state_layers:
                    _reset_single_token_prompts(
                        builder._modelopt_state_layers,
                        active,
                        prefill[:count],
                        common_attn_metadata.seq_lens_cpu_upper_bound,
                    )
                active.masked_fill_(prefill[:count].to(active.device, non_blocking=True), 0)
            metadata._modelopt_decode_slots = active
        return metadata

    builder._modelopt_decode_slots = slots
    builder.build = build_with_phase


def _reject_recomputed_outputs(model_runner):
    """Stop when a preempted request would get back a full-precision state.

    vLLM recomputes the prompt and the tokens generated so far as one prefill, which is
    never rounded. The error collected in the FP4 state would silently disappear.
    """
    if hasattr(model_runner, "_modelopt_execute_model"):
        return
    execute = model_runner._modelopt_execute_model = model_runner.execute_model

    @wraps(execute)
    def execute_model(scheduler_output, *args, **kwargs):
        cached = scheduler_output.scheduled_cached_reqs
        recomputed = [
            req_id
            for req_id, outputs in zip(cached.req_ids, cached.num_output_tokens, strict=True)
            if outputs and req_id in cached.resumed_req_ids
        ]
        # Model runner V2 receives a resumed request as a new one with a longer prefill.
        recomputed += [
            request.req_id
            for request in scheduler_output.scheduled_new_reqs
            if len(request.prefill_token_ids or ()) > request.prompt_len
        ]
        if recomputed:
            raise RuntimeError(
                "FP4 state simulation cannot continue a preempted request: vLLM would recompute "
                f"its generated tokens with full-precision states ({', '.join(recomputed)}). "
                "Raise --gpu-memory-utilization or lower --max-num-seqs so that no request is "
                "preempted, then run the evaluation again."
            )
        return execute(scheduler_output, *args, **kwargs)

    model_runner.execute_model = execute_model


def bind_vllm_linear_attention(model, model_runner):
    """Validate state-only adapters before calibration or generation."""
    layers = [m for m in model.modules() if isinstance(m, _QuantVllmLinearAttention)]
    for layer in layers:
        layer.validate_linear_attention()
    enabled = {layer.prefix: layer for layer in layers if layer.linear_attention_is_enabled}
    if not enabled:
        return
    _validate_runtime(model_runner)
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder

    bound = set()
    for groups in model_runner.attn_groups:
        for group in groups:
            names = enabled.keys() & set(group.layer_names)
            if not names:
                continue
            for builder in group.metadata_builders:
                if not isinstance(builder, GDNAttentionMetadataBuilder):
                    raise ValueError("FP4 states require a GDN metadata builder")
                _bind_decode_slots(
                    builder,
                    model_runner.vllm_config.scheduler_config.max_num_seqs,
                    [enabled[name] for name in sorted(names)],
                )
                bound.update(names)
    if bound != enabled.keys():
        raise ValueError("Missing vLLM metadata builders for active FP4 layers")
    _reject_recomputed_outputs(model_runner)


def _validate_runtime(runner):
    import vllm
    from vllm.config import CUDAGraphMode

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
    if config.model_config.enforce_eager or config.compilation_config.cudagraph_mode not in (
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ):
        raise ValueError("FP4 state simulation requires full decode CUDA graphs")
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


def _metadata():
    from vllm.forward_context import get_forward_context

    return get_forward_context().attn_metadata


class _QuantVllmLinearAttention(_LinearAttentionQuantMixin):
    linear_attention_quantizer_names = ("gdn_state_quantizer", "gdn_w_quantizer")

    def _setup(self):
        from .vllm import create_parallel_state

        super()._setup()
        self.parallel_state = create_parallel_state()

    def validate_linear_attention(self):
        super().validate_linear_attention()
        if not self.linear_attention_is_enabled:
            return
        if not self._linear_attn_state._if_quant:
            raise ValueError("The selected FP4 state quantizer must be active")
        if self.get_state_shape()[-1][-1] != 128:
            raise ValueError("FP4 state simulation requires 128 keys")

    def _round_after_decode(self):
        if not self._linear_attn_state.is_enabled or not self._linear_attn_state._if_quant:
            return
        metadata = _metadata()
        metadata = metadata.get(self.prefix) if isinstance(metadata, dict) else metadata
        if metadata is None or metadata.num_decodes == 0:
            return
        if metadata.spec_sequence_masks is not None:
            raise ValueError("FP4 state simulation does not support speculative decode")
        if not hasattr(metadata, "_modelopt_decode_slots"):
            raise RuntimeError("Bind FP4 state QDQ to the vLLM runner before graph capture")
        from ...kernels.quantization.linear_attention.state_fp4 import state_fp4_cache_qdq_

        state_fp4_cache_qdq_(
            self.kv_cache[1], metadata._modelopt_decode_slots, self.linear_attention_config.rounding
        )

    def _forward_core(self, *args, **kwargs):
        # The fused norm path delegates here too. Hooking both would round twice.
        output = super()._forward_core(*args, **kwargs)
        self._round_after_decode()
        return output


class _QuantVllmKimiLinear(_QuantVllmLinearAttention):
    linear_attention_quantizer_names = ("kda_state_quantizer",)

    def validate_linear_attention(self):
        super().validate_linear_attention()
        if self._linear_attn_state.is_enabled and self.gate_lower_bound is not None:
            raise ValueError("FP4 states require Kimi-Linear with unbounded gates")

    def _forward(self, *args, **kwargs):
        output = super()._forward(*args, **kwargs)
        self._round_after_decode()
        return output


def _register_vllm_linear_attention(model):
    adapters = {
        (
            "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
            "QwenGatedDeltaNetAttention",
        ): _QuantVllmLinearAttention,
        (
            "vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn",
            "KimiGatedDeltaNetAttention",
        ): _QuantVllmKimiLinear,
    }
    for module in model.modules():
        cls = type(module)
        adapter = adapters.get((cls.__module__, cls.__name__))
        if adapter is not None and cls not in QuantModuleRegistry:
            QuantModuleRegistry.register({cls: f"vllm_{cls.__name__}"})(adapter)


CUSTOM_MODEL_PLUGINS.add(_register_vllm_linear_attention)
