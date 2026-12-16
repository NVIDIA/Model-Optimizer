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

"""ModelOpt sparse attention backend for vLLM.

Installs backend-matched vLLM attention implementations that use the ModelOpt
Triton kernel with paged KV cache support. Integration approach:

- No module replacement — the Attention module stays intact with all its state
- Only ``impl`` is swapped to the matching FlashAttention or FlashInfer adapter
- KV cache update follows the selected backend's native version-specific contract
- ``forward()`` calls ModelOpt Triton only when a validated transform is active

Vllm-free config helpers (``match_sparse_config`` / ``load_from_checkpoint_metadata``)
live in ``plugins/sparse_attn_config.py`` and are unit-testable without vLLM.
"""

import functools
import inspect
import math
import warnings
from dataclasses import dataclass

import torch
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
)

from modelopt.torch.kernels.common.attention.decode_attention import (
    attention_decode as triton_decode_attention,
)
from modelopt.torch.kernels.common.attention.triton_fa import attention as triton_attention
from modelopt.torch.kernels.quantization.attention.bmm2_qdq import fake_quant_v_onwrite
from modelopt.torch.kernels.sparsity.attention.calibrate import (
    _validate_threshold_trials,
    attention_calibrate,
)

from .sparse_attn_calibration import merge_phase_counts, split_records_by_phase

__all__ = [
    "ModelOptSparseAttentionBackend",
    "ModelOptSparseAttentionImpl",
    "collect_calibration_counts",
    "disable_calibration",
    "enable_calibration",
    "iter_sparse_impls",
]


@functools.cache
def _flash_attention_kv_cache_layout() -> str:
    """Return the installed vLLM backend's K/V packing contract."""
    get_cache_shape = getattr(FlashAttentionBackend, "get_kv_cache_shape", None)
    if get_cache_shape is None:
        # vLLM >= 0.29 no longer exposes this helper; validate the live cache below.
        return "packed"
    cache_shape = get_cache_shape(3, 16, 1, 16)
    if cache_shape == (2, 3, 16, 1, 16):
        return "kv-first"
    if cache_shape == (3, 2, 16, 1, 16):
        return "blocks-first"
    if cache_shape == (3, 1, 16, 32):
        return "packed"
    raise RuntimeError(f"Unsupported vLLM FlashAttention KV cache shape {cache_shape}")


def _flash_attention_kv_cache_views(kv_cache: torch.Tensor, head_size: int):
    """Return logical K/V cache views for the installed FlashAttention layout."""
    cache_layout = _flash_attention_kv_cache_layout()
    if cache_layout == "kv-first":
        return kv_cache.unbind(0)
    if cache_layout == "blocks-first":
        return kv_cache.unbind(1)
    if kv_cache.ndim != 4 or kv_cache.shape[-1] != 2 * head_size:
        raise RuntimeError(
            f"Unsupported packed vLLM FlashAttention KV cache shape {tuple(kv_cache.shape)}"
        )
    return kv_cache.transpose(1, 2).split(head_size, dim=-1)


def _target_sparse_ratio_for_phase(target_sparse_ratio, phase: str) -> float:
    """Return target sparsity for a phase, defaulting old checkpoint metadata."""
    if isinstance(target_sparse_ratio, float | int):
        return float(target_sparse_ratio)
    if isinstance(target_sparse_ratio, dict):
        return float(target_sparse_ratio.get(phase, 0.5))
    return 0.5


def _resolve_skip_softmax_calibration(
    sparse_kw: dict,
    *,
    is_prefill: bool,
    max_seq_len: int,
) -> None:
    """Convert exported calibration params into the scalar threshold kernel API."""
    threshold_scale_factor = sparse_kw.pop("threshold_scale_factor", None)
    sparse_target_ratio = sparse_kw.pop("target_sparse_ratio", None)
    if threshold_scale_factor is None:
        return

    phase = "prefill" if is_prefill else "decode"
    params = threshold_scale_factor.get(phase) if isinstance(threshold_scale_factor, dict) else None
    if not isinstance(params, dict):
        return

    try:
        a = float(params["a"])
        b = float(params["b"])
        seq_len = int(max_seq_len)
    except (KeyError, TypeError, ValueError):
        return
    if a <= 0.0 or seq_len <= 0:
        return

    target = _target_sparse_ratio_for_phase(sparse_target_ratio, phase)
    scale_factor = a * math.exp(b * target)
    # The current Triton kernel accepts one scalar threshold per launch. Use
    # the max KV length in the scheduled batch; shorter sequences are denser.
    threshold = scale_factor / seq_len
    if threshold >= 1.0:
        warnings.warn(
            "Disabling calibrated skip-softmax for this vLLM launch because "
            f"the derived threshold is outside the valid lambda range: "
            f"phase={phase}, seq_len={seq_len}, scale_factor={scale_factor:.6g}, "
            f"target_sparse_ratio={target:.6g}, threshold={threshold:.6g}.",
            stacklevel=2,
        )
        return
    sparse_kw["skip_softmax_threshold"] = threshold


def _build_sparse_kw(layer_cfg: dict) -> dict:
    """Convert one checkpoint layer config into kernel kwargs."""
    sparse_kw = {}
    sparsity_n = layer_cfg.get("sparsity_n", 0)
    if sparsity_n > 0:
        sparse_kw["sparsity_n"] = sparsity_n
        sparse_kw["sparsity_m"] = layer_cfg.get("sparsity_m", 4)
        sparse_kw["dense_sink_tokens"] = layer_cfg.get("dense_sink_tokens", 0)
        sparse_kw["dense_recent_tokens"] = layer_cfg.get("dense_recent_tokens", 64)

    threshold = layer_cfg.get("skip_softmax_threshold")
    if threshold is not None:
        sparse_kw["skip_softmax_threshold"] = threshold
    threshold_scale_factor = layer_cfg.get("threshold_scale_factor")
    if threshold_scale_factor is not None:
        sparse_kw["threshold_scale_factor"] = threshold_scale_factor
        sparse_kw["target_sparse_ratio"] = layer_cfg.get("target_sparse_ratio")

    return sparse_kw


def _bmm_qdq_from_layer(layer, attr: str, default_amax: float | None):
    """Map an enabled BMM2 quantizer to the kernel's QDQ mode and scalar amax."""
    quantizer = getattr(layer, attr, None)
    if quantizer is None or not getattr(quantizer, "is_enabled", False):
        return None, default_amax
    if getattr(quantizer, "rounding", "nearest") != "nearest":
        raise NotImplementedError("Fused attention does not support stochastic rounding")
    if (
        getattr(quantizer, "is_nvfp4_dynamic", False)
        and (quantizer.block_sizes or {}).get(-1) == 16
    ):
        mode = "nvfp4"
        if getattr(quantizer, "is_nvfp4_fp8_upcast", False):
            # The kernel's NVFP4 V QDQ blocks along keys, as NVFP4 P @ V would; an fp8_upcast KV
            # cache blocks each token along head_dim, as the V quantizer does at module level.
            if attr != "v_bmm_quantizer" or getattr(layer, "_value_quant_in_kernel", False):
                raise NotImplementedError(f"{attr} with fp8_upcast is not supported in the kernel")
            return None, default_amax
    elif getattr(quantizer, "num_bits", None) == (4, 3) and not getattr(
        quantizer, "block_sizes", None
    ):
        # Per-tensor FP8 E4M3 (static scale amax/448)
        mode = "fp8"
    else:
        raise NotImplementedError(
            f"{attr} is enabled with an unsupported format; only dynamic block-16 NVFP4 "
            "or per-tensor FP8 E4M3 is supported"
        )
    amax = getattr(quantizer, "_amax", None)
    if amax is None:
        return mode, default_amax
    if getattr(amax, "numel", lambda: 1)() != 1:
        raise NotImplementedError(f"{attr} requires a scalar amax, got shape {tuple(amax.shape)}")
    return mode, float(amax)


def _p_qdq_from_layer(layer) -> tuple[str | None, float]:
    return _bmm_qdq_from_layer(layer, "p_bmm_quantizer", 1.0)


def _v_qdq_from_layer(layer) -> tuple[str | None, float | None]:
    return _bmm_qdq_from_layer(layer, "v_bmm_quantizer", None)


def _quant_kw_from_impl(impl, layer):
    """Resolve the compact P/V QDQ contract once for one attention launch."""
    quant_kw = getattr(impl, "quant_kw", None)
    if quant_kw is None:
        p_qdq, p_qdq_amax = _p_qdq_from_layer(layer)
        v_qdq, v_qdq_amax = _v_qdq_from_layer(layer)
    else:
        p_qdq, p_qdq_amax = quant_kw["p_qdq"], quant_kw["p_qdq_amax"]
        v_qdq, v_qdq_amax = quant_kw["v_qdq"], quant_kw["v_qdq_amax"]
    return p_qdq, p_qdq_amax, v_qdq, v_qdq_amax


def _any_quant_active(layer, p_qdq, v_qdq) -> bool:
    """Return whether native fallback would omit any Q/K/P/V transform."""
    k_quantizer = getattr(layer, "k_bmm_quantizer", None)
    return bool(
        p_qdq
        or v_qdq
        or getattr(layer, "_query_quant_in_kernel", False)
        or getattr(k_quantizer, "is_enabled", False)
    )


def _should_run_modelopt_kernel(sparse_kw, quant_active: bool) -> bool:
    """Return whether a launch has effective work for the ModelOpt kernel."""
    return bool(sparse_kw or quant_active)


@dataclass(frozen=True, slots=True)
class _ResolvedForward:
    p_qdq: str | None
    p_qdq_amax: float
    v_qdq: str | None
    v_qdq_amax: float | None
    quant_active: bool


def _resolve_forward(
    impl,
    layer,
    attn_metadata,
    output_scale,
    output_block_scale,
    *,
    require_flashinfer_metadata: bool = False,
) -> _ResolvedForward | None:
    """Resolve shared transform state or request the backend's native path."""
    p_qdq, p_qdq_amax, v_qdq, v_qdq_amax = _quant_kw_from_impl(impl, layer)
    quant_active = _any_quant_active(layer, p_qdq, v_qdq)
    transform_active = _should_run_modelopt_kernel(getattr(impl, "sparse_kw", None), quant_active)

    if getattr(attn_metadata, "use_cascade", False):
        # Cascade is unimplemented by the ModelOpt kernel. Quantization must not be
        # silently dropped (it would change numerics), so reject it; a sparse-only
        # transform is numerically safe to delegate to the native dense path.
        if transform_active and quant_active:
            raise NotImplementedError(
                "vLLM cascade attention is incompatible with active ModelOpt attention quantization"
            )
        return None

    if require_flashinfer_metadata:
        missing = [name for name in _FLASHINFER_METADATA_FIELDS if not hasattr(attn_metadata, name)]
        if missing:
            if transform_active:
                raise NotImplementedError(
                    "FlashInfer metadata is missing the ModelOpt attention transform "
                    f"fields: {', '.join(missing)}"
                )
            return None

    if transform_active and (output_scale is not None or output_block_scale is not None):
        raise NotImplementedError("Fused attention output quantization is unsupported")

    return _ResolvedForward(
        p_qdq=p_qdq,
        p_qdq_amax=p_qdq_amax,
        v_qdq=v_qdq,
        v_qdq_amax=v_qdq_amax,
        quant_active=quant_active,
    )


def _record_sparse_validation(impl, phase: str, output, max_seq_len: int) -> None:
    """Collect serving counters only while the calibration worker validates."""
    stats = getattr(impl, "_sparse_validation_stats", None)
    if stats is None:
        return
    record = stats.setdefault(
        phase,
        {
            "total": 0,
            "skipped": 0,
            "launches": 0,
            "unmeasured_launches": 0,
            "min_seq_len": max_seq_len,
        },
    )
    record["launches"] += 1
    record["min_seq_len"] = min(record["min_seq_len"], max_seq_len)
    total = getattr(output, "_sparsity_total", None)
    skipped = getattr(output, "_sparsity_skipped", None)
    if total is None or skipped is None or total <= 0 or not 0 <= skipped <= total:
        record["unmeasured_launches"] += 1
    else:
        record["total"] += int(total)
        record["skipped"] += int(skipped)


def _calibration_active(impl) -> bool:
    """Return whether skip-softmax calibration mode is enabled on an impl."""
    return bool(getattr(impl, "_calibrate", False)) and bool(
        getattr(impl, "_calib_threshold_trials", None)
    )


def _forward_calibrate(
    impl,
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    num_actual_tokens: int,
    output: torch.Tensor,
) -> torch.Tensor:
    """Measure per-request tile-skip stats via the paged Triton calibration kernel.

    Each scheduled request is calibrated independently (batch=1) so its KV
    length is the per-sample length the exponential fit needs, and so the
    kernel keeps the uniform-length contract it was validated against. The
    kernel computes full attention, so ``output`` is written densely — no
    sparsification is applied to generation (the dense Triton kernel's
    numerics may differ slightly from the native backend's).

    Phase and causality are decided per request: ``q_len > 1`` is (chunked)
    prefill (causal — the kernel offsets the query into the KV span). A
    ``q_len == 1`` row is a decode step (full-cache, non-causal) only when
    its KV span exceeds the request's prompt (at least one generated token);
    a 1-token row still inside the prompt is the final chunk of a chunked
    prefill and is recorded as prefill. Prompt lengths come from the runner's
    input batch (the installer attaches the runner as ``_calib_model_runner``;
    the input batch is resolved per forward because vLLM can rebuild it after
    install, same request order as the metadata rows); without it,
    ``q_len == 1`` falls back to decode. A mixed prefill/decode batch
    therefore contributes correctly to both phase fits.

    Records raw per-threshold tile counts (not ratios) on
    ``impl._calib_records`` so tensor-parallel workers can be aggregated by
    summing counts before the fit.
    """
    if key_cache.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError(
            f"skip-softmax calibration requires an fp16/bf16 KV cache, got {key_cache.dtype}"
        )
    if key_cache.ndim != 4 or key_cache.shape[2] != impl.num_kv_heads:
        raise NotImplementedError(
            "skip-softmax calibration requires a logical KV-cache view shaped "
            f"[blocks, page, heads, dim], got {tuple(key_cache.shape)} with "
            f"num_kv_heads={impl.num_kv_heads}"
        )
    page_size = key_cache.shape[1]
    trials = impl._calib_threshold_trials
    batch = seq_lens.shape[0]
    # Hoist per-request tensors out of the loop: kernel args are sliced views
    # of these, so the loop performs no allocations or casts.
    b_seq_len_i32 = (cu_seqlens_q[1 : batch + 1] - cu_seqlens_q[:batch]).to(torch.int32)
    seq_lens_i32 = seq_lens[:batch].to(torch.int32)
    b_start_loc_zero = torch.zeros(1, device=query.device, dtype=torch.int32)
    # Copy scheduling metadata once per launch. The calibration wrapper and
    # counter collection still synchronize once per measured request.
    cu_seqlens_q_cpu = cu_seqlens_q[: batch + 1].cpu()
    seq_lens_cpu = seq_lens[:batch].cpu()
    # Per-request prompt lengths (same request order as the metadata rows)
    # distinguish decode steps from 1-token final chunks of a chunked
    # prefill. Resolved from the runner per forward: vLLM can replace
    # input_batch after install (KV-cache init for hybrid models).
    input_batch = getattr(getattr(impl, "_calib_model_runner", None), "input_batch", None)

    q = query[:num_actual_tokens].contiguous()
    # Dummy K/V: in paged mode KV is read from the cache via block_table.
    # Only shape[1] (num_kv_heads) is consulted, to compute the GQA ratio.
    k_dummy = torch.empty(0, impl.num_kv_heads, impl.head_size, device=q.device, dtype=q.dtype)

    for i in range(batch):
        q_start = int(cu_seqlens_q_cpu[i])
        q_len = int(cu_seqlens_q_cpu[i + 1]) - q_start
        if q_len <= 0:
            continue
        seq_k = int(seq_lens_cpu[i])
        if q_len > 1:
            phase = "prefill"
        elif input_batch is not None and seq_k <= int(input_batch.num_prompt_tokens[i]):
            # 1-token final chunk of a chunked prefill: still inside the prompt.
            phase = "prefill"
        else:
            phase = "decode"

        oi, counters = attention_calibrate(
            q[q_start : q_start + q_len],
            k_dummy,
            k_dummy,
            b_start_loc=b_start_loc_zero,
            b_seq_len=b_seq_len_i32[i : i + 1],
            max_input_len=q_len,
            is_causal=q_len > 1,
            softmax_scale=impl.scale,
            b_seq_len_k=seq_lens_i32[i : i + 1],
            max_input_len_k=seq_k,
            threshold_trials=trials,
            k_cache=key_cache,
            v_cache=value_cache,
            block_table=block_table[i : i + 1],
            page_size=page_size,
        )
        output[q_start : q_start + q_len] = oi

        # One host transfer for both counter columns (counters is GPU-resident).
        counters_cpu = counters.cpu()
        impl._calib_records.append(
            {
                "phase": phase,
                "sample_length": seq_k,
                "total_tiles": counters_cpu[:, 0].tolist(),
                "skipped_tiles": counters_cpu[:, 1].tolist(),
            }
        )

    return output


# Resolution guards raw configured transforms; dispatch rechecks effective
# sparse work after calibration and decode-only pruning.
def _forward_modelopt(
    impl,
    *,
    layer,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    num_actual_tokens: int,
    max_query_len: int,
    max_seq_len: int,
    is_causal: bool,
    output: torch.Tensor,
    p_qdq: str | None,
    p_qdq_amax: float,
    v_qdq: str | None,
    v_qdq_amax: float | None,
    quant_active: bool,
    dense_fallback,
    prepare_modelopt=None,
) -> torch.Tensor:
    """Run the compact ModelOpt path over a backend-normalized paged cache."""
    batch = seq_lens.shape[0]
    b_start_loc = cu_seqlens_q[:batch]
    b_seq_len = cu_seqlens_q[1 : batch + 1] - cu_seqlens_q[:batch]
    is_decode_only = max_query_len <= 1
    page_size = key_cache.shape[1]

    sparse_kw = dict(getattr(impl, "sparse_kw", {}))
    _resolve_skip_softmax_calibration(
        sparse_kw,
        is_prefill=not is_decode_only,
        max_seq_len=max_seq_len,
    )
    if is_decode_only:
        # N:M sparse softmax is prefill-only.
        for name in ("sparsity_n", "sparsity_m", "dense_sink_tokens", "dense_recent_tokens"):
            sparse_kw.pop(name, None)
    if not _should_run_modelopt_kernel(sparse_kw, quant_active):
        # Dynamic calibration can disable sparse work for a launch. Preserve the
        # backend's native dense path when no ModelOpt transform remains active.
        _record_sparse_validation(
            impl, "decode" if is_decode_only else "prefill", None, max_seq_len
        )
        return dense_fallback()
    if prepare_modelopt is not None:
        prepare_modelopt()

    v_cache_quantized = v_qdq == "nvfp4"
    if v_cache_quantized:
        v_qdq_scale = 1.0 if v_qdq_amax is None else v_qdq_amax / (6.0 * 448.0)
        if not (math.isfinite(v_qdq_scale) and v_qdq_scale > 0):
            raise ValueError(f"v_bmm_quantizer amax must be finite and positive, got {v_qdq_amax}")
        prev = seq_lens - b_seq_len
        fake_quant_v_onwrite(
            value_cache,
            block_table,
            (prev // 16) * 16,
            (seq_lens // 16) * 16,
            max_new_tokens=max_query_len,
            page_size=page_size,
            v_qdq_scale=v_qdq_scale,
        )

    q = query[:num_actual_tokens].contiguous()
    if getattr(layer, "_query_quant_in_kernel", False):
        valid_q = torch.arange(q.shape[0], device=q.device) < cu_seqlens_q[-1]
        q = q.masked_fill(~valid_q[:, None, None], 0)
        q = layer.q_bmm_quantizer(q.float())
    use_split_k_decode = (
        is_decode_only
        and "skip_softmax_threshold" not in sparse_kw
        and (p_qdq == "nvfp4" or v_qdq == "nvfp4")
    )
    if use_split_k_decode:
        triton_out = triton_decode_attention(
            q[:batch],
            key_cache,
            value_cache,
            block_table,
            seq_lens,
            softmax_scale=impl.scale,
            page_size=page_size,
            p_qdq=p_qdq,
            p_qdq_amax=p_qdq_amax,
            v_qdq=v_qdq,
            v_qdq_amax=v_qdq_amax,
            v_cache_quantized=v_cache_quantized,
        )
        output[:batch] = triton_out
        return output

    # Paged mode reads K/V through the cache. The dummy shape provides the GQA ratio.
    if getattr(impl, "_sparse_validation_stats", None) is not None:
        sparse_kw["measure_sparsity"] = True
    k_dummy = torch.empty(0, impl.num_kv_heads, impl.head_size, device=q.device, dtype=q.dtype)
    triton_out = triton_attention(
        q,
        k=k_dummy,
        v=k_dummy,
        b_start_loc=b_start_loc,
        b_seq_len=b_seq_len,
        max_input_len=max_query_len,
        is_causal=is_causal,
        softmax_scale=impl.scale,
        b_start_loc_k=None,
        b_seq_len_k=seq_lens,
        max_input_len_k=max_seq_len,
        k_cache=key_cache,
        v_cache=value_cache,
        block_table=block_table,
        page_size=page_size,
        p_qdq=p_qdq,
        p_qdq_amax=p_qdq_amax,
        v_qdq=v_qdq,
        v_qdq_amax=v_qdq_amax,
        v_cache_quantized=v_cache_quantized,
        **sparse_kw,
    )
    _record_sparse_validation(
        impl, "decode" if is_decode_only else "prefill", triton_out, max_seq_len
    )
    output[:num_actual_tokens] = triton_out
    return output


def _dispatch_modelopt(
    impl,
    *,
    query: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    num_actual_tokens: int,
    max_query_len: int,
    output: torch.Tensor,
    num_decodes: int,
    num_prefills: int,
    num_decode_tokens: int,
    num_prefill_tokens: int,
    max_seq_len_decode: int | None = None,
    max_seq_len_prefill: int | None = None,
    **common_kw,
) -> torch.Tensor:
    """Run the ModelOpt path, splitting mixed decode+prefill batches by phase.

    NVFP4 P-QDQ is schedule-sensitive by design, so a decode result must not
    depend on whether a prefill request is co-scheduled. When a batch mixes
    ``q_len==1`` decode rows with ``q_len>1`` (chunked-)prefill rows,
    ``max_query_len > 1`` and the whole batch would otherwise take the prefill
    skip-softmax path. Split so each phase runs its own schedule -- decode rows
    always take the fixed decode path.

    Both adapters route through this dispatch, but the split is live only on
    FlashInfer: its metadata carries the ``num_decodes``/``num_prefills``
    counts (and vLLM reorders those batches decode-first). vLLM's
    FlashAttention metadata has no phase counts, so FA mixed batches fall
    through to the whole-batch path and are classified by ``max_query_len``
    alone (decode rows then follow the prefill contract for that launch).
    """
    if not (num_decodes and num_prefills):
        return _forward_modelopt(
            impl,
            query=query,
            block_table=block_table,
            seq_lens=seq_lens,
            cu_seqlens_q=cu_seqlens_q,
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            output=output,
            **common_kw,
        )

    if num_decode_tokens % num_decodes:
        raise NotImplementedError("Non-uniform mixed decode is unsupported")
    if num_decode_tokens + num_prefill_tokens != num_actual_tokens:
        raise ValueError("Mixed-batch token counts do not match common metadata")

    # Sparse-only launches may have an inactive phase (for example N:M sparsity
    # is prefill-only). Compute the native result once, then overwrite each
    # active phase with its ModelOpt result.
    if not common_kw.get("quant_active", False):
        common_kw["dense_fallback"]()

    # Each phase derives its skip threshold from its own KV maximum: reusing
    # the batch-global max_seq_len (e.g. a co-scheduled 32k prefill next to 2k
    # decodes) would shrink the decode threshold far below — much denser than
    # — the calibrated target. Fall back to the batch-global value only when
    # the builder did not provide per-phase maxima.
    decode_kw = dict(common_kw)
    if max_seq_len_decode is not None:
        decode_kw["max_seq_len"] = max_seq_len_decode
    prefill_kw = dict(common_kw)
    if max_seq_len_prefill is not None:
        prefill_kw["max_seq_len"] = max_seq_len_prefill

    _forward_modelopt(
        impl,
        query=query[:num_decode_tokens],
        block_table=block_table[:num_decodes],
        seq_lens=seq_lens[:num_decodes],
        cu_seqlens_q=cu_seqlens_q[: num_decodes + 1],
        num_actual_tokens=num_decode_tokens,
        max_query_len=num_decode_tokens // num_decodes,
        output=output[:num_decode_tokens],
        **decode_kw,
    )
    prefill_start = num_decode_tokens
    prefill_cu_seqlens_q = cu_seqlens_q[num_decodes:] - cu_seqlens_q[num_decodes]
    _forward_modelopt(
        impl,
        query=query[prefill_start : prefill_start + num_prefill_tokens],
        block_table=block_table[num_decodes : num_decodes + num_prefills],
        seq_lens=seq_lens[num_decodes : num_decodes + num_prefills],
        cu_seqlens_q=prefill_cu_seqlens_q,
        num_actual_tokens=num_prefill_tokens,
        max_query_len=max_query_len,
        output=output[prefill_start : prefill_start + num_prefill_tokens],
        **prefill_kw,
    )
    return output


class ModelOptSparseAttentionImpl(FlashAttentionImpl):
    """FlashAttention adapter for the compact ModelOpt Triton path."""

    def _forward_vllm_flash_attn(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor | None,
        output_scale: torch.Tensor | None,
        output_block_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Delegate a launch back to vLLM's native FlashAttention impl."""
        return super().forward(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward with ModelOpt Triton sparse attention kernel."""
        assert output is not None, "Output tensor must be provided."

        if attn_metadata is None:
            return output.fill_(0)

        native_result = None

        def native_forward():
            # Memoized: a split mixed batch may request the native dense result
            # for an inactive phase after it was already computed for the batch.
            nonlocal native_result
            if native_result is None:
                native_result = self._forward_vllm_flash_attn(
                    layer,
                    query,
                    key,
                    value,
                    kv_cache,
                    attn_metadata,
                    output,
                    output_scale,
                    output_block_scale,
                )
            return native_result

        if _calibration_active(self):
            if getattr(attn_metadata, "use_cascade", False):
                # Cascade splits shared prefixes across requests, so per-request
                # KV lengths are unavailable; skip measurement for this launch.
                return native_forward()
            # vLLM >= 0.15 writes the current K/V to the paged cache before
            # impl.forward, so the calibrate kernel reads a complete cache.
            key_cache, value_cache = _flash_attention_kv_cache_views(kv_cache, self.head_size)
            return _forward_calibrate(
                self,
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                block_table=attn_metadata.block_table,
                seq_lens=attn_metadata.seq_lens,
                cu_seqlens_q=attn_metadata.query_start_loc,
                num_actual_tokens=attn_metadata.num_actual_tokens,
                output=output,
            )

        resolved = _resolve_forward(
            self,
            layer,
            attn_metadata,
            output_scale,
            output_block_scale,
        )
        if resolved is None:
            _record_sparse_validation(
                self,
                "decode" if getattr(attn_metadata, "max_query_len", 0) <= 1 else "prefill",
                None,
                getattr(attn_metadata, "max_seq_len", 0),
            )
            return native_forward()

        key_cache, value_cache = _flash_attention_kv_cache_views(kv_cache, self.head_size)
        is_decode_only = attn_metadata.max_query_len <= 1
        common_kw = {
            "layer": layer,
            "key_cache": key_cache,
            "value_cache": value_cache,
            "max_seq_len": attn_metadata.max_seq_len,
            "is_causal": getattr(attn_metadata, "causal", not is_decode_only),
            "p_qdq": resolved.p_qdq,
            "p_qdq_amax": resolved.p_qdq_amax,
            "v_qdq": resolved.v_qdq,
            "v_qdq_amax": resolved.v_qdq_amax,
            "quant_active": resolved.quant_active,
            "dense_fallback": native_forward,
        }
        # Split mixed decode+prefill batches so decode rows never fall into the
        # schedule-sensitive prefill skip-softmax path (see _dispatch_modelopt).
        return _dispatch_modelopt(
            self,
            query=query,
            block_table=attn_metadata.block_table,
            seq_lens=attn_metadata.seq_lens,
            cu_seqlens_q=attn_metadata.query_start_loc,
            num_actual_tokens=attn_metadata.num_actual_tokens,
            max_query_len=attn_metadata.max_query_len,
            output=output,
            num_decodes=getattr(attn_metadata, "num_decodes", 0),
            num_prefills=getattr(attn_metadata, "num_prefills", 0),
            num_decode_tokens=getattr(attn_metadata, "num_decode_tokens", 0),
            num_prefill_tokens=getattr(attn_metadata, "num_prefill_tokens", 0),
            **common_kw,
        )


class ModelOptSparseAttentionBackend(FlashAttentionBackend):
    """Attention backend that uses ModelOpt's sparse Triton kernel.

    Inherits everything from FlashAttentionBackend except get_impl_cls and get_name.
    """

    @staticmethod
    def get_name() -> str:
        """Return backend name."""
        return "MODELOPT_SPARSE"

    @staticmethod
    def get_impl_cls() -> type:
        """Return the attention implementation class."""
        return ModelOptSparseAttentionImpl


_FLASHINFER_PATCHED = False
_FLASHINFER_IMPL_CLS: type | None = None
_FLASHINFER_METADATA_FIELDS = {
    "_modelopt_block_table": "block_table_tensor",
    "_modelopt_seq_lens": "seq_lens",
    "_modelopt_query_start_loc": "query_start_loc",
    "_modelopt_num_actual_tokens": "num_actual_tokens",
    "_modelopt_max_query_len": "max_query_len",
    "_modelopt_max_seq_len": "max_seq_len",
    "_modelopt_causal": "causal",
}


def _reset_flashinfer_state_for_tests() -> None:
    """Clear lazy state without unwrapping the process-wide builder patch."""
    global _FLASHINFER_PATCHED, _FLASHINFER_IMPL_CLS
    _FLASHINFER_PATCHED = False
    _FLASHINFER_IMPL_CLS = None


def patch_flashinfer_metadata_builder() -> bool:
    """Attach the common paged metadata needed by the ModelOpt kernels."""
    global _FLASHINFER_PATCHED
    if _FLASHINFER_PATCHED:
        return True
    try:
        from vllm.v1.attention.backends.flashinfer import FlashInferMetadataBuilder
    except ImportError:
        return False

    orig_build = FlashInferMetadataBuilder.build
    if getattr(orig_build, "_modelopt_sparse_metadata_patch", False):
        _FLASHINFER_PATCHED = True
        return True
    # vLLM compatibility contract: build has a named ``common_attn_metadata``
    # argument and returns a mutable metadata object that accepts attached fields.
    build_sig = inspect.signature(orig_build)

    @functools.wraps(orig_build)
    def build(*args, **kwargs):
        metadata = orig_build(*args, **kwargs)
        common = build_sig.bind(*args, **kwargs).arguments["common_attn_metadata"]
        for target, source in _FLASHINFER_METADATA_FIELDS.items():
            setattr(metadata, target, getattr(common, source))
        # Per-phase KV maxima for the mixed-batch split (batch is reordered
        # decode-first): computed once per build — not per layer forward — so
        # the split's threshold derivation neither reuses the batch-global max
        # nor syncs the stream inside every layer.
        num_decodes = getattr(metadata, "num_decodes", 0)
        num_prefills = getattr(metadata, "num_prefills", 0)
        max_seq_len_decode = max_seq_len_prefill = None
        if num_decodes and num_prefills:
            # Prefer the host-resident copy the runner may already carry;
            # fall back to one device->host copy per mixed-batch build.
            seq_lens_cpu = getattr(common, "seq_lens_cpu", None)
            if seq_lens_cpu is None:
                seq_lens_cpu = common.seq_lens.cpu()
            max_seq_len_decode = int(seq_lens_cpu[:num_decodes].max())
            max_seq_len_prefill = int(seq_lens_cpu[num_decodes : num_decodes + num_prefills].max())
        metadata._modelopt_max_seq_len_decode = max_seq_len_decode
        metadata._modelopt_max_seq_len_prefill = max_seq_len_prefill
        return metadata

    setattr(build, "_modelopt_sparse_metadata_patch", True)
    FlashInferMetadataBuilder.build = build
    _FLASHINFER_PATCHED = True
    return True


def _flashinfer_kv_cache_views(kv_cache: torch.Tensor, head_size: int):
    """Return logical [blocks, page, heads, dim] K/V views for FlashInfer."""
    if kv_cache.ndim == 5 and kv_cache.shape[1] == 2:
        return kv_cache[:, 0], kv_cache[:, 1]
    if kv_cache.ndim == 4 and kv_cache.shape[-1] == 2 * head_size:
        return kv_cache.transpose(1, 2).split(head_size, dim=-1)
    raise ValueError(
        "FlashInfer KV cache must have logical shape [blocks, 2, page, heads, dim] "
        "or [blocks, heads, page, 2 * dim], "
        f"got {tuple(kv_cache.shape)}"
    )


def _flashinfer_cache_write(layer, key, value, kv_cache, attn_metadata, impl) -> None:
    """Issue FlashInfer's native paged K/V cache write."""
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        key,
        value,
        kv_cache[:, 0],
        kv_cache[:, 1],
        attn_metadata.slot_mapping,
        impl.kv_cache_dtype,
        layer._k_scale,
        layer._v_scale,
    )


def _maybe_update_flashinfer_cache(layer, key, value, kv_cache, attn_metadata, impl) -> None:
    """Write K/V when the selected vLLM release performs updates in forward."""
    from vllm.v1.attention.backends.flashinfer import FlashInferBackend

    if not getattr(FlashInferBackend, "forward_includes_kv_cache_update", True):
        return
    if getattr(impl, "kv_sharing_target_layer_name", None) is not None:
        return
    _flashinfer_cache_write(layer, key, value, kv_cache, attn_metadata, impl)


def _flashinfer_forward(
    impl,
    native_forward,
    layer,
    query,
    key,
    value,
    kv_cache,
    attn_metadata,
    output=None,
    output_scale=None,
    output_block_scale=None,
):
    """Run the FlashInfer adapter with module-scope, directly testable logic."""
    assert output is not None, "Output tensor must be provided."
    if attn_metadata is None:
        return output.fill_(0)

    dense_output = None
    cache_prepared = False

    def dense_fallback():
        nonlocal cache_prepared, dense_output
        if dense_output is None:
            dense_output = native_forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
            cache_prepared = True
        return dense_output

    def prepare_modelopt():
        nonlocal cache_prepared
        if not cache_prepared:
            _maybe_update_flashinfer_cache(layer, key, value, kv_cache, attn_metadata, impl)
            cache_prepared = True

    if _calibration_active(impl):
        if getattr(attn_metadata, "use_cascade", False):
            # Cascade splits shared prefixes across requests, so per-request
            # KV lengths are unavailable; skip measurement for this launch.
            return dense_fallback()
        missing = [name for name in _FLASHINFER_METADATA_FIELDS if not hasattr(attn_metadata, name)]
        if missing:
            raise NotImplementedError(
                "FlashInfer metadata is missing the ModelOpt calibration "
                f"fields: {', '.join(missing)}"
            )
        key_cache, value_cache = _flashinfer_kv_cache_views(kv_cache, impl.head_size)
        # Order matters: releases that update the KV cache inside forward must
        # write the current K/V before the calibrate kernel reads the cache.
        prepare_modelopt()
        return _forward_calibrate(
            impl,
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            block_table=attn_metadata._modelopt_block_table,
            seq_lens=attn_metadata._modelopt_seq_lens,
            cu_seqlens_q=attn_metadata._modelopt_query_start_loc,
            num_actual_tokens=attn_metadata._modelopt_num_actual_tokens,
            output=output,
        )

    resolved = _resolve_forward(
        impl,
        layer,
        attn_metadata,
        output_scale,
        output_block_scale,
        require_flashinfer_metadata=True,
    )
    if resolved is None:
        _record_sparse_validation(
            impl,
            "decode" if getattr(attn_metadata, "_modelopt_max_query_len", 0) <= 1 else "prefill",
            None,
            getattr(attn_metadata, "_modelopt_max_seq_len", 0),
        )
        return dense_fallback()

    key_cache, value_cache = _flashinfer_kv_cache_views(kv_cache, impl.head_size)
    max_query_len = attn_metadata._modelopt_max_query_len
    is_decode_only = max_query_len <= 1
    common_kw = {
        "layer": layer,
        "key_cache": key_cache,
        "value_cache": value_cache,
        "max_seq_len": attn_metadata._modelopt_max_seq_len,
        "is_causal": getattr(attn_metadata, "_modelopt_causal", not is_decode_only),
        "p_qdq": resolved.p_qdq,
        "p_qdq_amax": resolved.p_qdq_amax,
        "v_qdq": resolved.v_qdq,
        "v_qdq_amax": resolved.v_qdq_amax,
        "quant_active": resolved.quant_active,
        "dense_fallback": dense_fallback,
        "prepare_modelopt": prepare_modelopt,
    }
    return _dispatch_modelopt(
        impl,
        query=query,
        block_table=attn_metadata._modelopt_block_table,
        seq_lens=attn_metadata._modelopt_seq_lens,
        cu_seqlens_q=attn_metadata._modelopt_query_start_loc,
        num_actual_tokens=attn_metadata._modelopt_num_actual_tokens,
        max_query_len=max_query_len,
        output=output,
        num_decodes=getattr(attn_metadata, "num_decodes", 0),
        num_prefills=getattr(attn_metadata, "num_prefills", 0),
        num_decode_tokens=getattr(attn_metadata, "num_decode_tokens", 0),
        num_prefill_tokens=getattr(attn_metadata, "num_prefill_tokens", 0),
        max_seq_len_decode=getattr(attn_metadata, "_modelopt_max_seq_len_decode", None),
        max_seq_len_prefill=getattr(attn_metadata, "_modelopt_max_seq_len_prefill", None),
        **common_kw,
    )


def get_flashinfer_sparse_impl_cls() -> type:
    """Return the lazy FlashInfer adapter without requiring it for FA users."""
    global _FLASHINFER_IMPL_CLS
    if _FLASHINFER_IMPL_CLS is not None:
        return _FLASHINFER_IMPL_CLS

    from vllm.v1.attention.backends.flashinfer import FlashInferImpl

    class ModelOptSparseFlashInferImpl(FlashInferImpl):
        """FlashInfer adapter for the compact ModelOpt Triton path."""

        def forward(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output=None,
            output_scale=None,
            output_block_scale=None,
        ):
            return _flashinfer_forward(
                self,
                super().forward,
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )

    _FLASHINFER_IMPL_CLS = ModelOptSparseFlashInferImpl
    return _FLASHINFER_IMPL_CLS


def select_sparse_impl_cls(impl) -> type | None:
    """Return the ModelOpt adapter matching a native vLLM implementation."""
    if isinstance(impl, ModelOptSparseAttentionImpl):
        return None
    if _FLASHINFER_IMPL_CLS is not None and isinstance(impl, _FLASHINFER_IMPL_CLS):
        return None
    if isinstance(impl, FlashAttentionImpl):
        return ModelOptSparseAttentionImpl
    try:
        from vllm.v1.attention.backends.flashinfer import FlashInferImpl
    except ImportError:
        return None
    if isinstance(impl, FlashInferImpl) and patch_flashinfer_metadata_builder():
        return get_flashinfer_sparse_impl_cls()
    return None


def _clone_sparse_impl(old_impl, new_cls=None):
    """Create a sparse impl while preserving vLLM's initialized runtime state."""
    if new_cls is None:
        new_cls = select_sparse_impl_cls(old_impl)
    if new_cls is None:
        raise TypeError(f"Unsupported vLLM attention implementation: {type(old_impl).__name__}")
    if getattr(old_impl, "sinks", None) is not None:
        raise NotImplementedError(f"{new_cls.__name__} does not support attention sinks yet.")

    try:
        old_state = vars(old_impl)
    except TypeError as err:
        raise TypeError(
            "Cannot clone vLLM attention impl state: old impl does not expose __dict__."
        ) from err

    new_impl = object.__new__(new_cls)
    new_impl.__dict__.update(old_state)
    return new_impl


def iter_sparse_impls(model):
    """Yield every ModelOpt sparse attention impl reachable from a vLLM model.

    Walks ``model.named_modules()`` and returns the swapped ``impl`` of each
    attention layer (FlashAttention or FlashInfer adapter). Used by the
    calibration installer and RPC methods to toggle calibration mode and
    harvest stats without knowing vLLM's module layout.
    """
    for _, module in model.named_modules():
        impl = getattr(module, "impl", None)
        if impl is None:
            continue
        if isinstance(impl, ModelOptSparseAttentionImpl) or (
            _FLASHINFER_IMPL_CLS is not None and isinstance(impl, _FLASHINFER_IMPL_CLS)
        ):
            yield impl


def enable_calibration(impls, threshold_trials: list[float]) -> None:
    """Put a set of sparse impls into calibration mode and clear prior records."""
    threshold_trials = _validate_threshold_trials(threshold_trials)
    for impl in impls:
        impl._calibrate = True
        impl._calib_threshold_trials = list(threshold_trials)
        impl._calib_records = []


def disable_calibration(impls) -> None:
    """Turn off calibration mode (collected records are left intact)."""
    for impl in impls:
        impl._calibrate = False


def collect_calibration_counts(model) -> dict[str, list[dict]]:
    """Harvest one rank's raw per-phase tile counts from every calibrating impl.

    Sums counts across the rank's layers per aligned sample (every layer sees
    the same launches in the same order), keeping raw
    ``{"sample_length", "total_tiles", "skipped_tiles"}`` records per phase.
    The driver merges these across TP ranks with
    :func:`~.sparse_attn_calibration.merge_phase_counts` and fits once per
    phase with :func:`~.sparse_attn_calibration.fit_from_counts` — sparsity
    ratios are only formed after the global merge.
    """
    splits = [
        split_records_by_phase(getattr(impl, "_calib_records", []))
        for impl in iter_sparse_impls(model)
    ]
    # Same merge as the cross-rank aggregation: every layer sees every launch,
    # so a layer with no records for a phase others measured indicates a
    # collection bug (merge_phase_counts raises).
    return merge_phase_counts(splits, source_desc="attention layer")
