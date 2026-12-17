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

"""Host-side contract for ModelOpt-controlled mask-reuse capture.

The vLLM backend measures rank-local sufficient statistics.  This module owns
the trusted inputs, validates every echoed invocation, merges tensor-parallel
consumer-head shards, and emits the normalized rows consumed by
``calibrate_mask_reuse_policy``.  It never fabricates missing GPU statistics.
"""

from __future__ import annotations

import json
import math
import struct
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import cast

from modelopt.torch.sparsity.attention_sparsity.calibration._artifacts import (
    _check_fields,
    _hex_digest,
    _unique_object,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse import (
    MaskReuseCalibrationError,
    canonical_prefill_threshold_scale_factor,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_contracts import (
    _PROMPT_IDENTITY,
    _discovery_edges,
    _discovery_layout,
    _float_hex,
    _invocation_parameters,
    _measured_fields,
    _prefill_log2,
    validate_context_buckets,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_contracts import (
    _eligible_tiles as _eligible_tiles,
)

__all__ = [
    "CAPTURE_SCHEMA_VERSION",
    "MAX_QUERY_CHUNK_TOKENS",
    "CaptureContractError",
    "MergedCapture",
    "PromptSpec",
    "build_capture_invocation",
    "canonical_json_sha256",
    "load_prompt_specs",
    "load_vanilla_prefill_fit",
    "merge_rank_captures",
    "merge_rank_topology_discovery_captures",
    "parse_prompt_specs_jsonl",
    "parse_vanilla_prefill_fit",
    "source_capture_sha256",
    "validate_begin_acks",
    "validate_capture_statuses",
]

CAPTURE_SCHEMA_VERSION = 2
MAX_QUERY_CHUNK_TOKENS = 8192
_QUERY_START_ALIGNMENT = 128
_SPLITS = frozenset({"calibration", "heldout"})
_PARTITIONS = frozenset({"development", "outer_test"})
_PROMPT_FIELDS = frozenset({*_PROMPT_IDENTITY, "prompt", "min_kv_tokens", "max_kv_tokens"})
_TOKEN_PROMPT_FIELDS = _PROMPT_FIELDS | {"prompt_token_ids", "prompt_token_ids_sha256"}


_STATUS_FIELDS = frozenset({"capture_schema_version", "available", "rank", "world_size", "reason"})
_ACK_FIELDS = frozenset(
    {
        "capture_schema_version",
        "armed",
        "rank",
        "world_size",
        "invocation_sha256",
    }
)
_RANK_CAPTURE_FIELDS = frozenset(
    {
        "capture_schema_version",
        "rank",
        "world_size",
        "invocation",
        "invocation_sha256",
        "geometry",
        "global_num_heads",
        "eligible_tiles",
        "anchor_stats_by_layer",
        "consumer_layers",
        "attention_call_counts",
        "tp_head_order_evidence",
        "dense_shadow_evidence",
    }
)

_RANK_TOPOLOGY_CAPTURE_FIELDS = (_RANK_CAPTURE_FIELDS - {"consumer_layers"}) | {
    "capture_mode",
    "attention_layers",
    "max_reuse_span",
    "consumer_candidates_by_layer",
}

_CONSUMER_STATS_FIELDS = frozenset({"anchor_layer", "consumer_head_start", "dropped_mass"})
_CANDIDATE_STATS_FIELDS = frozenset({"consumer_head_start", "dropped_mass"})
_ATTENTION_CALL_COUNT_FIELDS = frozenset({"prefill", "decode"})
_TP_HEAD_ORDER_FIELDS = frozenset(
    {
        "sentinel_device_type",
        "gather_dim",
        "local_rank",
        "local_num_heads",
        "gathered_rank_local_head",
    }
)
_DENSE_SHADOW_FIELDS = frozenset({"enabled", "atol_hex", "rtol_hex", "validated_layer_indices"})


class CaptureContractError(ValueError):
    """Raised when capture inputs or backend evidence violate the contract."""


_exact_fields = partial(_check_fields, error=CaptureContractError)


def _integer(value: object, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise CaptureContractError(f"{label} must be an integer >= {minimum}")
    return value


def _fraction(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
        raise CaptureContractError(f"{label} must be finite and in [0, 1]")
    return float(value)


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CaptureContractError(f"{label} must be a non-empty string")
    result = value.strip()
    if unicodedata.normalize("NFC", result) != result or any(
        ord(character) < 32 for character in result
    ):
        raise CaptureContractError(f"{label} must be NFC text without control characters")
    return result


def _sha256(value: object, label: str) -> str:
    return _hex_digest(value, 64, label, error=CaptureContractError)


def _canonical_float_hex(value: object, label: str) -> float:
    try:
        return _float_hex(value, label)
    except MaskReuseCalibrationError as error:
        raise CaptureContractError(str(error)) from error


_reject_duplicate_json_keys = _unique_object(CaptureContractError)


def canonical_json_sha256(value: object) -> str:
    """Hash the canonical JSON encoding used by capture RPC acknowledgements."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class PromptSpec:
    """One preregistered prompt/context capture unit."""

    split: str
    partition: str
    inner_fold: int | None
    prompt_id: str
    source: str
    source_group_sha256: str
    prompt: str
    min_kv_tokens: int
    max_kv_tokens: int | None
    prompt_token_ids: tuple[int, ...] | None = None
    prompt_token_ids_sha256: str | None = None

    def __post_init__(self) -> None:
        # Text prompts gain frozen tokens via dataclasses.replace after parsing.
        if self.prompt_token_ids is not None:
            length = len(self.prompt_token_ids)
            if length < self.min_kv_tokens or (
                self.max_kv_tokens is not None and length > self.max_kv_tokens
            ):
                raise CaptureContractError("prompt token length lies outside its context bucket")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> PromptSpec:
        """Parse one strict prompt-plan object."""
        fields = (
            _TOKEN_PROMPT_FIELDS
            if set(raw) & (_TOKEN_PROMPT_FIELDS - _PROMPT_FIELDS)
            else _PROMPT_FIELDS
        )
        _exact_fields(raw, fields, "prompt")
        split = raw["split"]
        if split not in _SPLITS:
            raise CaptureContractError(f"prompt.split must be one of {sorted(_SPLITS)}")
        partition = raw["partition"]
        if partition not in _PARTITIONS:
            raise CaptureContractError(f"prompt.partition must be one of {sorted(_PARTITIONS)}")
        expected_split = "calibration" if partition == "development" else "heldout"
        if split != expected_split:
            raise CaptureContractError("prompt.split and prompt.partition disagree")
        raw_fold = raw["inner_fold"]
        if partition == "development":
            inner_fold = _integer(raw_fold, "prompt.inner_fold")
        elif raw_fold is not None:
            raise CaptureContractError("outer_test prompts must have null inner_fold")
        else:
            inner_fold = None
        prompt = raw["prompt"]
        if not isinstance(prompt, str) or not prompt:
            raise CaptureContractError("prompt.prompt must be a non-empty string")
        minimum = _integer(raw["min_kv_tokens"], "prompt.min_kv_tokens", minimum=1)
        maximum = raw["max_kv_tokens"]
        if maximum is not None:
            maximum = _integer(maximum, "prompt.max_kv_tokens", minimum=minimum)
        token_ids = None
        token_hash = None
        if fields == _TOKEN_PROMPT_FIELDS:
            raw_ids = raw["prompt_token_ids"]
            if not isinstance(raw_ids, list) or not raw_ids:
                raise CaptureContractError("prompt.prompt_token_ids must be a non-empty list")
            token_hash = _sha256(raw["prompt_token_ids_sha256"], "prompt.prompt_token_ids_sha256")
            if source_capture_sha256(raw_ids) != token_hash:
                raise CaptureContractError("prompt token hash does not match prompt_token_ids")
            token_ids = tuple(raw_ids)
        return cls(
            split=split,
            partition=partition,
            inner_fold=inner_fold,
            prompt_id=_text(raw["prompt_id"], "prompt.prompt_id"),
            source=_text(raw["source"], "prompt.source"),
            source_group_sha256=_sha256(raw["source_group_sha256"], "prompt.source_group_sha256"),
            prompt=prompt,
            min_kv_tokens=minimum,
            max_kv_tokens=maximum,
            prompt_token_ids=token_ids,
            prompt_token_ids_sha256=token_hash,
        )

    @property
    def bucket(self) -> tuple[int, int | None]:
        """Return the calibrated context-bucket bounds."""
        return self.min_kv_tokens, self.max_kv_tokens


def parse_prompt_specs_jsonl(payload: bytes) -> list[PromptSpec]:
    """Parse exact strict-JSONL prompt bytes and reject split leakage."""
    if not isinstance(payload, bytes):
        raise CaptureContractError("prompt file payload must be bytes")
    try:
        # JSONL records use LF; Unicode line separators are valid inside JSON strings.
        lines = payload.decode("utf-8").split("\n")
    except UnicodeDecodeError as error:
        raise CaptureContractError("prompt file must be UTF-8") from error
    prompts: list[PromptSpec] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line, object_pairs_hook=_reject_duplicate_json_keys)
        except json.JSONDecodeError as error:
            raise CaptureContractError(f"line {line_number}: invalid JSON: {error.msg}") from error
        except CaptureContractError as error:
            raise CaptureContractError(f"line {line_number}: {error}") from error
        if not isinstance(raw, dict):
            raise CaptureContractError(f"line {line_number}: prompt must be an object")
        try:
            prompts.append(PromptSpec.from_mapping(raw))
        except CaptureContractError as error:
            raise CaptureContractError(f"line {line_number}: {error}") from error
    if not prompts:
        raise CaptureContractError("prompt file contains no prompts")

    by_split = {split: [prompt for prompt in prompts if prompt.split == split] for split in _SPLITS}
    if any(not values for values in by_split.values()):
        raise CaptureContractError("prompt file requires calibration and heldout splits")
    calibration_ids = {prompt.prompt_id for prompt in by_split["calibration"]}
    heldout_ids = {prompt.prompt_id for prompt in by_split["heldout"]}
    for split, values in by_split.items():
        identifiers = [prompt.prompt_id for prompt in values]
        if len(identifiers) != len(set(identifiers)):
            raise CaptureContractError(f"prompt IDs must be unique within the {split} split")
    if calibration_ids & heldout_ids:
        raise CaptureContractError("prompt IDs overlap calibration and heldout splits")
    group_assignments: dict[str, tuple[str, int | None]] = {}
    for prompt in prompts:
        assignment = (prompt.partition, prompt.inner_fold)
        previous = group_assignments.setdefault(prompt.source_group_sha256, assignment)
        if previous != assignment:
            raise CaptureContractError(
                "one source group is assigned to multiple partitions or inner folds"
            )
    split_buckets = {
        split: {prompt.bucket for prompt in values} for split, values in by_split.items()
    }
    if split_buckets["calibration"] != split_buckets["heldout"]:
        raise CaptureContractError("heldout context buckets must match calibration buckets")
    try:
        validate_context_buckets(split_buckets["calibration"])
    except ValueError as error:
        raise CaptureContractError(str(error)) from error
    keys = [(prompt.split, prompt.prompt_id, prompt.bucket) for prompt in prompts]
    if len(keys) != len(set(keys)):
        raise CaptureContractError("prompt file repeats a split/prompt/context capture")
    return sorted(
        prompts,
        key=lambda prompt: (
            prompt.min_kv_tokens,
            math.inf if prompt.max_kv_tokens is None else prompt.max_kv_tokens,
            prompt.split,
            prompt.prompt_id,
        ),
    )


def load_prompt_specs(path: str | Path) -> list[PromptSpec]:
    """Load strict JSONL prompt specifications from a path."""
    return parse_prompt_specs_jsonl(Path(path).read_bytes())


def _parse_strict_json_object(payload: bytes, label: str) -> Mapping[str, object]:
    try:
        raw = json.loads(payload, object_pairs_hook=_reject_duplicate_json_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        detail = error.msg if isinstance(error, json.JSONDecodeError) else str(error)
        raise CaptureContractError(f"{label} is invalid JSON: {detail}") from error
    if not isinstance(raw, dict):
        raise CaptureContractError(f"{label} must be a JSON object")
    return raw


def parse_vanilla_prefill_fit(payload: bytes) -> dict[str, object]:
    """Parse and canonicalize exact vanilla-calibration JSON bytes."""
    return canonical_prefill_threshold_scale_factor(
        _parse_strict_json_object(payload, "vanilla calibration")
    )


def load_vanilla_prefill_fit(path: str | Path) -> dict[str, object]:
    """Load and canonicalize an existing ModelOpt vanilla skip-softmax fit."""
    return parse_vanilla_prefill_fit(Path(path).read_bytes())


def source_capture_sha256(prompt_token_ids: Sequence[int]) -> str:
    """Fingerprint exact token IDs independently of prompt labels and splits."""
    if not prompt_token_ids:
        raise CaptureContractError("prompt token IDs must not be empty")
    digest = sha256(b"modelopt-mask-reuse-token-ids-v1\0")
    digest.update(struct.pack("<Q", len(prompt_token_ids)))
    block = []
    for index, token_id in enumerate(prompt_token_ids):
        if type(token_id) is int and 0 <= token_id < 2**64:
            block.append(token_id)
            if len(block) == 4096:
                digest.update(struct.pack("<4096Q", *block))
                block.clear()
            continue
        if block:
            digest.update(struct.pack(f"<{len(block)}Q", *block))
            block.clear()
        token = _integer(token_id, f"prompt_token_ids[{index}]", minimum=0)
        if token >= 2**64:
            raise CaptureContractError(f"prompt_token_ids[{index}] exceeds uint64")
        digest.update(struct.pack("<Q", token))
    if block:
        digest.update(struct.pack(f"<{len(block)}Q", *block))
    return digest.hexdigest()


def _expected_final_geometry(sample_length: int) -> dict[str, int]:
    q_start = ((sample_length - 1) // MAX_QUERY_CHUNK_TOKENS) * MAX_QUERY_CHUNK_TOKENS
    q_tokens = sample_length - q_start
    if q_tokens <= _QUERY_START_ALIGNMENT:
        raise CaptureContractError(
            "the deployed q-stage-2 contract requires a final prefill chunk of at least "
            "129 tokens; adjust the prompt length"
        )
    return {
        "q_tokens": q_tokens,
        "kv_tokens": sample_length,
        "q_start_tokens": q_start,
    }


def build_capture_invocation(
    *,
    model: str,
    checkpoint_manifest_sha256: str,
    prompt: PromptSpec,
    prompt_token_ids: Sequence[int],
    target_sparsity: float,
    threshold_scale_factor: Mapping[str, object],
) -> dict[str, object]:
    """Build the exact invocation the backend must echo before evidence is trusted."""
    model = _text(model, "model")
    checkpoint_identity = _sha256(checkpoint_manifest_sha256, "checkpoint_manifest_sha256")
    token_identity = None
    if prompt.prompt_token_ids is not None:
        if tuple(prompt_token_ids) != prompt.prompt_token_ids:
            raise CaptureContractError("capture token IDs differ from the frozen prompt plan")
        token_identity = source_capture_sha256(prompt_token_ids)
        if token_identity != prompt.prompt_token_ids_sha256:
            raise CaptureContractError("capture token IDs differ from the frozen prompt plan")
    sample_length = len(prompt_token_ids)
    if sample_length < prompt.min_kv_tokens or (
        prompt.max_kv_tokens is not None and sample_length > prompt.max_kv_tokens
    ):
        raise CaptureContractError(
            f"prompt {prompt.prompt_id!r} token length {sample_length} lies outside "
            f"bucket [{prompt.min_kv_tokens}, {prompt.max_kv_tokens}]"
        )
    target = _fraction(target_sparsity, "target_sparsity")
    if not 0.0 < target < 1.0:
        raise CaptureContractError("target_sparsity must be in (0, 1)")

    if set(threshold_scale_factor) != {"formula", "prefill"}:
        raise CaptureContractError("threshold_scale_factor must be canonical ModelOpt metadata")
    params = threshold_scale_factor["prefill"]
    if not isinstance(params, Mapping):
        raise CaptureContractError("threshold_scale_factor.prefill must be an object")
    lower = params.get("min_observed_sparsity")
    upper = params.get("max_observed_sparsity")
    if (lower is not None and target < float(lower)) or (
        upper is not None and target > float(upper)
    ):
        raise CaptureContractError(
            f"target_sparsity={target} is outside the observed vanilla calibration range"
        )
    threshold_log2 = _prefill_log2(params, target, sample_length)
    # ``math.exp2`` was added in Python 3.11; ModelOpt still supports 3.10.
    threshold_lambda = 2.0**threshold_log2
    if not math.isfinite(threshold_log2) or not 0.0 < threshold_lambda < 1.0:
        raise CaptureContractError("vanilla fit derives a threshold outside (0, 1)")

    invocation = {
        "capture_schema_version": CAPTURE_SCHEMA_VERSION,
        "model": model,
        "checkpoint_manifest_sha256": checkpoint_identity,
        **{key: getattr(prompt, key) for key in _PROMPT_IDENTITY},
        "source_capture_sha256": (
            token_identity
            if token_identity is not None
            else source_capture_sha256(prompt_token_ids)
        ),
        "min_kv_tokens": prompt.min_kv_tokens,
        "max_kv_tokens": prompt.max_kv_tokens,
        "target_sparsity_hex": target.hex(),
        "sample_length": sample_length,
        "threshold_log2_hex": threshold_log2.hex(),
        "threshold_lambda_hex": threshold_lambda.hex(),
        "expected_geometry": _expected_final_geometry(sample_length),
    }
    _validate_invocation(invocation)
    return invocation


def _validate_invocation(raw: object) -> dict[str, object]:
    if not isinstance(raw, Mapping):
        raise CaptureContractError("capture invocation must be an object")
    try:
        _invocation_parameters(raw)
    except MaskReuseCalibrationError as error:
        raise CaptureContractError(str(error)) from error
    # Worker identities must already be canonical before we hash the request.
    for key in ("model", "prompt_id", "source"):
        _text(raw[key], f"capture invocation.{key}")
    for key in ("checkpoint_manifest_sha256", "source_group_sha256", "source_capture_sha256"):
        _sha256(raw[key], f"capture invocation.{key}")
    return dict(raw)


def _validate_rank_envelope(
    values: Sequence[Mapping[str, object]], expected_fields: frozenset[str], label: str
) -> tuple[int, list[Mapping[str, object]]]:
    if not values:
        raise CaptureContractError(f"{label} returned no rank payloads")
    world_sizes: set[int] = set()
    ranks: list[int] = []
    for index, value in enumerate(values):
        if not isinstance(value, Mapping):
            raise CaptureContractError(f"{label}[{index}] must be an object")
        _exact_fields(value, expected_fields, f"{label}[{index}]")
        if value["capture_schema_version"] != CAPTURE_SCHEMA_VERSION:
            raise CaptureContractError(f"{label}[{index}] has an unsupported schema version")
        ranks.append(_integer(value["rank"], f"{label}[{index}].rank"))
        world_sizes.add(_integer(value["world_size"], f"{label}[{index}].world_size", minimum=1))
    if len(world_sizes) != 1:
        raise CaptureContractError(f"{label} disagrees on world_size")
    world_size = next(iter(world_sizes))
    if len(values) != world_size or sorted(ranks) != list(range(world_size)):
        raise CaptureContractError(f"{label} does not exactly cover ranks [0, {world_size})")
    return world_size, sorted(values, key=lambda value: cast("int", value["rank"]))


def validate_capture_statuses(values: Sequence[Mapping[str, object]]) -> int:
    """Require the env-gated backend capture sink on every worker rank."""
    world_size, ordered = _validate_rank_envelope(values, _STATUS_FIELDS, "capture status")
    failures = []
    for value in ordered:
        if not isinstance(value["available"], bool):
            raise CaptureContractError("capture status.available must be boolean")
        reason = value["reason"]
        if reason is not None and not isinstance(reason, str):
            raise CaptureContractError("capture status.reason must be a string or null")
        if not value["available"]:
            failures.append(f"rank {value['rank']}: {reason or 'unavailable'}")
    if failures:
        raise CaptureContractError("mask-reuse capture is unavailable: " + "; ".join(failures))
    return world_size


def validate_begin_acks(
    values: Sequence[Mapping[str, object]], invocation: Mapping[str, object]
) -> int:
    """Validate that every rank armed the exact same invocation before generation."""
    _validate_invocation(invocation)
    expected_digest = canonical_json_sha256(invocation)
    world_size, ordered = _validate_rank_envelope(values, _ACK_FIELDS, "capture begin")
    for value in ordered:
        if value["armed"] is not True:
            raise CaptureContractError(f"capture begin rank {value['rank']} did not arm")
        if value["invocation_sha256"] != expected_digest:
            raise CaptureContractError(
                f"capture begin rank {value['rank']} acknowledged the wrong invocation"
            )
    return world_size


def _parse_attention_call_counts(raw: object, *, rank: int) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        raise CaptureContractError(f"rank {rank} attention_call_counts must be an object")
    _exact_fields(raw, _ATTENTION_CALL_COUNT_FIELDS, f"rank {rank} attention_call_counts")
    return {
        name: _integer(raw[name], f"rank {rank} attention_call_counts.{name}")
        for name in ("prefill", "decode")
    }


def _parse_tp_head_order_evidence(
    raw: object,
    *,
    rank: int,
    world_size: int,
    global_num_heads: int,
) -> dict[str, object]:
    if not isinstance(raw, Mapping):
        raise CaptureContractError(f"rank {rank} tp_head_order_evidence must be an object")
    _exact_fields(raw, _TP_HEAD_ORDER_FIELDS, f"rank {rank} tp_head_order_evidence")
    if raw["sentinel_device_type"] != "cuda":
        raise CaptureContractError(f"rank {rank} TP sentinel was not gathered on CUDA")
    if raw["gather_dim"] != 0:
        raise CaptureContractError(f"rank {rank} TP sentinel must be gathered along dim 0")
    if _integer(raw["local_rank"], f"rank {rank} TP local_rank") != rank:
        raise CaptureContractError(f"rank {rank} TP sentinel reports a different local rank")
    local_num_heads = _integer(raw["local_num_heads"], f"rank {rank} TP local_num_heads", minimum=1)
    if local_num_heads * world_size != global_num_heads:
        raise CaptureContractError(
            f"rank {rank} local head count does not evenly cover global heads"
        )
    gathered = raw["gathered_rank_local_head"]
    expected = [
        [global_head // local_num_heads, global_head % local_num_heads]
        for global_head in range(global_num_heads)
    ]
    if gathered != expected:
        raise CaptureContractError(
            f"rank {rank} TP all-gather is not rank-major in global-head order"
        )
    return {
        "rank": rank,
        "global_head_start": rank * local_num_heads,
        "local_num_heads": local_num_heads,
        "sentinel_device_type": "cuda",
        "gather_dim": 0,
        "gathered_rank_local_head": expected,
    }


def _parse_dense_shadow_evidence(raw: object, *, rank: int) -> dict[str, object]:
    if not isinstance(raw, Mapping):
        raise CaptureContractError(f"rank {rank} dense_shadow_evidence must be an object")
    _exact_fields(raw, _DENSE_SHADOW_FIELDS, f"rank {rank} dense_shadow_evidence")
    enabled = raw["enabled"]
    if not isinstance(enabled, bool):
        raise CaptureContractError(f"rank {rank} dense_shadow_evidence.enabled must be boolean")
    atol = _canonical_float_hex(raw["atol_hex"], f"rank {rank} dense shadow atol")
    rtol = _canonical_float_hex(raw["rtol_hex"], f"rank {rank} dense shadow rtol")
    if atol != 0.0 or rtol != 0.0:
        raise CaptureContractError("dense shadow evidence must use bitwise zero tolerances")
    raw_layers = raw["validated_layer_indices"]
    if not isinstance(raw_layers, list):
        raise CaptureContractError(
            f"rank {rank} dense_shadow_evidence.validated_layer_indices must be a list"
        )
    layers = [_integer(layer, f"rank {rank} dense shadow layer") for layer in raw_layers]
    if layers != sorted(set(layers)):
        raise CaptureContractError(f"rank {rank} dense shadow layers must be sorted and unique")
    if not enabled and layers:
        raise CaptureContractError(
            f"rank {rank} disabled dense shadow cannot report validated layers"
        )
    return {
        "enabled": enabled,
        "atol_hex": atol.hex(),
        "rtol_hex": rtol.hex(),
        "validated_layer_indices": layers,
    }


@dataclass(frozen=True, slots=True)
class MergedCapture:
    """One compact normalized capture plus auditable metadata."""

    capture: dict[str, object]
    manifest: dict[str, object]


def merge_rank_captures(
    values: Sequence[Mapping[str, object]],
    invocation: Mapping[str, object],
    *,
    streamed_chunk: bool = False,
) -> MergedCapture:
    """Merge raw per-rank sufficient statistics without inventing absent rows."""
    return _merge_ranks(values, invocation, streamed_chunk, discovery=False)


def merge_rank_topology_discovery_captures(
    values: Sequence[Mapping[str, object]],
    invocation: Mapping[str, object],
    *,
    streamed_chunk: bool = False,
) -> MergedCapture:
    """Merge bounded all-candidate topology-discovery shards."""
    return _merge_ranks(values, invocation, streamed_chunk, discovery=True)


def _rank_edges(raw, anchors, layout):
    if layout is None:
        consumers = raw["consumer_layers"]
        if not isinstance(consumers, Mapping) or not consumers:
            raise CaptureContractError("consumer_layers must be a non-empty object")
        for key, stats in consumers.items():
            if not isinstance(key, str) or not key.isdigit() or key != str(int(key)):
                raise CaptureContractError("consumer keys must be canonical integer strings")
            if not isinstance(stats, Mapping):
                raise CaptureContractError(f"consumer_layers[{key}] must be an object")
            _exact_fields(stats, _CONSUMER_STATS_FIELDS, f"consumer_layers[{key}]")
            anchor = _integer(stats["anchor_layer"], "anchor_layer")
            if anchor >= int(key) or anchor not in anchors:
                raise CaptureContractError(f"invalid anchor {anchor} for consumer {key}")
            yield int(key), anchor, stats
        return

    try:
        yield from _discovery_edges(raw, layout, _CANDIDATE_STATS_FIELDS)
    except MaskReuseCalibrationError as error:
        raise CaptureContractError(str(error)) from error


def _append_shard(rows, stats, tp, heads, label):
    start = _integer(stats["consumer_head_start"], f"{label}.consumer_head_start")
    matrix = stats["dropped_mass"]
    if (
        start != tp["global_head_start"]
        or start != len(rows)
        or not isinstance(matrix, list)
        or len(matrix) != tp["local_num_heads"]
    ):
        raise CaptureContractError(f"{label} does not match its TP head shard")
    for head, row in enumerate(matrix, start):
        if not isinstance(row, list) or len(row) != heads:
            raise CaptureContractError(f"{label} head {head} must cover all {heads} donors")
        rows.append(
            [
                _fraction(mass, f"{label}.dropped_mass[{head}][{donor}]")
                for donor, mass in enumerate(row)
            ]
        )


def _merge_ranks(values, invocation, streamed_chunk, *, discovery):
    trusted = _validate_invocation(invocation)
    digest = canonical_json_sha256(trusted)
    fields = _RANK_TOPOLOGY_CAPTURE_FIELDS if discovery else _RANK_CAPTURE_FIELDS
    world, ordered = _validate_rank_envelope(values, fields, "capture drain")
    tp_evidence = []
    matrices: dict[tuple[int, int], list[list[float]]] = {}
    common = None
    for rank, raw in enumerate(ordered):
        label = f"capture drain rank {rank}"
        if raw["invocation"] != trusted or raw["invocation_sha256"] != digest:
            raise CaptureContractError(f"{label} echoed the wrong invocation or digest")

        try:
            measured = _measured_fields(raw, trusted["expected_geometry"])
            if discovery and raw["capture_mode"] != "topology_discovery":
                raise CaptureContractError("wrong topology capture mode")
            anchors = measured["anchor_stats_by_layer"]
            layout = _discovery_layout(raw, anchors) if discovery else None
        except MaskReuseCalibrationError as error:
            raise CaptureContractError(f"{label}: {error}") from error
        heads = measured["global_num_heads"]
        counts = _parse_attention_call_counts(raw["attention_call_counts"], rank=rank)
        shadow = _parse_dense_shadow_evidence(raw["dense_shadow_evidence"], rank=rank)
        evidence = heads, anchors, layout, counts, shadow
        if common is not None and common != evidence:
            raise CaptureContractError(
                "capture ranks disagree on heads, anchors, layout, attention call counts or dense shadow evidence"
            )
        common = evidence
        tp = _parse_tp_head_order_evidence(
            raw["tp_head_order_evidence"], rank=rank, world_size=world, global_num_heads=heads
        )
        tp_evidence.append(tp)
        # Ranks arrive in order. The TP sentinel fixes each rank's global head offset.
        edges = 0
        for consumer, anchor, stats in _rank_edges(raw, anchors, layout):
            key = consumer, anchor
            if rank and key not in matrices:
                raise CaptureContractError(f"{label} changed the donor for consumer {consumer}")
            _append_shard(
                matrices.setdefault(key, []),
                stats,
                tp,
                heads,
                f"{label} candidate {anchor}->{consumer}",
            )
            edges += 1
        if edges != len(matrices):
            raise CaptureContractError("capture ranks disagree on consumer coverage")

    assert common is not None
    heads, anchors, layout, counts, shadow = common
    layers = sorted(set(anchors) | {consumer for consumer, _ in matrices})
    chunks = (
        1
        if streamed_chunk
        else (cast("int", trusted["sample_length"]) + MAX_QUERY_CHUNK_TOKENS - 1)
        // MAX_QUERY_CHUNK_TOKENS
    )
    if counts["prefill"] != chunks * len(layers):
        raise CaptureContractError(
            "capture prefill attention call count does not match chunks times layers"
        )
    if counts["decode"]:
        raise CaptureContractError("capture observed a decode attention call at max_tokens=1")
    if shadow["enabled"] and shadow["validated_layer_indices"] != layers:
        raise CaptureContractError(
            "dense shadow evidence does not cover every captured attention layer"
        )

    shared = {
        "invocation": trusted,
        "global_num_heads": heads,
        "eligible_tiles": measured["eligible_tiles"],
    }
    capture = {
        **shared,
        "geometry": measured["geometry"],
        "anchor_stats_by_layer": {
            str(layer): {
                "retained_tiles": list(stats.retained_tiles),
                "dropped_mass": list(stats.dropped_mass),
            }
            for layer, stats in anchors.items()
        },
    }

    manifest = {
        **shared,
        "capture_schema_version": CAPTURE_SCHEMA_VERSION,
        "invocation_sha256": digest,
        "world_size": world,
        "candidate_cell_count": len(matrices) * heads * heads,
        "attention_call_counts": counts,
        "tp_head_order_evidence": tp_evidence,
        "dense_shadow_evidence": shadow,
    }
    if layout is None:
        capture["compact_capture_schema_version"] = 1
        capture["consumer_layers"] = {
            str(layer): {"anchor_layer": anchor, "dropped_mass": rows}
            for (layer, anchor), rows in sorted(matrices.items())
        }
        manifest["compact_capture_sha256"] = canonical_json_sha256(capture)
    else:
        candidates: dict[str, dict[str, object]] = {}
        for (consumer, anchor), rows in sorted(matrices.items()):
            candidates.setdefault(str(consumer), {})[str(anchor)] = {"dropped_mass": rows}
        topology = {"attention_layers": layers, "max_reuse_span": layout[1]}
        capture.update(
            topology,
            topology_discovery_capture_schema_version=1,
            consumer_candidates_by_layer=candidates,
        )
        manifest.update(
            topology,
            capture_mode="topology_discovery",
            candidate_edge_count=len(matrices),
            topology_discovery_capture_sha256=canonical_json_sha256(capture),
        )
    return MergedCapture(capture, manifest)
