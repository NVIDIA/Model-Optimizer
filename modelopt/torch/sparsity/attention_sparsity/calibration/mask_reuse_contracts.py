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

"""Shared numerical and input contracts for mask-reuse capture and calibration."""

import json
import math
from collections.abc import Mapping
from fractions import Fraction
from functools import partial
from typing import Any, cast

from ._artifacts import _check_fields
from .mask_reuse import (
    _DEPLOYMENT_GEOMETRY_CONTRACT,
    AnchorLayerStats,
    MaskReuseCalibrationError,
    _integer,
    _number,
)

__all__ = [
    "required_skipped_tiles",
    "selection_target_met",
    "threshold_pair_matches",
    "validate_capture_scope",
    "validate_context_buckets",
    "validate_manifest_counts",
    "validate_model_geometry",
]


def required_skipped_tiles(ratio: float, eligible_tiles: int) -> int:
    """Round the user's decimal saving target upward using exact integer arithmetic."""
    if isinstance(ratio, bool) or not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("BMM1 skip ratio must be finite and in [0, 1]")
    if type(eligible_tiles) is not int or eligible_tiles < 0:
        raise ValueError("eligible tiles must be a nonnegative integer")
    target = Fraction(str(ratio)) * eligible_tiles
    return (target.numerator + target.denominator - 1) // target.denominator


def _prefill_log2(params, target, length):
    """Keep the same binary64 evaluation order for capture, dense replay and refit."""
    return (
        math.log2(float(params["a"]))
        + float(params["b"]) * target * math.log2(math.e)
        - math.log2(length)
    )


def threshold_pair_matches(log2_threshold: float, threshold: float) -> bool:
    """Validate diagnostic lambda against authoritative log2, allowing one binary64 ULP."""
    if not math.isfinite(log2_threshold) or not math.isfinite(threshold) or threshold <= 0:
        return False
    try:
        expected = 2.0**log2_threshold
    except OverflowError:
        return False
    return math.isfinite(expected) and abs(expected - threshold) <= math.ulp(expected)


def validate_context_buckets(buckets) -> None:
    """Bounds are inclusive: distinct ranges cannot touch or overlap."""
    previous_max = 0
    for minimum, maximum in sorted(set(buckets), key=lambda pair: pair[0]):
        if type(minimum) is not int or minimum <= 0:
            raise ValueError("context bucket minimum must be a positive integer")
        if maximum is not None and (type(maximum) is not int or maximum < minimum):
            raise ValueError("context bucket maximum must be an integer at least its minimum")
        if previous_max is None or minimum <= previous_max:
            raise ValueError("context buckets must be ordered and non-overlapping")
        previous_max = maximum


def validate_manifest_counts(manifest) -> None:
    """Verify row counts before opening the capture in a solver."""
    for name in ("capture_count", "candidate_cell_count"):
        if type(manifest.get(name)) is not int or manifest[name] <= 0:
            raise ValueError(f"capture manifest {name} must be positive")
    rows = manifest.get("captures")
    if not isinstance(rows, list) or len(rows) != manifest["capture_count"]:
        raise ValueError("capture manifest captures do not match capture_count")
    total = 0
    for row in rows:
        value = row.get("candidate_cell_count") if isinstance(row, dict) else None
        if type(value) is not int or value < 0:
            raise ValueError("capture candidate_cell_count must be a nonnegative integer")
        total += value
    if total != manifest["candidate_cell_count"]:
        raise ValueError("capture manifest candidate-cell total is inconsistent")


def validate_model_geometry(checkpoint, layers, heads) -> None:
    """Bind captured full-attention layers and query heads to the checkpoint config."""
    config = json.loads((checkpoint.checkpoint_root / "config.json").read_bytes())
    config = config.get("text_config", config)
    # Some multimodal checkpoints nest the language model's settings under llm_config.
    if "num_attention_heads" not in config:
        config = config.get("llm_config", config)
    types = config.get("layers_block_type", config.get("layer_types"))
    count = config.get("num_hidden_layers")
    # Nemotron-H checkpoints declare the complete block list instead of a count.
    if "num_hidden_layers" not in config and isinstance(types, list):
        count = len(types)
    if type(count) is not int or count <= 0 or type(config.get("num_attention_heads")) is not int:
        raise ValueError("checkpoint config must declare layer and attention-head counts")
    pattern = config.get("hybrid_override_pattern")
    if types is not None:
        if not isinstance(types, list) or len(types) != count:
            raise ValueError("checkpoint attention layer types do not match num_hidden_layers")
        expected = [i for i, kind in enumerate(types) if kind in ("attention", "full_attention")]
    elif pattern is not None:
        if not isinstance(pattern, str) or len(pattern) != count:
            raise ValueError("checkpoint hybrid pattern does not match num_hidden_layers")
        expected = [i for i, kind in enumerate(pattern) if kind == "*"]
    else:
        expected = list(range(count))
    if sorted(layers) != expected or heads != config["num_attention_heads"]:
        raise ValueError(
            "capture/topology does not cover the checkpoint's full-attention layers and heads"
        )


def validate_capture_scope(manifest, *, diagnostic=False) -> None:
    """Keep final-chunk captures out of ordinary prefill policy calibration."""
    if not diagnostic and manifest.get("capture_manifest_schema_version") not in (10, 11):
        raise ValueError(
            "policy calibration requires whole-prefill captures; use --diagnostic-final-chunk for diagnostics"
        )


def selection_target_met(artifact) -> bool:
    """Read the selection outcome without using a rounded display ratio."""
    report = artifact["calibration_report"]
    if "bmm1_skip_objective" in report:
        return report["bmm1_skip_objective"]["target_met"] is True
    rows = report.get("by_bucket", [])
    return bool(rows) and all(row["bmm1_skip_objective"]["target_met"] is True for row in rows)


_PROMPT_IDENTITY = (
    "split",
    "partition",
    "inner_fold",
    "prompt_id",
    "source",
    "source_group_sha256",
)
_PARENT_FIELDS = frozenset(
    {
        *_PROMPT_IDENTITY,
        "model",
        "checkpoint_manifest_sha256",
        "source_capture_sha256",
        "sample_length",
        "target_sparsity_hex",
    }
)
_INVOCATION_FIELDS = _PARENT_FIELDS | {
    "capture_schema_version",
    "min_kv_tokens",
    "max_kv_tokens",
    "threshold_log2_hex",
    "threshold_lambda_hex",
    "expected_geometry",
}
_GEOMETRY_FIELDS = frozenset({"q_tokens", "kv_tokens", "q_start_tokens"})
_ANCHOR_FIELDS = frozenset({"retained_tiles", "dropped_mass"})
_SPLITS = ("calibration", "heldout")
_PARTITIONS = ("development", "outer_test")


_exact_fields = partial(_check_fields, error=MaskReuseCalibrationError)


def _float_hex(value: object, label: str) -> float:
    if not isinstance(value, str):
        raise MaskReuseCalibrationError(f"{label} must be a canonical float.hex string")
    try:
        parsed = float.fromhex(value)
    except ValueError as error:
        raise MaskReuseCalibrationError(f"{label} must be a canonical float.hex string") from error
    if not math.isfinite(parsed) or parsed.hex() != value:
        raise MaskReuseCalibrationError(f"{label} must be a canonical finite float.hex string")
    return parsed


def _geometry(raw: object, label: str) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        raise MaskReuseCalibrationError(f"{label} must be an object")
    _exact_fields(raw, _GEOMETRY_FIELDS, label)
    q_tokens = _integer(raw["q_tokens"], f"{label}.q_tokens", minimum=129)
    if q_tokens > int(cast("int", _DEPLOYMENT_GEOMETRY_CONTRACT["max_query_chunk_tokens"])):
        raise MaskReuseCalibrationError(f"{label}.q_tokens exceeds the deployment maximum")
    kv_tokens = _integer(raw["kv_tokens"], f"{label}.kv_tokens", minimum=q_tokens)
    q_start = _integer(raw["q_start_tokens"], f"{label}.q_start_tokens")
    alignment = int(
        cast("int", _DEPLOYMENT_GEOMETRY_CONTRACT["query_chunk_start_alignment_tokens"])
    )
    if q_start % alignment or q_start + q_tokens != kv_tokens:
        raise MaskReuseCalibrationError(f"{label} is not a bottom-right aligned final chunk")
    return {"q_tokens": q_tokens, "kv_tokens": kv_tokens, "q_start_tokens": q_start}


def _eligible_tiles(geometry: Mapping[str, int]) -> int:
    q_blocks = (geometry["q_tokens"] + 127) // 128
    first_eligible = geometry["q_start_tokens"] // 128 + 1
    return q_blocks * (2 * first_eligible + q_blocks - 1) // 2


def _canonical_layer_key(value: object, label: str) -> int:
    if not isinstance(value, str) or not value.isdigit() or value != str(int(value)):
        raise MaskReuseCalibrationError(f"{label} keys must be canonical nonnegative integers")
    return int(value)


def _discovery_layout(raw, anchors):
    layers = raw["attention_layers"]
    if not isinstance(layers, list) or len(layers) < 2:
        raise MaskReuseCalibrationError("discovery requires at least two attention layers")
    layers = [_integer(layer, "attention layer") for layer in layers]
    if layers != sorted(anchors):
        raise MaskReuseCalibrationError("attention_layers must equal the sorted anchor candidates")
    span = _integer(raw["max_reuse_span"], "max_reuse_span", minimum=1)
    if span >= len(layers):
        raise MaskReuseCalibrationError("max_reuse_span must be smaller than the layer count")
    return layers, span


def _discovery_edges(raw, layout, fields):
    """Visit the exact window in layer order for both rank shards and merged captures."""
    layers, span = layout
    candidates = raw["consumer_candidates_by_layer"]
    if not isinstance(candidates, Mapping) or candidates.keys() != set(map(str, layers[1:])):
        raise MaskReuseCalibrationError("topology candidates must cover all non-first layers")
    for i, consumer in enumerate(layers[1:], 1):
        window = layers[max(0, i - span) : i]
        by_anchor = candidates[str(consumer)]
        if not isinstance(by_anchor, Mapping) or by_anchor.keys() != set(map(str, window)):
            raise MaskReuseCalibrationError(
                f"candidate window for consumer {consumer} does not match max_reuse_span"
            )
        for anchor in window:
            stats = by_anchor[str(anchor)]
            if not isinstance(stats, Mapping):
                raise MaskReuseCalibrationError(f"candidate {anchor}->{consumer} must be an object")
            _exact_fields(stats, fields, f"candidate {anchor}->{consumer}")
            yield consumer, anchor, stats


def _invocation_parameters(invocation, *, analytical=False) -> dict[str, Any]:
    """Decode parameters common to a worker request and its persisted capture."""
    if not isinstance(invocation, Mapping):
        raise MaskReuseCalibrationError("capture invocation must be an object")
    _exact_fields(invocation, _INVOCATION_FIELDS, "capture invocation")
    if invocation["capture_schema_version"] != 2:
        raise MaskReuseCalibrationError("capture_schema_version must be 2")

    split = invocation["split"]
    if split not in _SPLITS:
        raise MaskReuseCalibrationError("capture split must be calibration or heldout")
    partition = invocation["partition"]
    if partition not in _PARTITIONS:
        raise MaskReuseCalibrationError("capture partition must be development or outer_test")
    expected_split = "calibration" if partition == "development" else "heldout"
    if split != expected_split:
        raise MaskReuseCalibrationError("capture split and partition disagree")
    raw_fold = invocation["inner_fold"]
    if partition == "development":
        inner_fold = _integer(raw_fold, "inner_fold")
    elif raw_fold is not None:
        raise MaskReuseCalibrationError("outer_test capture must have null inner_fold")
    else:
        inner_fold = None
    minimum = _integer(invocation["min_kv_tokens"], "min_kv_tokens", minimum=1)
    maximum = invocation["max_kv_tokens"]
    if maximum is not None:
        maximum = _integer(maximum, "max_kv_tokens", minimum=minimum)
    sample_length = _integer(invocation["sample_length"], "sample_length", minimum=1)

    target = _float_hex(invocation["target_sparsity_hex"], "target_sparsity_hex")
    threshold_log2 = _float_hex(invocation["threshold_log2_hex"], "threshold_log2_hex")
    threshold_lambda = _float_hex(invocation["threshold_lambda_hex"], "threshold_lambda_hex")
    if not 0.0 < target < 1.0:
        raise MaskReuseCalibrationError("target_sparsity must be in (0, 1)")
    if not analytical and (threshold_log2 >= 0.0 or not 0.0 < threshold_lambda < 1.0):
        raise MaskReuseCalibrationError("threshold must be in (0, 1)")
    if not threshold_pair_matches(threshold_log2, threshold_lambda):
        raise MaskReuseCalibrationError("threshold lambda and log2 fields disagree")
    expected_geometry = _geometry(invocation["expected_geometry"], "expected_geometry")

    if expected_geometry["kv_tokens"] != sample_length:
        raise MaskReuseCalibrationError("capture geometry does not match its invocation")
    return {
        "split": split,
        "partition": partition,
        "inner_fold": inner_fold,
        "min_kv_tokens": minimum,
        "max_kv_tokens": maximum,
        "target_sparsity": target,
        "sample_length": sample_length,
        "threshold_log2": threshold_log2,
        "threshold_lambda": threshold_lambda,
        "geometry": expected_geometry,
    }


def _measured_fields(raw, expected_geometry) -> dict[str, Any]:
    """Check measured geometry and per-head statistics before merging or fitting."""
    observed_geometry = _geometry(raw["geometry"], "geometry")
    if expected_geometry != observed_geometry:
        raise MaskReuseCalibrationError("capture geometry does not match its invocation")
    global_num_heads = _integer(raw["global_num_heads"], "global_num_heads", minimum=1)
    eligible_tiles = _integer(raw["eligible_tiles"], "eligible_tiles", minimum=1)
    if eligible_tiles != _eligible_tiles(observed_geometry):
        raise MaskReuseCalibrationError(
            "eligible_tiles does not match 128x128 bottom-right causal geometry"
        )

    raw_anchors = raw["anchor_stats_by_layer"]
    if not isinstance(raw_anchors, Mapping) or not raw_anchors:
        raise MaskReuseCalibrationError("anchor_stats_by_layer must be non-empty")
    anchors: dict[int, AnchorLayerStats] = {}
    for raw_layer, raw_stats in raw_anchors.items():
        layer = _canonical_layer_key(raw_layer, "anchor_stats_by_layer")
        if not isinstance(raw_stats, Mapping):
            raise MaskReuseCalibrationError(f"anchor_stats_by_layer[{layer}] must be an object")
        _exact_fields(raw_stats, _ANCHOR_FIELDS, f"anchor_stats_by_layer[{layer}]")
        retained_raw = raw_stats["retained_tiles"]
        dropped_raw = raw_stats["dropped_mass"]
        if not isinstance(retained_raw, list) or not isinstance(dropped_raw, list):
            raise MaskReuseCalibrationError(f"anchor_stats_by_layer[{layer}] must use arrays")
        if len(retained_raw) != global_num_heads or len(dropped_raw) != global_num_heads:
            raise MaskReuseCalibrationError(
                f"anchor_stats_by_layer[{layer}] does not cover all global heads"
            )
        retained = tuple(
            _integer(value, f"anchor {layer} retained[{head}]")
            for head, value in enumerate(retained_raw)
        )
        if any(value > eligible_tiles for value in retained):
            raise MaskReuseCalibrationError(f"anchor {layer} retained tiles exceed eligible")
        dropped = tuple(
            _number(value, f"anchor {layer} dropped[{head}]", minimum=0.0, maximum=1.0)
            for head, value in enumerate(dropped_raw)
        )
        anchors[layer] = AnchorLayerStats(retained, dropped)
    return {
        "geometry": observed_geometry,
        "global_num_heads": global_num_heads,
        "eligible_tiles": eligible_tiles,
        "anchor_stats_by_layer": dict(sorted(anchors.items())),
    }
