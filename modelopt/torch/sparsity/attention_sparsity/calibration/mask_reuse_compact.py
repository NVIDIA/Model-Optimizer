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

"""Streaming selector for compact mask-reuse capture JSONL.

One compact record stores the anchor vectors and consumer ``[H, H]`` risk
matrices for a single prompt and target sparsity.  The selector makes three
semantic passes (validation, calibration selection, frozen-policy evaluation)
and hashes the exact file bytes before and after selection/evaluation to detect
concurrent mutation. Selection retains development risk matrices long enough to
optimize the worst prompt under the requested BMM1 target; held-out captures
remain evaluation-only.
"""

from __future__ import annotations

import json
import math
import time
import unicodedata
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pulp

import modelopt

from ._artifacts import _unique_object
from .analytical_dense import validate_analytical_dense
from .capture_provenance import capture_deployment_geometry
from .checkpoint_manifest import VerifiedCheckpointManifest
from .mask_reuse import (
    _CALIBRATION_PROTOCOL,
    _DEPLOYMENT_GEOMETRY_CONTRACT,
    AnchorLayerStats,
    Bucket,
    ConsumerHead,
    MaskReuseCalibrationError,
    _AnchorEvaluation,
    _bucket_key,
    _canonical_evidence,
    _capture_fingerprint_owner,
    _Choice,
    _donor_head_candidates,
    _DonorOption,
    _dropped_mass_matrix,
    _integer,
    _normalize_topology,
    _number,
    _pareto_donor_options,
    _ReuseEvaluation,
    _risk_variant,
    _Selection,
    _sha256,
    _validate_donor_head_mode,
    _validate_shared_prefix_provenance,
    canonical_prefill_threshold_scale_factor,
)
from .mask_reuse_contracts import (
    _SPLITS,
    _canonical_layer_key,
    _exact_fields,
    _invocation_parameters,
    _measured_fields,
    _prefill_log2,
    required_skipped_tiles,
    threshold_pair_matches,
    validate_context_buckets,
    validate_model_geometry,
)
from .mask_reuse_reduction import _PRICE_REDUCTION, _BucketTables, _layout_start, _PricedRelaxation
from .mask_reuse_search import _PolicySearch, _RefitIncumbent, _selected_binary_keys
from .mask_reuse_solver import (
    DEFAULT_REFIT_TIME_LIMIT_SECONDS,
    MaskReuseSolverConfig,
    _SolverSession,
)

__all__ = [
    "CompactMaskReuseCapture",
    "CompactMaskReuseCaptureSource",
    "calibrate_compact_mask_reuse_policy",
    "load_compact_mask_reuse_captures",
]

_CAPTURE_FIELDS = frozenset(
    {
        "compact_capture_schema_version",
        "invocation",
        "geometry",
        "global_num_heads",
        "eligible_tiles",
        "anchor_stats_by_layer",
        "consumer_layers",
    }
)


_CONSUMER_FIELDS = frozenset({"anchor_layer", "dropped_mass"})


_MONOTONIC_ATOL = 1e-7


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise MaskReuseCalibrationError(f"{label} must be a non-empty string")
    if unicodedata.normalize("NFC", value) != value or any(
        ord(character) < 32 for character in value
    ):
        raise MaskReuseCalibrationError(f"{label} must be NFC text without control characters")
    return value


@dataclass(frozen=True, slots=True)
class CompactConsumerStats:
    """One consumer layer's global consumer-by-donor dropped-mass matrix."""

    anchor_layer: int
    dropped_mass: Sequence[Sequence[float]]


@dataclass(frozen=True, slots=True)
class _Capture:
    model: str
    checkpoint_manifest_sha256: str
    split: str
    partition: str
    inner_fold: int | None
    prompt_id: str
    source: str
    source_group_sha256: str
    source_capture_sha256: str
    min_kv_tokens: int
    max_kv_tokens: int | None
    target_sparsity: float
    sample_length: int
    threshold_log2: float
    threshold_lambda: float
    geometry: Mapping[str, int]
    global_num_heads: int
    eligible_tiles: int

    @property
    def bucket(self) -> Bucket:
        """Return this capture's context bounds."""
        return self.min_kv_tokens, self.max_kv_tokens


def _capture_fields(raw, version_field, expected, label) -> dict[str, Any]:
    analytical = validate_analytical_dense(raw, version_field=version_field)
    _exact_fields(raw, expected | ({"analytical_dense"} if analytical else set()), label)
    if raw[version_field] not in ((1, 2) if analytical else (1,)):
        raise MaskReuseCalibrationError(f"unsupported {version_field}")
    invocation = raw["invocation"]

    params = _invocation_parameters(invocation, analytical=analytical)
    if type(invocation["capture_schema_version"]) is not int:
        raise MaskReuseCalibrationError("capture_schema_version must be 2")
    length, maximum = params["sample_length"], params["max_kv_tokens"]
    if length < params["min_kv_tokens"] or (maximum is not None and length > maximum):
        raise MaskReuseCalibrationError("sample_length lies outside its context bucket")
    measured = _measured_fields(raw, params["geometry"])

    return {
        "model": _text(invocation["model"], "model"),
        "checkpoint_manifest_sha256": _sha256(
            invocation["checkpoint_manifest_sha256"], "checkpoint_manifest_sha256"
        ),
        **params,
        **measured,
        "prompt_id": _text(invocation["prompt_id"], "prompt_id"),
        "source": _text(invocation["source"], "source"),
        "source_group_sha256": _sha256(invocation["source_group_sha256"], "source_group_sha256"),
        "source_capture_sha256": _sha256(
            invocation["source_capture_sha256"], "source_capture_sha256"
        ),
    }


@dataclass(frozen=True, slots=True)
class CompactMaskReuseCapture(_Capture):
    """One prompt/target capture decoded without expanding candidate rows."""

    anchor_stats_by_layer: Mapping[int, AnchorLayerStats]
    consumer_layers: Mapping[int, CompactConsumerStats]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> CompactMaskReuseCapture:
        """Parse one strict compact-capture object."""
        data = _capture_fields(
            raw, "compact_capture_schema_version", _CAPTURE_FIELDS, "compact capture"
        )
        raw_consumers = raw["consumer_layers"]
        if not isinstance(raw_consumers, Mapping):
            raise MaskReuseCalibrationError("consumer_layers must be an object")
        consumers: dict[int, CompactConsumerStats] = {}
        for raw_layer, raw_stats in raw_consumers.items():
            layer = _canonical_layer_key(raw_layer, "consumer_layers")
            if not isinstance(raw_stats, Mapping):
                raise MaskReuseCalibrationError(f"consumer_layers[{layer}] must be an object")
            _exact_fields(raw_stats, _CONSUMER_FIELDS, f"consumer_layers[{layer}]")
            anchor = _integer(raw_stats["anchor_layer"], f"consumer_layers[{layer}].anchor")
            matrix = _dropped_mass_matrix(
                raw_stats["dropped_mass"],
                heads=data["global_num_heads"],
                label=f"consumer_layers[{layer}]",
            )
            consumers[layer] = CompactConsumerStats(anchor, matrix)
        return cls(**data, consumer_layers=dict(sorted(consumers.items())))

    def _matrix_pairs(self, previous):
        for layer, stats in self.consumer_layers.items():
            yield (
                layer,
                stats.anchor_layer,
                stats.dropped_mass,
                previous.consumer_layers[layer].dropped_mass,
            )


_reject_duplicate_json_keys = _unique_object(MaskReuseCalibrationError)


@dataclass(frozen=True, slots=True)
class _CaptureSource:
    path: Path

    def _read(self, decode, label):
        seen = False
        with self.path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                seen = True
                try:
                    raw = json.loads(line, object_pairs_hook=_reject_duplicate_json_keys)
                    if not isinstance(raw, dict):
                        raise MaskReuseCalibrationError(f"{label} must be an object")
                    yield decode(raw)
                except json.JSONDecodeError as error:
                    raise MaskReuseCalibrationError(
                        f"line {line_number}: invalid JSON: {error.msg}"
                    ) from error
                except MaskReuseCalibrationError as error:
                    raise MaskReuseCalibrationError(f"line {line_number}: {error}") from error
        if not seen:
            raise MaskReuseCalibrationError(f"{label} input is empty")

    def sha256(self) -> str:
        """Hash exact file bytes without loading the capture bundle."""
        digest = sha256()
        with self.path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class CompactMaskReuseCaptureSource(_CaptureSource):
    """Re-iterable JSONL input for fixed-layout calibration."""

    topology: Mapping[str, object] | None = None
    discovery_span: int | None = None

    def __iter__(self) -> Iterator[CompactMaskReuseCapture]:
        yield from self._read(self._decode, "compact capture")

    def _decode(self, raw):
        if "topology_discovery_capture_schema_version" not in raw:
            if self.discovery_span is not None:
                raise MaskReuseCalibrationError(
                    "discovery manifest requires discovery capture rows"
                )
            return CompactMaskReuseCapture.from_mapping(raw)
        # Discovery shares compact parsing helpers, so defer this circular import.
        from .mask_reuse_topology import TopologyDiscoveryCapture

        if self.topology is None:
            raise MaskReuseCalibrationError("discovery captures require an explicit topology")
        anchors, nearest = _normalize_topology(self.topology)
        original = TopologyDiscoveryCapture.from_mapping(raw)
        if self.discovery_span is not None and original.max_reuse_span != self.discovery_span:
            raise MaskReuseCalibrationError("discovery reuse span differs from the manifest")
        if tuple(nearest) != original.attention_layers:
            raise MaskReuseCalibrationError("projection topology differs from capture layer set")
        consumers = {}
        for layer, anchor in nearest.items():
            if layer == anchor:
                continue
            candidates = original.consumer_candidates_by_layer.get(layer, {})
            if anchor not in candidates:
                raise MaskReuseCalibrationError("projection donor is outside captured reuse span")
            consumers[layer] = CompactConsumerStats(anchor, candidates[anchor])
        # Reuse the already verified matrices instead of serializing and validating them again.
        return CompactMaskReuseCapture(
            **{field.name: getattr(original, field.name) for field in fields(_Capture)},
            anchor_stats_by_layer={
                layer: original.anchor_stats_by_layer[layer] for layer in anchors
            },
            consumer_layers=consumers,
        )


def load_compact_mask_reuse_captures(
    path: str | Path, *, topology=None, discovery_span=None
) -> CompactMaskReuseCaptureSource:
    """Return a lazy, re-iterable compact-capture source."""
    source = CompactMaskReuseCaptureSource(Path(path), topology, discovery_span)
    if not source.path.is_file():
        raise MaskReuseCalibrationError(f"compact capture file does not exist: {source.path}")
    return source


def _validate_threshold(capture: _Capture, fit: Mapping[str, object]) -> None:
    params = fit["prefill"]
    assert isinstance(params, Mapping)
    lower = params.get("min_observed_sparsity")
    upper = params.get("max_observed_sparsity")
    if (lower is not None and capture.target_sparsity < float(lower)) or (
        upper is not None and capture.target_sparsity > float(upper)
    ):
        raise MaskReuseCalibrationError(
            f"target_sparsity={capture.target_sparsity} is outside the vanilla fit range"
        )
    expected_log2 = _prefill_log2(params, capture.target_sparsity, capture.sample_length)
    if capture.threshold_log2.hex() != expected_log2.hex():
        raise MaskReuseCalibrationError("capture threshold_log2 differs from vanilla fit")
    if not threshold_pair_matches(expected_log2, capture.threshold_lambda):
        raise MaskReuseCalibrationError("capture threshold_lambda differs from vanilla fit")


def _capture_order_key(capture: _Capture) -> tuple[object, ...]:
    return (
        capture.min_kv_tokens,
        math.inf if capture.max_kv_tokens is None else capture.max_kv_tokens,
        _SPLITS.index(capture.split),
        capture.prompt_id,
        capture.target_sparsity,
    )


def _validate_monotonic_pair(previous, current):
    identity = (current.bucket, current.split, current.prompt_id)
    if identity != (previous.bucket, previous.split, previous.prompt_id):
        return
    if current.threshold_log2 >= 0:
        # The explicitly tagged native-dense branch resets savings/risk to zero.
        return
    for layer, stats in current.anchor_stats_by_layer.items():
        prior = previous.anchor_stats_by_layer[layer]
        if any(a > b for a, b in zip(stats.retained_tiles, prior.retained_tiles, strict=True)):
            raise MaskReuseCalibrationError(
                f"anchor {layer} retained counts increase with target sparsity"
            )
        if any(
            a + _MONOTONIC_ATOL < b
            for a, b in zip(stats.dropped_mass, prior.dropped_mass, strict=True)
        ):
            raise MaskReuseCalibrationError(
                f"anchor {layer} dropped mass decreases with target sparsity"
            )
    for consumer, anchor, matrix, previous_matrix in current._matrix_pairs(previous):
        if any(
            current_value + _MONOTONIC_ATOL < previous_value
            for current_row, previous_row in zip(matrix, previous_matrix, strict=True)
            for current_value, previous_value in zip(current_row, previous_row, strict=True)
        ):
            raise MaskReuseCalibrationError(
                f"candidate {anchor}->{consumer} dropped mass decreases with target sparsity"
            )


def _validate_records(source, fit, allow_same_group_prefixes, *, geometry_rows=None):
    split_buckets: dict[str, set[Bucket]] = defaultdict(set)
    prompts: dict[tuple[Bucket, str], set[str]] = defaultdict(set)
    menus: dict[tuple[Bucket, str, str], set[float]] = defaultdict(set)
    fingerprint_owner = {}
    prompt_source_rows = {}
    split_prompt_ids: dict[str, set[str]] = defaultdict(set)
    prompt_buckets = {}
    split_fingerprints: dict[str, set[str]] = defaultdict(set)
    group_assignments = {}
    fingerprint_groups = {}
    capture_count = analytical_dense_count = 0
    previous = None
    for capture in source:
        capture_count += 1
        analytical_dense_count += capture.threshold_log2 >= 0
        _validate_threshold(capture, fit)
        if previous is not None:
            if _capture_order_key(capture) <= _capture_order_key(previous):
                raise MaskReuseCalibrationError("capture records are not in canonical order")
            if (capture.model, capture.checkpoint_manifest_sha256, capture.global_num_heads) != (
                previous.model,
                previous.checkpoint_manifest_sha256,
                previous.global_num_heads,
            ):
                raise MaskReuseCalibrationError(
                    "captures must use one model, checkpoint, and head count"
                )
            _validate_monotonic_pair(previous, capture)
        key = capture.bucket, capture.split, capture.prompt_id
        targets = menus[key]
        if capture.target_sparsity in targets:
            raise MaskReuseCalibrationError("duplicate prompt target")
        targets.add(capture.target_sparsity)
        if len(targets) > 1:
            # The canonical order puts all targets of a prompt next to one another.
            for name in (
                "source",
                "source_group_sha256",
                "partition",
                "inner_fold",
                "source_capture_sha256",
                "sample_length",
                "geometry",
                "eligible_tiles",
            ):
                if getattr(previous, name) != getattr(capture, name):
                    raise MaskReuseCalibrationError(
                        "prompt metadata differs across target sparsities"
                    )
            previous = capture
            continue
        previous = capture
        split_buckets[capture.split].add(capture.bucket)
        prompts[(capture.bucket, capture.split)].add(capture.prompt_id)
        split_prompt_ids[capture.split].add(capture.prompt_id)
        prompt_identity = (capture.split, capture.prompt_id)
        if prompt_buckets.setdefault(prompt_identity, capture.bucket) != capture.bucket:
            raise MaskReuseCalibrationError("a prompt ID is assigned to multiple context buckets")
        split_fingerprints[capture.split].add(capture.source_capture_sha256)
        assignment = (capture.partition, capture.inner_fold)
        previous_assignment = group_assignments.setdefault(capture.source_group_sha256, assignment)
        if previous_assignment != assignment:
            raise MaskReuseCalibrationError(
                "one source group is assigned to multiple partitions or inner folds"
            )
        previous_group = fingerprint_groups.setdefault(
            capture.source_capture_sha256, capture.source_group_sha256
        )
        if previous_group != capture.source_group_sha256:
            raise MaskReuseCalibrationError(
                "one rendered source capture is assigned to multiple source groups"
            )
        owner_key = (capture.split, capture.source_capture_sha256)
        owner = _capture_fingerprint_owner(capture, allow_same_group_prefixes)
        if fingerprint_owner.setdefault(owner_key, owner) != owner:
            raise MaskReuseCalibrationError("one source fingerprint names multiple prompt captures")

        row = {
            name: getattr(capture, name)
            for name in (
                "min_kv_tokens",
                "max_kv_tokens",
                "split",
                "prompt_id",
                "source",
                "source_group_sha256",
                "partition",
                "inner_fold",
                "source_capture_sha256",
            )
        }
        prompt_source_rows[key] = row
        if geometry_rows is not None:
            geometry_rows[key] = {
                k: row[k]
                for k in (
                    "split",
                    "prompt_id",
                    "source_capture_sha256",
                    "min_kv_tokens",
                    "max_kv_tokens",
                )
            }
            geometry_rows[key].update(capture.geometry)
    if previous is None or not all(split_buckets[split] for split in _SPLITS):
        raise MaskReuseCalibrationError("captures require calibration and heldout splits")
    if split_prompt_ids["calibration"] & split_prompt_ids["heldout"]:
        raise MaskReuseCalibrationError("prompt IDs overlap calibration and heldout splits")
    if split_fingerprints["calibration"] & split_fingerprints["heldout"]:
        raise MaskReuseCalibrationError("source captures overlap calibration and heldout splits")
    if split_buckets["calibration"] != split_buckets["heldout"]:
        raise MaskReuseCalibrationError("heldout context buckets must match calibration buckets")
    buckets = tuple(sorted(split_buckets["calibration"], key=_bucket_key))
    try:
        validate_context_buckets(buckets)
    except ValueError as error:
        raise MaskReuseCalibrationError(str(error)) from error
    canonical_menus: dict[Bucket, tuple[float, ...]] = {}
    for bucket in buckets:
        calibration_prompts = sorted(prompts[(bucket, "calibration")])
        menu = menus[(bucket, "calibration", calibration_prompts[0])]
        for split in _SPLITS:
            for prompt in prompts[(bucket, split)]:
                if menus[(bucket, split, prompt)] != menu:
                    raise MaskReuseCalibrationError("target-sparsity menu differs across prompts")
        canonical_menus[bucket] = tuple(sorted(menu))

    return {
        "model": previous.model,
        "checkpoint_manifest_sha256": previous.checkpoint_manifest_sha256,
        "global_num_heads": previous.global_num_heads,
        "buckets": buckets,
        "prompts": {key: tuple(sorted(value)) for key, value in prompts.items()},
        "menus": canonical_menus,
        "prompt_sources": tuple(
            prompt_source_rows[key] for key in sorted(prompt_source_rows, key=str)
        ),
        "calibration_prompt_ids": tuple(sorted(split_prompt_ids["calibration"])),
        "heldout_prompt_ids": tuple(sorted(split_prompt_ids["heldout"])),
        "capture_count": capture_count,
        "analytical_dense_count": analytical_dense_count,
    }


@dataclass(frozen=True, slots=True)
class _CaptureDataset:
    model: str
    checkpoint_manifest_sha256: str
    global_num_heads: int
    buckets: tuple[Bucket, ...]
    prompts: Mapping[tuple[Bucket, str], tuple[str, ...]]
    menus: Mapping[Bucket, tuple[float, ...]]
    prompt_sources: tuple[Mapping[str, object], ...]
    calibration_prompt_ids: tuple[str, ...]
    heldout_prompt_ids: tuple[str, ...]
    capture_count: int
    analytical_dense_count: int

    def validate_inputs(self, checkpoint, layers, allow_prefixes, source):
        if any(hi is None for _, hi in self.buckets):
            raise MaskReuseCalibrationError(
                "calibration context ranges require finite maximum lengths"
            )
        if self.checkpoint_manifest_sha256 != checkpoint.sha256 or self.model != checkpoint.model:
            raise MaskReuseCalibrationError(
                "capture model or digest differs from verified checkpoint"
            )
        validate_model_geometry(checkpoint, layers, self.global_num_heads)
        _validate_shared_prefix_provenance(allow_prefixes, source, self.buckets)

    def provenance(self, schema, input_sha256, source):
        result = {
            "input_capture_count": self.capture_count,
            "canonical_input_sha256": input_sha256,
            "calibration_prompt_ids": list(self.calibration_prompt_ids),
            "heldout_prompt_ids": list(self.heldout_prompt_ids),
            "prompt_sources": list(self.prompt_sources),
            "selection_split": "calibration",
            "evaluation_split": "heldout",
        }
        if source is not None:
            result["source"] = dict(source)
        dense = self.analytical_dense_count
        if dense:
            result["input_capture_schema_versions"] = [2] if dense == self.capture_count else [1, 2]
            result["analytical_dense_capture_count"] = dense
        else:
            result[schema] = 1
        return result


@dataclass(frozen=True, slots=True)
class _Dataset(_CaptureDataset):
    anchors: tuple[int, ...]
    nearest: Mapping[int, int]
    consumer_layers: tuple[int, ...]
    targets: tuple[ConsumerHead, ...]
    deployment_geometry: Mapping[str, object]


def _validate_dataset(
    source: CompactMaskReuseCaptureSource,
    *,
    fit: Mapping[str, object],
    anchors: tuple[int, ...],
    nearest: Mapping[int, int],
    allow_same_group_prefixes: bool = False,
) -> _Dataset:
    expected_anchor_set = set(anchors)
    consumer_to_anchor = {layer: anchor for layer, anchor in nearest.items() if layer != anchor}
    expected_consumer_set = set(consumer_to_anchor)

    def records():
        for capture in source:
            if set(capture.anchor_stats_by_layer) != expected_anchor_set:
                raise MaskReuseCalibrationError(
                    "compact capture does not cover every topology anchor"
                )
            if set(capture.consumer_layers) != expected_consumer_set:
                raise MaskReuseCalibrationError("compact capture does not cover every reuse layer")
            for layer, stats in capture.consumer_layers.items():
                if stats.anchor_layer != consumer_to_anchor[layer]:
                    raise MaskReuseCalibrationError(
                        f"consumer layer {layer} does not match the explicit topology"
                    )
            yield capture

    observations: dict[tuple[Bucket, str, str], dict[str, object]] = {}
    metadata = _validate_records(
        records(), fit, allow_same_group_prefixes, geometry_rows=observations
    )
    global_num_heads = metadata["global_num_heads"]
    consumer_layers = tuple(sorted(expected_consumer_set))
    targets = tuple((layer, head) for layer in consumer_layers for head in range(global_num_heads))
    return _Dataset(
        **metadata,
        anchors=anchors,
        nearest=nearest,
        consumer_layers=consumer_layers,
        targets=targets,
        deployment_geometry={
            "contract": dict(_DEPLOYMENT_GEOMETRY_CONTRACT),
            "observations": [observations[key] for key in sorted(observations, key=str)],
        },
    )


@dataclass(slots=True)
class _SelectionAccumulator:
    prompt_mass: Mapping[float, dict[str, np.ndarray]]
    retained_by_anchor: Mapping[float, np.ndarray]
    eligible_sum: dict[float, int]
    anchor_evaluation: Mapping[float, _AnchorEvaluation]
    anchor_risks: Mapping[float, dict[str, tuple[float, ...]]]


def _prior_assignments(candidate, dataset):
    assignments = {}
    seen = set()
    layers = {str(layer) for layer in dataset.consumer_layers}
    for policy in candidate["context_policies"]:
        bucket = (policy["min_kv_tokens"], policy["max_kv_tokens"])
        if bucket not in dataset.buckets or bucket in seen:
            raise MaskReuseCalibrationError(
                "prior candidate has unknown or duplicate context range"
            )
        seen.add(bucket)
        if policy.get("exact") is True:
            continue
        target = policy["target_sparsity"]
        maps, fallback = policy["headmaps"], policy["fallback_heads"]
        if target not in dataset.menus[bucket] or set(maps) != layers or set(fallback) != layers:
            raise MaskReuseCalibrationError("prior candidate has invalid target or consumer layers")
        selected = {}
        for layer in dataset.consumer_layers:
            donors = maps[str(layer)]
            dense = fallback[str(layer)]
            heads = dataset.global_num_heads
            if (
                len(donors) != heads
                or any(type(d) is not int or not 0 <= d < heads for d in donors)
                or any(type(h) is not int or not 0 <= h < heads for h in dense)
                or len(set(dense)) != len(dense)
            ):
                raise MaskReuseCalibrationError("prior candidate has invalid head map")
            for head, donor in enumerate(donors):
                selected[layer, head] = -1 if head in dense else donor
        assignments[bucket, target] = selected
    if len(seen) != len(dataset.buckets):
        raise MaskReuseCalibrationError("prior candidate does not cover the capture ranges")
    return assignments


def _selection_pass(
    source: CompactMaskReuseCaptureSource,
    dataset: _Dataset,
    *,
    max_anchor_dropped_mass: float | None,
    target_bmm1_skip_ratio: float,
    anchor_report_threshold: float = 0.02,
    solver_session: _SolverSession | None = None,
    donor_head_mode: str = "calibrated",
    previous_ranges=None,
) -> dict[Bucket, _Selection]:
    session = solver_session or _SolverSession()
    consumer_index = {layer: index for index, layer in enumerate(dataset.consumer_layers)}
    anchor_index = {layer: index for index, layer in enumerate(dataset.anchors)}
    accumulators: dict[Bucket, _SelectionAccumulator] = {}
    for bucket in dataset.buckets:
        menus = dataset.menus[bucket]
        accumulators[bucket] = _SelectionAccumulator(
            prompt_mass={target: {} for target in menus},
            retained_by_anchor={
                target: np.zeros((len(dataset.anchors), dataset.global_num_heads), dtype=np.int64)
                for target in menus
            },
            eligible_sum=dict.fromkeys(menus, 0),
            anchor_evaluation={target: _AnchorEvaluation() for target in menus},
            anchor_risks={target: {} for target in menus},
        )
    for capture in source:
        if capture.split != "calibration":
            continue
        accumulator = accumulators[capture.bucket]
        target = capture.target_sparsity
        accumulator.eligible_sum[target] += capture.eligible_tiles
        for layer, stats in capture.anchor_stats_by_layer.items():
            accumulator.retained_by_anchor[target][anchor_index[layer]] += np.asarray(
                stats.retained_tiles, dtype=np.int64
            )
        evaluation = accumulator.anchor_evaluation[target]
        dropped = [
            value
            for stats in capture.anchor_stats_by_layer.values()
            for value in stats.dropped_mass
        ]
        accumulator.anchor_risks[target][capture.prompt_id] = tuple(dropped)
        evaluation.record(
            dropped,
            capture.eligible_tiles * len(dropped),
            sum(sum(stats.retained_tiles) for stats in capture.anchor_stats_by_layer.values()),
            anchor_report_threshold if max_anchor_dropped_mass is None else max_anchor_dropped_mass,
        )

        for layer, stats in capture.consumer_layers.items():
            if capture.prompt_id not in accumulator.prompt_mass[target]:
                accumulator.prompt_mass[target][capture.prompt_id] = np.empty(
                    (
                        len(dataset.consumer_layers),
                        dataset.global_num_heads,
                        dataset.global_num_heads,
                    ),
                    dtype=np.float64,
                )
            accumulator.prompt_mass[target][capture.prompt_id][consumer_index[layer]] = np.asarray(
                stats.dropped_mass, dtype=np.float64
            )

    def donor_options(
        accumulator: _SelectionAccumulator,
        *,
        target: float,
        layer: int,
        head: int,
        retained: np.ndarray,
        prompts: tuple[str, ...],
        preserve_donor=None,
    ) -> tuple[_DonorOption, ...]:
        options = [
            _DonorOption(
                _Choice(0, True, accumulator.eligible_sum[target]),
                0,
                tuple(0.0 for _ in prompts),
            )
        ]
        layer_row = consumer_index[layer]
        for donor in _donor_head_candidates(donor_head_mode, head, dataset.global_num_heads):
            retained_tiles = int(retained[donor])
            options.append(
                _DonorOption(
                    _Choice(donor, False, retained_tiles),
                    accumulator.eligible_sum[target] - retained_tiles,
                    tuple(
                        float(accumulator.prompt_mass[target][prompt][layer_row, head, donor])
                        for prompt in prompts
                    ),
                )
            )
        kept = _pareto_donor_options(options)
        if preserve_donor is not None:
            match = next(
                (
                    o
                    for o in options
                    if o.choice.fallback == (preserve_donor < 0)
                    and (preserve_donor < 0 or o.choice.donor_head == preserve_donor)
                ),
                None,
            )
            if match is None:
                raise MaskReuseCalibrationError(
                    "prior candidate uses a donor excluded from this refit"
                )
            if match not in kept:
                kept = (*kept, match)
        return kept

    def make_menus(accumulator, target, prompts, prior=None):
        for layer in dataset.consumer_layers:
            retained = accumulator.retained_by_anchor[target][anchor_index[dataset.nearest[layer]]]
            for head in range(dataset.global_num_heads):
                yield (
                    (layer, head),
                    donor_options(
                        accumulator,
                        target=target,
                        layer=layer,
                        head=head,
                        retained=retained,
                        prompts=prompts,
                        preserve_donor=None if prior is None else prior[layer, head],
                    ),
                )

    heads = len(dataset.nearest) * dataset.global_num_heads

    reducing = (
        _PRICE_REDUCTION and session.config.backend == "highs" and bool(dataset.consumer_layers)
    )
    # A fixed layout is one anchor path, so discovery's priced relaxation applies to it
    # unchanged: a consumer's table sits at its anchor's position and its offset from it.
    position = {layer: index for index, layer in enumerate(sorted(dataset.nearest))}
    starts = [position[anchor] for anchor in dataset.anchors]
    stops = [*starts[1:], len(position)]
    span = max(stop - start for start, stop in zip(starts, stops)) - 1
    edge_allowed = np.zeros((len(position), span + 1), dtype=bool)
    edge_allowed[starts, [stop - start - 1 for start, stop in zip(starts, stops)]] = True
    where = {
        layer: (position[anchor], position[layer] - position[anchor] - 1)
        for layer, anchor in dataset.nearest.items()
        if layer != anchor
    }
    donor_allowed = (
        None if donor_head_mode == "calibrated" else np.eye(dataset.global_num_heads, dtype=bool)
    )

    def layout_tables(accumulator, target, prompts, required):
        count = dataset.global_num_heads
        risk = np.zeros((len(prompts), len(position), span, count, count))
        anchor = np.zeros((len(prompts), len(position)))
        for row, prompt in enumerate(prompts):
            mass = accumulator.prompt_mass[target][prompt]
            for layer, (start, offset) in where.items():
                risk[row, start, offset] = mass[consumer_index[layer]]
            if max_anchor_dropped_mass is None:
                # Every policy uses every anchor, so only their total matters.
                anchor[row, starts[0]] = sum(accumulator.anchor_risks[target][prompt])
        skipped = np.zeros((len(position), count), dtype=np.int64)
        skipped[starts] = accumulator.eligible_sum[target] - accumulator.retained_by_anchor[target]
        return _BucketTables(
            risk=risk,
            anchor=anchor,
            skipped=skipped,
            required=required,
            eligible=accumulator.eligible_sum[target],
        )

    def priced_start(incumbent, table, work_limit, remaining_seconds, tolerance):
        """Offer the incumbent the assignment that the bound's prices lead to."""
        choice = _layout_start(
            incumbent.menus,
            table.anchor.sum(axis=1),
            table.required,
            work_limit,
            tolerance,
            remaining_seconds,
        )
        if choice is not None:
            incumbent.consider([menu[option] for menu, option in zip(incumbent.menus, choice)])

    def solve_target(
        bucket, target, incumbent, stage_session, phase, keep=None, objective_target=None
    ):
        accumulator = accumulators[bucket]
        prompts = dataset.prompts[(bucket, "calibration")]
        problem = pulp.LpProblem("compact_mask_reuse", pulp.LpMinimize)
        scale = incumbent.risk_scale
        problem._mask_reuse_objective_target = (
            objective_target * scale
            if phase == "risk" and objective_target is not None
            else objective_target
        )
        variables = {}
        options = {}
        prompt_risk_terms = defaultdict(list)
        menus = zip(incumbent.keys, incumbent.menus, strict=True)
        for (layer, head), menu in menus:
            choice_variables = []
            for option_index, option in enumerate(menu):
                if keep is not None and not (
                    keep.fallbacks[0][(*where[layer], head)]
                    if option.choice.fallback
                    else keep.donors[0][(*where[layer], head, option.choice.donor_head)]
                ):
                    continue
                key = (layer, head, option_index)
                variable = pulp.LpVariable(
                    f"choice_{layer}_{head}_{option_index}",
                    lowBound=0,
                    upBound=1,
                    cat="Binary",
                )
                variables[key] = variable
                options[key] = option
                choice_variables.append(variable)
                for prompt, risk in zip(prompts, option.risk_by_prompt, strict=True):
                    prompt_risk_terms[prompt].append((risk * scale) * variable)
            if not choice_variables:
                # The reduction leaves this head no option: no policy is within its limit.
                return False
            problem += pulp.lpSum(choice_variables) == 1, f"choose_{layer}_{head}"

        def observe_assignment():
            keys = _selected_binary_keys(variables)
            if keys is None or len(keys) != len(incumbent.keys):
                return
            if any(key[:2] != expected for key, expected in zip(keys, incumbent.keys, strict=True)):
                return
            incumbent.consider([options[key] for key in keys])

        problem._mask_reuse_observe_assignment = observe_assignment

        bmm1_skipped = pulp.lpSum(
            options[key].bmm1_skipped_tiles * variable for key, variable in variables.items()
        )
        retained_reuse = pulp.lpSum(
            options[key].choice.retained_tiles * variable for key, variable in variables.items()
        )
        worst_prompt_risk = pulp.LpVariable("worst_prompt_selection_risk", lowBound=0.0)
        for prompt_index, prompt in enumerate(prompts):
            anchor_risk = (
                sum(accumulator.anchor_risks[target][prompt])
                if max_anchor_dropped_mass is None
                else 0.0
            )
            problem += (
                anchor_risk * scale + pulp.lpSum(prompt_risk_terms[prompt]) <= worst_prompt_risk,
                f"reuse_risk_{prompt_index}",
            )
        problem += bmm1_skipped >= incumbent.required, "minimum_bmm1_skips"
        expression = worst_prompt_risk
        if phase == "cost":
            problem += worst_prompt_risk <= float(incumbent.ceiling) * scale, "global_risk_ceiling"
            expression = retained_reuse
        seed = incumbent.best
        if seed is not None:
            initial = {
                var: 1.0
                for key, var in variables.items()
                if seed.choices[key[:2]] == options[key].choice
            }
            # A reduction below the seed's own value can omit some of its choices.
            if len(initial) == len(incumbent.keys):
                initial[worst_prompt_risk] = float(seed.risk_objective) * scale
                problem._mask_reuse_initial_values = initial
        # Pricing, exact replay and cross-target comparisons all use unscaled mass.
        try:
            return stage_session.minimize(problem, expression, phase)
        finally:
            if phase == "risk" and scale != 1.0:
                for record in stage_session.records:
                    for field in ("primal_bound", "dual_bound", "assignment_objective"):
                        if field in record:
                            record[field] /= scale

    selections = {}
    for bucket in dataset.buckets:
        started = time.monotonic()
        accumulator = accumulators[bucket]
        prompts = dataset.prompts[(bucket, "calibration")]

        def remaining_seconds(started=started):
            return session.config.time_limit_seconds - (time.monotonic() - started)

        search = _PolicySearch(session, heads, remaining_seconds)
        frontier = search.rows
        refits = {}

        for target in dataset.menus[bucket]:
            anchors = [accumulator.anchor_risks[target][prompt] for prompt in prompts]
            safe = max_anchor_dropped_mass is None or all(
                sum(map(Fraction, values)) <= Fraction(max_anchor_dropped_mass) * len(values)
                for values in anchors
            )
            eligible = accumulator.eligible_sum[target] * heads
            frontier[target] = {
                "target_sparsity": target,
                "anchor_safe": safe,
                "target_bmm1_skip_ratio": target_bmm1_skip_ratio,
                "target_bmm1_skip_ratio_feasible": False,
                "anchor_calibration": accumulator.anchor_evaluation[target].to_mapping(),
                "retained_anchor_tiles": accumulator.anchor_evaluation[target].retained_tiles,
            }
            if not safe:
                continue
            prior = (previous_ranges or {}).get((bucket, target))
            incumbent = _RefitIncumbent(
                dict(make_menus(accumulator, target, prompts, prior)),
                anchors,
                target,
                eligible,
                required_skipped_tiles(target_bmm1_skip_ratio, eligible),
                heads,
                max_anchor_dropped_mass is None,
            )
            incumbent.initialize()
            if prior is not None:
                incumbent.consider(
                    [
                        next(
                            o
                            for o in menu
                            if (-1 if o.choice.fallback else o.choice.donor_head) == prior[key]
                        )
                        for key, menu in zip(incumbent.keys, incumbent.menus, strict=True)
                    ]
                )
            refits[target] = incumbent
            if incumbent.best is None:
                maximum = incumbent.maximum
                # initialize() keeps the largest saving of a target that cannot be met
                assert maximum is not None
                frontier[target].update(
                    maximum_feasible_bmm1_skipped_tiles=maximum.bmm1_skipped_tiles,
                    maximum_feasible_bmm1_skip_ratio=maximum.bmm1_skipped_tiles / eligible,
                )
                continue
            search.feasible[target] = incumbent.best
            if reducing:
                table = layout_tables(accumulator, target, prompts, incumbent.required)
                relaxed = _PricedRelaxation([table], edge_allowed, donor_allowed)
                if search.price(target, relaxed):
                    priced_start(
                        incumbent,
                        table,
                        relaxed.work_limit,
                        remaining_seconds,
                        search.price_tolerance,
                    )
                    search.feasible[target] = incumbent.best

        def run(target, phase, remaining_stages, ceiling=None):
            incumbent = refits[target]
            if phase == "cost":
                incumbent.ceiling = ceiling
                incumbent.rank = None
                assert incumbent.best is not None
                if incumbent.best.risk_objective > ceiling:
                    incumbent.best = None
                else:
                    retained = sum(c.retained_tiles for c in incumbent.best.choices.values())
                    incumbent.rank = (retained, incumbent.best.risk_objective, ())

            def solve(keep, stage, objective_target=None):
                return solve_target(bucket, target, incumbent, stage, phase, keep, objective_target)

            fixed = frontier[target]["retained_anchor_tiles"] + len(starts) * (
                dataset.global_num_heads * accumulator.eligible_sum[target]
            )
            search.solve_stage(
                target,
                phase,
                remaining_stages,
                solve,
                lambda: incumbent.best,
                ceiling,
                fixed=fixed,
                bucket=bucket,
                target=target,
            )

            if incumbent.best is None:
                search.feasible.pop(target, None)
            else:
                search.feasible[target] = incumbent.best

        selected = search.select(run, refits=refits)
        if selected is not None:
            for target, incumbent in refits.items():
                if incumbent.maximum is not None:
                    continue
                row = frontier[target]
                row["target_bmm1_skip_ratio_feasible"] = True
                policy = incumbent.best
                if policy is None:
                    continue

                retained = sum(c.retained_tiles for c in policy.choices.values())
                cost = 2 * retained + row["retained_anchor_tiles"]
                row.update(
                    combined_tile_cost=cost,
                    retained_reuse_tiles=retained,
                    bmm1_skipped_tiles=policy.bmm1_skipped_tiles,
                    achieved_bmm1_skip_ratio=policy.bmm1_skipped_tiles / policy.bmm1_eligible_tiles,
                    fallback_head_count=sum(c.fallback for c in policy.choices.values()),
                    worst_prompt_model_wide_reuse_dropped_mass=policy.worst_prompt_reuse_dropped_mass,
                )
        elif refits:
            maxima = [i.maximum for i in refits.values() if i.maximum is not None]

            assert len(maxima) == len(refits)  # no target was met, so each kept its largest saving
            selected = max(maxima, key=lambda s: s.bmm1_skipped_tiles)
            selected = replace(selected, target_bmm1_skip_ratio_met=False)
        else:
            target = dataset.menus[bucket][0]
            selected = _Selection(
                None,
                {k: _Choice(0, True, accumulator.eligible_sum[target]) for k in dataset.targets},
                (),
                "no_target_sparsity_satisfied_anchor_calibration_constraint",
                bmm1_eligible_tiles=accumulator.eligible_sum[target] * heads,
                target_bmm1_skip_ratio_met=target_bmm1_skip_ratio == 0,
            )
        selections[bucket] = replace(selected, frontier=tuple(frontier.values()))
    return selections


def _context_policy(bucket, target, consumers, heads, choices, *, joint=False):
    policy = {"min_kv_tokens": bucket[0], "max_kv_tokens": bucket[1]}
    if target is None:
        return {**policy, "exact": True}
    headmaps = {}
    fallback = {}
    for layer in consumers:
        row = [choices[bucket, layer, h] if joint else choices[layer, h] for h in range(heads)]
        headmaps[str(layer)] = [choice.donor_head for choice in row]
        fallback[str(layer)] = [h for h, choice in enumerate(row) if choice.fallback]
    return {**policy, "target_sparsity": target, "headmaps": headmaps, "fallback_heads": fallback}


def _evaluation_pass(
    source,
    dataset,
    policies,
    nearest,
    *,
    anchor_threshold,
    reuse_threshold,
    include_anchor,
    joint=False,
):
    """Replay the exported head maps on both splits and independently certify calibration risk."""
    heads = dataset.global_num_heads
    head_count = len(nearest) * heads
    anchors = [layer for layer, donor in nearest.items() if layer == donor]
    reuse = {key: _ReuseEvaluation() for key in dataset.prompts}
    anchor = {key: _AnchorEvaluation() for key in dataset.prompts}
    risks = {}
    for capture in source:
        bucket = capture.bucket
        policy = policies[bucket]
        if capture.target_sparsity != policy.get("target_sparsity", dataset.menus[bucket][0]):
            continue
        key = (bucket, capture.split)
        exact = policy.get("exact", False)
        result = reuse[key]
        previous_mass = result.dropped_mass_sum
        result.model_wide_eligible_tiles += capture.eligible_tiles * head_count
        exact_mass = Fraction(0)
        for consumer, donor_layer in nearest.items():
            if consumer == donor_layer:
                continue
            result.eligible_tiles += capture.eligible_tiles * heads
            if exact:
                result.retained_tiles += capture.eligible_tiles * heads
                continue
            matrix = (
                capture.consumer_candidates_by_layer[consumer][donor_layer]
                if joint
                else capture.consumer_layers[consumer].dropped_mass
            )
            retained = capture.anchor_stats_by_layer[donor_layer].retained_tiles
            fallback = set(policy["fallback_heads"][str(consumer)])
            for head, donor in enumerate(policy["headmaps"][str(consumer)]):
                if head in fallback:
                    result.retained_tiles += capture.eligible_tiles
                    continue
                mass = matrix[head][donor]
                if capture.split == "calibration":
                    exact_mass += Fraction(mass)
                result.retained_tiles += retained[donor]
                result.sparse_observations += 1
                result.dropped_mass_sum += mass
                result.worst_dropped_mass = max(result.worst_dropped_mass, mass)
                result.violations += int(mass > reuse_threshold)
        eligible = capture.eligible_tiles * heads * len(anchors)
        if exact:
            dropped = [0.0] * (heads * len(anchors))
            kept = eligible
        else:
            stats = [capture.anchor_stats_by_layer[layer] for layer in anchors]
            dropped = [mass for row in stats for mass in row.dropped_mass]
            kept = sum(sum(row.retained_tiles) for row in stats)
        anchor[key].record(dropped, eligible, kept, anchor_threshold)
        if capture.split == "calibration":
            if include_anchor:
                exact_mass += sum(map(Fraction, dropped))
            risks[bucket] = max(risks.get(bucket, 0), exact_mass)
        total = (result.dropped_mass_sum - previous_mass + sum(dropped)) / head_count
        result.prompt_count += 1
        result.total_prompt_risk_sum += total
        result.worst_prompt_total_risk = max(result.worst_prompt_total_risk, total)

    reports = {}
    for split in _SPLITS:
        overall_reuse = _ReuseEvaluation()
        overall_anchor = _AnchorEvaluation()
        for bucket in dataset.buckets:
            key = bucket, split
            if anchor[key].prompt_count != len(dataset.prompts[key]):
                raise MaskReuseCalibrationError(
                    f"evaluation pass did not cover every {split} prompt in bucket {bucket}"
                )
            overall_reuse.add(reuse[key])
            overall_anchor.add(anchor[key])
        reuse[None, split] = overall_reuse
        anchor[None, split] = overall_anchor
        for bucket in (*dataset.buckets, None):
            row = reports.setdefault(bucket, {})
            measurement = reuse[bucket, split]
            exact = (
                policies[bucket].get("exact", False)
                if bucket is not None
                else joint and all(p.get("exact") for p in policies.values())
            )
            row[f"reuse_{split}"] = measurement.to_mapping()
            row[f"anchor_{split}"] = anchor[bucket, split].to_mapping(
                exact=exact, report_only=include_anchor
            )
            if joint:
                eligible = measurement.model_wide_eligible_tiles
                row[f"bmm1_{split}"] = {
                    "eligible_tiles": eligible,
                    "skipped_tiles": measurement.skipped_tiles,
                    "model_wide_bmm1_tile_skip_ratio": measurement.skipped_tiles / eligible
                    if eligible
                    else 0.0,
                }
    return reuse, reports, risks


def _ratio(value, name):
    return _number(value, name, minimum=0.0, maximum=1.0)


def calibrate_compact_mask_reuse_policy(
    captures: CompactMaskReuseCaptureSource | str | Path,
    *,
    vanilla_calibration: Mapping[str, object],
    topology: Mapping[str, object],
    checkpoint_manifest: VerifiedCheckpointManifest,
    evidence: Mapping[str, object],
    max_anchor_dropped_mass: float | None = None,
    anchor_dropped_mass_report_threshold: float | None = None,
    reuse_dropped_mass_report_threshold: float,
    target_bmm1_skip_ratio: float,
    source_provenance: Mapping[str, object] | None = None,
    solver_config: MaskReuseSolverConfig | None = None,
    donor_head_mode: str = "calibrated",
    allow_same_group_prefixes: bool = False,
    previous_candidate: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Refit a fixed topology, preserving same-index restriction when requested.

    Pass ``donor_head_mode="same_index"`` after same-index topology discovery;
    exact fallback remains an option for every consumer head.
    Shared prefixes require separately verified whole-prefill parent provenance;
    their original request multiplicities are preserved, not deduplicated.
    """
    _validate_donor_head_mode(donor_head_mode)
    if not isinstance(checkpoint_manifest, VerifiedCheckpointManifest):
        raise MaskReuseCalibrationError(
            "checkpoint_manifest must be returned by verify_checkpoint_manifest"
        )
    source = (
        captures
        if isinstance(captures, CompactMaskReuseCaptureSource)
        else load_compact_mask_reuse_captures(captures)
    )
    threshold_scale_factor = canonical_prefill_threshold_scale_factor(vanilla_calibration)
    params = threshold_scale_factor["prefill"]
    assert isinstance(params, Mapping)
    if not {"min_observed_sparsity", "max_observed_sparsity"} <= params.keys():
        raise MaskReuseCalibrationError("compact schema-v3 export requires vanilla fit bounds")
    anchors, nearest = _normalize_topology(topology)
    dataset = _validate_dataset(
        source,
        fit=threshold_scale_factor,
        anchors=anchors,
        nearest=nearest,
        allow_same_group_prefixes=allow_same_group_prefixes,
    )
    dataset.validate_inputs(
        checkpoint_manifest, dataset.nearest, allow_same_group_prefixes, source_provenance
    )
    checkpoint_identity = checkpoint_manifest.sha256
    canonical_evidence = _canonical_evidence(evidence)
    deployment_geometry = capture_deployment_geometry(
        dataset.deployment_geometry, source_provenance
    )
    input_sha256 = source.sha256()
    if canonical_evidence["reuse_bundle_sha256"] != input_sha256:
        raise MaskReuseCalibrationError(
            "evidence.reuse_bundle_sha256 does not match the compact capture file"
        )
    anchor_bound, anchor_report_threshold, objective_variant = _risk_variant(
        max_anchor_dropped_mass, anchor_dropped_mass_report_threshold
    )
    report_only = anchor_bound is None
    reuse_report_threshold = _ratio(
        reuse_dropped_mass_report_threshold, "reuse_dropped_mass_report_threshold"
    )
    bmm1_target = _ratio(target_bmm1_skip_ratio, "target_bmm1_skip_ratio")
    previous_ranges = {}
    if previous_candidate is not None:
        prior_evidence = previous_candidate.get("evidence")
        if (
            previous_candidate.get("checkpoint_manifest_sha256") != checkpoint_identity
            or not isinstance(prior_evidence, Mapping)
            or prior_evidence.get("reuse_bundle_sha256") != input_sha256
            or previous_candidate.get("global_num_heads") != dataset.global_num_heads
            or previous_candidate.get("anchors") != list(anchors)
            or previous_candidate.get("nearest") != {str(k): v for k, v in nearest.items()}
        ):
            raise MaskReuseCalibrationError(
                "prior candidate has different capture, checkpoint or topology"
            )
        try:
            previous_ranges = _prior_assignments(previous_candidate, dataset)
        except (KeyError, TypeError, AttributeError) as error:
            raise MaskReuseCalibrationError("invalid prior candidate context policy") from error
    solver_session = _SolverSession(
        solver_config or MaskReuseSolverConfig(time_limit_seconds=DEFAULT_REFIT_TIME_LIMIT_SECONDS)
    )
    selections = _selection_pass(
        source,
        dataset,
        max_anchor_dropped_mass=anchor_bound,
        target_bmm1_skip_ratio=bmm1_target,
        anchor_report_threshold=anchor_report_threshold,
        solver_session=solver_session,
        donor_head_mode=donor_head_mode,
        previous_ranges=previous_ranges,
    )

    policies = {
        bucket: _context_policy(
            bucket,
            selections[bucket].target_sparsity,
            dataset.consumer_layers,
            dataset.global_num_heads,
            selections[bucket].choices,
        )
        for bucket in dataset.buckets
    }
    reuse_evaluations, metrics, replay_risks = _evaluation_pass(
        source,
        dataset,
        policies,
        dataset.nearest,
        anchor_threshold=anchor_report_threshold,
        reuse_threshold=reuse_report_threshold,
        include_anchor=report_only,
    )
    if source.sha256() != input_sha256:
        raise MaskReuseCalibrationError(
            "compact capture file changed during calibration; discard this result"
        )

    bucket_reports = []
    target_menus = []
    total_fallback = 0
    total_bmm1_eligible = 0
    total_bmm1_skipped = 0
    for bucket in dataset.buckets:
        selection = selections[bucket]
        reuse_calibration = reuse_evaluations[(bucket, "calibration")]

        policy = policies[bucket]
        fallback_heads = policy.get("fallback_heads", {})
        fallback_count = (
            len(dataset.targets)
            if selection.target_sparsity is None
            else sum(len(heads) for heads in fallback_heads.values())
        )
        total_fallback += fallback_count
        total_bmm1_eligible += selection.bmm1_eligible_tiles
        total_bmm1_skipped += selection.bmm1_skipped_tiles
        target_menus.append(
            {
                "min_kv_tokens": bucket[0],
                "max_kv_tokens": bucket[1],
                "target_sparsities": [row["target_sparsity"] for row in selection.frontier],
            }
        )
        bucket_reports.append(
            {
                "min_kv_tokens": bucket[0],
                "max_kv_tokens": bucket[1],
                "selected_target_sparsity": selection.target_sparsity,
                "selection_status": (
                    "target_bmm1_skip_ratio_met"
                    if selection.target_bmm1_skip_ratio_met
                    else (
                        "target_bmm1_skip_ratio_unmet_maximum_feasible"
                        if selection.target_sparsity is not None
                        else selection.exact_reason
                    )
                ),
                "target_sparsity_frontier": list(selection.frontier),
                "fallback_head_count": fallback_count,
                "bmm1_skip_objective": {
                    "target": bmm1_target,
                    "target_met": selection.target_bmm1_skip_ratio_met,
                    "eligible_tiles": selection.bmm1_eligible_tiles,
                    "skipped_tiles": selection.bmm1_skipped_tiles,
                    "achieved": (
                        selection.bmm1_skipped_tiles / selection.bmm1_eligible_tiles
                        if selection.bmm1_eligible_tiles
                        else 0.0
                    ),
                },
                "reuse_selection_objective": {
                    "hard_maximum": None,
                    "worst_development_prompt_model_wide_dropped_mass": (
                        selection.worst_prompt_reuse_dropped_mass
                    ),
                    "mean_development_prompt_model_wide_dropped_mass": (
                        selection.mean_prompt_reuse_dropped_mass
                    ),
                    "worst_individual_dropped_mass": (
                        selection.worst_individual_reuse_dropped_mass
                    ),
                },
                **metrics[bucket],
            }
        )
        if selection.target_sparsity is not None:
            if (
                reuse_calibration.eligible_tiles - reuse_calibration.retained_tiles
                != selection.bmm1_skipped_tiles
                or reuse_calibration.model_wide_eligible_tiles != selection.bmm1_eligible_tiles
            ):
                raise MaskReuseCalibrationError(
                    "frozen-policy replay disagrees with calibration tile counts"
                )
            exact_risk = Fraction(selection.risk_objective) / (
                len(dataset.nearest) * dataset.global_num_heads
            )
            if replay_risks[bucket] != selection.risk_objective:
                raise MaskReuseCalibrationError(
                    "frozen-policy replay disagrees with the assignment risk"
                )
            chosen = next(
                row
                for row in selection.frontier
                if row["target_sparsity"] == selection.target_sparsity
            )
            bucket_reports[-1]["selection_result"] = {
                "scope": "fixed_topology_all_targets_and_permitted_donors",
                **chosen.get("selection_outcome", {"status": "target_unmet"}),
                "worst_prompt_risk_exact": str(exact_risk),
            }
        if report_only:
            bucket_reports[-1]["risk_selection_objective"] = {
                "metric": "per_prompt_mean_across_all_attention_layers_and_heads_anchor_or_reuse_dropped_mass",
                "hard_maximum": None,
                "worst_development_prompt_model_wide_total_dropped_mass": selection.worst_prompt_total_dropped_mass,
                "mean_development_prompt_model_wide_total_dropped_mass": selection.mean_prompt_total_dropped_mass,
                "worst_individual_dropped_mass": selection.worst_individual_dropped_mass,
            }

    candidate_cell_count = (
        dataset.capture_count
        * len(dataset.consumer_layers)
        * dataset.global_num_heads
        * dataset.global_num_heads
    )
    constraints = {
        "anchor": {
            "metric": "worst_prompt_mean_anchor_dropped_mass",
            "comparison": "<=",
            "maximum": anchor_bound,
        },
        "reuse": {
            "selection_metric": (
                "per_prompt_mean_across_all_attention_layers_and_heads_reuse_dropped_mass"
            ),
            "selection_hard_maximum": None,
            "report_metric": "per_prompt_candidate_reuse_dropped_mass",
            "report_threshold": reuse_report_threshold,
            "report_threshold_affects_selection": False,
        },
        "bmm1_skip_ratio": {
            "metric": "per_context_bucket_model_wide_eligible_bmm1_tile_skip_ratio",
            "comparison": ">=",
            "target": bmm1_target,
        },
    }
    provenance: dict[str, object] = {
        "calibrator": "modelopt.mask_reuse.compact_streaming",
        "objective_variant": objective_variant,
        "solver": solver_session.provenance(),
        **dataset.provenance("compact_capture_schema_version", input_sha256, source_provenance),
        "candidate_cell_count": candidate_cell_count,
        **{
            f"{partition}_source_group_sha256": sorted(
                {
                    str(row["source_group_sha256"])
                    for row in dataset.prompt_sources
                    if row["partition"] == partition
                }
            )
            for partition in ("development", "outer_test")
        },
        "streaming_passes": ["validation", "calibration_selection", "frozen_evaluation"],
        "threshold_semantics": "a * exp(b * target_sparsity) / sample_length",
        "threshold_implementation": {
            "threshold_log2": "log2(a) + b * target_sparsity * log2(e) - log2(sample_length)",
            "threshold_lambda": "exp2(threshold_log2)",
            "validation": "exact log2; diagnostic lambda within one binary64 ULP",
        },
        "checkpoint_manifest_sha256": checkpoint_identity,
        "target_sparsity_menus": target_menus,
        "constraints": constraints,
        "tie_breaks": [
            *(
                ["reject target sparsities exceeding the calibration anchor bound"]
                if not report_only
                else []
            ),
            "meet the requested BMM1 skip ratio in every context bucket",
            "minimum worst-prompt model-wide anchor-plus-reuse dropped mass"
            if report_only
            else "minimum worst-prompt model-wide reuse dropped mass",
            "within the shared risk ceiling, minimum equal-BMM combined tile cost 2*A_R + A_A",
            "smallest target sparsity",
        ],
        "selection_cost": {
            "formula": "2 * retained_reuse_tiles + retained_anchor_tiles",
            "bmm1_weight": 1.0,
            "bmm2_weight": 1.0,
        },
    }
    if report_only:
        constraints["anchor"] = {
            "selection_hard_maximum": None,
            "report_metric": "per_prompt_mean_across_selected_anchor_heads_dropped_mass",
            "report_threshold": anchor_report_threshold,
            "report_threshold_affects_selection": False,
        }
    if donor_head_mode != "calibrated":
        provenance["candidate_restrictions"] = {"donor_head_mode": donor_head_mode}
    denominator = len(dataset.targets) * len(dataset.buckets)
    report = {
        "model": dataset.model,
        "checkpoint_manifest_sha256": checkpoint_identity,
        "constraints": constraints,
        "selection_unit": "context_bucket",
        "by_bucket": bucket_reports,
        "overall": {
            "consumer_head_bucket_count": denominator,
            "fallback_head_bucket_count": total_fallback,
            "fallback_fraction": total_fallback / denominator if denominator else 0.0,
            "bmm1_skip_objective": {
                "target_per_context_bucket": bmm1_target,
                "all_context_buckets_met": all(
                    selection.target_bmm1_skip_ratio_met for selection in selections.values()
                ),
                "eligible_tiles": total_bmm1_eligible,
                "skipped_tiles": total_bmm1_skipped,
                "achieved_model_wide": (
                    total_bmm1_skipped / total_bmm1_eligible if total_bmm1_eligible else 0.0
                ),
            },
            **metrics[None],
        },
        "promotion": {
            "status": "candidate_only",
            "eligible": False,
            "reasons": [
                "grouped inner-fold modal and safety stability not evaluated",
                "preregistered outer gate with at least 99 independent groups per family cell not evaluated",
                "deployment rectangular-geometry promotion gate not evaluated",
                "matched dense quality must be within one percentage point on each key benchmark",
            ],
        },
    }
    provenance["selection_mode"] = "risk_band"
    return {
        "version": 3,
        "promotion_status": "candidate_only",
        "objective_variant": objective_variant,
        "phase": "prefill",
        "decode": {"mode": "dense"},
        "calibration_protocol": _CALIBRATION_PROTOCOL,
        "producer": {"name": "modelopt", "version": modelopt.__version__},
        "evidence": canonical_evidence,
        "threshold_scale_factor": threshold_scale_factor,
        "model": dataset.model,
        "checkpoint_manifest_sha256": checkpoint_identity,
        "global_num_heads": dataset.global_num_heads,
        "target_bmm1_skip_ratio": bmm1_target,
        "anchors": list(dataset.anchors),
        "nearest": {str(layer): anchor for layer, anchor in dataset.nearest.items()},
        "deployment_geometry_validated": False,
        "deployment_geometry": deployment_geometry,
        "context_policies": list(policies.values()),
        "provenance": provenance,
        "calibration_report": report,
    }
