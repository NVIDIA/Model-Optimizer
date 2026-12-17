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

"""Development-only joint topology selection for cross-layer mask reuse.

Topology discovery treats every earlier attention layer as a potential mask
donor.  It jointly selects one global anchor topology, one target sparsity per
context bucket, and per-consumer-head donor/fallback choices.  Only development
captures participate in selection; held-out captures evaluate the frozen
result.

The selected topology is intentionally a candidate artifact.  It must be fed
back into the ordinary fixed-topology compact collector and calibrator before
deployment.  This keeps the serving topology global while retaining the
existing context-bucket policy contract.
"""

from __future__ import annotations

import itertools
import math
import time
from array import array
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import Any
from weakref import ref

import numpy as np
import pulp

import modelopt

from .checkpoint_manifest import VerifiedCheckpointManifest
from .mask_reuse import (
    AnchorLayerStats,
    Bucket,
    MaskReuseCalibrationError,
    _Choice,
    _donor_head_candidates,
    _DonorOption,
    _dropped_mass_matrix,
    _pareto_donor_options,
    _risk_variant,
    _sha256,
    _validate_donor_head_mode,
    canonical_prefill_threshold_scale_factor,
)
from .mask_reuse_compact import (
    _Capture,
    _capture_fields,
    _CaptureDataset,
    _CaptureSource,
    _context_policy,
    _evaluation_pass,
    _ratio,
    _validate_records,
)
from .mask_reuse_contracts import _discovery_edges, _discovery_layout, required_skipped_tiles
from .mask_reuse_reduction import (
    _PRICE_REDUCTION,
    _BucketTables,
    _layout_start,
    _PricedRelaxation,
    _Reduction,
)
from .mask_reuse_search import _PolicySearch, _selected_binary_keys
from .mask_reuse_solver import (
    MaskReuseSolverConfig,
    MaskReuseSolverError,
    MaskReuseSolverFailure,
    _risk_scale,
    _SolverSession,
)

__all__ = [
    "TopologyDiscoveryCapture",
    "TopologyDiscoveryCaptureSource",
    "calibrate_mask_reuse_topology",
    "load_topology_discovery_captures",
]

_CAPTURE_FIELDS = frozenset(
    {
        "topology_discovery_capture_schema_version",
        "invocation",
        "geometry",
        "global_num_heads",
        "eligible_tiles",
        "attention_layers",
        "max_reuse_span",
        "anchor_stats_by_layer",
        "consumer_candidates_by_layer",
    }
)
_CANDIDATE_FIELDS = frozenset({"dropped_mass"})
_MAX_TARGET_COMBINATIONS = 4096
# Select a representation, not a smaller candidate family. Every omitted risk
# row is checked before accepting a completed risk or cost solve.
_GENERATED_RISK_TERM_THRESHOLD = 1_000_000
# Memoryview/bytes headers outweigh tuple savings on very short vectors.
_PACKED_RISK_MIN_PROMPTS = 16
# Whether the work targets can be met, and the most work any policy can skip, depend
# only on the option of each head that skips the most.
_MOST_WORK = "most_work"


def _prompt_risk_vector(values, count: int) -> Sequence[float]:
    if count < _PACKED_RISK_MIN_PROMPTS:
        return tuple(values)
    return memoryview(array("d", values).tobytes()).cast("d")


@dataclass(frozen=True, slots=True)
class TopologyDiscoveryCapture(_Capture):
    """One prompt/target all-earlier-layer topology-discovery capture."""

    attention_layers: tuple[int, ...]
    max_reuse_span: int
    anchor_stats_by_layer: Mapping[int, AnchorLayerStats]
    consumer_candidates_by_layer: Mapping[int, Mapping[int, tuple[tuple[float, ...], ...]]]

    def _matrix_pairs(self, previous):
        for consumer, by_anchor in self.consumer_candidates_by_layer.items():
            for anchor, matrix in by_anchor.items():
                yield (
                    consumer,
                    anchor,
                    matrix,
                    previous.consumer_candidates_by_layer[consumer][anchor],
                )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> TopologyDiscoveryCapture:
        """Parse a discovery capture and require every permitted edge."""
        data = _capture_fields(
            raw,
            "topology_discovery_capture_schema_version",
            _CAPTURE_FIELDS,
            "topology discovery capture",
        )
        layout = _discovery_layout(raw, data["anchor_stats_by_layer"])
        candidates: dict[int, dict[int, tuple[tuple[float, ...], ...]]] = {}
        for consumer, anchor, stats in _discovery_edges(raw, layout, _CANDIDATE_FIELDS):
            candidates.setdefault(consumer, {})[anchor] = _dropped_mass_matrix(
                stats["dropped_mass"],
                heads=data["global_num_heads"],
                label=f"candidate {anchor}->{consumer}.dropped_mass",
            )
        layers, span = layout
        return cls(
            **data,
            attention_layers=tuple(layers),
            max_reuse_span=span,
            consumer_candidates_by_layer=candidates,
        )


@dataclass(frozen=True, slots=True)
class TopologyDiscoveryCaptureSource(_CaptureSource):
    """Re-iterable strict JSONL source for topology discovery."""

    def validated_dataset(
        self, *, fit: Mapping[str, object], allow_same_group_prefixes: bool = False
    ) -> _Dataset:
        """Validate records; verified coefficient sources can reuse this result."""
        return _validate_dataset(self, fit=fit, allow_same_group_prefixes=allow_same_group_prefixes)

    def __iter__(self) -> Iterator[TopologyDiscoveryCapture]:
        yield from self._read(TopologyDiscoveryCapture.from_mapping, "topology discovery capture")


def load_topology_discovery_captures(
    path: str | Path,
) -> TopologyDiscoveryCaptureSource:
    """Return a lazy topology-discovery capture source."""
    source = TopologyDiscoveryCaptureSource(Path(path))
    if not source.path.is_file():
        raise MaskReuseCalibrationError(
            f"topology discovery capture file does not exist: {source.path}"
        )
    return source


@dataclass(frozen=True, slots=True)
class _Dataset(_CaptureDataset):
    attention_layers: tuple[int, ...]
    max_reuse_span: int


def _validate_dataset(
    source: TopologyDiscoveryCaptureSource,
    *,
    fit: Mapping[str, object],
    allow_same_group_prefixes: bool = False,
) -> _Dataset:

    layout = None

    def records():
        nonlocal layout
        for capture in source:
            current = capture.attention_layers, capture.max_reuse_span
            if layout is not None and layout != current:
                raise MaskReuseCalibrationError("capture layer set or span differs")
            layout = current
            yield capture

    data = _validate_records(records(), fit, allow_same_group_prefixes)
    assert layout is not None
    combinations = math.prod(map(len, data["menus"].values()))
    if combinations > _MAX_TARGET_COMBINATIONS:
        raise MaskReuseCalibrationError(
            f"joint target menu has {combinations} combinations; maximum is "
            f"{_MAX_TARGET_COMBINATIONS}"
        )

    return _Dataset(**data, attention_layers=layout[0], max_reuse_span=layout[1])


@dataclass(slots=True)
class _Accumulator:
    eligible_sum: int
    retained: np.ndarray
    anchor_prompt_means: dict[str, np.ndarray]
    anchor_prompt_values: dict[str, np.ndarray]
    prompt_mass: dict[str, Mapping[tuple[int, int], np.ndarray]]


@dataclass(frozen=True, slots=True)
class _FrozenSelection:
    targets: Mapping[Bucket, float] | None
    anchors: tuple[int, ...]
    nearest: Mapping[int, int]
    choices: Mapping[tuple[Bucket, int, int], _Choice]
    combined_tile_cost: int
    fallback_count: int
    bmm1_skipped_tiles: int
    bmm1_eligible_tiles: int
    target_bmm1_skip_ratio_met: bool
    worst_prompt_total_dropped_mass: float
    mean_prompt_total_dropped_mass: float
    worst_individual_dropped_mass: float
    risk_objective: float | Fraction
    exact_reason: str | None = None

    @property
    def bmm1_skip_ratio(self) -> float:
        return (
            self.bmm1_skipped_tiles / self.bmm1_eligible_tiles if self.bmm1_eligible_tiles else 0.0
        )


def _stride_paths(layers, choices, max_reuse_span):
    if choices is None:
        return None
    if (
        not isinstance(choices, Sequence)
        or isinstance(choices, str | bytes)
        or not choices
        or any(type(stride) is not int or stride < 2 for stride in choices)
        or len(set(choices)) != len(choices)
    ):
        raise MaskReuseCalibrationError("anchor_stride_choices must be distinct integers >= 2")
    paths = {
        stride: tuple(
            (start, min(start + stride, len(layers))) for start in range(0, len(layers), stride)
        )
        for stride in sorted(choices)
    }
    if any(stop - start - 1 > max_reuse_span for path in paths.values() for start, stop in path):
        raise MaskReuseCalibrationError("capture max_reuse_span cannot support requested stride")
    return paths


def _selection_pass(
    source: TopologyDiscoveryCaptureSource,
    dataset: _Dataset,
    *,
    target_bmm1_skip_ratio: float,
    max_anchor_dropped_mass: float | None = None,
    solver_session: _SolverSession | None = None,
    donor_head_mode: str = "calibrated",
    stride_paths: Mapping[int, tuple[tuple[int, int], ...]] | None = None,
) -> tuple[_FrozenSelection, list[dict[str, Any]]]:
    session = solver_session or _SolverSession()
    layers = dataset.attention_layers
    layer_index = {layer: index for index, layer in enumerate(layers)}
    allowed_edges = (
        None if stride_paths is None else {edge for path in stride_paths.values() for edge in path}
    )
    restricted = donor_head_mode != "calibrated" or stride_paths is not None
    accumulators: dict[tuple[Bucket, float], _Accumulator] = {}
    for bucket in dataset.buckets:
        for target in dataset.menus[bucket]:
            accumulators[(bucket, target)] = _Accumulator(
                eligible_sum=0,
                retained=np.zeros((len(layers), dataset.global_num_heads), dtype=np.int64),
                anchor_prompt_means={},
                anchor_prompt_values={},
                prompt_mass={},
            )
    peak_risk = 0.0
    for capture in source:
        session._remaining_seconds()
        if capture.split != "calibration":
            continue
        accumulator = accumulators[(capture.bucket, capture.target_sparsity)]
        accumulator.eligible_sum += capture.eligible_tiles
        prompt_means = np.zeros(len(layers), dtype=np.float64)
        prompt_values = np.zeros((len(layers), dataset.global_num_heads), dtype=np.float64)
        for layer, stats in capture.anchor_stats_by_layer.items():
            index = layer_index[layer]
            accumulator.retained[index] += np.asarray(stats.retained_tiles, dtype=np.int64)
            prompt_means[index] = sum(stats.dropped_mass) / dataset.global_num_heads
            prompt_values[index] = np.asarray(stats.dropped_mass, dtype=np.float64)
        if capture.prompt_id in accumulator.anchor_prompt_means:
            raise MaskReuseCalibrationError(
                "topology discovery captures contain a duplicate calibration prompt target"
            )
        accumulator.anchor_prompt_means[capture.prompt_id] = prompt_means
        accumulator.anchor_prompt_values[capture.prompt_id] = prompt_values
        if max_anchor_dropped_mass is None:
            peak_risk = max(peak_risk, float(prompt_values.max()))
        prompt_mass: dict[tuple[int, int], np.ndarray] = {}
        for consumer, by_anchor in capture.consumer_candidates_by_layer.items():
            for anchor, matrix in by_anchor.items():
                prompt_mass[(anchor, consumer)] = np.asarray(matrix, dtype=np.float64)
                peak_risk = max(peak_risk, float(prompt_mass[(anchor, consumer)].max()))
        accumulator.prompt_mass[capture.prompt_id] = prompt_mass

    risk_scale = _risk_scale(peak_risk)

    def anchor_cost(start, targets):
        cost = 0
        for bucket in dataset.buckets:
            accumulator = accumulators[(bucket, targets[bucket])]
            cost += accumulator.eligible_sum * dataset.global_num_heads + int(
                accumulator.retained[start].sum()
            )
        return cost

    # Cache only within this selection pass, whose capture-backed accumulators are fixed.
    @cache
    def donor_options(
        bucket: Bucket,
        target: float,
        *,
        anchor: int,
        consumer: int,
        head: int,
    ) -> tuple[_DonorOption, ...]:
        accumulator = accumulators[(bucket, target)]
        retained = accumulator.retained[layer_index[anchor]]
        prompts = dataset.prompts[(bucket, "calibration")]
        options = [
            _DonorOption(
                _Choice(0, True, accumulator.eligible_sum),
                0,
                _prompt_risk_vector(itertools.repeat(0.0, len(prompts)), len(prompts)),
            )
        ]
        for donor in _donor_head_candidates(donor_head_mode, head, dataset.global_num_heads):
            retained_tiles = int(retained[donor])
            options.append(
                _DonorOption(
                    _Choice(donor, False, retained_tiles),
                    accumulator.eligible_sum - retained_tiles,
                    _prompt_risk_vector(
                        (
                            float(accumulator.prompt_mass[prompt][(anchor, consumer)][head, donor])
                            for prompt in prompts
                        ),
                        len(prompts),
                    ),
                )
            )

        return _pareto_donor_options(options)

    def eligible_bmm1_tiles(targets: Mapping[Bucket, float]) -> int:
        return sum(
            accumulators[(bucket, targets[bucket])].eligible_sum
            * dataset.global_num_heads
            * len(layers)
            for bucket in dataset.buckets
        )

    def freeze_selection(
        targets, anchors, nearest, choices, combined_tile_cost, minimum, target_met
    ):
        prompt_risks: list[Fraction] = []
        worst_individual_risk = 0.0
        for bucket in dataset.buckets:
            accumulator = accumulators[(bucket, targets[bucket])]
            for prompt in dataset.prompts[(bucket, "calibration")]:
                anchor_indices = [layer_index[anchor] for anchor in anchors]
                anchor_values = accumulator.anchor_prompt_values[prompt][anchor_indices]
                total = (
                    sum(map(Fraction, anchor_values.flat), Fraction(0))
                    if max_anchor_dropped_mass is None
                    else Fraction(0)
                )
                worst_individual_risk = max(
                    worst_individual_risk,
                    float(anchor_values.max()) if max_anchor_dropped_mass is None else 0.0,
                )
                for consumer, anchor in nearest.items():
                    if consumer == anchor:
                        continue
                    matrix = accumulator.prompt_mass[prompt][(anchor, consumer)]
                    for head in range(dataset.global_num_heads):
                        choice = choices[(bucket, consumer, head)]
                        if choice.fallback:
                            continue
                        risk = float(matrix[head, choice.donor_head])
                        total += Fraction(risk)
                        worst_individual_risk = max(worst_individual_risk, risk)
                prompt_risks.append(total / (len(layers) * dataset.global_num_heads))
        skipped = sum(
            accumulators[(bucket, targets[bucket])].eligible_sum - choice.retained_tiles
            for (bucket, _, _), choice in choices.items()
        )
        session.require_work_target(skipped, minimum, phase="topology_policy_extraction")
        if target_met:
            for bucket in dataset.buckets:
                accumulator = accumulators[(bucket, targets[bucket])]
                bucket_skipped = sum(
                    accumulator.eligible_sum - choice.retained_tiles
                    for (choice_bucket, _, _), choice in choices.items()
                    if choice_bucket == bucket
                )
                eligible = accumulator.eligible_sum * len(layers) * dataset.global_num_heads
                session.require_work_target(
                    bucket_skipped,
                    required_skipped_tiles(target_bmm1_skip_ratio, eligible),
                    phase=f"topology_bucket_{bucket}",
                )
        return _FrozenSelection(
            targets=targets,
            anchors=anchors,
            nearest=nearest,
            choices=choices,
            combined_tile_cost=combined_tile_cost,
            fallback_count=sum(choice.fallback for choice in choices.values()),
            bmm1_skipped_tiles=skipped,
            bmm1_eligible_tiles=eligible_bmm1_tiles(targets),
            target_bmm1_skip_ratio_met=target_met,
            worst_prompt_total_dropped_mass=float(max(prompt_risks, default=0.0)),
            mean_prompt_total_dropped_mass=(
                float(sum(prompt_risks) / len(prompt_risks)) if prompt_risks else 0.0
            ),
            worst_individual_dropped_mass=worst_individual_risk,
            risk_objective=max(prompt_risks) * len(layers) * dataset.global_num_heads,
        )

    def anchor_cap_met(anchors, targets) -> bool:
        if max_anchor_dropped_mass is None:
            return True
        indices = [layer_index[anchor] for anchor in anchors]
        for bucket in dataset.buckets:
            for values in accumulators[bucket, targets[bucket]].anchor_prompt_values.values():
                mass = values[indices]
                if sum(map(Fraction, mass.flat)) > Fraction(max_anchor_dropped_mass) * mass.size:
                    return False
        return True

    heads = len(layers) * dataset.global_num_heads
    span = dataset.max_reuse_span
    edge_allowed = np.zeros((len(layers), span + 1), dtype=bool)
    for start in range(len(layers)):
        for stop in range(start + 1, min(len(layers), start + span + 1) + 1):
            edge_allowed[start, stop - start - 1] = (
                allowed_edges is None or (start, stop) in allowed_edges
            )
    donor_allowed = None
    if donor_head_mode != "calibrated":
        donor_allowed = np.zeros((dataset.global_num_heads,) * 2, dtype=bool)
        for head in range(dataset.global_num_heads):
            donor_allowed[
                head, list(_donor_head_candidates(donor_head_mode, head, dataset.global_num_heads))
            ] = True

    tables: dict[tuple[Bucket, float], _BucketTables] = {}

    def bucket_tables(bucket: Bucket, target: float) -> _BucketTables:
        if (bucket, target) in tables:
            return tables[bucket, target]
        accumulator = accumulators[(bucket, target)]
        prompts = dataset.prompts[(bucket, "calibration")]
        risk = np.zeros(
            (len(prompts), len(layers), span, dataset.global_num_heads, dataset.global_num_heads)
        )
        anchor = np.zeros((len(prompts), len(layers)))
        for index, prompt in enumerate(prompts):
            for start in range(len(layers)):
                for consumer in range(start + 1, min(len(layers), start + span + 1)):
                    risk[index, start, consumer - start - 1] = accumulator.prompt_mass[prompt][
                        (layers[start], layers[consumer])
                    ]
            if max_anchor_dropped_mass is None:
                # Same coefficients as the anchor terms of the program's risk rows.
                anchor[index] = dataset.global_num_heads * accumulator.anchor_prompt_means[prompt]
        tables[bucket, target] = _BucketTables(
            risk=risk * risk_scale,
            anchor=anchor * risk_scale,
            skipped=accumulator.eligible_sum - accumulator.retained,
            required=required_skipped_tiles(
                target_bmm1_skip_ratio, accumulator.eligible_sum * heads
            ),
            eligible=accumulator.eligible_sum,
        )
        return tables[bucket, target]

    reducing = _PRICE_REDUCTION and session.config.backend == "highs"

    def remaining_seconds() -> float:
        return session.config.time_limit_seconds - session.elapsed_seconds

    search = _PolicySearch(session, heads, remaining_seconds, risk_scale)

    def priced_policy(values, edges, work_limit) -> _FrozenSelection | None:
        """Replay exactly one work-feasible policy on an anchor layout, if it has one."""
        targets = dict(zip(dataset.buckets, values, strict=True))
        if stride_paths is not None and tuple(edges) not in stride_paths.values():
            return None
        anchors = tuple(layers[start] for start, _ in edges)
        if not anchor_cap_met(anchors, targets):
            return None
        pairs = [(start, consumer) for start, stop in edges for consumer in range(start + 1, stop)]
        choices = {}
        cost = sum(anchor_cost(start, targets) for start, _ in edges)
        for bucket in dataset.buckets:
            table = bucket_tables(bucket, targets[bucket])
            keys = [
                (bucket, layers[consumer], head)
                for _, consumer in pairs
                for head in range(dataset.global_num_heads)
            ]
            if not keys:
                if table.required > 0:
                    return None
                continue
            menus = [
                donor_options(
                    bucket,
                    targets[bucket],
                    anchor=layers[start],
                    consumer=layers[consumer],
                    head=head,
                )
                for start, consumer in pairs
                for head in range(dataset.global_num_heads)
            ]
            choice = _layout_start(
                menus,
                table.anchor[:, [start for start, _ in edges]].sum(axis=1),
                table.required,
                work_limit,
                search.price_tolerance,
                remaining_seconds,
                risk_scale=risk_scale,
            )
            if choice is None:
                return None
            for key, menu, option in zip(keys, menus, choice, strict=True):
                choices[key] = menu[option].choice
                cost += 2 * menu[option].choice.retained_tiles
        return freeze_selection(
            targets,
            anchors,
            {layer: layers[start] for start, stop in edges for layer in layers[start:stop]},
            choices,
            cost,
            rows[values]["required_bmm1_skipped_tiles"],
            True,
        )

    observed: _FrozenSelection | None = None
    observed_rank: tuple | None = None

    def solve_path(
        targets: Mapping[Bucket, float],
        *,
        minimum_bmm1_skipped_tiles: int | None,
        phase: str,
        stage: _SolverSession,
        ceiling=None,
        target_met: bool,
        keep=None,
        start_policy: _FrozenSelection | None = None,
        objective_target: float | None = None,
    ) -> bool:
        most_work = keep == _MOST_WORK
        keep = None if most_work else keep
        edge_costs = {}
        for start in range(len(layers)):
            cost = anchor_cost(start, targets)
            maximum_stop = min(len(layers), start + dataset.max_reuse_span + 1)
            for stop in range(start + 1, maximum_stop + 1):
                if allowed_edges is not None and (start, stop) not in allowed_edges:
                    continue
                if keep is not None and not keep.edges[start, stop - start - 1]:
                    continue
                edge_costs[start, stop] = cost
        if keep is not None:
            # A reduction that leaves no complete anchor path leaves no policy.
            reached = {0}
            for start, stop in sorted(edge_costs):
                if start in reached:
                    reached.add(stop)
            if len(layers) not in reached:
                return False

        problem = pulp.LpProblem("mask_reuse_topology", pulp.LpMinimize)
        problem._mask_reuse_objective_target = objective_target
        edge_variables = {
            edge_key: pulp.LpVariable(
                f"edge_{edge_key[0]}_{edge_key[1]}", lowBound=0, upBound=1, cat="Binary"
            )
            for edge_key in edge_costs
        }
        if stride_paths is not None:
            stride_variables = {
                stride: pulp.LpVariable(f"stride_{stride}", lowBound=0, upBound=1, cat="Binary")
                for stride in stride_paths
            }
            problem += pulp.lpSum(stride_variables.values()) == 1, "choose_complete_stride_path"
            for edge_key, variable in edge_variables.items():
                # A union of edges alone would admit hybrid paths mixing strides.
                problem += (
                    variable
                    == pulp.lpSum(
                        stride_variables[stride]
                        for stride, path in stride_paths.items()
                        if edge_key in path
                    ),
                    f"stride_edge_{edge_key[0]}_{edge_key[1]}",
                )
        outgoing = {
            node: pulp.lpSum(
                variable for (start, _), variable in edge_variables.items() if start == node
            )
            for node in range(len(layers))
        }
        incoming = {
            node: pulp.lpSum(
                variable for (_, stop), variable in edge_variables.items() if stop == node
            )
            for node in range(1, len(layers) + 1)
        }
        problem += outgoing[0] == 1, "path_start"
        problem += incoming[len(layers)] == 1, "path_end"
        for node in range(1, len(layers)):
            if len(incoming[node]) or len(outgoing[node]):
                problem += incoming[node] == outgoing[node], f"path_flow_{node}"

        # Each selected anchor contributes its own dropped mass; each selected
        # reuse consumer contributes its donor-specific dropped mass below.
        # Exact fallback contributes zero. The common denominator includes all
        # attention layer-heads, so topology and donor choices share one risk
        # objective without an anchor-only acceptance threshold.
        # Assemble coefficients directly; one temporary expression per scalar
        # duplicates the large prompt-by-donor matrix in Python objects.
        prompt_keys = tuple(
            sorted(
                (
                    (bucket, prompt)
                    for bucket in dataset.buckets
                    for prompt in dataset.prompts[(bucket, "calibration")]
                ),
                key=str,
            )
        )
        prompt_indices = {
            (bucket, prompt): index
            for bucket in dataset.buckets
            for index, prompt in enumerate(dataset.prompts[(bucket, "calibration")])
        }
        pair_count = sum(
            min(dataset.max_reuse_span, len(layers) - start - 1) for start in range(len(layers))
        )
        donor_count = dataset.global_num_heads if donor_head_mode == "calibrated" else 1
        risk_terms = (
            len(prompt_keys) * pair_count * dataset.global_num_heads * donor_count
            if keep is None
            else sum(
                len(dataset.prompts[(bucket, "calibration")])
                * int(keep.donors[index].sum() + keep.fallbacks[index].sum())
                for index, bucket in enumerate(dataset.buckets)
            )
        )
        # Each deferred row costs a complete re-solve; a reduced program is small
        # enough to carry more of its rows from the start.
        generated_risk = risk_terms > _GENERATED_RISK_TERM_THRESHOLD * (1 if keep is None else 8)
        active_prompts = (
            {next(key for key in prompt_keys if key[0] == bucket) for bucket in dataset.buckets}
            if generated_risk
            else set(prompt_keys)
        )
        active_positions = {
            bucket: tuple(
                (index, prompt)
                for index, prompt in enumerate(dataset.prompts[(bucket, "calibration")])
                if (bucket, prompt) in active_prompts
            )
            for bucket in dataset.buckets
        }
        prompt_risk_terms = {key: pulp.LpAffineExpression() for key in active_prompts}

        def add_anchor_risk(expression, bucket, prompt):
            if max_anchor_dropped_mass is not None:
                return
            prompt_means = accumulators[(bucket, targets[bucket])].anchor_prompt_means[prompt]
            for start in range(len(layers)):
                coefficient = dataset.global_num_heads * float(prompt_means[start])
                if coefficient != 0:
                    for variable, weight in outgoing[start].items():
                        expression.addterm(variable, risk_scale * coefficient * weight)

        for bucket in dataset.buckets:
            accumulator = accumulators[(bucket, targets[bucket])]
            for prompt in dataset.prompts[(bucket, "calibration")]:
                prompt_means = accumulator.anchor_prompt_means[prompt]
                if max_anchor_dropped_mass is None:
                    if (bucket, prompt) in active_prompts:
                        add_anchor_risk(prompt_risk_terms[(bucket, prompt)], bucket, prompt)
                else:
                    problem += (
                        pulp.lpSum(
                            (float(prompt_means[start]) - max_anchor_dropped_mass) * outgoing[start]
                            for start in range(len(layers))
                        )
                        <= 0
                    )

        choice_variables: dict[tuple[int, Bucket, int, int, int], pulp.LpVariable] = {}
        choice_options: dict[tuple[int, Bucket, int, int, int], _DonorOption] = {}
        seed_enabled = (
            session.config.backend == "highs"
            and max_anchor_dropped_mass is None
            and not restricted
            and keep is None
        )
        choice_by_donor = {}
        seed_choices = {}
        seed_pair_savings = defaultdict(int)
        for start in range(len(layers)):
            anchor = layers[start]
            stage._remaining_seconds()
            maximum_consumer_stop = min(len(layers), start + dataset.max_reuse_span + 1)
            for consumer_index in range(start + 1, maximum_consumer_stop):
                if allowed_edges is not None and not any(
                    edge_start == start and stop > consumer_index
                    for edge_start, stop in allowed_edges
                ):
                    continue
                offset = consumer_index - start - 1
                if keep is not None and not keep.pairs[start, offset]:
                    continue
                consumer = layers[consumer_index]
                # Donor choices depend on the anchor-consumer pair, not on the
                # selected segment's stop. Link one choice group to every edge
                # that covers this consumer instead of duplicating it per edge.
                pair_active = pulp.lpSum(
                    edge_variable
                    for (edge_start, stop), edge_variable in edge_variables.items()
                    if edge_start == start and stop > consumer_index
                )
                for bucket_index, bucket in enumerate(dataset.buckets):
                    for head in range(dataset.global_num_heads):
                        options = donor_options(
                            bucket,
                            targets[bucket],
                            anchor=anchor,
                            consumer=consumer,
                            head=head,
                        )
                        variables_for_choice = []
                        best_seed = None
                        most = max(option.bmm1_skipped_tiles for option in options) * most_work
                        for option_index, option in enumerate(options):
                            if option.bmm1_skipped_tiles < most:
                                continue
                            if keep is not None and not (
                                keep.fallbacks[bucket_index][start, offset, head]
                                if option.choice.fallback
                                else keep.donors[bucket_index][
                                    start, offset, head, option.choice.donor_head
                                ]
                            ):
                                continue
                            key = (start, bucket, consumer, head, option_index)
                            variable = pulp.LpVariable(
                                (f"choice_{start}_{bucket_index}_{consumer}_{head}_{option_index}"),
                                lowBound=0,
                                upBound=1,
                                cat="Binary",
                            )
                            choice_variables[key] = variable
                            choice_options[key] = option
                            variables_for_choice.append(variable)
                            if start_policy is not None:
                                choice_by_donor[start, bucket, consumer, head, option.choice] = (
                                    variable,
                                    option,
                                )
                            if seed_enabled and (
                                best_seed is None
                                or option.bmm1_skipped_tiles > best_seed[1].bmm1_skipped_tiles
                            ):
                                best_seed = variable, option
                            for prompt_index, prompt in active_positions[bucket]:
                                risk = option.risk_by_prompt[prompt_index]
                                expression = prompt_risk_terms[(bucket, prompt)]
                                if risk != 0:
                                    expression.addterm(variable, risk_scale * risk)
                        problem += (
                            pulp.lpSum(variables_for_choice) == pair_active,
                            f"choose_{start}_{bucket_index}_{consumer}_{head}",
                        )
                        if seed_enabled:
                            assert best_seed is not None
                            seed_choices[(start, bucket, consumer, head)] = best_seed
                            seed_pair_savings[(start, consumer_index)] += best_seed[
                                1
                            ].bmm1_skipped_tiles

        cost_expression = pulp.LpAffineExpression(
            (variable, edge_costs[edge_key])
            for edge_key, variable in edge_variables.items()
            if edge_costs[edge_key] != 0
        ) + pulp.LpAffineExpression(
            (variable, 2 * choice_options[key].choice.retained_tiles)
            for key, variable in choice_variables.items()
            if choice_options[key].choice.retained_tiles != 0
        )
        bmm1_skipped_expression = pulp.LpAffineExpression(
            (variable, choice_options[key].bmm1_skipped_tiles)
            for key, variable in choice_variables.items()
            if choice_options[key].bmm1_skipped_tiles != 0
        )
        worst_prompt_risk = pulp.LpVariable("worst_prompt_total_dropped_mass", lowBound=0.0)
        before_risk_names = tuple(problem.constraints)
        risk_names = {key: f"total_risk_{index}" for index, key in enumerate(prompt_keys)}

        def append_risk_constraint(current_problem, prompt_key, expression):
            # Transfer one expression into the constraint instead of retaining
            # both a source affine map and its full-sized comparison copy.
            expression.addterm(worst_prompt_risk, -1)
            current_problem += (
                pulp.LpConstraint(e=expression, sense=pulp.LpConstraintLE, rhs=0),
                risk_names[prompt_key],
            )

        for prompt_key in prompt_keys:
            if prompt_key in active_prompts:
                append_risk_constraint(problem, prompt_key, prompt_risk_terms.pop(prompt_key))

        def prompt_risk_value(prompt_key, edge_values, choice_values):
            bucket, prompt = prompt_key
            prompt_means = accumulators[(bucket, targets[bucket])].anchor_prompt_means[prompt]
            value = 0
            for start, weight, assignment in edge_values:
                coefficient = dataset.global_num_heads * float(prompt_means[start])
                if coefficient != 0:
                    value += assignment * (coefficient * weight)
            index = prompt_indices[prompt_key]
            for option, assignment in choice_values[bucket]:
                risk = option.risk_by_prompt[index]
                if risk != 0:
                    value += assignment * risk
            return value * risk_scale

        if generated_risk:
            problem_ref = ref(problem)
            all_risk_names = set(risk_names.values())
            before_risk_set = set(before_risk_names)
            diagnostics = {
                "total_prompts": len(prompt_keys),
                "active_prompts": len(active_prompts),
                "separation_passes": 0,
                "all_prompt_checks": 0,
                "row_materialization_seconds": 0.0,
            }
            problem._mask_reuse_risk_generation = diagnostics
            # Retain the original term order without scanning foreign buckets per row.
            choices_by_bucket = defaultdict(list)
            for key, variable in choice_variables.items():
                choices_by_bucket[key[1]].append((variable, choice_options[key]))

            def solution_value(variable):
                value = variable.varValue
                if value is None or not math.isfinite(value):
                    raise MaskReuseSolverFailure(
                        "invalid assignment during prompt-risk separation", session.records
                    )
                return value

            def separate_prompt_risks():
                current_problem = problem_ref()
                assert current_problem is not None
                diagnostics["separation_passes"] += 1
                if len(active_prompts) == len(prompt_keys):
                    # The solver session has already validated every active row.
                    return False
                # Keep every exactly nonzero assignment, including sub-.5
                # values. Native feasibility is checked by the solver session.
                edge_values = []
                if max_anchor_dropped_mass is None:
                    for start in range(len(layers)):
                        for variable, weight in outgoing[start].items():
                            value = solution_value(variable)
                            if value != 0:
                                edge_values.append((start, weight, value))
                choice_values = defaultdict(list)
                for key, variable in choice_variables.items():
                    value = solution_value(variable)
                    if value != 0:
                        choice_values[key[1]].append((choice_options[key], value))
                worst_value = solution_value(worst_prompt_risk)
                violated = []
                for prompt_key in prompt_keys:
                    if prompt_key in active_prompts:
                        continue
                    residual = prompt_risk_value(prompt_key, edge_values, choice_values)
                    residual -= worst_value
                    diagnostics["all_prompt_checks"] += 1
                    # Restore every positive row; the final assignment guard
                    # is looser than native tolerances and cannot omit a row.
                    if residual > 0:
                        violated.append(prompt_key)
                row_started = time.monotonic()
                for prompt_key in violated:
                    bucket, prompt = prompt_key
                    expression = pulp.LpAffineExpression()
                    add_anchor_risk(expression, bucket, prompt)
                    index = prompt_indices[prompt_key]
                    for variable, option in choices_by_bucket[bucket]:
                        risk = option.risk_by_prompt[index]
                        if risk != 0:
                            expression.addterm(variable, risk_scale * risk)
                    append_risk_constraint(current_problem, prompt_key, expression)
                    active_prompts.add(prompt_key)
                if violated:
                    # Preserve the eager risk-row order and position before
                    # saving constraints and already-fixed semantic objectives.
                    constraints = current_problem.constraints
                    ordered = [(name, constraints[name]) for name in before_risk_names]
                    ordered.extend(
                        (risk_names[key], constraints[risk_names[key]])
                        for key in prompt_keys
                        if key in active_prompts
                    )
                    ordered.extend(
                        (name, row)
                        for name, row in constraints.items()
                        if name not in before_risk_set and name not in all_risk_names
                    )
                    constraints.clear()
                    constraints.update(ordered)
                    diagnostics["active_prompts"] = len(active_prompts)
                diagnostics["row_materialization_seconds"] += time.monotonic() - row_started
                return bool(violated)

            problem._mask_reuse_separate_constraints = separate_prompt_risks

        if minimum_bmm1_skipped_tiles is not None:
            for bucket_index, bucket in enumerate(dataset.buckets):
                eligible = (
                    accumulators[(bucket, targets[bucket])].eligible_sum
                    * len(layers)
                    * dataset.global_num_heads
                )
                bucket_skipped = pulp.lpSum(
                    choice_options[key].bmm1_skipped_tiles * variable
                    for key, variable in choice_variables.items()
                    if key[1] == bucket
                )
                problem += (
                    bucket_skipped >= required_skipped_tiles(target_bmm1_skip_ratio, eligible),
                    f"minimum_bmm1_skipped_tiles_bucket_{bucket_index}",
                )

        def replay_assignment():
            edges = _selected_binary_keys(edge_variables)
            if not edges:
                return
            edges.sort()
            if (
                edges[0][0] != 0
                or edges[-1][1] != len(layers)
                or any(a[1] != b[0] for a, b in itertools.pairwise(edges))
            ):
                return
            if stride_paths is not None and tuple(edges) not in stride_paths.values():
                return
            anchors = tuple(layers[start] for start, _ in edges)
            nearest = {
                layer: layers[start] for start, stop in edges for layer in layers[start:stop]
            }
            chosen = _selected_binary_keys(choice_variables)
            if chosen is None:
                return
            choices = {}
            cost = sum(edge_costs[edge] for edge in edges)
            skips = dict.fromkeys(dataset.buckets, 0)
            for key in chosen:
                start, bucket, consumer, head, _ = key
                head_key = bucket, consumer, head
                if nearest[consumer] != layers[start] or consumer in anchors or head_key in choices:
                    return
                option = choice_options[key]
                choices[head_key] = option.choice
                cost += 2 * option.choice.retained_tiles
                skips[bucket] += option.bmm1_skipped_tiles
            if len(choices) != (len(layers) - len(anchors)) * dataset.global_num_heads * len(
                dataset.buckets
            ):
                return
            for bucket in dataset.buckets:
                acc = accumulators[bucket, targets[bucket]]
                eligible = acc.eligible_sum * len(layers) * dataset.global_num_heads
                if target_met and skips[bucket] < required_skipped_tiles(
                    target_bmm1_skip_ratio, eligible
                ):
                    return
            if not anchor_cap_met(anchors, targets):
                return
            return freeze_selection(
                targets, anchors, nearest, choices, cost, minimum_bmm1_skipped_tiles, target_met
            )

        def observe_assignment():
            nonlocal observed, observed_rank
            result = replay_assignment()
            if result is None or (ceiling is not None and result.risk_objective > ceiling):
                return
            rank = (result.risk_objective, result.combined_tile_cost)
            if phase == "maximum_work":
                rank = (-result.bmm1_skipped_tiles, result.risk_objective)
            if phase == "cost":
                rank = (result.combined_tile_cost, result.risk_objective)
            if observed_rank is None or rank < observed_rank:
                observed, observed_rank = result, rank

        problem._mask_reuse_observe_assignment = observe_assignment

        def supply_start(initial_values, edge_values, choice_values):
            totals = [prompt_risk_value(key, edge_values, choice_values) for key in prompt_keys]
            supplied_risk = max(totals)
            if supplied_risk != 0:
                initial_values[worst_prompt_risk] = supplied_risk
            variables = problem.variables()
            previous_values = [variable.varValue for variable in variables]
            try:
                for variable in variables:
                    variable.varValue = initial_values.get(variable, 0.0)
                start_feasible = problem.valid(1e-5)
                observe_assignment()
            finally:
                for variable, previous in zip(variables, previous_values, strict=True):
                    variable.varValue = previous
            # Absent variables are explicitly zero, not unspecified native
            # values. The adapter consumes this complete assignment once.
            # It is only a warm start: discard it if any row is violated.
            if start_feasible:
                problem._mask_reuse_initial_values = initial_values
            return supplied_risk, start_feasible

        if seed_enabled:
            # With no anchor-risk cap, each edge's maximum saving is separable
            # across heads and contexts. A longest DAG path supplies an incumbent.
            best_saving, predecessor = {0: 0}, {}
            for edge_key in edge_variables:
                start, stop = edge_key
                if start not in best_saving:
                    continue
                saving = best_saving[start] + sum(
                    seed_pair_savings[(start, consumer)] for consumer in range(start + 1, stop)
                )
                if stop not in best_saving or saving > best_saving[stop]:
                    best_saving[stop] = saving
                    predecessor[stop] = edge_key
            maximum_saving = best_saving[len(layers)]
            problem._mask_reuse_initial_diagnostics = {
                "kind": "maximum_bmm1_path_incumbent_not_optimal_risk_policy",
                "maximum_bmm1_skipped_tiles": maximum_saving,
                "minimum_bmm1_skipped_tiles": minimum_bmm1_skipped_tiles,
                "supplied": False,
            }
            if minimum_bmm1_skipped_tiles is None or maximum_saving >= minimum_bmm1_skipped_tiles:
                selected_edges = {}
                stop = len(layers)
                while stop:
                    start, end = predecessor[stop]
                    selected_edges[start] = end
                    stop = start
                initial_values = {
                    variable: 1.0
                    for (start, stop), variable in edge_variables.items()
                    if selected_edges.get(start) == stop
                }
                edge_values = [
                    (start, weight, 1.0)
                    for start in range(len(layers))
                    for variable, weight in outgoing[start].items()
                    if variable in initial_values
                ]
                choice_values = defaultdict(list)
                for (start, bucket, consumer, _), (variable, option) in seed_choices.items():
                    if layer_index[consumer] < selected_edges.get(start, 0):
                        initial_values[variable] = 1.0
                        choice_values[bucket].append((option, 1.0))
                supplied_risk, seed_feasible = supply_start(
                    initial_values, edge_values, choice_values
                )
                problem._mask_reuse_initial_diagnostics.update(
                    supplied=seed_feasible,
                    worst_prompt_total_dropped_mass=supplied_risk / risk_scale,
                    calibration_prompt_rows_checked=len(prompt_keys),
                    all_prompt_risks_valid=True,
                )

        if phase == "cost":
            problem += worst_prompt_risk <= float(ceiling) * risk_scale, "global_risk_ceiling"
        if start_policy is not None and session.config.backend == "highs":
            # Start the reduced program from the verified policy that sized it.
            indices = sorted(layer_index[anchor] for anchor in start_policy.anchors)
            start_edges = list(zip(indices, [*indices[1:], len(layers)]))
            start_keys = [
                (layer_index[start_policy.nearest[consumer]], bucket, consumer, head, choice)
                for (bucket, consumer, head), choice in start_policy.choices.items()
            ]
            if all(edge_key in edge_variables for edge_key in start_edges) and all(
                start_key in choice_by_donor for start_key in start_keys
            ):
                initial_values = {edge_variables[edge_key]: 1.0 for edge_key in start_edges}
                if stride_paths is not None:
                    for stride, path in stride_paths.items():
                        if tuple(start_edges) == path:
                            initial_values[stride_variables[stride]] = 1.0
                choice_values = defaultdict(list)
                for start_key in start_keys:
                    variable, option = choice_by_donor[start_key]
                    initial_values[variable] = 1.0
                    choice_values[start_key[1]].append((option, 1.0))
                edge_values = [
                    (start, weight, 1.0)
                    for start in indices
                    for variable, weight in outgoing[start].items()
                    if variable in initial_values
                ]
                supply_start(initial_values, edge_values, choice_values)
        expression = {
            "risk": worst_prompt_risk,
            "cost": cost_expression,
            "maximum_work": -bmm1_skipped_expression,
        }[phase]
        return stage.minimize(problem, expression, phase)

    menus = [dataset.menus[bucket] for bucket in dataset.buckets]
    tuples = list(itertools.product(*menus))
    rows, feasible, priced = search.rows, search.feasible, search.priced

    for values in tuples:
        targets = dict(zip(dataset.buckets, values, strict=True))
        required = sum(
            required_skipped_tiles(
                target_bmm1_skip_ratio, accumulators[bucket, target].eligible_sum * heads
            )
            for bucket, target in targets.items()
        )
        rows[values] = {
            "target_sparsity_by_bucket": [
                {"min_kv_tokens": b[0], "max_kv_tokens": b[1], "target_sparsity": t}
                for b, t in targets.items()
            ],
            "required_bmm1_skipped_tiles": required,
            "bmm1_eligible_tiles": eligible_bmm1_tiles(targets),
            "target_bmm1_skip_ratio": target_bmm1_skip_ratio,
            "feasible": None,
            "target_bmm1_skip_ratio_feasible": None,
        }

    def record_feasible(values, selection):
        feasible[values] = selection
        rows[values].update(
            feasible=True,
            target_bmm1_skip_ratio_feasible=True,
            combined_tile_cost=selection.combined_tile_cost,
            fallback_head_bucket_count=selection.fallback_count,
            anchors=list(selection.anchors),
            bmm1_skipped_tiles=selection.bmm1_skipped_tiles,
            achieved_bmm1_skip_ratio=selection.bmm1_skip_ratio,
            worst_prompt_model_wide_total_dropped_mass=selection.worst_prompt_total_dropped_mass,
            mean_prompt_model_wide_total_dropped_mass=selection.mean_prompt_total_dropped_mass,
        )

    def policy_variables(values, policy):
        """The variables one policy uses, and each bucket's worst-prompt risk under it."""
        anchors = sorted(layer_index[anchor] for anchor in policy.anchors)
        edges = np.zeros_like(edge_allowed)
        pairs = np.zeros((len(layers), span), dtype=bool)
        for start, stop in zip(anchors, [*anchors[1:], len(layers)]):
            edges[start, stop - start - 1] = True
            pairs[start, : stop - start - 1] = True
        shape = (len(layers), span, dataset.global_num_heads)
        donors, fallbacks, peaks = [], [], []
        for index, bucket in enumerate(dataset.buckets):
            table = bucket_tables(bucket, values[index])
            risk = table.anchor[:, anchors].sum(axis=1)
            chosen = np.zeros((*shape, dataset.global_num_heads), dtype=bool)
            exact = np.zeros(shape, dtype=bool)
            for (owner, consumer, head), choice in policy.choices.items():
                if owner != bucket:
                    continue
                start = layer_index[policy.nearest[consumer]]
                offset = layer_index[consumer] - start - 1
                if choice.fallback:
                    exact[start, offset, head] = True
                else:
                    chosen[start, offset, head, choice.donor_head] = True
                    risk = risk + table.risk[:, start, offset, head, choice.donor_head]
            donors.append(chosen)
            fallbacks.append(exact)
            peaks.append(float(risk.max()))
        return _Reduction(edges, pairs, tuple(donors), tuple(fallbacks)), peaks

    def freeing(keep, used, free):
        """Keep ``keep`` for the buckets ``free`` selects and the policy's own choices elsewhere."""
        return _Reduction(
            keep.edges,
            keep.pairs,
            tuple(a if on else b for on, a, b in zip(free, keep.donors, used.donors)),
            tuple(a if on else b for on, a, b in zip(free, keep.fallbacks, used.fallbacks)),
        )

    def run(values, phase, stages_left, ceiling=None):
        nonlocal observed, observed_rank
        previous = feasible.get(values)
        observed = (
            previous
            if previous is not None
            and (phase == "risk" or (phase == "cost" and previous.risk_objective <= ceiling))
            else None
        )
        observed_rank = None
        if observed is not None:
            observed_rank = (observed.combined_tile_cost, observed.risk_objective)
            if phase == "risk":
                observed_rank = observed_rank[::-1]
        row = rows[values]
        targets = dict(zip(dataset.buckets, values, strict=True))

        def solve(keep, stage, objective_target=None):
            return solve_path(
                targets,
                minimum_bmm1_skipped_tiles=None
                if phase == "maximum_work"
                else row["required_bmm1_skipped_tiles"],
                target_met=phase != "maximum_work",
                phase=phase,
                ceiling=ceiling,
                stage=stage,
                keep=keep,
                start_policy=None if keep in (None, _MOST_WORK) else observed,
                objective_target=objective_target,
            )

        def restrict(keep, cost_limit):
            assert observed is not None
            # With a single layout, only peak risk couples the context buckets.
            # A bucket already below the lower bound cannot improve the maximum.
            if cost_limit is None:
                if int(keep.edges.sum()) != len(observed.anchors):
                    return keep
                used, peaks = policy_variables(values, observed)
                free = [peak * (1 + 1e-12) > priced[values].bound for peak in peaks]
                return freeing(keep, used, free)
            # For the short cost dive, let only buckets with risk to spare move
            # on the verified layout. The full solve still considers all buckets.
            used, peaks = policy_variables(values, observed)
            free = [peak + float(search.tolerance) * risk_scale <= cost_limit for peak in peaks]
            if not any(free) or all(free):
                return keep
            return freeing(
                _Reduction(
                    used.edges,
                    used.pairs,
                    tuple(a | b for a, b in zip(keep.donors, used.donors)),
                    tuple(a | b for a, b in zip(keep.fallbacks, used.fallbacks)),
                ),
                used,
                free,
            )

        met = search.solve_stage(
            values,
            phase,
            stages_left,
            solve,
            lambda: observed,
            ceiling,
            restrict=restrict,
            most_work=_MOST_WORK if reducing else None,
            targets=values,
        )

        if phase == "risk" and met is False and observed is None:
            row["feasible"] = row["target_bmm1_skip_ratio_feasible"] = False
        if observed is not None and phase != "maximum_work":
            record_feasible(values, observed)
        return observed

    if reducing:
        for values in tuples:
            if remaining_seconds() <= 0:
                break
            relaxed = _PricedRelaxation(
                [bucket_tables(bucket, target) for bucket, target in zip(dataset.buckets, values)],
                edge_allowed,
                donor_allowed,
            )
            if not search.price(values, relaxed):
                continue

            layouts = (
                [priced[values].edges, relaxed.most_work_edges()]
                if stride_paths is None
                else list(stride_paths.values())
            )
            policies = []
            for edges in dict.fromkeys(layouts):
                policy = priced_policy(values, edges, relaxed.work_limit)
                if policy is not None:
                    policies.append(policy)
                    if stride_paths is None:
                        break
            if policies:
                record_feasible(
                    values, min(policies, key=lambda x: (x.risk_objective, x.combined_tile_cost))
                )

    selected = search.select(run)
    frontier = list(rows.values())
    if selected is not None:
        return selected, frontier

    if any(row["feasible"] is None for row in frontier):
        raise MaskReuseSolverError(
            "no verified topology and at least one unresolved target tuple", frontier
        )
    maxima = []
    for i, values in enumerate(tuples):
        maximum = run(values, "maximum_work", len(tuples) - i)
        if maximum is not None and rows[values]["maximum_work"].get("finished"):
            rows[values].update(
                maximum_feasible_bmm1_skipped_tiles=maximum.bmm1_skipped_tiles,
                maximum_feasible_bmm1_skip_ratio=maximum.bmm1_skip_ratio,
            )
            maxima.append(maximum)
    if maxima:
        return max(maxima, key=lambda x: x.bmm1_skipped_tiles), frontier
    anchors = layers
    exact_targets = {bucket: dataset.menus[bucket][0] for bucket in dataset.buckets}
    return (
        _FrozenSelection(
            targets=None,
            anchors=anchors,
            nearest={layer: layer for layer in layers},
            choices={},
            combined_tile_cost=2 * eligible_bmm1_tiles(exact_targets),
            fallback_count=0,
            bmm1_skipped_tiles=0,
            bmm1_eligible_tiles=eligible_bmm1_tiles(exact_targets),
            target_bmm1_skip_ratio_met=False,
            worst_prompt_total_dropped_mass=0.0,
            mean_prompt_total_dropped_mass=0.0,
            worst_individual_dropped_mass=0.0,
            risk_objective=0.0,
            exact_reason="no_joint_target_and_topology_had_a_feasible_solver_solution",
        ),
        frontier,
    )


def _canonical_evidence(evidence: Mapping[str, object]) -> dict[str, str]:
    expected = {
        "topology_discovery_capture_sha256",
        "vanilla_fit_sha256",
        "prompt_plan_sha256",
    }
    if set(evidence) != expected:
        raise MaskReuseCalibrationError(
            "topology evidence fields differ; "
            f"missing={sorted(expected - evidence.keys())}, "
            f"extra={sorted(evidence.keys() - expected)}"
        )
    return {key: _sha256(evidence[key], f"evidence.{key}") for key in sorted(expected)}


def calibrate_mask_reuse_topology(
    captures: TopologyDiscoveryCaptureSource | str | Path,
    *,
    vanilla_calibration: Mapping[str, object],
    checkpoint_manifest: VerifiedCheckpointManifest,
    evidence: Mapping[str, object],
    anchor_dropped_mass_report_threshold: float | None = None,
    max_anchor_dropped_mass: float | None = None,
    reuse_dropped_mass_report_threshold: float,
    target_bmm1_skip_ratio: float,
    solver_config: MaskReuseSolverConfig | None = None,
    donor_head_mode: str = "calibrated",
    anchor_stride_choices: Sequence[int] | None = None,
    allow_same_group_prefixes: bool = False,
    source_provenance: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Select a global candidate topology and evaluate it without held-out tuning.

    ``target_bmm1_skip_ratio`` is the minimum fraction of eligible QK tiles
    skipped by non-fallback reuse consumers across all attention layers in the
    calibration split. Among policies that meet the target, selection minimizes
    worst-prompt model-wide anchor-plus-reuse dropped mass. If the target is
    structurally infeasible,
    the returned candidate maximizes BMM1 skips and explicitly reports the gap.

    The anchor and reuse dropped-mass report thresholds only count diagnostic
    exceedances after selection. They never accept, reject, or retune a policy.

    ``same_index`` donor mode restricts reuse to the matching global head index,
    retaining exact fallback. Optional anchor strides refer to full-attention
    layer positions and restrict selection to one complete stride topology.

    Shared prefixes require separately verified whole-prefill parent provenance;
    original request multiplicities are preserved, not deduplicated.
    """
    solver_session = _SolverSession(solver_config)
    _validate_donor_head_mode(donor_head_mode)
    if not isinstance(checkpoint_manifest, VerifiedCheckpointManifest):
        raise MaskReuseCalibrationError(
            "checkpoint_manifest must be returned by verify_checkpoint_manifest"
        )
    source = (
        captures
        if isinstance(captures, TopologyDiscoveryCaptureSource)
        else load_topology_discovery_captures(captures)
    )
    fit = canonical_prefill_threshold_scale_factor(vanilla_calibration)
    params = fit["prefill"]
    assert isinstance(params, Mapping)
    fit_bounds_available = {
        "min_observed_sparsity",
        "max_observed_sparsity",
    } <= params.keys()
    dataset = (
        source.validated_dataset(fit=fit, allow_same_group_prefixes=True)
        if allow_same_group_prefixes
        else source.validated_dataset(fit=fit)
    )
    dataset.validate_inputs(
        checkpoint_manifest, dataset.attention_layers, allow_same_group_prefixes, source_provenance
    )
    stride_paths = _stride_paths(
        dataset.attention_layers, anchor_stride_choices, dataset.max_reuse_span
    )
    canonical_evidence = _canonical_evidence(evidence)
    input_sha256 = source.sha256()
    if canonical_evidence["topology_discovery_capture_sha256"] != input_sha256:
        raise MaskReuseCalibrationError(
            "evidence.topology_discovery_capture_sha256 does not match the capture file"
        )
    anchor_bound, anchor_report_threshold, objective_variant = _risk_variant(
        max_anchor_dropped_mass, anchor_dropped_mass_report_threshold
    )
    report_only = anchor_bound is None
    reuse_report_threshold = _ratio(
        reuse_dropped_mass_report_threshold, "reuse_dropped_mass_report_threshold"
    )
    bmm1_target = _ratio(target_bmm1_skip_ratio, "target_bmm1_skip_ratio")
    solver_session._remaining_seconds()
    selection, frontier = _selection_pass(
        source,
        dataset,
        target_bmm1_skip_ratio=bmm1_target,
        max_anchor_dropped_mass=anchor_bound,
        solver_session=solver_session,
        donor_head_mode=donor_head_mode,
        stride_paths=stride_paths,
    )

    consumers = [layer for layer, anchor in selection.nearest.items() if layer != anchor]
    policies = {
        bucket: _context_policy(
            bucket,
            None if selection.targets is None else selection.targets[bucket],
            consumers,
            dataset.global_num_heads,
            selection.choices,
            joint=True,
        )
        for bucket in dataset.buckets
    }
    bmm1_evaluations, metrics, replay_risks = _evaluation_pass(
        source,
        dataset,
        policies,
        selection.nearest,
        anchor_threshold=anchor_report_threshold,
        reuse_threshold=reuse_report_threshold,
        include_anchor=report_only,
        joint=True,
    )
    if source.sha256() != input_sha256:
        raise MaskReuseCalibrationError(
            "topology discovery capture file changed during calibration; discard this result"
        )

    bucket_reports = []
    overall_bmm1_calibration = bmm1_evaluations[None, "calibration"]
    for bucket in dataset.buckets:
        fallback_heads = policies[bucket].get("fallback_heads", {})
        bmm1_calibration = bmm1_evaluations[bucket, "calibration"]
        bucket_reports.append(
            {
                "min_kv_tokens": bucket[0],
                "max_kv_tokens": bucket[1],
                "selected_target_sparsity": (
                    None if selection.targets is None else selection.targets[bucket]
                ),
                "fallback_head_count": sum(len(heads) for heads in fallback_heads.values()),
                **metrics[bucket],
                "bmm1_skip_objective": {
                    "target": bmm1_target,
                    "target_met": bmm1_calibration.skipped_tiles
                    >= required_skipped_tiles(
                        bmm1_target, bmm1_calibration.model_wide_eligible_tiles
                    ),
                    "eligible_tiles": bmm1_calibration.model_wide_eligible_tiles,
                    "skipped_tiles": bmm1_calibration.skipped_tiles,
                },
            }
        )

    if selection.targets is not None and (
        overall_bmm1_calibration.model_wide_eligible_tiles != selection.bmm1_eligible_tiles
        or overall_bmm1_calibration.skipped_tiles != selection.bmm1_skipped_tiles
    ):
        raise MaskReuseCalibrationError(
            "BMM1 objective accounting differs between selection and calibration evaluation"
        )

    bmm1_objective = {
        "enabled": True,
        "metric": "model_wide_eligible_bmm1_tile_skip_ratio",
        "selection_split": "calibration",
        "comparison": ">=",
        "target": bmm1_target,
        "target_met": selection.target_bmm1_skip_ratio_met,
        "calibration_eligible_tiles": selection.bmm1_eligible_tiles,
        "minimum_required_skipped_tiles": sum(
            required_skipped_tiles(
                bmm1_target, bmm1_evaluations[(bucket, "calibration")].model_wide_eligible_tiles
            )
            for bucket in dataset.buckets
        ),
        "scope": "every_context_bucket",
        "calibration_skipped_tiles": selection.bmm1_skipped_tiles,
        "achieved": selection.bmm1_skip_ratio,
        "maximum_pooled_skip_ratio": (
            selection.bmm1_skip_ratio if selection.target_bmm1_skip_ratio_met is False else None
        ),
    }
    risk_selection_objective = {
        "metric": (
            "per_prompt_mean_across_all_attention_layers_and_heads_anchor_or_reuse_dropped_mass"
            if report_only
            else "per_prompt_mean_across_all_attention_layers_and_heads_reuse_dropped_mass"
        ),
        "selection_split": "calibration",
        "optimization": ["minimum_worst_prompt"],
        "hard_maximum": None,
        "exact_fallback_risk": 0.0,
        "worst_development_prompt_model_wide_total_dropped_mass": (
            selection.worst_prompt_total_dropped_mass
        ),
        "mean_development_prompt_model_wide_total_dropped_mass": (
            selection.mean_prompt_total_dropped_mass
        ),
        "worst_individual_dropped_mass": selection.worst_individual_dropped_mass,
    }

    constraints = {
        "anchor": {
            "selection_hard_maximum": anchor_bound,
            "report_metric": (
                "per_prompt_mean_across_selected_anchor_layers_and_heads_dropped_mass"
            ),
            "report_threshold": anchor_report_threshold,
            "report_threshold_affects_selection": not report_only,
        },
        "reuse": {
            "selection_hard_maximum": None,
            "report_metric": "per_prompt_candidate_reuse_dropped_mass",
            "report_threshold": reuse_report_threshold,
            "report_threshold_affects_selection": False,
        },
        "bmm1_skip_ratio": bmm1_objective,
    }
    if not report_only:
        constraints["anchor"] = {
            "metric": "per_prompt_mean_across_selected_anchor_layers_and_heads_dropped_mass",
            "comparison": "<=",
            "maximum": anchor_bound,
        }
        risk_selection_objective["worst_development_prompt_model_wide_dropped_mass"] = (
            selection.worst_prompt_total_dropped_mass
        )
        risk_selection_objective["mean_development_prompt_model_wide_dropped_mass"] = (
            selection.mean_prompt_total_dropped_mass
        )
    if selection.targets is None:
        selection_status = selection.exact_reason
    elif selection.target_bmm1_skip_ratio_met:
        selection_status = "target_bmm1_skip_ratio_met"
    else:
        selection_status = "target_bmm1_skip_ratio_unmet_maximum_feasible"
    report = {
        "model": dataset.model,
        "checkpoint_manifest_sha256": checkpoint_manifest.sha256,
        "selection_status": selection_status,
        "selected_anchors": list(selection.anchors),
        "combined_tile_cost": selection.combined_tile_cost,
        "fallback_head_bucket_count": selection.fallback_count,
        "risk_selection_objective": risk_selection_objective,
        "constraints": constraints,
        "joint_frontier": frontier,
        "by_bucket": bucket_reports,
        "overall": metrics[None],
    }
    provenance = {
        "calibrator": "modelopt.mask_reuse.topology_discovery",
        "objective_variant": objective_variant,
        "solver": solver_session.provenance(),
        **dataset.provenance(
            "topology_discovery_capture_schema_version", input_sha256, source_provenance
        ),
        "selection_scope": "one_global_topology_across_context_buckets",
        "selection_result": next(
            (row["selection_outcome"] for row in frontier if "selection_outcome" in row),
            {"status": "target_unmet"},
        ),
        "max_reuse_span": dataset.max_reuse_span,
        "vanilla_fit_bounds_available": fit_bounds_available,
        "selection_cost": {
            "formula": (
                "anchor: eligible_bmm1 + retained_bmm2; "
                "consumer: 2 * retained_anchor; fallback: 2 * eligible"
            ),
            "bmm1_weight": 1.0,
            "bmm2_weight": 1.0,
        },
        "bmm1_skip_objective": {
            "formula": (
                "BMM1 tiles skipped by non-fallback reuse consumers / "
                "eligible BMM1 tiles across all attention layers"
            ),
            "selection_split": "calibration",
            "requested_target": bmm1_target,
        },
        "tie_breaks": [
            *(
                ["maximum feasible model-wide BMM1 tile skip ratio"]
                if selection.target_bmm1_skip_ratio_met is False
                else []
            ),
            "minimum worst-prompt model-wide anchor-plus-reuse dropped mass"
            if report_only
            else "minimum worst-prompt model-wide reuse dropped mass",
            "within the shared risk ceiling, minimum equal-BMM total tile cost",
            "smallest target-sparsity tuple",
        ],
        "downstream_contract": (
            "freeze anchors and nearest, then project the discovery captures in the fixed-topology refit"
        ),
    }
    if selection.targets is not None:
        if max(replay_risks.values()) != selection.risk_objective:
            raise MaskReuseCalibrationError(
                "frozen topology replay disagrees with the selected risk"
            )
        provenance["selection_mode"] = "risk_band"
        provenance["worst_prompt_risk_exact"] = str(
            Fraction(selection.risk_objective)
            / (len(dataset.attention_layers) * dataset.global_num_heads)
        )
        for bucket in dataset.buckets:
            work = bmm1_evaluations[bucket, "calibration"]
            if selection.target_bmm1_skip_ratio_met and work.skipped_tiles < required_skipped_tiles(
                bmm1_target, work.model_wide_eligible_tiles
            ):
                raise MaskReuseCalibrationError(
                    "frozen topology replay failed the per-range work target"
                )
    restrictions: dict[str, object] = {}
    if donor_head_mode != "calibrated":
        restrictions["donor_head_mode"] = donor_head_mode
    if stride_paths is not None:
        restrictions["anchor_stride_choices"] = list(stride_paths)
        restrictions["selected_anchor_stride"] = next(
            (
                stride
                for stride, path in stride_paths.items()
                if tuple(dataset.attention_layers[start] for start, _ in path) == selection.anchors
            ),
            None,
        )
    if restrictions:
        provenance["candidate_restrictions"] = restrictions
    return {
        "topology_selection_schema_version": 1,
        "promotion_status": "topology_candidate_only",
        "objective_variant": objective_variant,
        "phase": "prefill",
        "producer": {"name": "modelopt", "version": modelopt.__version__},
        "model": dataset.model,
        "checkpoint_manifest_sha256": checkpoint_manifest.sha256,
        "global_num_heads": dataset.global_num_heads,
        "attention_layers": list(dataset.attention_layers),
        "max_reuse_span": dataset.max_reuse_span,
        "target_bmm1_skip_ratio": bmm1_target,
        "bmm1_skip_objective": bmm1_objective,
        "risk_selection_objective": risk_selection_objective,
        **({"reuse_selection_objective": risk_selection_objective} if not report_only else {}),
        "anchors": list(selection.anchors),
        "nearest": {str(layer): anchor for layer, anchor in selection.nearest.items()},
        "threshold_scale_factor": fit,
        "evidence": canonical_evidence,
        "discovery_context_policies": list(policies.values()),
        "constraints": constraints,
        "provenance": provenance,
        "calibration_report": report,
    }
