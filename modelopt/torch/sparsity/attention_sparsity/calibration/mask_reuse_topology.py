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

"""Validate complete per-layer topology discovery captures."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

from .mask_reuse import AnchorLayerStats, MaskReuseCalibrationError, _dropped_mass_matrix
from .mask_reuse_compact import (
    _Capture,
    _capture_fields,
    _CaptureDataset,
    _CaptureSource,
    _validate_records,
)
from .mask_reuse_contracts import _discovery_edges, _discovery_layout

__all__ = [
    "TopologyDiscoveryCapture",
    "TopologyDiscoveryCaptureSource",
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
