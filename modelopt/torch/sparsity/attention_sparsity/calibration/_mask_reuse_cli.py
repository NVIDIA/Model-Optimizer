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

"""Shared command-line contract for topology discovery and fixed-policy refit."""

from __future__ import annotations

from pathlib import Path

from ..plugins.mask_reuse_stream import validate_whole_prefill_captures
from ._artifacts import _canonical_json_bytes, _publish_bytes
from .capture_provenance import capture_source_provenance
from .checkpoint_manifest import stable_file_sha256, verify_checkpoint_manifest
from .mask_reuse_solver import MaskReuseSolverConfig


def add_arguments(parser, *, time_limit, path_type=Path):
    for name in ("checkpoint", "capture-manifest", "vanilla-config"):
        parser.add_argument("--" + name, type=path_type, required=True)
    parser.add_argument(
        "--checkpoint-manifest", type=Path, help="Optional external content manifest"
    )
    risk = parser.add_mutually_exclusive_group()
    risk.add_argument("--max-anchor-dropped-mass", type=float, help="Legacy hard anchor cap")
    risk.add_argument(
        "--anchor-dropped-mass-report-threshold", type=float, help="Report only (default 0.02)"
    )
    parser.add_argument("--solver", choices=("cbc", "highs"), default="highs")
    parser.add_argument("--solver-time-limit-seconds", type=float, default=time_limit)
    parser.add_argument(
        "--diagnostic-final-chunk",
        action="store_true",
        help="Allow final-chunk evidence for diagnostics",
    )
    parser.add_argument(
        "--allow-unmet-target",
        action="store_true",
        help="Export a maximum-skip candidate if the target is infeasible",
    )
    parser.add_argument(
        "--reuse-dropped-mass-report-threshold",
        type=float,
        required=True,
        help="Report only, with no effect on selection",
    )
    parser.add_argument(
        "--target-bmm1-skip-ratio",
        type=float,
        required=True,
        help="Minimum model-wide BMM1 tile skip ratio in each context bucket",
    )


def selection_options(args, *, time_limit):
    return {
        "max_anchor_dropped_mass": args.max_anchor_dropped_mass,
        "anchor_dropped_mass_report_threshold": getattr(
            args, "anchor_dropped_mass_report_threshold", None
        ),
        "solver_config": MaskReuseSolverConfig(
            backend=getattr(args, "solver", "highs"),
            time_limit_seconds=getattr(args, "solver_time_limit_seconds", time_limit),
        ),
        "reuse_dropped_mass_report_threshold": args.reuse_dropped_mass_report_threshold,
        "target_bmm1_skip_ratio": args.target_bmm1_skip_ratio,
    }


def capture_source(source, manifest, digest):
    whole = "whole_prefill" in manifest
    plan = validate_whole_prefill_captures(source, manifest) if whole else {}
    return {
        "capture_manifest_sha256": digest,
        "capture_provider": capture_source_provenance(manifest),
        "capture_scope": "whole_prefill" if whole else "final_chunk_diagnostic",
        **plan,
    }


def check_inputs(args, checkpoint, files):
    """Recheck every input against its original snapshot before publishing."""
    for path, label, expected in files:
        if stable_file_sha256(path, label=label) != expected:
            raise ValueError(f"{label} changed during calibration")
    if (
        verify_checkpoint_manifest(args.checkpoint, manifest_path=checkpoint.manifest_path)
        != checkpoint
    ):
        raise ValueError("checkpoint changed during calibration")


def unresolved(path, error):
    payload = _canonical_json_bytes(
        {"selection_status": "unresolved", "error": str(error), "solver": error.diagnostics}
    )
    try:
        _publish_bytes(path, payload)
    except OSError as publication_error:
        print(f"[ModelOpt] Could not publish unresolved report: {publication_error}")
    print(f"[ModelOpt] Selection unresolved; report: {path.resolve()}")
    return 3
