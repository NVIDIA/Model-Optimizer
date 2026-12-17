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

"""Select a global mask-reuse topology from bounded discovery captures.

The output is a development-selected, held-out-evaluated topology candidate.
Pass this artifact and the same discovery captures to ``calibrate_mask_reuse.py``
to refit head maps and thresholds with the selected anchors frozen.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

from modelopt.torch.sparsity.attention_sparsity.calibration import _mask_reuse_cli as cli
from modelopt.torch.sparsity.attention_sparsity.calibration._artifacts import (
    _canonical_json_bytes,
    _json_object,
    _publish_bytes,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.capture_provenance import (
    validate_capture_manifest,
    validate_discovery_cells,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.checkpoint_manifest import (
    read_stable_file_snapshot,
    stable_file_sha256,
    verify_checkpoint_manifest,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_contracts import (
    selection_target_met,
    validate_capture_scope,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_solver import (
    MaskReuseSolverError,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_topology import (
    calibrate_mask_reuse_topology,
    load_topology_discovery_captures,
)
from modelopt.torch.sparsity.attention_sparsity.plugins.mask_reuse_capture import (
    canonical_json_sha256,
    parse_vanilla_prefill_fit,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select a development-only global mask-reuse topology"
    )
    cli.add_arguments(parser, time_limit=600.0, path_type=None)
    parser.add_argument("--captures", required=True)
    parser.add_argument("--prompt-plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--output-report", type=Path, help="Defaults to OUTPUT.report.json")
    return parser


def _validate_manifest(
    raw: Mapping[str, object],
    *,
    checkpoint_sha256: str,
    model: str,
    capture_sha256: str,
    vanilla_sha256: str,
    prompt_sha256: str,
    fit: Mapping[str, object],
) -> None:
    validate_capture_manifest(
        raw,
        checkpoint_sha256=checkpoint_sha256,
        model=model,
        capture_sha256=capture_sha256,
        vanilla_sha256=vanilla_sha256,
        discovery_only=True,
    )
    if raw["prompt_plan_file_sha256"] != prompt_sha256 or raw[
        "vanilla_fit_sha256"
    ] != canonical_json_sha256(fit):
        raise ValueError("topology capture manifest does not match its prompt plan or fit")
    if not isinstance(raw["plan"], str) or not raw["plan"].endswith("_topology_discovery"):
        raise ValueError("topology capture manifest plan is not a discovery preset")


def run(args: argparse.Namespace) -> Path:
    captures_path = Path(args.captures)
    manifest_path = Path(args.capture_manifest)
    vanilla_path = Path(args.vanilla_config)
    prompt_path = Path(args.prompt_plan)
    output_path = Path(args.output)
    report_path = args.output_report or Path(str(output_path) + ".report.json")
    if output_path.resolve() == report_path.resolve():
        raise ValueError("topology and report output paths must differ")
    for path in (output_path, report_path):
        if path.exists() or path.is_symlink():
            raise ValueError(f"output already exists: {path}")
    capture_sha256 = stable_file_sha256(captures_path, label="topology discovery captures")
    manifest_snapshot = read_stable_file_snapshot(manifest_path, label="topology capture manifest")
    vanilla_snapshot = read_stable_file_snapshot(vanilla_path, label="vanilla calibration")
    prompt_sha256 = stable_file_sha256(prompt_path, label="prompt plan")
    checkpoint = verify_checkpoint_manifest(
        args.checkpoint, manifest_path=getattr(args, "checkpoint_manifest", None)
    )
    fit = parse_vanilla_prefill_fit(vanilla_snapshot.payload)
    manifest = _json_object(manifest_snapshot.payload, label="topology capture manifest")
    validate_capture_scope(manifest, diagnostic=getattr(args, "diagnostic_final_chunk", False))
    _validate_manifest(
        manifest,
        checkpoint_sha256=checkpoint.sha256,
        model=checkpoint.model,
        capture_sha256=capture_sha256,
        vanilla_sha256=vanilla_snapshot.sha256,
        prompt_sha256=prompt_sha256,
        fit=fit,
    )
    source = load_topology_discovery_captures(captures_path)
    source_provenance = cli.capture_source(source, manifest, manifest_snapshot.sha256)
    first = next(iter(source), None)
    if first is None:
        raise ValueError("topology capture file is empty")
    if first.max_reuse_span != manifest["max_reuse_span"]:
        raise ValueError("capture manifest max_reuse_span does not match captures")
    validate_discovery_cells(manifest, len(first.attention_layers), first.global_num_heads)
    result = calibrate_mask_reuse_topology(
        source,
        vanilla_calibration=fit,
        checkpoint_manifest=checkpoint,
        evidence={
            "topology_discovery_capture_sha256": capture_sha256,
            "vanilla_fit_sha256": str(manifest["vanilla_fit_sha256"]),
            "prompt_plan_sha256": prompt_sha256,
        },
        **cli.selection_options(args, time_limit=600.0),
        allow_same_group_prefixes="whole_prefill" in manifest,
        source_provenance=source_provenance,
    )
    provenance = result["provenance"]
    if not isinstance(provenance, dict):
        raise ValueError("selected topology provenance must be an object")
    if provenance["input_capture_count"] != manifest["capture_count"]:
        raise ValueError("capture manifest count does not match capture records")
    cli.check_inputs(
        args,
        checkpoint,
        (
            (captures_path, "topology discovery captures", capture_sha256),
            (manifest_path, "topology capture manifest", manifest_snapshot.sha256),
            (vanilla_path, "vanilla calibration", vanilla_snapshot.sha256),
            (prompt_path, "prompt plan", prompt_sha256),
        ),
    )
    if not selection_target_met(result) and not getattr(args, "allow_unmet_target", False):
        _publish_bytes(report_path, _canonical_json_bytes(result["calibration_report"]))
        raise ValueError(
            f"BMM1 target infeasible; no topology exported. Report: {report_path.resolve()}"
        )
    _publish_bytes(output_path, _canonical_json_bytes(result))
    print(f"[ModelOpt] Wrote topology candidate to {output_path.resolve()}")
    print(f"[ModelOpt] anchors={result['anchors']}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except MaskReuseSolverError as error:
        report_path = args.output_report or Path(args.output + ".report.json")
        return cli.unresolved(report_path, error)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
