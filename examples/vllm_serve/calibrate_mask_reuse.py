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

"""Build a fail-closed schema-v3 mask-reuse candidate from compact captures.

The input is compact capture JSONL emitted by ``collect_mask_reuse.py``. Its
streaming selector never expands the full consumer-head by donor-head matrix
into repeated row objects. This command cannot promote a serving policy until
the grouped inner/outer protocol is implemented and its preregistered gates pass.

See examples/vllm_serve/MASK_REUSE.md for the capture and refit commands.
The final output is candidate-only and must be rejected by serving.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

from modelopt.torch.sparsity.attention_sparsity.calibration import _mask_reuse_cli as cli
from modelopt.torch.sparsity.attention_sparsity.calibration._artifacts import (
    _canonical_json_bytes,
    _json_object,
    _publish_bytes,
    _published_files,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.capture_provenance import (
    validate_capture_manifest,
    validate_discovery_cells,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.checkpoint_manifest import (
    StableFileSnapshot,
    read_stable_file_snapshot,
    stable_file_sha256,
    verify_checkpoint_manifest,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_compact import (
    calibrate_compact_mask_reuse_policy,
    load_compact_mask_reuse_captures,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_contracts import (
    selection_target_met,
    validate_capture_scope,
    validate_model_geometry,
)
from modelopt.torch.sparsity.attention_sparsity.calibration.mask_reuse_solver import (
    DEFAULT_REFIT_TIME_LIMIT_SECONDS,
    MaskReuseSolverError,
)

_EVIDENCE_ARTIFACTS = {
    "calibration_plan_sha256": "calibration_plan",
    "family_registry_sha256": "family_registry",
    "grouped_fit_sha256": "grouped_fit",
    "outer_report_sha256": "outer_report",
}


def _load_json_snapshot(path: Path, *, label: str) -> tuple[dict[str, object], StableFileSnapshot]:
    snapshot = read_stable_file_snapshot(path, label=label)
    return _json_object(snapshot.payload, label=f"{label} at {path}"), snapshot


def _evidence_artifacts(
    args: argparse.Namespace, *, vanilla_fit_sha256: str, checkpoint_sha256: str
) -> tuple[dict[str, str], dict[str, Path]]:
    paths = {
        field: Path(getattr(args, attribute))
        for field, attribute in _EVIDENCE_ARTIFACTS.items()
        if getattr(args, attribute, None) is not None
    }
    evidence = {"vanilla_fit_sha256": vanilla_fit_sha256}
    for field, path in paths.items():
        value, snapshot = _load_json_snapshot(path, label=field)
        evidence[field] = snapshot.sha256
        if not value:
            raise ValueError(f"{field} must contain a nonempty JSON evidence object")
        if "checkpoint_manifest_sha256" in value:
            if value["checkpoint_manifest_sha256"] != checkpoint_sha256:
                raise ValueError(f"{field} belongs to a different checkpoint")
        if "vanilla_fit_sha256" in value and value["vanilla_fit_sha256"] != vanilla_fit_sha256:
            raise ValueError(f"{field} refers to a different vanilla fit")
    paths["vanilla_fit_sha256"] = args.vanilla_config
    paths["reuse_bundle_sha256"] = args.compact_captures
    evidence["reuse_bundle_sha256"] = stable_file_sha256(
        args.compact_captures, label="reuse_bundle_sha256"
    )
    return evidence, paths


def _publish_candidate_outputs(
    policy_path: Path, policy_payload: bytes, report_path: Path, report_payload: bytes
) -> None:
    if policy_path.exists() or report_path.exists():
        raise FileExistsError("candidate outputs already exist; refusing to overwrite them")
    with _published_files((report_path, report_payload), (policy_path, policy_payload)):
        pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a fail-closed schema-v3 candidate from schema-v4 mask-reuse capture evidence"
        ),
        allow_abbrev=False,
    )
    cli.add_arguments(parser, time_limit=DEFAULT_REFIT_TIME_LIMIT_SECONDS)
    parser.add_argument("--compact-captures", type=Path, required=True, help="Collector JSONL")
    parser.add_argument(
        "--topology", type=Path, required=True, help="Anchor and nearest-layer JSON"
    )
    for name in _EVIDENCE_ARTIFACTS.values():
        parser.add_argument(
            "--" + name.replace("_", "-"), type=Path, help="Optional additional provenance JSON"
        )

    parser.add_argument(
        "--previous-candidate",
        type=Path,
        help="Use a capture-matched prior policy as the initial head assignment",
    )
    parser.add_argument("--topology-sha256", help="Expected SHA-256 of the topology file")
    parser.add_argument("--output-policy", type=Path, default=Path("mask_reuse_candidate.json"))
    parser.add_argument(
        "--output-report", type=Path, default=Path("mask_reuse_calibration_report.json")
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.output_policy.resolve() == args.output_report.resolve():
        parser.error("--output-policy and --output-report must be different paths")
    for path in (args.output_policy, args.output_report):
        if path.exists() or path.is_symlink():
            parser.error(f"output already exists: {path}")

    try:
        checkpoint = verify_checkpoint_manifest(
            args.checkpoint, manifest_path=args.checkpoint_manifest
        )
        vanilla_config, vanilla_snapshot = _load_json_snapshot(
            args.vanilla_config, label="vanilla config"
        )
        topology, topology_snapshot = _load_json_snapshot(args.topology, label="topology")
        capture_manifest, capture_manifest_snapshot = _load_json_snapshot(
            args.capture_manifest, label="capture manifest"
        )
        evidence, evidence_paths = _evidence_artifacts(
            args, vanilla_fit_sha256=vanilla_snapshot.sha256, checkpoint_sha256=checkpoint.sha256
        )
        capture_manifest_sha256 = capture_manifest_snapshot.sha256
        topology_sha256 = topology_snapshot.sha256
        if args.topology_sha256 is not None and args.topology_sha256 != topology_sha256:
            raise ValueError("topology file SHA-256 does not match --topology-sha256")
        previous = None
        prior_provenance = {}
        donor_mode = "calibrated"
        if "topology_selection_schema_version" in topology:
            if (
                type(topology["topology_selection_schema_version"]) is not int
                or topology["topology_selection_schema_version"] != 1
                or topology.get("checkpoint_manifest_sha256") != checkpoint.sha256
                or topology.get("model") != checkpoint.model
                or topology.get("promotion_status") != "topology_candidate_only"
            ):
                raise ValueError("discovered topology does not match its schema or checkpoint")
            if not selection_target_met(topology) and not args.allow_unmet_target:
                raise ValueError("discovered topology did not meet the BMM1 skip target")
            validate_model_geometry(
                checkpoint, topology["attention_layers"], topology["global_num_heads"]
            )
            if sorted(int(layer) for layer in topology["nearest"]) != topology["attention_layers"]:
                raise ValueError("topology nearest mapping does not cover attention_layers")
            donor_mode = (
                topology["provenance"]
                .get("candidate_restrictions", {})
                .get("donor_head_mode", "calibrated")
            )
            topology = {key: topology[key] for key in ("anchors", "nearest")}
        validate_capture_scope(capture_manifest, diagnostic=args.diagnostic_final_chunk)
        validate_capture_manifest(
            capture_manifest,
            checkpoint_sha256=checkpoint.sha256,
            model=checkpoint.model,
            capture_sha256=evidence["reuse_bundle_sha256"],
            vanilla_sha256=evidence["vanilla_fit_sha256"],
        )
        discovery = capture_manifest.get("capture_mode") == "topology_discovery"
        source = (
            load_compact_mask_reuse_captures(
                args.compact_captures,
                topology=topology,
                discovery_span=capture_manifest["max_reuse_span"],
            )
            if discovery
            else load_compact_mask_reuse_captures(args.compact_captures)
        )
        provenance = cli.capture_source(source, capture_manifest, capture_manifest_sha256)
        first = next(iter(source), None)
        if first is None:
            raise ValueError("capture file is empty")
        if discovery:
            layers = len(first.anchor_stats_by_layer) + len(first.consumer_layers)
            validate_discovery_cells(capture_manifest, layers, first.global_num_heads)
        if args.previous_candidate:
            previous, snapshot = _load_json_snapshot(
                args.previous_candidate, label="prior candidate"
            )
            prior_provenance["previous_candidate_sha256"] = snapshot.sha256
        artifact = calibrate_compact_mask_reuse_policy(
            source,
            vanilla_calibration=vanilla_config,
            topology=topology,
            checkpoint_manifest=checkpoint,
            evidence=evidence,
            **cli.selection_options(args, time_limit=DEFAULT_REFIT_TIME_LIMIT_SECONDS),
            allow_same_group_prefixes="whole_prefill" in capture_manifest,
            previous_candidate=previous,
            donor_head_mode=donor_mode,
            source_provenance={
                **prior_provenance,
                **provenance,
                "topology_file_sha256": topology_sha256,
            },
        )
        provenance = artifact.get("provenance")
        if not isinstance(provenance, dict):
            raise ValueError("calibrator returned no provenance object")
        if provenance.get("input_capture_count") != capture_manifest["capture_count"]:
            raise ValueError("calibrator capture count does not match capture manifest")
        if discovery:
            provenance["discovery_projection"] = {
                "source_candidate_cell_count": capture_manifest["candidate_cell_count"],
                "topology_sha256": topology_sha256,
                "source_capture_sha256": evidence["reuse_bundle_sha256"],
            }
        elif provenance.get("candidate_cell_count") != capture_manifest["candidate_cell_count"]:
            raise ValueError("calibrator candidate-cell count does not match capture manifest")
        cli.check_inputs(
            args,
            checkpoint,
            [
                *((path, field, evidence[field]) for field, path in evidence_paths.items()),
                (args.capture_manifest, "capture manifest", capture_manifest_sha256),
                (args.topology, "topology", topology_sha256),
            ],
        )
    except MaskReuseSolverError as error:
        return cli.unresolved(args.output_report, error)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if (
        artifact.get("promotion_status") != "candidate_only"
        or artifact.get("deployment_geometry_validated") is not False
    ):
        parser.error("calibrator did not return a fail-closed candidate-only artifact")

    report = artifact.get("calibration_report")
    if not isinstance(report, Mapping):
        parser.error("calibrator returned no calibration_report object")

    if not selection_target_met(artifact) and not args.allow_unmet_target:
        payload = _canonical_json_bytes(report)
        try:
            _publish_bytes(args.output_report, payload)
        except OSError as error:
            parser.error(f"could not publish infeasibility report: {error}")
        print(
            f"[ModelOpt] BMM1 target infeasible; no policy exported. Report: {args.output_report.resolve()}"
        )
        return 2

    try:
        policy_payload = _canonical_json_bytes(artifact)
        policy_digest = sha256(policy_payload).hexdigest()
        report_payload = _canonical_json_bytes({**report, "candidate_policy_sha256": policy_digest})
        _publish_candidate_outputs(
            args.output_policy, policy_payload, args.output_report, report_payload
        )
    except OSError as error:
        parser.error(f"could not write calibration outputs: {error}")

    print(f"[ModelOpt] Wrote fail-closed mask-reuse candidate to {args.output_policy.resolve()}")
    print(f"[ModelOpt] Wrote calibration report to {args.output_report.resolve()}")
    print(f"MASK_REUSE_FA4_CANDIDATE_SHA256={policy_digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
