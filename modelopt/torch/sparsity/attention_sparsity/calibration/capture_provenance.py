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

"""Provider identity for legacy FA4 and accuracy-reference capture manifests."""

from collections.abc import Mapping

from .mask_reuse_contracts import validate_manifest_counts

__all__ = [
    "capture_deployment_geometry",
    "capture_protocol",
    "capture_source_fields",
    "capture_source_provenance",
    "validate_capture_manifest",
    "validate_capture_source",
    "validate_discovery_cells",
]

_SOURCE_SUFFIXES = (
    "",
    "_commit",
    "_git_tree",
    "_git_archive_sha256",
    "_manifest_path",
    "_manifest_sha256",
    "_directory_count",
    "_file_count",
    "_total_size_bytes",
)


def capture_source_fields(*, reference: bool) -> frozenset[str]:
    """Return the exact source fields for one capture-manifest provider."""
    prefix = "provider_source" if reference else "fa4_source"
    fields = {prefix + suffix for suffix in _SOURCE_SUFFIXES}
    if reference:
        fields.update({"provider_kind", "evidence_level"})
    return frozenset(fields)


def validate_capture_source(raw: Mapping[str, object], *, reference: bool) -> None:
    """Validate source evidence without interpreting a reference run as FA4 parity."""
    prefix = "provider_source" if reference else "fa4_source"
    if reference:
        if raw.get("provider_kind") != "triton-reference":
            raise ValueError("capture manifest provider_kind must be triton-reference")
        if raw.get("evidence_level") != "accuracy-reference-only":
            raise ValueError("reference capture evidence_level must be accuracy-reference-only")
    extended_page = raw.get("capture_manifest_schema_version") in (8, 9, 10, 11)
    if extended_page:
        page = raw.get("observed_kv_page_tokens")
        if not reference or type(page) is not int or page <= 0:
            raise ValueError("reference capture observed_kv_page_tokens must be a positive integer")
    elif "observed_kv_page_tokens" in raw:
        raise ValueError("observed KV pages require reference capture schema 8 or 9")
    for suffix, length in {
        "_commit": 40,
        "_git_tree": 40,
        "_git_archive_sha256": 64,
        "_manifest_sha256": 64,
    }.items():
        field = prefix + suffix
        value = raw.get(field)
        if (
            not isinstance(value, str)
            or len(value) != length
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"capture manifest {field} is not canonical hexadecimal evidence")
    for suffix in ("", "_manifest_path"):
        field = prefix + suffix
        if not isinstance(raw.get(field), str) or not raw[field]:
            raise ValueError(f"capture manifest {field} must be a non-empty path")
    for suffix in ("_directory_count", "_file_count", "_total_size_bytes"):
        field = prefix + suffix
        value = raw.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"capture manifest {field} must be an integer >= 0")
    if raw[prefix + "_file_count"] == 0:
        raise ValueError("capture manifest must bind at least one provider source file")


def capture_source_provenance(raw: Mapping[str, object]) -> dict[str, object]:
    """Carry provider identity into a candidate without changing the capture payload."""
    reference = raw.get("capture_manifest_schema_version") in (6, 7, 8, 9, 10, 11)
    validate_capture_source(raw, reference=reference)
    result = {field: raw[field] for field in sorted(capture_source_fields(reference=reference))}
    if raw.get("capture_manifest_schema_version") in (8, 9, 10, 11):
        result["observed_kv_page_tokens"] = raw["observed_kv_page_tokens"]
    if not reference:
        result["provider_kind"] = "fa4"
        result["evidence_level"] = "fa4-calibration-observations"
    return result


def capture_deployment_geometry(
    geometry: Mapping[str, object], source_provenance: Mapping[str, object] | None
) -> Mapping[str, object]:
    """Bind a reference candidate to observed cache pages without changing logical tiles."""
    provider = (source_provenance or {}).get("capture_provider", {})
    if not isinstance(provider, Mapping) or "observed_kv_page_tokens" not in provider:
        return geometry
    page = provider["observed_kv_page_tokens"]
    if (
        provider.get("provider_kind") != "triton-reference"
        or provider.get("evidence_level") != "accuracy-reference-only"
        or type(page) is not int
        or page <= 0
    ):
        raise ValueError("nondefault KV pages require explicit reference capture provenance")
    contract = geometry["contract"]
    if not isinstance(contract, Mapping):
        raise ValueError("deployment geometry contract must be an object")
    return {**geometry, "contract": {**contract, "kv_page_tokens": page}}


def capture_protocol(*, reference: bool, discovery: bool) -> str:
    """Select the protocol shared by manifest writers and readers."""
    if reference:
        return (
            "modelopt_vllm_mask_reuse_reference_topology_discovery_v1"
            if discovery
            else "modelopt_vllm_mask_reuse_reference_target_sparsity_v1"
        )
    return (
        "modelopt_vllm_mask_reuse_topology_discovery_v1"
        if discovery
        else "modelopt_vllm_mask_reuse_target_sparsity_v4"
    )


def validate_capture_manifest(
    raw: Mapping[str, object],
    *,
    checkpoint_sha256: str,
    model: str,
    capture_sha256: str,
    vanilla_sha256: str,
    discovery_only: bool = False,
) -> int:
    """Verify the exact manifest schema, input digests and provider for either layout."""
    version = raw.get("capture_manifest_schema_version")
    if type(version) is not int or not 4 <= version <= 11 or (discovery_only and version % 2 == 0):
        raise ValueError("unsupported capture manifest schema version")
    reference = version >= 6
    discovery = version % 2 == 1
    bundle = (
        "topology_discovery_capture_file_sha256" if discovery else "compact_capture_file_sha256"
    )
    expected = {
        "capture_protocol": capture_protocol(reference=reference, discovery=discovery),
        "model": model,
        "checkpoint_manifest_sha256": checkpoint_sha256,
        "vanilla_config_file_sha256": vanilla_sha256,
        bundle: capture_sha256,
    }
    if discovery:
        expected["capture_mode"] = "topology_discovery"
        span = raw.get("max_reuse_span")
        if type(span) is not int or span <= 0:
            raise ValueError("discovery capture requires a positive reuse span")
    fields = (
        expected.keys()
        | capture_source_fields(reference=reference)
        | {
            "capture_manifest_schema_version",
            "checkpoint_manifest_path",
            "checkpoint_file_count",
            "checkpoint_total_size_bytes",
            "plan",
            "engine_kwargs",
            "dense_shadow_validation_requested",
            "target_sparsity_hex",
            "vanilla_threshold_scale_factor",
            "vanilla_fit_sha256",
            "prompt_plan_file_sha256",
            "capture_count",
            "candidate_cell_count",
            "captures",
        }
    )
    if discovery:
        fields.add("max_reuse_span")
    if version >= 8:
        fields.add("observed_kv_page_tokens")
    if version >= 10:
        fields.add("whole_prefill")
    if fields != raw.keys():
        raise ValueError(
            f"capture manifest fields do not match schema. "
            f"missing={sorted(fields - raw.keys())}, extra={sorted(raw.keys() - fields)}"
        )
    for field, value in expected.items():
        if raw[field] != value:
            raise ValueError(f"capture manifest {field} does not match its verified input")
    if not isinstance(raw["engine_kwargs"], Mapping):
        raise ValueError("capture manifest engine_kwargs must be an object")
    if not isinstance(raw["dense_shadow_validation_requested"], bool):
        raise ValueError("capture manifest dense_shadow_validation_requested must be boolean")
    validate_capture_source(raw, reference=reference)
    validate_manifest_counts(raw)
    return version


def validate_discovery_cells(manifest, layers: int, heads: int) -> None:
    """Check the unprojected donor matrices against every manifest row."""
    span = manifest["max_reuse_span"]
    cells = heads**2 * sum(min(span, i) for i in range(layers))
    if any(row["candidate_cell_count"] != cells for row in manifest["captures"]):
        raise ValueError("discovery candidate-cell count does not match capture geometry")
